"""Boundary-Aware Mamba U-Net (BA-Mamba U-Net) architecture.

ResNet50 encoder (ImageNet) -> 1x1 channel reduction (2048 -> 512)
-> two Visual Mamba bridge blocks -> U-Net decoder (Visual Mamba in the
first two stages, SE attention in all stages) -> segmentation head and
boundary head.

Parameter names are kept identical to the original training script so
that checkpoints produced by it load with ``strict=True``.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

try:
    from mamba_ssm import Mamba

    MAMBA_AVAILABLE = True
except ImportError:
    Mamba = None
    MAMBA_AVAILABLE = False


class MambaSSMFallback(nn.Module):
    """Gated depthwise-convolution sequence mixer.

    Used automatically when the ``mamba-ssm`` package is not installed.
    The results reported in the accompanying manuscript were obtained with
    this module (see README).
    """

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        d_inner = int(d_model * expand)

        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            d_inner,
            d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=d_inner,
            bias=True,
        )
        self.act = nn.SiLU()
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        residual = x
        xz = self.in_proj(x)
        x_, z = xz.chunk(2, dim=-1)

        x_ = x_.transpose(1, 2)
        x_ = self.conv1d(x_)[..., : x_.shape[-1]]
        x_ = x_.transpose(1, 2)

        x_ = self.act(x_)
        z = self.act(z)

        out = self.out_proj(x_ * z)
        return self.norm(out + residual)


def _sequence_mixer(dim, d_state, d_conv, expand):
    if MAMBA_AVAILABLE:
        return Mamba(dim, d_state=d_state, d_conv=d_conv, expand=expand)
    return MambaSSMFallback(dim, d_state, d_conv, expand)


class VisualMambaBlock(nn.Module):
    """Four-directional (LR, RL, TD, DT) scan block with residual FFN."""

    def __init__(self, dim, d_state=16, d_conv=4, expand=2, drop=0.0):
        super().__init__()

        self.norm = nn.LayerNorm(dim)

        self.mamba_lr = _sequence_mixer(dim, d_state, d_conv, expand)
        self.mamba_rl = _sequence_mixer(dim, d_state, d_conv, expand)
        self.mamba_td = _sequence_mixer(dim, d_state, d_conv, expand)
        self.mamba_dt = _sequence_mixer(dim, d_state, d_conv, expand)

        self.proj = nn.Linear(dim, dim, bias=False)
        self.drop = nn.Dropout(drop)
        self.norm2 = nn.LayerNorm(dim)

        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(dim * 4, dim),
            nn.Dropout(drop),
        )

    def forward(self, x):
        B, C, H, W = x.shape

        tokens = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
        tokens = self.norm(tokens)

        lr = self.mamba_lr(tokens)
        rl = self.mamba_rl(tokens.flip(1)).flip(1)

        td_tokens = tokens.reshape(B, H, W, C).permute(0, 2, 1, 3).reshape(B, H * W, C)
        td = self.mamba_td(td_tokens)
        dt = self.mamba_dt(td_tokens.flip(1)).flip(1)

        fused = (lr + rl + td + dt) / 4.0
        fused = self.drop(self.proj(fused))

        tokens_out = tokens + fused
        tokens_out = tokens_out + self.ffn(self.norm2(tokens_out))

        out = tokens_out.reshape(B, H, W, C).permute(0, 3, 1, 2)
        return x + out


class SEBlock(nn.Module):
    """Squeeze-and-excitation channel attention (reduction ratio 8)."""

    def __init__(self, channels, ratio=8):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // ratio, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        B, C, _, _ = x.shape
        w = self.gap(x).view(B, C)
        w = self.fc(w).view(B, C, 1, 1)
        return x * w


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, use_mamba=True, use_se=True, d_state=8, drop=0.0):
        super().__init__()

        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.skip_proj = nn.Conv2d(skip_ch, out_ch, 1, bias=False)
        self.conv = ConvBlock(in_ch + out_ch, out_ch)
        self.mamba = VisualMambaBlock(out_ch, d_state=d_state, drop=drop) if use_mamba else None
        self.se = SEBlock(out_ch) if use_se else None

    def forward(self, x, skip):
        x = self.up(x)
        skip = self.skip_proj(skip)

        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)

        x = self.conv(torch.cat([x, skip], dim=1))

        if self.mamba is not None:
            x = self.mamba(x)
        if self.se is not None:
            x = self.se(x)
        return x


class BoundaryHead(nn.Module):
    """Two 3x3 convolutions + one 1x1 convolution + sigmoid."""

    def __init__(self, in_ch):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.head(x)


class BAMambaUNet(nn.Module):
    """Boundary-Aware Mamba U-Net.

    Returns ``(seg_logits, boundary_prob)`` with shapes
    ``(B, num_classes, H, W)`` and ``(B, 1, H, W)``.
    """

    def __init__(self, num_classes=3, d_state=16, pretrained=True):
        super().__init__()

        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet50(weights=weights)

        self.enc0 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.pool = backbone.maxpool
        self.enc1 = backbone.layer1
        self.enc2 = backbone.layer2
        self.enc3 = backbone.layer3
        self.enc4 = backbone.layer4

        self.bridge_reduce = nn.Sequential(
            nn.Conv2d(2048, 512, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        self.bridge_mamba1 = VisualMambaBlock(512, d_state=d_state, drop=0.1)
        self.bridge_mamba2 = VisualMambaBlock(512, d_state=d_state, drop=0.1)

        self.dec1 = DecoderBlock(512, 1024, 256, use_mamba=True, use_se=True, d_state=d_state // 2, drop=0.05)
        self.dec2 = DecoderBlock(256, 512, 128, use_mamba=True, use_se=True, d_state=d_state // 2, drop=0.05)
        self.dec3 = DecoderBlock(128, 256, 64, use_mamba=False, use_se=True)
        self.dec4 = DecoderBlock(64, 64, 32, use_mamba=False, use_se=True)

        self.final_up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.final_conv = ConvBlock(32, 32)

        self.seg_head = nn.Conv2d(32, num_classes, 1)
        self.boundary_head = BoundaryHead(32)

    def forward(self, x):
        s0 = self.enc0(x)
        s1 = self.pool(s0)

        s2 = self.enc1(s1)
        s3 = self.enc2(s2)
        s4 = self.enc3(s3)
        b = self.enc4(s4)

        b = self.bridge_reduce(b)
        b = self.bridge_mamba1(b)
        b = self.bridge_mamba2(b)

        d1 = self.dec1(b, s4)
        d2 = self.dec2(d1, s3)
        d3 = self.dec3(d2, s2)
        d4 = self.dec4(d3, s0)

        out = self.final_conv(self.final_up(d4))

        return self.seg_head(out), self.boundary_head(out)


# Backwards-compatible name used by the original scripts.
MambaUNet = BAMambaUNet
