"""Loss functions.

L_seg   = 0.50 * WCE + 0.30 * Dice + 0.20 * FocalTversky
L_bnd   = 0.50 * BCE + 0.50 * BoundaryDice
L_total = L_seg + 0.15 * L_bnd
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, num_classes=3, smooth=1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, pred, target):
        prob = F.softmax(pred, dim=1)
        oh = F.one_hot(target, self.num_classes).permute(0, 3, 1, 2).float()
        inter = (oh * prob).sum(dim=(2, 3))
        union = (oh + prob).sum(dim=(2, 3))
        dice = (2 * inter + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class FocalTverskyLoss(nn.Module):
    def __init__(self, num_classes=3, alpha=0.65, beta=0.35, gamma=0.75, smooth=1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, pred, target):
        prob = F.softmax(pred, dim=1)
        oh = F.one_hot(target, self.num_classes).permute(0, 3, 1, 2).float()
        tp = (oh * prob).sum(dim=(2, 3))
        fp = ((1 - oh) * prob).sum(dim=(2, 3))
        fn = (oh * (1 - prob)).sum(dim=(2, 3))
        tv = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        return torch.pow(1 - tv, self.gamma).mean()


class SegLoss(nn.Module):
    def __init__(self, class_weights, num_classes=3):
        super().__init__()
        self.register_buffer("class_weights", class_weights)
        self.dc = DiceLoss(num_classes)
        self.ftv = FocalTverskyLoss(num_classes)

    def forward(self, pred, target):
        ce = F.cross_entropy(pred, target, weight=self.class_weights, reduction="mean")
        return 0.50 * ce + 0.30 * self.dc(pred, target) + 0.20 * self.ftv(pred, target)


class BoundaryDiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = pred.view(pred.size(0), -1)
        target = target.view(target.size(0), -1)
        inter = (pred * target).sum(dim=1)
        union = pred.sum(dim=1) + target.sum(dim=1)
        dice = (2 * inter + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class TotalLoss(nn.Module):
    def __init__(self, class_weights, num_classes=3, boundary_weight=0.15):
        super().__init__()
        self.seg = SegLoss(class_weights, num_classes)
        self.bce = nn.BCELoss()
        self.bdice = BoundaryDiceLoss()
        self.boundary_weight = boundary_weight

    def forward(self, seg_out, bound_out, masks, boundaries):
        loss_seg = self.seg(seg_out, masks)
        loss_bnd = 0.5 * self.bce(bound_out, boundaries) + 0.5 * self.bdice(bound_out, boundaries)
        return loss_seg + self.boundary_weight * loss_bnd
