"""Train BA-Mamba U-Net on the UAV landing-risk dataset.

Example:
    python train.py --data-root data --output checkpoints/ba_mamba_unet.pth
"""

import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ba_mamba_unet.data import NUM_CLASSES, SegDataset
from ba_mamba_unet.inference import metrics_from_confusion_matrix, update_confusion_matrix
from ba_mamba_unet.losses import TotalLoss
from ba_mamba_unet.model import MAMBA_AVAILABLE, BAMambaUNet


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data")
    p.add_argument("--output", default="checkpoints/ba_mamba_unet.pth")
    p.add_argument("--img-size", type=int, default=512)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--early-stop", type=int, default=30)
    p.add_argument("--class-weights", type=float, nargs=3, default=[1.0, 1.0, 2.2])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=0)
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    with torch.set_grad_enabled(training):
        for images, masks, boundaries, _ in loader:
            images = images.to(device)
            masks = masks.to(device)
            boundaries = boundaries.to(device)

            seg_out, bound_out = model(images)
            loss = criterion(seg_out, bound_out, masks, boundaries)

            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item()
            update_confusion_matrix(cm, seg_out.argmax(dim=1), masks, NUM_CLASSES)

    miou = metrics_from_confusion_matrix(cm)["iou"].mean()
    return total_loss / len(loader), float(miou)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device: {device}")
    print(f"Sequence mixer: {'mamba-ssm' if MAMBA_AVAILABLE else 'MambaSSMFallback'}")

    train_ds = SegDataset(args.data_root, "train", args.img_size, augment=True)
    val_ds = SegDataset(args.data_root, "validation", args.img_size, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    model = BAMambaUNet(num_classes=NUM_CLASSES, d_state=16).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    criterion = TotalLoss(torch.tensor(args.class_weights), NUM_CLASSES).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=7, min_lr=1e-7
    )

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    best_miou, patience = 0.0, 0

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_miou = run_epoch(model, train_loader, criterion, device, optimizer)
        vl_loss, vl_miou = run_epoch(model, val_loader, criterion, device)
        scheduler.step(vl_miou)

        msg = (f"Epoch {epoch:3d}/{args.epochs} | train loss {tr_loss:.4f} mIoU {tr_miou:.4f} | "
               f"val loss {vl_loss:.4f} mIoU {vl_miou:.4f} | lr {optimizer.param_groups[0]['lr']:.2e}")

        if vl_miou > best_miou:
            best_miou, patience = vl_miou, 0
            torch.save({"epoch": epoch, "model": model.state_dict(), "best_miou": best_miou}, args.output)
            msg += "  [saved]"
        else:
            patience += 1
        print(msg)

        if patience >= args.early_stop:
            print(f"Early stopping: no improvement for {args.early_stop} epochs.")
            break

    print(f"Best validation mIoU: {best_miou:.4f}")
    print(f"Evaluate with: python evaluate.py --checkpoint {args.output} --data-root {args.data_root}")


if __name__ == "__main__":
    main()
