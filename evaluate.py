"""Evaluate a trained BA-Mamba U-Net on the test split with 4-way TTA,
and produce class-wise Grad-CAM and boundary-head visualisations.

Example:
    python evaluate.py --checkpoint checkpoints/ba_mamba_unet.pth --data-root data --out results
"""

import argparse
import csv
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ba_mamba_unet.data import CLASS_NAMES, NUM_CLASSES, SegDataset, mask_to_rgb
from ba_mamba_unet.inference import metrics_from_confusion_matrix, predict_tta, update_confusion_matrix
from ba_mamba_unet.model import MAMBA_AVAILABLE, BAMambaUNet

DISPLAY_NAMES = ["Low-risk", "Safe", "Risky"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", default="data")
    p.add_argument("--split", default="test")
    p.add_argument("--out", default="results")
    p.add_argument("--img-size", type=int, default=512)
    p.add_argument("--num-xai", type=int, default=6, help="number of images with Grad-CAM panels")
    p.add_argument("--no-panels", action="store_true", help="skip per-image prediction panels")
    return p.parse_args()


def load_model(path, device):
    model = BAMambaUNet(num_classes=NUM_CLASSES, d_state=16, pretrained=False).to(device)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    print(f"Loaded checkpoint (epoch {ckpt.get('epoch', '?')}, best val mIoU {ckpt.get('best_miou', '?')})")
    return model


# ----------------------------------------------------------------- Grad-CAM

def gradcam(model, image, prediction):
    """Class-wise Grad-CAM on ``model.final_conv``.

    The target score for class c is the mean logit of c over the pixels
    predicted as c.
    """
    store = {}
    handle = model.final_conv.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
    try:
        with torch.enable_grad():
            model.zero_grad(set_to_none=True)
            logits, _ = model(image)
            act = store["act"]
            cams, present = [], []
            for c in range(NUM_CLASSES):
                region = (prediction == c).float()
                n = region.sum()
                if n.item() == 0:
                    cams.append(np.zeros(image.shape[-2:], np.float32))
                    present.append(False)
                    continue
                score = (logits[:, c] * region).sum() / n
                grads = torch.autograd.grad(score, act, retain_graph=True)[0]
                cam = F.relu((grads.mean(dim=(2, 3), keepdim=True) * act).sum(dim=1, keepdim=True))
                cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
                rng = cam.max() - cam.min()
                cam = (cam - cam.min()) / rng if rng.item() > 1e-8 else torch.zeros_like(cam)
                cams.append(cam.detach().cpu().numpy())
                present.append(True)
    finally:
        handle.remove()
    return cams, present


def heat_overlay(image, cam, alpha=0.45):
    heat = cv2.applyColorMap(np.uint8(np.clip(cam, 0, 1) * 255), cv2.COLORMAP_JET)
    return cv2.addWeighted(image, 1 - alpha, cv2.cvtColor(heat, cv2.COLOR_BGR2RGB), alpha, 0)


# ----------------------------------------------------------------- figures

def save_panel(path, image, gt, pred, title):
    overlay = cv2.addWeighted(image, 0.6, mask_to_rgb(pred), 0.4, 0)
    error = (gt != pred).astype(np.uint8) * 255
    fig, ax = plt.subplots(1, 5, figsize=(22, 5))
    for a, img, t in zip(ax, [image, mask_to_rgb(gt), mask_to_rgb(pred), overlay, error],
                         ["Image", "Ground truth", "Prediction", "Overlay", "Error map"]):
        a.imshow(img, cmap="gray" if t == "Error map" else None)
        a.set_title(t)
        a.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_xai_panel(path, image, gt, pred, cams, present, boundary, title):
    overlay = cv2.addWeighted(image, 0.6, mask_to_rgb(pred), 0.4, 0)
    fig, ax = plt.subplots(2, 4, figsize=(16, 8))
    top = [(image, "Image"), (mask_to_rgb(gt), "Ground truth"),
           (mask_to_rgb(pred), "Prediction"), (overlay, "Prediction overlay")]
    for a, (img, t) in zip(ax[0], top):
        a.imshow(img)
        a.set_title(t)
    for c in range(NUM_CLASSES):
        ax[1, c].imshow(heat_overlay(image, cams[c]))
        ax[1, c].set_title(f"{DISPLAY_NAMES[c]} Grad-CAM" + ("" if present[c] else " (absent)"))
    ax[1, 3].imshow(boundary, cmap="magma", vmin=0, vmax=1)
    ax[1, 3].set_title("Boundary head")
    for a in ax.flat:
        a.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix(cm, out_dir, normalized):
    data = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) if normalized else cm
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(data, vmin=0, vmax=1) if normalized else ax.imshow(data)
    ax.set_title("Normalized confusion matrix" if normalized else "Confusion matrix")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Ground-truth class")
    ax.set_xticks(range(NUM_CLASSES), DISPLAY_NAMES)
    ax.set_yticks(range(NUM_CLASSES), DISPLAY_NAMES)
    thr = data.max() / 2
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            v = data[i, j]
            txt = f"{v * 100:.2f}%" if normalized else f"{int(v):,}"
            ax.text(j, i, txt, ha="center", va="center", color="white" if v > thr else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    name = "normalized_confusion_matrix.png" if normalized else "confusion_matrix.png"
    fig.savefig(os.path.join(out_dir, name), dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_metric_charts(m, out_dir):
    for key, label in [("iou", "IoU"), ("dice", "Dice")]:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(range(NUM_CLASSES), m[key])
        ax.set_xticks(range(NUM_CLASSES), DISPLAY_NAMES)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(label)
        ax.set_title(f"Class-wise {label}")
        for i, v in enumerate(m[key]):
            ax.text(i, min(v + 0.02, 1.02), f"{v:.4f}", ha="center")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"{key}.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    x, w = np.arange(NUM_CLASSES), 0.25
    for off, key, label in [(-w, "precision", "Precision"), (0, "recall", "Recall"), (w, "f1", "F1-score")]:
        ax.bar(x + off, m[key], w, label=label)
    ax.set_xticks(x, DISPLAY_NAMES)
    ax.set_ylim(0, 1.05)
    ax.set_title("Class-wise precision, recall and F1-score")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "precision_recall_f1.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_csvs(m, cm, out_dir):
    with open(os.path.join(out_dir, "metrics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "iou", "dice", "precision", "recall", "f1"])
        for i, name in enumerate(CLASS_NAMES):
            w.writerow([name] + [f"{m[k][i]:.6f}" for k in ["iou", "dice", "precision", "recall", "f1"]])
        w.writerow(["macro_mean"] + [f"{m[k].mean():.6f}" for k in ["iou", "dice", "precision", "recall", "f1"]])
        w.writerow([])
        w.writerow(["pixel_accuracy", f"{m['pixel_accuracy']:.6f}"])

    with open(os.path.join(out_dir, "confusion_matrix.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ground_truth \\ prediction"] + CLASS_NAMES)
        for i, name in enumerate(CLASS_NAMES):
            w.writerow([name] + cm[i].tolist())


# ----------------------------------------------------------------- main

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | sequence mixer: {'mamba-ssm' if MAMBA_AVAILABLE else 'MambaSSMFallback'}")

    dirs = {k: os.path.join(args.out, k) for k in ["panels", "xai"]}
    for d in [args.out, *dirs.values()]:
        os.makedirs(d, exist_ok=True)

    dataset = SegDataset(args.data_root, args.split, args.img_size, augment=False)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    model = load_model(args.checkpoint, device)

    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    for idx, (image, mask, _, names) in enumerate(loader):
        image = image.to(device)
        prob, boundary = predict_tta(model, image, with_boundary=True)
        pred = prob.argmax(dim=1)
        update_confusion_matrix(cm, pred, mask, NUM_CLASSES)

        stem = os.path.splitext(names[0])[0]
        rgb = (image[0].cpu().numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8)
        gt_np, pred_np = mask[0].numpy(), pred[0].cpu().numpy()

        if not args.no_panels:
            save_panel(os.path.join(dirs["panels"], f"{stem}.png"), rgb, gt_np, pred_np, names[0])

        if idx < args.num_xai:
            cams, present = gradcam(model, image, pred)
            save_xai_panel(os.path.join(dirs["xai"], f"{stem}_xai.png"), rgb, gt_np, pred_np,
                           cams, present, boundary[0, 0].cpu().numpy(), names[0])

        print(f"\r{idx + 1}/{len(loader)}", end="")
    print()

    m = metrics_from_confusion_matrix(cm)
    save_confusion_matrix(cm, args.out, normalized=False)
    save_confusion_matrix(cm, args.out, normalized=True)
    save_metric_charts(m, args.out)
    save_csvs(m, cm, args.out)

    for i, name in enumerate(CLASS_NAMES):
        print(f"{name:9s} IoU {m['iou'][i]:.4f}  Dice {m['dice'][i]:.4f}  "
              f"P {m['precision'][i]:.4f}  R {m['recall'][i]:.4f}  F1 {m['f1'][i]:.4f}")
    print(f"PA {m['pixel_accuracy']:.4f} | mIoU {m['iou'].mean():.4f} | mDice {m['dice'].mean():.4f} | "
          f"mPrecision {m['precision'].mean():.4f} | mRecall {m['recall'].mean():.4f} | mF1 {m['f1'].mean():.4f}")
    print(f"Results written to {args.out}")


if __name__ == "__main__":
    main()
