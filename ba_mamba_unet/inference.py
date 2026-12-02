"""Test-time augmentation and metric computation."""

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def predict_tta(model, images, with_boundary=False):
    """Four-way TTA: identity, horizontal flip, vertical flip, both flips.

    Returns averaged class probabilities (and boundary probabilities if
    ``with_boundary`` is True).
    """
    model.eval()
    flips = [None, [-1], [-2], [-1, -2]]
    probs, bnds = [], []

    for dims in flips:
        x = images if dims is None else images.flip(dims)
        logits, boundary = model(x)
        p = F.softmax(logits, dim=1)
        if dims is not None:
            p = p.flip(dims)
            boundary = boundary.flip(dims)
        probs.append(p)
        bnds.append(boundary)

    prob = sum(probs) / 4.0
    if with_boundary:
        return prob, sum(bnds) / 4.0
    return prob


def update_confusion_matrix(cm, pred, target, num_classes=3):
    pred = pred.reshape(-1).cpu().numpy()
    target = target.reshape(-1).cpu().numpy()
    valid = (target >= 0) & (target < num_classes)
    cm += np.bincount(
        num_classes * target[valid].astype(np.int64) + pred[valid],
        minlength=num_classes ** 2,
    ).reshape(num_classes, num_classes)
    return cm


def metrics_from_confusion_matrix(cm):
    """Class-wise IoU, Dice, precision, recall and F1 plus pixel accuracy.

    Metrics are computed from pixel counts accumulated over the whole split
    and macro-averaged over classes.
    """
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp

    def div(a, b):
        return np.divide(a, b, out=np.zeros_like(a), where=b != 0)

    precision = div(tp, tp + fp)
    recall = div(tp, tp + fn)
    return {
        "iou": div(tp, tp + fp + fn),
        "dice": div(2 * tp, 2 * tp + fp + fn),
        "precision": precision,
        "recall": recall,
        "f1": div(2 * precision * recall, precision + recall),
        "pixel_accuracy": tp.sum() / cm.sum() if cm.sum() > 0 else 0.0,
    }
