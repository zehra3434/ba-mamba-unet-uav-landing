"""Dataset loading and boundary-target generation."""

import os
import random
from glob import glob

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

NUM_CLASSES = 3
CLASS_NAMES = ["low_risk", "safe", "risky"]

# RGB colours used for visualisation: yellow, green, red.
CLASS_COLORS = np.array(
    [
        [255, 255, 0],
        [0, 255, 0],
        [255, 0, 0],
    ],
    dtype=np.uint8,
)


def mask_to_rgb(mask):
    mask = np.clip(np.asarray(mask, dtype=np.int64), 0, NUM_CLASSES - 1)
    return CLASS_COLORS[mask]


def create_boundary_mask(mask):
    """Boundary target: Canny edges on the class mask, dilated with a 3x3 kernel."""
    mask_scaled = mask.astype(np.uint8) * 80
    edges = cv2.Canny(mask_scaled, 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    return (edges / 255.0).astype(np.float32)


class SegDataset(Dataset):
    """Reads ``<root>/<split>/images/*.jpg`` and ``<root>/<split>/masks/*.png``.

    Masks store class ids directly (0 = low-risk, 1 = safe, 2 = risky).
    Images are resized to ``img_size`` and scaled to [0, 1].

    Returns ``(image, mask, boundary, filename)``.
    """

    def __init__(self, root_dir, split, img_size=512, augment=False):
        self.img_dir = os.path.join(root_dir, split, "images")
        self.mask_dir = os.path.join(root_dir, split, "masks")
        self.img_size = img_size
        self.augment = augment

        self.image_paths = sorted(glob(os.path.join(self.img_dir, "*")))
        self.mask_paths = sorted(glob(os.path.join(self.mask_dir, "*")))

        if len(self.image_paths) != len(self.mask_paths):
            raise ValueError(f"{split}: number of images and masks differ.")
        for img_path, mask_path in zip(self.image_paths, self.mask_paths):
            img_stem = os.path.splitext(os.path.basename(img_path))[0]
            mask_stem = os.path.splitext(os.path.basename(mask_path))[0]
            if img_stem != mask_stem:
                raise ValueError(f"Image/mask mismatch: {img_path} vs {mask_path}")

        print(f"{split}: {len(self.image_paths)} images (augment={augment})")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = cv2.imread(self.image_paths[idx])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)

        image = cv2.resize(image, (self.img_size, self.img_size))
        mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        mask = np.clip(mask.astype(np.int32), 0, NUM_CLASSES - 1)
        image = image.astype(np.float32) / 255.0

        if self.augment:
            if random.random() < 0.5:
                image = np.fliplr(image).copy()
                mask = np.fliplr(mask).copy()
            if random.random() < 0.5:
                image = np.flipud(image).copy()
                mask = np.flipud(mask).copy()
            if random.random() < 0.5:
                k = random.choice([1, 2, 3])
                image = np.rot90(image, k).copy()
                mask = np.rot90(mask, k).copy()
            if random.random() < 0.3:
                image = np.clip(image * random.uniform(0.85, 1.15), 0, 1)
            if random.random() < 0.3:
                for c in range(3):
                    image[..., c] = np.clip(image[..., c] * random.uniform(0.9, 1.1), 0, 1)

        boundary = create_boundary_mask(mask)

        image = torch.from_numpy(image.transpose(2, 0, 1).copy()).float()
        mask = torch.from_numpy(mask.copy()).long()
        boundary = torch.from_numpy(boundary.copy()).float().unsqueeze(0)

        return image, mask, boundary, os.path.basename(self.image_paths[idx])
