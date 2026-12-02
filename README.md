# BA-Mamba U-Net: Boundary-Aware Mamba U-Net for UAV Emergency Landing-Risk Segmentation

Code and dataset for the manuscript **"Deep Learning-Based Autonomous Landing Decision Mechanism for Unmanned Aerial Vehicles under Emergency Conditions"**.

The model predicts a three-class, pixel-level landing-risk map (low-risk / safe / risky) from a single RGB aerial image.

## Architecture

- **Encoder:** ResNet50 pretrained on ImageNet; skip features at 1/2, 1/4, 1/8 and 1/16 resolution.
- **Bridge:** 1×1 convolution (2048 → 512 channels) + BN + ReLU, followed by two Visual Mamba blocks. Each block scans the feature map in four directions (left→right, right→left, top→bottom, bottom→top), averages the results, and applies a residual projection and a feed-forward network.
- **Decoder:** four U-Net stages (bilinear upsampling, 1×1 skip projection, two 3×3 conv–BN–ReLU). Visual Mamba blocks are used in stages 1–2, squeeze-and-excitation attention (r = 8) in all stages.
- **Heads:** a 1×1 segmentation head (3 classes) and a boundary head (two 3×3 convs + 1×1 conv + sigmoid). The boundary head is supervised with Canny edges of the ground-truth mask, dilated with a 3×3 kernel.

## Repository layout

```
ba_mamba_unet/
  model.py       BA-Mamba U-Net
  data.py        dataset loader, augmentation, boundary targets
  losses.py      WCE + Dice + Focal Tversky, boundary BCE + Dice
  inference.py   4-way test-time augmentation, metrics
train.py         training script
evaluate.py      test-set evaluation, Grad-CAM and boundary visualisation
data/            dataset (see data/README.md)
results/         test-set metrics reported in the manuscript
```

## Installation

```bash
pip install -r requirements.txt
```

Python 3.10 and PyTorch 2.x were used.

### Sequence mixer

`model.py` uses the selective-scan `Mamba` layer from [`mamba-ssm`](https://github.com/state-spaces/mamba) when that package is installed, and otherwise falls back to `MambaSSMFallback`, a gated depthwise-convolution sequence mixer. **The results in `results/` and in the manuscript were obtained with `MambaSSMFallback`.** The two variants have different parameters, so a checkpoint trained with one cannot be loaded with the other. The training and evaluation scripts print which variant is active.

## Training

```bash
python train.py --data-root data --output checkpoints/ba_mamba_unet.pth
```

| Setting                 | Value                                                          |
|-------------------------|----------------------------------------------------------------|
| Input size              | 512 × 512 (images scaled to [0, 1])                            |
| Batch size / epochs     | 2 / 150 (early stopping, patience 30)                          |
| Optimiser               | AdamW, lr 1e-4, weight decay 1e-4                              |
| Scheduler               | ReduceLROnPlateau on validation mIoU (factor 0.5, patience 7)  |
| Gradient clipping       | 1.0                                                            |
| Class weights           | 1.0 / 1.0 / 2.2 (low-risk / safe / risky)                      |
| Segmentation loss       | 0.5·WCE + 0.3·Dice + 0.2·Focal Tversky (α 0.65, β 0.35, γ 0.75) |
| Boundary loss           | 0.5·BCE + 0.5·Dice                                             |
| Total loss              | L_seg + 0.15·L_bnd                                             |
| Augmentation            | horizontal/vertical flip, 90° rotations, brightness and per-channel scaling |
| Seed                    | 42                                                             |

The checkpoint with the highest validation mIoU is kept.

## Evaluation

```bash
python evaluate.py --checkpoint checkpoints/ba_mamba_unet.pth --data-root data --out results
```

Predictions are averaged over four views (identity, horizontal flip, vertical flip, both). Metrics are computed from pixel counts accumulated over the whole test split and macro-averaged over classes. The script writes `metrics.csv`, `confusion_matrix.csv`, confusion-matrix and per-class metric figures, per-image prediction panels, and Grad-CAM panels (computed on the last decoder convolution) together with the boundary-head output.

## Results (test split, 34 images, 4-way TTA)

| Class    | IoU    | Precision | Recall | F1     |
|----------|--------|-----------|--------|--------|
| Low-risk | 0.9592 | 0.9754    | 0.9830 | 0.9792 |
| Safe     | 0.9732 | 0.9901    | 0.9828 | 0.9864 |
| Risky    | 0.9482 | 0.9720    | 0.9748 | 0.9734 |
| **Mean** | **0.9602** | **0.9791** | **0.9802** | **0.9797** |

Pixel accuracy: 0.9809. Raw values: [`results/`](results/).

Trained weights are not stored in this repository because of their size.

## Dataset

339 images (1920 × 1080) captured at about 30 m over two Samsun University campuses and labelled into three classes; 271 / 34 / 34 train / validation / test. See [`data/README.md`](data/README.md).

## Citation

Citation details will be added after publication.

## License

Code: MIT (see [`LICENSE`](LICENSE)). Dataset: CC BY 4.0 (see [`data/README.md`](data/README.md)).
