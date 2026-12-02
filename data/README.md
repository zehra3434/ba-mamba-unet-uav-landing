# UAV Landing-Risk Segmentation Dataset

339 RGB aerial images captured over the Ballıca and Canik campuses of Samsun University (Türkiye) at an altitude of approximately 30 m. Every pixel is labelled with one of three landing-risk classes.

## Structure

```
data/
├── train/       271 samples
├── validation/   34 samples
├── test/         34 samples
│   ├── images/  <split>_NNNN.jpg   RGB, 1920 × 1080
│   └── masks/   <split>_NNNN.png   8-bit, single channel, pixel value = class id
└── metadata.csv
```

Each image and its mask share the same file stem.

## Classes

| ID | Class     | Content                                          | Landing status          | Colour in figures |
|----|-----------|--------------------------------------------------|-------------------------|-------------------|
| 0  | Low-risk  | Grass, soil and similar natural ground           | Conditionally suitable  | Yellow            |
| 1  | Safe      | Concrete, asphalt and other hard surfaces        | Suitable for landing    | Green             |
| 2  | Risky     | Trees, vehicles, people, buildings, benches, etc.| Not suitable for landing| Red               |

Pixel distribution over the full dataset: low-risk 32.5 %, safe 42.6 %, risky 24.9 %.

Masks were drawn manually as polygons on the Roboflow platform.

## Metadata

`metadata.csv` has one row per sample:

| Column            | Meaning                                                   |
|-------------------|-----------------------------------------------------------|
| `sample_id`       | File stem, e.g. `train_0001`                              |
| `split`           | `train`, `validation` or `test`                           |
| `source_sequence` | Video sequence the frame was extracted from (`seq01`–`seq05`) |
| `frame_index`     | Frame number within that sequence                         |

The images are frames extracted from five flight video sequences. The train/validation/test split was made at the frame level, so frames from the same sequence appear in more than one split:

| Sequence | Train | Validation | Test |
|----------|------:|-----------:|-----:|
| seq01    | 133   | 20         | 15   |
| seq02    | 24    | 5          | 4    |
| seq03    | 46    | 3          | 9    |
| seq04    | 34    | 2          | 2    |
| seq05    | 34    | 4          | 4    |

Use `source_sequence` to build a sequence-disjoint split if needed.

## License

The dataset is released under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) license. Images are provided for research purposes only; do not attempt to identify individuals who appear in them.
