# Methodology

This document describes what the code does. The hypotheses, the metrics and the pre-registered values are in `docs/experimental_protocol.md`. Where the code differs from the protocol, the protocol's deviation log lists the difference.

## 1. Pipeline

```mermaid
flowchart LR
    A[DeepFish tray pictures + labels] --> B[Parse instances, crop boxes]
    B --> C[Tray-grouped split 60/20/20, seed 0]
    C --> D[Nested k-shot support sets]
    C --> E[Test images]
    E --> P[Perturbations, 8 families x 5 severities]
    D --> F[Frozen backbone features]
    E --> F
    P --> F
    F --> G[NCM / logistic regression / k-NN]
    F --> Z[BioCLIP zero-shot text prompts]
    G --> M[Top-1, macro-F1, per-class recall, bootstrap CI]
    Z --> M
    S[Synthetic renders + ArUco marker] --> L
    B --> L[Segmentation: MobileSAM or classical]
    L --> N[Longest axis in px, px/cm from marker]
    N --> Q[MAE cm, MAPE, scale failure rate]
```

## 2. Data and splits

- Instances are fish polygons and boxes from the COCO file. The image given to a model is the box plus a 5% margin cropped from the tray picture (`src/data/registry.py`).
- Species with fewer than 30 instances or fewer than 30 training instances are dropped, and the cuttlefish `Sepia officinalis` is excluded (`configs/data.yaml`). This leaves 10 species.
- Splits group by tray picture: all fish of one tray go to one partition. A greedy rule places groups with rare classes first and gives each group to the partition whose per-class deficit it reduces most (`src/data/splits.py`). Split files are written to `data/splits/`.
- k-shot support sets (k in {1, 5, 10, 25}, seeds {0, 1, 2}) are nested in k for a fixed seed and drawn from the training partition. Every retained class has at least 30 training images, so k = 25 is always met.

## 3. Species identification

- Four frozen backbones: BioCLIP (ViT-B/16), DINOv2 ViT-S/14, ImageNet ViT-S/16, ResNet-50 (see `docs/model_card.md`).
- Features are L2-normalised.
- Classifiers: nearest class mean (cosine), logistic regression (scikit-learn, lbfgs, standardised features), and k-NN (cosine, similarity-weighted vote, k = 5). Classes absent from the support set are never predicted.
- Zero-shot BioCLIP: five text templates per class built from the taxonomic string, the scientific name and, where given, the common name. The class vector is the renormalised mean of the normalised text embeddings. Taxonomy comes from `configs/species_taxa.yaml` (10 classes; orders, families and English names from the WoRMS REST API, retrieved 2026-11-30; FishBase was not consulted). Without an entry, the class name is used as the scientific name. Templates are fixed before evaluation and not tuned on test data.
- Metrics: top-1 accuracy, macro-F1 (mean over classes present in the true or predicted labels, which is all 10 classes in the test partition), per-class recall, a percentile bootstrap interval over test images (1,000 resamples), and the accuracy drop under perturbation.
- Cross-setting evaluation is implemented for datasets with more than one setting. DeepFish market trays has one setting, so the cross-setting evaluation does not apply to it (see `docs/limitations.md`).

## 4. Perturbations

Applied to test images only. The classifier is fitted once on all unperturbed training crops (logistic regression, C = 1), not on k-shot support sets. Eight families at five severities each, deterministic given the seed. Values are in `configs/robustness.yaml`.

| Family | Parameter at severity 1 to 5 |
| --- | --- |
| Illumination | gain factor 1.2, 1.5, 2.0, 2.8, 4.0 (darker or brighter, sign from the seed), plus a left-to-right gradient of 0, 0.1, 0.2, 0.3, 0.45 |
| Colour cast | channel shift 0.05, 0.10, 0.18, 0.28, 0.40 |
| Gaussian blur | sigma 0.8, 1.5, 2.5, 4.0, 6.0 px at a 128 px wide reference image, scaled by width / 128 |
| Motion blur | line kernel 3, 7, 11, 17, 25 px at the same reference width, random direction |
| JPEG | quality 80, 50, 30, 15, 5 |
| Rotation | 5, 15, 30, 60, 90 degrees, sign from the seed, canvas unchanged |
| Background replacement | procedural texture with noise amplitude 0.1 to 0.9 and contrast 0.1 to 0.8; needs a foreground mask |
| Occlusion | one rectangle covering 3%, 8%, 15%, 25%, 40% of the image |

The default perturbation run in `configs/species.yaml` covers seven families. Background replacement needs a foreground mask, which the DeepFish records do not provide (`mask_path` is empty), so it is not part of the default run.

## 5. Length estimation

1. Scale: an ArUco marker (`DICT_4X4_50`, id 0, black square 50 mm per side) is detected with OpenCV. `px_per_cm` is the mean side length in pixels divided by 5.0. If no marker is found, the image is a scale failure unless `px_per_cm` is passed in.
2. Segmentation: MobileSAM with a box or point prompt, or a classical background-model segmenter for plain backgrounds.
3. Pixel length: the longest axis of the mask, as the long side of the minimum-area rectangle (`minrect`, default), the first principal axis (`pca`), or the Feret diameter. A skeleton path length is reported separately. It is not a fork length.
4. Snout-to-fork length needs landmark annotations on real images, so the length measure is the longest axis. The scale is valid when the marker is in the plane of the fish.
5. Metrics: MAE in cm, MAPE in percent, maximum relative error, signed bias, and scale failure rate.

On tray pictures there is no marker and no pixel scale. `src/size/tray.py` segments each labelled fish with a MobileSAM box prompt taken from the annotation and reports the mask length in pixels and the scale implied by the label (`length_px / length_cm`). The spread of the implied scale within one picture is a consistency check, not an error in cm. `src/size/evaluate.py` (command line `scripts/evaluate_length.py tray`) scores the measurement step without an absolute scale. For each labelled fish, the scale of the picture is the median of `length_px / length_cm` over the other labelled fish of the same picture, and the fish is predicted with it (leave one fish out; pictures with one labelled fish are skipped). It reports MAE, MAPE with an interval from resampling pictures, and the Spearman correlation between mask length in pixels and the label, pooled and within pictures. A constant ratio between the label definition and the mask length is absorbed by the fitted scale. The same module scores synthetic renders (`synthetic`) and a field folder with a marker and `metadata.csv` in the schema of `docs/field_protocol.md` (`field`). The code was checked against exact ground truth only on synthetic renders (tolerances in `tests/test_size.py`). Those tests check code correctness.

## 6. Reproducibility

Seeds are fixed in configuration files. Features are cached under `data/features/`, which is git-ignored. See `docs/reproducibility.md`.

## 6. Run of 2026-12-28 and summary of results

The first full run used the methods above without change: seven perturbation families (background replacement excluded, because it needs a fish mask), k-shot rows for nearest class mean, logistic regression and k-NN, per-seed bootstrap intervals over test crops (the summary tables report the mean of the per-seed bounds and the standard deviation over seeds), and paired per-seed differences between encoders. `scripts/summarise_results.py` makes the tables in `results/summary/` and the figures in `figures/results/`. Results are in `docs/results.md`.

