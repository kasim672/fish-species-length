# Fish catch species identification and length estimation under changing image settings

[![tests](https://github.com/kasim672/fish-species-length/actions/workflows/tests.yml/badge.svg)](https://github.com/kasim672/fish-species-length/actions/workflows/tests.yml)
[![licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
[![python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![status: experiments run, results reported](https://img.shields.io/badge/status-experiments%20run%2C%20results%20reported-green.svg)](#6-results)

This repository studies how the image setting changes species identification and length estimation on fish catch photographs. The data are 2,191 labelled fish from 294 market-tray pictures (10 species) and 560 labelled fish from one laboratory conveyor-belt group (4 species, split by specimen), which gives two real capture settings. The pre-registered experiments were run once on one machine. On the market trays, frozen BioCLIP features with logistic regression reach 92.9% top-1 with all training crops and 82.4% with 5 images per species, and the other encoders are within 3 points of it at 5 images or more except ResNet-50. BioCLIP is not better than DINOv2 on the AutoFish set. Of the five hypotheses, none is supported on the species tasks (H1, H2, H4 not supported, H3 not testable), and H5 is supported on synthetic renders only. Length error in cm is measured on synthetic renders (0.8% MAPE with a marker); on real tray pictures the length results are consistency values against homography-based labels.

## At a glance

| Item | Value |
| --- | --- |
| Research question | How much do image settings degrade species identification and length estimation, and how many labelled images per species do frozen BioCLIP, DINOv2 and ImageNet features need? |
| Data | DeepFish market trays (2,191 instances, 10 species, 294 pictures) and AutoFish `group_01` (560 instances, 4 species, 14 fish). The two sets share no species |
| Methods | Frozen backbones (BioCLIP, DINOv2 ViT-S/14, ImageNet ViT-S/16, ResNet-50), zero-shot BioCLIP, k-shot classifiers, 8 perturbation families at 5 severities, MobileSAM or classical masks with ArUco scale for length |
| Status | Experiments E1 to E6b run on 2026-12-28; results in [docs/results.md](docs/results.md). 177 tests pass |
| Main results | DeepFish, logistic regression: 92.9% top-1 on all 1,298 training crops (95% CI 90.4 to 95.1), 82.4% at k = 5. Zero-shot BioCLIP 60.4% (55.9 to 64.8). Largest drop at severity 5: blur, 48 to 69 points. Synthetic length, full pipeline with marker: MAPE 0.80%, scale step 0.96% |
| Hardware used | NVIDIA RTX 4060 8 GB for the throughput benchmarks. Feature extraction fits in 8 GB at batch size 64 (peak 1,063 MB for BioCLIP, fp32) |

![Instances per species in the market-tray split](figures/species_counts.png)

*Instances per species in the DeepFish market-tray split (10 species, 2,191 instances).*

## Overview video
[![Title card of the one-minute narrated video: a market-tray photograph with fish boxes and the question of how many labelled photos per species a frozen model needs](media/overview-poster.jpg)](https://cdn.jsdelivr.net/gh/kasim672/fish-species-length@main/media/overview.mp4)

The video covers the question of how many labelled photos per species frozen BioCLIP features need to identify fish, the top-1 accuracy at 5 images per species, with all training crops and zero-shot, the effect of Gaussian blur, and the length error on synthetic renders. The file is also at [media/overview.mp4](media/overview.mp4).

<details><summary>Transcript</summary>

How many labelled photos per species does a frozen model need to identify fish? Which image changes break it?

2,191 fish, 10 species, 294 market-tray pictures.

BioCLIP stays frozen. A simple classifier learns from a few labelled images. Test crops are altered seven ways.

With 5 images per species, accuracy is 82.4 percent. All 1,298 training crops give 92.9 percent. Zero-shot gives 60.4 percent.

Blur breaks it most. At severity 5, Gaussian blur drops accuracy 48 to 69 points.

On synthetic renders with a marker, length error is 0.80 percent.

Market-tray photos and a laboratory conveyor. Length uses 49 synthetic renders. Three seeds, each experiment run once.

</details>

## How it works, in pictures
![Flowchart: tray pictures and labels, fish crops, frozen BioCLIP features, logistic regression, top-1 accuracy; test crops pass through 7 perturbation families at 5 severities into the same features](media/flowchart.png)

Tray pictures and labels are cut into fish crops. BioCLIP features stay frozen. A logistic regression is fitted on a few labelled images per species. Test crops are altered by 7 perturbation families at 5 severities and pass through the same features. The output is top-1 accuracy.

![Counts of fish, species and pictures next to the tray photograph](media/data.jpg)

The counts (2,191 fish, 10 species, 294 market-tray pictures) come from README.md and docs/results.md. The photograph is figures/tray_boxes.png, cropped. The 560 fish on the laboratory conveyor come from README.md.

![Top-1 accuracy of BioCLIP with logistic regression against labelled images per species](media/key-result.png)

The values 58.1, 82.4, 85.8, 89.3 and 92.9 percent are the BioCLIP row of the logistic-regression table in docs/results.md, and 60.4 percent is the zero-shot result in the same file. The accuracy is measured on 449 test crops.

## Contents

1. [Research questions and hypotheses](#1-research-questions-and-pre-registered-hypotheses)
2. [Motivation](#2-motivation)
3. [What this repository provides](#3-what-this-repository-provides)
4. [Data](#4-data)
5. [Methods](#5-methods)
6. [Results](#6-results)
7. [Scope of the results](#7-scope-of-the-results)
8. [Reproduce](#8-reproduce)
9. [Repository structure](#9-repository-structure)
10. [References and licences](#10-references-and-licences)
11. [Citation and licence](#11-citation-and-licence)

Also on this page: [Overview video](#overview-video) and [How it works, in pictures](#how-it-works-in-pictures), above.

## Quick start

```bash
git clone https://github.com/kasim672/fish-species-length.git
cd fish-species-length
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128   # pick the CUDA index that matches your driver
pip install -r requirements.txt
python scripts/download_data.py fetch deepfish_market        # about 1.2 GB
python scripts/download_data.py fetch-vendor                 # MobileSAM, about 41 MB
python -m src.data.registry build deepfish_market
python -m pytest -q -p no:cacheprovider                      # data-dependent tests skip without data
python -m src.train.extract_features --backbone bioclip --split train   # first experiment step (E1)
```

On Windows, run the same commands in PowerShell with `.venv\Scripts\python` in place of `python`. The full experiment list is in [section 8](#8-reproduce).

**Status: the experiments of the protocol have been run (2026-12-28). Results are in [section 6](#6-results) and [docs/results.md](docs/results.md).**

## 1. Research questions and pre-registered hypotheses

This repository measures how the image setting changes two tasks on fish catch photographs: identifying the species and estimating the length in centimetres. For species identification it compares frozen features from BioCLIP, DINOv2 ViT-S/14, an ImageNet ViT-S/16 and an ImageNet ResNet-50, with zero-shot BioCLIP prompts and with 1, 5, 10 and 25 labelled images per species, under graded image perturbations (seven families were run, see section 6). For length it segments the fish (MobileSAM or a background model), takes the longest axis of the mask and converts pixels to centimetres with an ArUco marker. The repository also contains a protocol for collecting a catch-image dataset in which the setting is varied on purpose.

1. How much do image settings (capture context, lighting, viewpoint, background, blur, occlusion, scale reference) degrade species identification and length estimation?
2. How many labelled images per species are needed to reach a given accuracy with frozen BioCLIP features, compared with DINOv2 and ImageNet features?

| Hypothesis | Statement |
| --- | --- |
| H1 | At k = 1 and 5 images per species, BioCLIP features give higher top-1 accuracy than DINOv2 ViT-S/14 features. **Not supported** (see section 6). |
| H2 | The BioCLIP advantage in H1 shrinks as k grows from 1 to 25. **Not supported.** |
| H3 | Accuracy is lower when train and test capture contexts differ. **Not testable** on the data used here (one context). |
| H4 | Occlusion and background replacement cause larger accuracy drops at severity 5 than blur and illumination changes. **Not supported.** |
| H5 | With a scale reference, length error is lower than without one, and the scale step alone has a MAPE under 5% on synthetic renders. Testable on synthetic renders only. **Supported on synthetic renders.** |

The protocol was written before any experiment: [docs/experimental_protocol.md](docs/experimental_protocol.md). Its deviation log records where the implemented code differs from the first draft.

## 2. Motivation

Catch monitoring needs the species and the length of each fish, and cameras can supply both, but the images come from many settings such as a measuring board, a market tray or a boat deck. Mots'oehli et al. describe a low-cost camera system that predicts species and length from catch images, and Silva et al. name few public datasets, image variability and poor generalisation across species as the main barriers to fish size estimation. BioCLIP is trained on biological images with taxonomic text and could reduce the number of labelled images needed, and this repository compares its behaviour under changes of capture setting with general-purpose encoders in a reproducible protocol that also covers length. Beery et al. report that classifiers generalise poorly to new camera locations, which makes setting shift the main variable here. Full citations are in [docs/literature_review.md](docs/literature_review.md).

## 3. What this repository provides

- `src/data`: DeepFish market-tray parser, AutoFish conveyor-belt parser, splits grouped by tray picture or by specimen, nested k-shot subsets, dataset registry.
- `src/species`: four frozen backbones with their exact preprocessing, zero-shot BioCLIP, nearest-class-mean, logistic-regression and k-NN classifiers, cross-setting and perturbation evaluation.
- `src/robustness`: eight deterministic perturbation families at five severities.
- `src/size`: ArUco scale detection, MobileSAM wrapper, classical segmenter, mask-to-length estimators, synthetic renderer with known length, and the length evaluation (`src/size/evaluate.py`, command line `scripts/evaluate_length.py`) with three modes: synthetic renders, tray pictures without scale, and field pictures with a marker.
- `src/common`, `src/train`: metrics with bootstrap intervals, seeding and I/O; command-line entry points for feature extraction, classifier fitting, zero-shot and throughput.
- `configs/`: all parameters. `tests/`: unit and integration tests. `docs/` (index in [docs/README.md](docs/README.md)): data card, model card, methodology, protocol, limitations, field protocol, literature review (28 cited references in the literature review; `docs/references.bib` has 32 entries, including the dataset paper, MobileSAM and the two ImageNet-weight recipe papers cited in the model card).

## 4. Data

| Item | Value |
| --- | --- |
| Source | DeepFish fish-market tray images, El Campello (Alicante, Spain), Zenodo record 6475675, v3.1 ([DOI](https://doi.org/10.5281/zenodo.6475675)) |
| Paper | Garcia-d'Urso et al., Scientific Data 9, 287 (2022) |
| Licence | CC BY 4.0 |
| Downloaded | 2 of 5 picture archives (1.08 GB) and the labels (72.5 MB) |
| Species kept | 10 (at least 30 instances and 30 training instances each) |
| Instances in split | 2,191 fish in 294 tray pictures: train 1,298, validation 444, test 449 |
| Length labels | Homography estimates from the known tray size; the annotations give no pixel scale, so length results on these pictures are consistency values |
| Capture settings | One (market tray, top view) |

Counts are read from `data/splits/deepfish_market_split.json`, which is built by `python -m src.data.registry build deepfish_market`. Details, the length-label definition and the survey of other candidate datasets are in [docs/data_card.md](docs/data_card.md).

A second capture setting, AutoFish (`lab_conveyor_belt`), is registered as `autofish`:

| Item | Value |
| --- | --- |
| Source | AutoFish, Hugging Face `vapaau/autofish`; Bengtson et al., arXiv:2501.03767 (2025) |
| Licence | CC BY 4.0 |
| Setting | Dead fish on a white laboratory conveyor belt, camera 1.5 m above, 2464 x 2056 px |
| Downloaded | One of 25 groups (`group_01`, 60 pictures, 16 fish, 640 instances) plus annotations and metadata, 452.5 MB |
| Species kept in the split | 4 (Gadus morhua, Melanogrammus aeglefinus, Merlangius merlangus, Merluccius merluccius), 560 instances, 14 fish; split by fish (train 7, validation 3, test 4 fish) |
| Length labels | Manual measurement in cm, rounded to 5 mm; definition (total, fork or standard) not stated in the text read, UNVERIFIED |
| Scale | No pixel scale in the annotations; the checkerboard calibration pictures of the record are not part of the data used |
| Overlap with the ten market-tray species | None. Hake (12 market-tray instances) is below the 30-instance filter |

Build the split with `python -m src.data.registry build autofish`. The data card has the verified counts and the differences from the dataset card (18,158 annotations against 18,160, seven categories against six).

![Instances per species in the split](figures/species_counts.png)

## 5. Methods

```mermaid
flowchart LR
    A[Tray pictures + labels] --> B[Crop fish boxes]
    B --> C[Tray-grouped split, seed 0]
    C --> D[Nested k-shot support sets]
    C --> E[Test crops]
    E --> P[8 perturbations x 5 severities]
    D --> F[Frozen backbone features]
    E --> F
    P --> F
    F --> G[NCM / logistic regression / k-NN]
    F --> Z[BioCLIP zero-shot prompts]
    G --> M[Top-1, macro-F1, recall, bootstrap CI]
    Z --> M
    B --> L[MobileSAM or classical mask]
    S[Synthetic renders + ArUco] --> L
    L --> N[Longest axis, px/cm from marker]
    N --> Q[MAE cm, MAPE, scale failures]
```

### Models

Throughput is measured on random 64 x 3 x 224 x 224 tensors (30 timed batches, RTX 4060 8 GB, fp32, no data loading) and comes from `results/benchmarks/throughput_species_backbones.json`. Parameter counts come from `results/benchmarks/model_parameters.json`. Details are in [docs/model_card.md](docs/model_card.md).

| Model | Parameters | Input | Licence | Throughput, peak VRAM (fp32) |
| --- | --- | --- | --- | --- |
| BioCLIP ViT-B/16 (`imageomics/bioclip`) | 149.6 M total, 86.2 M image encoder | 224 x 224 | MIT | 177.0 img/s, 1063 MB |
| DINOv2 ViT-S/14 (timm) | 21.6 M | 224 x 224 | Apache-2.0 | 404.4 img/s, 418 MB |
| ImageNet ViT-S/16 (timm) | 21.7 M | 224 x 224 | Apache-2.0 | 551.3 img/s, 351 MB |
| ResNet-50 a1 (timm) | 23.5 M | 224 x 224 | Apache-2.0 | 487.7 img/s, 773 MB |
| MobileSAM ViT-Tiny | 10.1 M total, 6.07 M image encoder | 1024 x 1024 | Apache-2.0 | 33.5 ms per image encoder pass, 275 MB (`results/benchmarks/throughput_mobilesam_encoder.json`) |

### Evaluation protocol and metrics

- Classifiers are fitted on 1, 5, 10 and 25 images per species (seeds 0, 1, 2; nested in k) and on all training images. BioCLIP is also evaluated zero-shot.
- Perturbations are applied to test images only. Seven families run on the tray crops. Background replacement needs a foreground mask, which the tray data do not provide; the default tray run covers the other seven families.
- Species metrics: top-1 accuracy, macro-F1, per-species recall, percentile bootstrap interval (1,000 resamples) over test images, accuracy drop in percentage points (stored as a fraction of 1 in the result files).
- Length metrics: MAE in cm, MAPE, maximum relative error, bias, scale failure rate. The mask-to-length step and the scale step are reported separately on synthetic renders.
- Length on tray pictures: these carry labels in cm and no pixel scale. The evaluation fits the scale of each picture on the other labelled fish of the same picture (leave one fish out), predicts the left-out fish and reports MAE, MAPE (with an interval from resampling pictures) and the Spearman correlation between mask length in pixels and the label, pooled and within pictures. This shows whether the mask length varies with the label length inside a picture. A constant ratio between label definition and mask length is absorbed by the fitted scale. The labels are homography estimates and which measurement they hold is unverified.

Methods in full: [docs/methodology.md](docs/methodology.md).

## 6. Results

Run on 2026-12-28 with `scripts/run_all_experiments.sh` (one pass, one RTX 4060 8 GB). The full tables, per-seed values and the decision for each hypothesis are in [docs/results.md](docs/results.md). Summary tables are in `results/summary/` and are written by `python scripts/summarise_results.py`. Intervals are 95% bootstrap intervals over test crops. They treat crops as independent and are therefore lower bounds on the uncertainty.

### Species identification

| Test | Result |
| --- | --- |
| DeepFish, zero-shot BioCLIP (449 test crops, 10 species) | top-1 60.4% (95% CI 55.9 to 64.8), macro-F1 57.8% (52.5 to 62.2) |
| DeepFish, logistic regression, k = 1 / 5 / 25 / all, BioCLIP | 58.1 / 82.4 / 89.3 / 92.9% top-1 (SD over 3 seeds 4.2 / 1.7 / 1.6 / 0) |
| Same, DINOv2 ViT-S/14 | 53.1 / 80.5 / 87.1 / 90.9% |
| Same, ImageNet ViT-S/16 | 55.2 / 82.4 / 87.7 / 90.0% |
| Same, ResNet-50 | 41.5 / 71.5 / 84.1 / 89.3% |
| AutoFish (160 test crops from 4 fish, 4 species), BioCLIP / DINOv2 / ViT-S/16 / ResNet-50, k = 5 | 42.7 / 56.0 / 68.1 / 42.3% top-1 |
| AutoFish, same encoders, all training crops | 65.0 / 80.0 / 75.6 / 65.6% |

![Top-1 accuracy against k, logistic regression, mean and SD over 3 seeds](figures/results/kshot_curves.png)

*Top-1 accuracy against labelled images per species (k) for the four frozen encoders on the two datasets. Error bars are the SD over 3 seeds; the all-data point is not plotted. On DeepFish BioCLIP is highest at k = 1 and 25 and within 0.3 points of ImageNet ViT-S/16 at k = 5 and 10, with overlapping error bars. On AutoFish (4 test fish, exploratory) it is level with ResNet-50 and below DINOv2 and ViT-S/16.*

### Perturbations

Accuracy drop at severity 5 in percentage points (full-data logistic regression, 449 test crops; seven families; background replacement is excluded because it needs a fish mask, which the DeepFish records do not provide). Blur is the most damaging family for all four encoders (Gaussian blur 48.6 to 68.6 points, motion blur 41.9 to 60.8). BioCLIP drops more than the others under illumination (35.4 against 10.0 to 12.7), occlusion (31.0 against 10.2 to 12.9) and JPEG (28.7 against 5.6 to 15.8). The table is in [docs/results.md](docs/results.md).

### Length

| Measure (49 synthetic renders with marker, classical segmenter) | Value |
| --- | --- |
| Full pipeline, MAE / MAPE | 0.24 cm / 0.80% (MobileSAM: 0.26 cm / 0.91%) |
| Mask step with true scale, MAE / MAPE | 0.53 cm / 1.69% |
| Scale step alone (marker against true px per cm), MAPE | 0.96%, maximum 2.4% |
| One fixed scale, no reference, MAE / MAPE | 7.03 cm / 26.2% |
| Marker not detected | 1 of 50 renders (2%) |
| Real tray pictures, test split, leave-one-fish-out MAPE (agreement with homography-based labels) | 8.5% (95% CI over pictures 6.0 to 11.5), 206 fish in 31 pictures |
| Spearman correlation of mask length with label, pooled / within pictures (mean) | 0.86 / 0.61 |

![Top-1 accuracy drop at severity 5 by perturbation family and encoder](figures/results/perturbation_severity5.png)

*Top-1 accuracy drop at severity 5, in percentage points, for seven perturbation families and four encoders (full-data logistic regression, 449 test crops). Made by `scripts/summarise_results.py`; values in `results/summary/perturbation_severity5.csv`.*

The 0.8% figure comes from 49 renders with a plain background and a flat marker. The real tray pictures carry no marker and no pixel scale, so their length results are the consistency values above.

### Hypothesis outcomes

| Hypothesis | Outcome | Numbers |
| --- | --- | --- |
| H1 | Not supported | BioCLIP minus DINOv2, logistic regression: DeepFish +5.0 pp (k = 1) and +1.9 pp (k = 5); AutoFish -3.3 and -13.3 pp. Mean over both datasets +0.9 and -5.7 pp |
| H2 | Not supported | DeepFish advantage over DINOv2 +5.0 pp at k = 1, +2.2 pp at k = 25, not monotone; over ResNet-50 +16.6 to +5.2 pp. On AutoFish BioCLIP has no advantage over DINOv2 or ViT-S/16 |
| H3 | Not testable | The two datasets share no species and each has one setting |
| H4 | Not supported | Occlusion drop at severity 5 is below Gaussian blur for all four encoders (for example 31.0 against 66.4 pp for BioCLIP). Background replacement, the other half of H4, is excluded because it needs a fish mask |
| H5 | Supported on synthetic renders only | MAPE 0.80% with marker against 26.2% with one fixed scale; scale step 0.96% (threshold 5%). Not testable on real images |

### Run times

Wall time per step of one pass on the RTX 4060, from `outputs/logs/run_all.log`. Other jobs on the machine were not controlled.

| Step | Content | Wall time |
| --- | --- | --- |
| tests | full test suite | 1 min 50 s |
| E1 | features, 4 backbones, 1,298 + 449 crops each (6,988 images, about 46 images/s overall) | 2 min 32 s |
| E2 | zero-shot BioCLIP | 9 s |
| E3 | k-shot classifiers, CPU | 51 s |
| E4 | 7 families x 5 severities x 4 backbones, 449 crops (62,860 images, about 30 images/s overall), then scoring | 34 min 48 s |
| E5b | AutoFish features and classifiers | 1 min 8 s |
| E6 | synthetic renders, classical and MobileSAM, 50 each | 33 s |
| E6b | MobileSAM on 31 tray pictures | 50 s |
| Total | | 42 min 52 s |

The crop cache of the DeepFish pictures took 30.7 s in a separate earlier run. The estimate of about 13 minutes for E1 made before the run (single decode per crop and backbone) was replaced by the cache; the measured time is 2.5 minutes.

## 7. Scope of the results

- Results: the confidence intervals resample crops, so they are narrower than an interval that resamples tray pictures or fish. The AutoFish test set has 4 fish, so encoder differences there are exploratory. Three seeds only; at k = 1 the SD over seeds is 4 to 19 points. The perturbation scores use the full-data classifier and cover seven of the eight families; background replacement needs a fish mask. The length results on real pictures are consistency measures against estimated labels, and the synthetic length result comes from 49 easy renders. Each experiment was run once.
- Two real capture settings (market tray and laboratory conveyor belt) with no common species, so H3 and the cross-setting code path cannot be tested on real images. AutoFish in this repository is one group of 16 fish, so its splits have three to seven fish per partition and its instances (40 per fish) are strongly correlated.
- AutoFish lengths are manual measurements in cm, but the length definition is UNVERIFIED and the calibration pictures are not part of the data used, so no pixel scale is derived for it.
- Length labels are homography estimates, and the tray pictures have no pixel scale and no ArUco marker. Length error in cm is reported on synthetic renders; on tray pictures the results report the consistency of the implied scale. The synthetic renders are easy cases (plain background, flat marker).
- Ten species from a Mediterranean market. Two of five picture archives were used.
- Splits group by tray picture; fish from one catch can still appear in different partitions.
- The results come from frozen features and simple classifiers. Three seeds give a rough estimate of support-set variance.
- The length measure is the longest axis of the mask, which differs from fork length.

Full list: [docs/limitations.md](docs/limitations.md). A protocol for collecting data that varies the setting on purpose is in [docs/field_protocol.md](docs/field_protocol.md).

## 8. Reproduce

Setup (local machine with a CUDA GPU; CI uses the CPU wheel):

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch==2.11.0 torchvision==0.26.0     # CUDA wheel from the PyTorch index that matches your driver
pip install -r requirements.txt
```

Data and weights (about 1.2 GB for the data, 0.9 GB for the models):

```bash
python scripts/download_data.py fetch deepfish_market
python scripts/download_data.py verify deepfish_market
python scripts/download_data.py fetch-vendor            # MobileSAM source and weights, about 41 MB
python -m src.data.registry build deepfish_market

# optional second setting, one group of AutoFish (452.5 MB), then link it as data/raw/autofish
python - <<'EOF'
from huggingface_hub import snapshot_download
print(snapshot_download('vapaau/autofish', repo_type='dataset', allow_patterns=['group_01/*', 'annotations.json', 'metadata.csv']))
EOF
ln -sfn <printed snapshot path> data/raw/autofish
python -m src.data.registry build autofish
```

Tests (no data, weights or GPU needed; data-dependent tests skip with a reason). Result on the development machine with data present on 2026-12-28: 177 passed in 117 s. `docs/test_output.txt` holds an earlier run (153 passed):

```bash
python -m pytest -q
```

Experiments:

```bash
# decode-once crop cache (optional, used automatically when complete)
python -m src.data.crop_cache build deepfish_market --splits train test
# E1: features, one process per backbone
for b in bioclip dinov2_s vit_s16 resnet50; do python -m src.train.extract_features --backbone $b --split train test; done
# E4: perturbed test features, all families and severities in one process per backbone
python -m src.train.extract_features --backbone bioclip --split test --perturb-all
# a single run: --perturb gaussian_blur 3. Complete outputs are skipped; --overwrite forces a recomputation
# E2
python -m src.train.zero_shot --config configs/species.yaml
# E3, and scoring of any perturbed features present (E5 is skipped: one capture setting)
python -m src.train.fit_kshot --config configs/species.yaml
# E6: synthetic renders with known length (classical segmenter; add --segmenter mobile_sam)
python scripts/evaluate_length.py synthetic --n 50 --out results/length/synthetic.json
# E6b: tray pictures, scale-free evaluation (needs MobileSAM and the pictures)
python scripts/evaluate_length.py tray --split test --device cuda --out results/length/tray_test.json
# length on field pictures with an ArUco marker, when such data exist (metadata schema in docs/field_protocol.md)
python scripts/evaluate_length.py field --metadata field/metadata.csv --images field/images --group-by setting viewpoint
# optional: write the renders to disk
python scripts/render_synthetic_fish.py --out data/synthetic_fish --n 50
# CPU input cost
python scripts/measure_input_cost.py --n 200 --out results/benchmarks/input_cost.json
# E7
python -m src.train.throughput
# summary tables (results/summary) and figures (figures/results) from the result files
python scripts/summarise_results.py
```

All steps in protocol order, restartable (a step with complete outputs is skipped; `SMOKE=1` runs 8 instances per split into a temporary folder):

```bash
bash scripts/run_all_experiments.sh
```

More detail, exact versions and run times of the checks: [docs/reproducibility.md](docs/reproducibility.md).

## 9. Repository structure

```
configs/       data, species, robustness and size settings
docs/          index (docs/README.md), data card, model card, methodology, protocol, limitations, field protocol, literature review, reproducibility
figures/       data and synthetic-check figures; figures/results for the result figures
results/       result files (species, species_autofish, length), summary tables (summary) and benchmarks
scripts/       data download, figures, result summary, rendering, length evaluation, input-cost measurement, parameter counts, smoke test
src/           data, species, robustness, size, common, train
tests/         unit and integration tests
```

## 10. References and licences

Literature review: [docs/literature_review.md](docs/literature_review.md). BibTeX: [docs/references.bib](docs/references.bib).

| Item | Licence |
| --- | --- |
| DeepFish market trays | CC BY 4.0 |
| BioCLIP (`imageomics/bioclip`) | MIT |
| DINOv2 ViT-S/14, ViT-S/16 augreg, ResNet-50 a1 (timm weights) | Apache-2.0 |
| MobileSAM | Apache-2.0 |
| This repository | MIT |

## 11. Citation and licence

Cite this software with [CITATION.cff](CITATION.cff). Code is released under the [MIT licence](LICENSE). Datasets and model weights keep their own licences, listed above.
