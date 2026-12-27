# Fish catch species identification and length estimation under changing image settings

[![tests](https://github.com/kasim672/fish-species-length/actions/workflows/tests.yml/badge.svg)](https://github.com/kasim672/fish-species-length/actions/workflows/tests.yml)
[![licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
[![python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![status: pipeline and protocol, no experiments run](https://img.shields.io/badge/status-pipeline%20and%20protocol%2C%20no%20experiments%20run-orange.svg)](#1-research-questions-and-pre-registered-hypotheses)

This repository studies how the image setting changes species identification and length estimation on fish catch photographs. The data are 2,191 labelled fish from 294 market-tray pictures (10 species) and 560 labelled fish from one laboratory conveyor-belt group (4 species, split by specimen), which gives two real capture settings. The code, tests and a pre-registered protocol are in place. No experiment has been run, so no results are reported.

## At a glance

| Item | Value |
| --- | --- |
| Research question | How much do image settings degrade species identification and length estimation, and how many labelled images per species do frozen BioCLIP, DINOv2 and ImageNet features need? |
| Data | DeepFish market trays (2,191 instances, 10 species, 294 pictures) and AutoFish `group_01` (560 instances, 4 species, 14 fish). The two sets share no species |
| Methods | Frozen backbones (BioCLIP, DINOv2 ViT-S/14, ImageNet ViT-S/16, ResNet-50), zero-shot BioCLIP, k-shot classifiers, 8 perturbation families at 5 severities, MobileSAM or classical masks with ArUco scale for length |
| Status | Pipeline, models and evaluation code implemented and tested (153 tests passed with data present). No experiments run |
| Hardware used | NVIDIA RTX 4060 8 GB for the throughput benchmarks. Feature extraction fits in 8 GB at batch size 64 (peak 1,063 MB for BioCLIP, fp32) |

![Instances per species in the market-tray split](figures/species_counts.png)

*Instances per species in the DeepFish market-tray split (10 species, 2,191 instances).*

## Contents

1. [Research questions and hypotheses](#1-research-questions-and-pre-registered-hypotheses)
2. [Motivation](#2-motivation)
3. [What this repository provides](#3-what-this-repository-provides)
4. [Data](#4-data)
5. [Methods](#5-methods)
6. [Planned experiments](#6-planned-experiments)
7. [Validity and limitations](#7-validity-and-limitations)
8. [Reproduce](#8-reproduce)
9. [Repository structure](#9-repository-structure)
10. [References and licences](#10-references-and-licences)
11. [Citation and licence](#11-citation-and-licence)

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

**Status: data pipeline, models and evaluation code are implemented and tested. Experiments have not been run yet, so no results are reported.**

## 1. Research questions and pre-registered hypotheses

This repository measures how the image setting changes two tasks on fish catch photographs: identifying the species and estimating the length in centimetres. For species identification it compares frozen features from BioCLIP, DINOv2 ViT-S/14, an ImageNet ViT-S/16 and an ImageNet ResNet-50, with zero-shot BioCLIP prompts and with 1, 5, 10 and 25 labelled images per species, under eight graded image perturbations. For length it segments the fish (MobileSAM or a background model), takes the longest axis of the mask and converts pixels to centimetres with an ArUco marker. The repository also contains a protocol for collecting a catch-image dataset in which the setting is varied on purpose.

1. How much do image settings (capture context, lighting, viewpoint, background, blur, occlusion, scale reference) degrade species identification and length estimation?
2. How many labelled images per species are needed to reach a given accuracy with frozen BioCLIP features, compared with DINOv2 and ImageNet features?

| Hypothesis | Statement |
| --- | --- |
| H1 | At k = 1 and 5 images per species, BioCLIP features give higher top-1 accuracy than DINOv2 ViT-S/14 features. |
| H2 | The BioCLIP advantage in H1 shrinks as k grows from 1 to 25. |
| H3 | Accuracy is lower when train and test capture contexts differ. Not testable on the data used here (one context). |
| H4 | Occlusion and background replacement cause larger accuracy drops at severity 5 than blur and illumination changes. |
| H5 | With a scale reference, length error is lower than without one, and the scale step alone has a MAPE under 5% on synthetic renders. Testable on synthetic renders only. |

The protocol was written before any experiment: [docs/experimental_protocol.md](docs/experimental_protocol.md). Its deviation log records where the implemented code differs from the first draft.

## 2. Motivation

Catch monitoring needs the species and the length of each fish, and cameras can supply both, but the images come from many settings such as a measuring board, a market tray or a boat deck. Mots'oehli et al. describe a low-cost camera system that predicts species and length from catch images, and Silva et al. name few public datasets, image variability and poor generalisation across species as the main barriers to fish size estimation. BioCLIP is trained on biological images with taxonomic text and could reduce the number of labelled images needed, but its behaviour under changes of capture setting has not been compared with general-purpose encoders in a reproducible protocol that also covers length. Beery et al. report that classifiers generalise poorly to new camera locations, which makes setting shift the main variable here. Full citations are in [docs/literature_review.md](docs/literature_review.md).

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
| Length labels | Homography estimates from the known tray size, not ruler measurements; no pixel scale, so cm error is not computable on these pictures |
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
| Scale | No pixel scale in the annotations; checkerboard calibration pictures exist and were not downloaded |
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
- Perturbations are applied to test images only. Seven families run on the tray crops. Background replacement needs a foreground mask, which the tray data do not provide, so it is not part of the default tray run.
- Species metrics: top-1 accuracy, macro-F1, per-species recall, percentile bootstrap interval (1,000 resamples) over test images, accuracy drop in percentage points (stored as a fraction of 1 in the result files).
- Length metrics: MAE in cm, MAPE, maximum relative error, bias, scale failure rate. The mask-to-length step and the scale step are reported separately on synthetic renders.
- Length on tray pictures: these carry labels in cm but no pixel scale, so error in cm against true length cannot be computed. The evaluation fits the scale of each picture on the other labelled fish of the same picture (leave one fish out), predicts the left-out fish and reports MAE, MAPE (with an interval from resampling pictures) and the Spearman correlation between mask length in pixels and the label, pooled and within pictures. This shows whether the mask length varies with the label length inside a picture. It does not measure the accuracy of the labels or of the absolute scale, and a constant ratio between label definition and mask length is absorbed by the fitted scale. The labels are homography estimates and which measurement they hold is unverified.

Methods in full: [docs/methodology.md](docs/methodology.md).

## 6. Planned experiments

GPU times are model compute from the measured fp32 throughput. Test crops: 449. Train and test crops to embed: 1,298 + 449 = 1,747. The summed time per image over the four backbones is 1/177.0 + 1/404.4 + 1/551.3 + 1/487.7 = 0.01199 s.

CPU input cost was measured once (`scripts/measure_input_cost.py`, `results/benchmarks/input_cost.json`): reading and cropping 200 random training instances from the zip archives took 20.3 s in one process, 101.7 ms per instance, and the 224 px pad-and-normalise step took 6.6 ms per instance, 108.3 ms in total. The cost is dominated by decoding the 12 MP tray picture for each crop. The feature extraction loop is single-process, and each backbone run decodes the pictures again. The input cost of one backbone run (0.1083 s per instance) is 9 times the summed GPU time of all four backbones (0.01199 s per instance), so it sets the wall-clock time. Perturbation time on the CPU was not measured and is not included.

| Experiment | Question | Configuration | Estimated GPU time (basis) |
| --- | --- | --- | --- |
| E1 Feature extraction | Input to all species experiments | 4 backbones, train and test crops, fp32 | GPU 1,747 x 0.01199 s = 21 s. Input 4 runs x 1,747 x 0.1083 s = 757 s. Total about 13 min |
| E2 Zero-shot | H1 baseline without labels | BioCLIP, 449 test crops, 5 templates | GPU 449 / 177.0 = 2.5 s. Input 449 x 0.1083 s = 49 s. Plus text encoding |
| E3 k-shot | H1, H2 | k in {1, 5, 10, 25} and all, 3 seeds, 3 classifiers, 4 backbones | CPU only; features cached |
| E4 Perturbation | H4 | 7 families x 5 severities x 449 test crops x 4 backbones | GPU 7 x 5 x 449 x 0.01199 s = 188 s. Input with one run per backbone, family and severity: 140 x 449 x 0.1083 s = 6,806 s = 113 min, plus perturbation time (not measured) and 140 model loads. The crop cache and the single-process loop (`--perturb-all`, deviation log entries 23 to 25) decode each crop once, which cuts the input part to 449 x 0.1083 s = 49 s per backbone. This is a design estimate, not a measurement |
| E5 Cross-setting | H3 | Requires one species set in two capture settings | Not runnable. AutoFish adds a second setting but shares no species with the ten kept market-tray species (see `docs/data_card.md`), so a classifier cannot be trained in one setting and tested in the other on the same classes |
| E5b AutoFish within-setting | H1, H2 on a second dataset | `autofish` registered; same extraction and classifier code with `dataset: autofish` in a copy of `configs/species.yaml` | Not run. Input cost of PNG crops was not added to `results/benchmarks/` |
| E6 Length on synthetic renders | H5 | `python scripts/evaluate_length.py synthetic --n 50`, classical and MobileSAM (`--segmenter mobile_sam`) | CPU; MobileSAM encoder 33.5 ms per render on the GPU |
| E6b Mask length on tray pictures | Scale-free consistency of mask length and length label | `python scripts/evaluate_length.py tray --split test --device cuda`: MobileSAM with annotated boxes, leave-one-fish-out scale per picture, Spearman correlation | At most 294 pictures x (33.5 ms encoder + about 0.1 s decoding, from the measured 101.7 ms per instance) = 39 s. Mask decoder time not measured |
| E7 Throughput and VRAM | Cost | One measurement per model, 30 batches | Done, see `results/benchmarks/` |

## 7. Validity and limitations

- Two real capture settings (market tray and laboratory conveyor belt) with no common species, so H3 and the cross-setting code path cannot be tested on real images. AutoFish in this repository is one group of 16 fish, so its splits have three to seven fish per partition and its instances (40 per fish) are strongly correlated.
- AutoFish lengths are manual measurements in cm, but the length definition is unverified and the pixel scale was not derived (calibration pictures not downloaded), so length error in cm by segmentation is not computed for it.
- Length labels are homography estimates, the tray pictures have no pixel scale and no ArUco marker. Length error in cm is computable on synthetic renders only; on tray pictures only the consistency of the implied scale is reported. Synthetic renders are easy cases and do not predict accuracy on real images.
- Ten species from a Mediterranean market. Two of five picture archives were used.
- Splits group by tray picture; fish from one catch can still appear in different partitions.
- Frozen features and simple classifiers do not bound what fine-tuning could reach. Three seeds give a rough estimate of support-set variance.
- Longest-axis length is not fork length. Snout-to-fork length is not implemented.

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

Tests (no data, weights or GPU needed; data-dependent tests skip with a reason). Result on the development machine with data present: 153 passed (`docs/test_output.txt`). The earlier run without data, 115 passed and 3 skipped, predates the download and length-evaluation tests and was not repeated:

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
figures/       data and synthetic-check figures
results/       benchmark files (results/benchmarks)
scripts/       data download, figures, rendering, length evaluation, input-cost measurement, parameter counts, smoke test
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
