# Reproducibility

Facts below were checked on 2026-11-30 on a machine with an RTX 4060 8 GB GPU. Source files: `docs/test_output.txt`, `docs/smoke_output.txt`.

## Environment

- Python 3.11. torch 2.11.0 and torchvision 0.26.0 are installed separately: a CUDA wheel locally (the checked machine used 2.11.0+cu128) and the CPU wheel in CI (`pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu`; both versions were found on that index). The GitHub workflow has not run yet.
- `requirements.txt` pins 16 packages, among them numpy 2.4.6, timm 1.0.30, open-clip-torch 4.2.2, scikit-learn 1.9.1, opencv-contrib-python-headless 4.13.0.92 and pillow 12.3.0.
- `opencv-contrib-python-headless` is required for `cv2.aruco`. Do not install `opencv-python-headless` together with it.
- Set `HF_HUB_OFFLINE=1` after the first download so that weights are read from the local Hugging Face cache.

## Data and weights

| Item | Command | Size |
| --- | --- | --- |
| DeepFish market trays (2 archives and labels) | `python scripts/download_data.py fetch deepfish_market` | about 1.15 GB |
| Check size and MD5 | `python scripts/download_data.py verify deepfish_market` | all five files returned `ok` |
| MobileSAM source and weights | `python scripts/download_data.py fetch-vendor` | about 41 MB; `verify-vendor` checked 18 files `ok` |
| Hugging Face weights (BioCLIP 602 MB, DINOv2 88 MB, ViT-S/16 88 MB, ResNet-50 103 MB) | fetched with the Hugging Face hub tools into the local cache | about 0.9 GB |
| Splits and k-shot subsets | `python -m src.data.registry build deepfish_market` | small JSON files in `data/splits/` |

Pictures are read directly from the zip archives (`src/data/zipstore.py`; its index is cached in `data/raw/deepfish_market/zip_index.json`). Nothing has to be extracted. MobileSAM source is taken from the `master` branch of its repository, and the SHA-256 values in `configs/data.yaml` pin the content.

The weights of timm models and of BioCLIP are loaded by name (`src/species/backbones.py`). Their repository ids and revisions are in `docs/model_card.md`.

## Download tool

`scripts/download_data.py` uses `src/common/download.py`. Each file is streamed to a `.part` file with the User-Agent `curl/8.5.0` (Zenodo answers 403 to browser-style agents), checked against the expected byte count and the MD5 (data files) or SHA-256 (MobileSAM files) from `configs/data.yaml`, and renamed only when the checks pass. A mismatch raises an error and removes the partial file. Setting the environment variable `FISH_DOWNLOAD_LOG` to a file path appends one provenance line per download; without it nothing is logged. MobileSAM files come from the `master` branch of its repository, so the SHA-256 values pin the content, not a commit.

## Open issues

1. Which measurement the CSV column `size (cm)` holds is UNVERIFIED (the paper's Figure 4 caption suggests the total length), and the tray size in cm is unknown. Absolute length error on real pictures is not computable. `scripts/evaluate_length.py tray` reports a scale-free consistency measure instead.
2. Three of five picture archives are not downloaded (2.2 GB). Fetching them could raise the class count above 10 (see `docs/data_card.md`).
3. DINOv2 runs at 224 px, not its native 518 px. The effect of padding against native resizing is untested.
4. The `background_replacement` perturbation is omitted from `species.yaml` because no masks are passed to it.
5. The GitHub workflow has not run.

## Tests

`python -m pytest -q` (markers `data`, `gpu`, `integration` in `pytest.ini`).

| Condition | Result |
| --- | --- |
| Data, weights, vendor code and Hugging Face cache present | 144 passed in 29 s |
| Data, weights, vendor code hidden and empty Hugging Face cache (CI-like), before `tests/test_download.py`, `tests/test_length_eval.py` and `tests/test_fit_kshot.py` were added | 115 passed, 3 skipped in 12.58 s; each skip states its reason. Not repeated after the three files were added |

The test output is saved in `docs/test_output.txt`. No test carries the `integration` marker, so `-m "not integration"` excludes nothing (also 144 passed).

## Plumbing check

`scripts/smoke_test.py --stage all` ran the perturbation suite on one crop, extracted features for 8 crops with each backbone, fitted the three classifiers on 8 crops, ran BioCLIP zero-shot with a 10 x 512 text matrix, and ran the length pipeline on 3 tray pictures with 7 labelled fish (19.8 s in total). It prints shapes and counts only. No accuracy or error value was computed or kept, and no number from it is a result (`docs/smoke_output.txt`).

## Seeds and determinism

Split seed 0. k-shot seeds 0, 1, 2 (nested in k). Perturbations are deterministic given the seed argument on one machine and library version. Bit-exact output across OpenCV or Pillow versions was not tested.

## Figures

`python scripts/make_figures.py` (26 s on CPU, deterministic) writes six figures to `figures/`:

- `species_counts.png`: instances per species in the downloaded archives (2,495 instances, 42 species, cuttlefish excluded), coloured by split; grey bars are species removed by the class filter.
- `crop_grid.png`: one crop for each of the 12 most frequent species.
- `tray_boxes.png`: one tray picture with boxes, species and length labels.
- `length_distribution.png`: length labels per kept species (1,104 labelled instances; `Diplodus sargus` has no labelled instance in the downloaded pictures).
- `perturbation_grid.png`: eight perturbations at severities 1, 3 and 5 on one crop; an elliptical stand-in mask is used for occlusion and background replacement.
- `synthetic_length_check.png`: estimated against true length on 40 synthetic renders; 39 measured, 1 without a detected marker. These are renders, not catch images.

## Measured throughput

Files in `results/benchmarks/`: `input_cost.json`, `throughput_species_backbones.json`, `throughput_mobilesam_encoder.json`, `model_parameters.json`. Throughput was measured on random tensors without data loading. The CPU input cost was measured separately by `scripts/measure_input_cost.py` (`input_cost.json`): 200 random training instances, one process, 101.7 ms per instance to read the tray picture from the zip archive and crop the fish box, and 6.6 ms for the 224 px pad and normalisation (108.3 ms in total). Archive pages may have been in the operating-system cache. The time to decode the picture, not the model, limits feature extraction.

## Not reproducible yet

No experiment has been run. There is no result file to reproduce.
