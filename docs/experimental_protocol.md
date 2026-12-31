# Experimental protocol (pre-registration)

Written: 2026-11-30. Status: written before any model was trained or evaluated. At the time of writing, no experiment has been run for this repository and there are no results. Frozen at git tag protocol-v1 (the first commit of this repository). Changes after this date are listed in the deviation log at the end of this file.

## 1. Research question

1. How much do image settings degrade species identification and length estimation from fish catch images? The settings are: capture context (controlled, out-of-water, in situ), lighting, viewpoint, background, blur, occlusion and scale reference.
2. How many labelled images per species are needed to reach a given accuracy when frozen BioCLIP features are used instead of DINOv2 or ImageNet features?

## 2. Hypotheses

Each hypothesis is stated so that it can be rejected by the measurements described below.

- **H1.** At k = 1 and k = 5 labelled images per species, frozen BioCLIP features give higher top-1 accuracy than frozen DINOv2 ViT-S/14 features, averaged over datasets and seeds.
- **H2.** The advantage of BioCLIP over each baseline in H1 shrinks as k grows from 1 to 25.
- **H3.** For every encoder, top-1 accuracy is lower when the classifier is trained on images from one capture context and tested on another than when train and test contexts match. The size of the drop is reported per context pair.
- **H4.** Among the perturbation families in section 5, occlusion and background replacement cause larger accuracy drops at severity 5 than blur and brightness changes, for the same encoder.
- **H5.** With a visible marker or board, length error in cm is lower than without a scale reference, and the error from the scale conversion step alone is under 5% (MAPE) on synthetic renders.

H1 to H5 are expectations, not findings. Any of them may be rejected.

## 3. Data

Dataset choice is not final at the time of writing. The selection rule is fixed here.

- **Species identification data.** Public fish image datasets whose licence permits research use and redistribution of derived split files. Each dataset must give a species label per image and a capture context that can be mapped to controlled, out-of-water or in situ. Datasets without a recoverable context are used only for the within-setting experiments.
- **Length data.** Images with ground-truth length in cm and either a marker, a measuring board with a known scale, or a recorded px_per_cm. If no public set meets this, only the synthetic renders and the field-protocol data are used, and the real-image length MAE is reported as not available.
- **Synthetic renders.** Segmented fish masks pasted on varied backgrounds at known length and known px_per_cm, with a rendered ArUco marker (DICT_4X4_50, 50 mm side) when the marker condition applies.
- **Licences and citations.** The licence, version and citation of every dataset are recorded in `docs/data_card.md` before use. A dataset with an unclear licence is not used.
- **Splits.** Per-dataset train, validation and test splits are taken from the dataset when official splits exist. Otherwise they are made once, stratified by species, with seed 0, and stored in `data/splits/`. When images of the same individual or the same photo session are identifiable, they stay in one split.
- **Class filter.** Only species with at least 25 + 5 images in the training pool are used, so that k = 25 support sets and a test set can be drawn. The filter and the resulting species count are reported.

## 4. Species identification

**Encoders (frozen, no fine-tuning):**

| Name | Source | Input |
| --- | --- | --- |
| BioCLIP | image encoder and text encoder of the public BioCLIP model | 224 x 224 |
| DINOv2 ViT-S/14 | self-supervised | 224 x 224 |
| ImageNet ViT-S/16 | supervised on ImageNet | 224 x 224 |
| ResNet-50 | supervised on ImageNet | 224 x 224 |

Exact checkpoints (repository, revision hash and licence) are recorded in the configuration files when they are chosen. Preprocessing follows each checkpoint's published transform.

**Zero-shot BioCLIP.** Text prompts use the scientific name, with a fixed template chosen before evaluation: `a photo of {genus} {species}.` A second run with common names is reported separately. The prompt template is not tuned on test data.

**k-shot classifiers.** k in {1, 5, 10, 25} images per species, seeds {0, 1, 2}. For each (k, seed) a support set is drawn from the training pool without replacement, nested across k within a seed (the k = 1 set is contained in the k = 5 set, and so on). The same support indices are used for all encoders. Classifier: multinomial logistic regression on L2-normalised features. The regularisation constant is C = 1 for k = 1 and is chosen from {0.1, 1, 10} by stratified cross-validation on the support set only for k >= 5. Test data are never used for selection.

**Metrics:** top-1 accuracy, macro-F1, per-species recall. Mean and standard deviation over 3 seeds are reported, together with a 95% bootstrap interval over test images (1,000 resamples) for the seed-averaged accuracy. With three seeds, no significance test is reported for seed variation. Differences between encoders are reported as paired differences per seed.

**Cross-setting evaluation.** For every ordered pair (train context, test context) with enough species overlap, train on the first and test on the second. Report the drop relative to the matched-context result and the number of species in the overlap.

## 5. Perturbation suite

Perturbations are applied to test images only. The classifier is trained on unperturbed support images. Five severity levels per family, applied with a fixed seed per image.

| Family | Severity 1 to 5 |
| --- | --- |
| Gaussian blur, sigma in px at 224 x 224 | 0.5, 1, 2, 3, 4 |
| Motion blur, kernel length in px | 3, 5, 9, 13, 17 |
| Brightness factor (darkening) | 0.8, 0.6, 0.4, 0.3, 0.2 |
| Brightness factor (overexposure) | 1.2, 1.5, 2.0, 2.5, 3.0 |
| Gaussian noise, standard deviation on [0, 1] scale | 0.02, 0.04, 0.08, 0.12, 0.18 |
| JPEG quality | 60, 40, 25, 15, 8 |
| In-plane rotation, degrees | 10, 20, 30, 45, 90 |
| Perspective tilt, maximum corner shift as fraction of side | 0.05, 0.10, 0.15, 0.20, 0.25 |
| Occlusion, random rectangle, fraction of image area | 0.05, 0.10, 0.20, 0.30, 0.40 |
| Background replacement (where a mask exists), share of background pixels replaced by an unrelated image | 0.25, 0.5, 0.75, 1.0 (severity 4 and 5 both full) |

The values are fixed here and are not tuned. Reported quantity: accuracy drop in percentage points relative to the unperturbed test set, per family and severity, per encoder. Where a family has fewer than five distinct levels, this is stated in the results.

## 6. Length estimation

1. **Segmentation.** Promptable segmenter (Segment Anything or SAM 2) with a box or point prompt. Box prompts come from ground-truth boxes where available, otherwise from the image centre region. The prompt source is reported.
2. **Pixel length.** Longest axis of the mask (largest distance between two mask boundary points). Where key points exist, snout-to-fork length is measured as a second variant. The definition of length (total, fork, standard) in the ground truth is recorded per dataset; the estimate is compared only with a matching definition.
3. **Scale.** ArUco marker detection (OpenCV, DICT_4X4_50, side 50 mm) gives px_per_cm from the mean side length in pixels. If a measuring board is used, px_per_cm comes from two annotated reference points. If neither is detected, the image is counted as a scale failure and is excluded from MAE but included in the failure rate.
4. **Metrics.** MAE in cm and MAPE in percent against ground-truth length, plus the scale failure rate. MAE is reported per species group and per setting.
5. **Synthetic check.** On synthetic renders with known length, report the error of the mask-to-length step and of the scale step separately, as defined by comparing the known value with the measured one under known and under marker-estimated px_per_cm.

## 7. Compute and reproducibility

- All feature extraction and classifier fits are run from scripts with fixed seeds and a saved configuration file. Raw results are written to `results/` as CSV with the commit hash.
- Support-set indices are saved in `data/splits/` as JSON.
- Library versions, checkpoint revisions and the run date are recorded per result file.

## 8. Analysis plan

- Primary outcomes: top-1 accuracy by encoder and k (H1, H2); accuracy drop by context pair (H3); accuracy drop by perturbation family at severity 5 (H4); length MAE, MAPE and scale failure rate (H5).
- Secondary outcomes: macro-F1, per-species recall, zero-shot accuracy, accuracy at severities 1 to 4.
- Negative and null results are reported with the same prominence as positive ones.
- Analyses not listed here are labelled exploratory in the report.

## 9. Limitations known in advance

- Public datasets may not cover the target region's species. Results on them may not carry over to local catch images.
- Capture context labels depend on dataset metadata and may be coarse.
- Frozen-feature k-shot results are not an upper bound for fine-tuned models. This protocol does not fine-tune.
- Synthetic renders do not reproduce lens distortion, fish curvature or scale-marker tilt unless these are added explicitly.
- Three seeds give a rough estimate of support-set variance only.

## 10. Deviation log

Entries are added below with date, change and reason.

### 2026-11-30 (before any experiment): amendments after the code and data stages

1. **Dataset (section 3).** The dataset is DeepFish fish-market trays (CC BY 4.0), restricted to two of five picture archives. It has one capture setting. H3 (cross-context transfer) cannot be tested on real images with it. It remains in the protocol and is reported as untested unless a second setting is added (see `docs/data_card.md`).
2. **Class filter (section 3).** The filter keeps species with at least 30 instances in total and at least 30 training instances (`min_instances_per_species`, `min_train_per_species` in `configs/data.yaml`), which implements the protocol's 25 + 5 rule on the training partition. It leaves 10 species. The count follows the real split and is reported here as required by the protocol.
3. **Splits (section 3).** Splits group by tray picture, 60/20/20, seed 0. k-shot support sets are written to `data/splits/deepfish_market_kshot.json`.
4. **Classifier (section 4).** The code uses logistic regression with C = 1 and standardised features at all k, with nearest class mean and k-NN (k = 5) as additional classifiers. The planned choice of C from {0.1, 1, 10} by cross-validation for k >= 5 is not implemented. `src.train.fit_kshot` reads the support sets from `data/splits/deepfish_market_kshot.json`; the internal sampler is used only when that file is missing and in the cross-setting function.
5. **Prompt template (section 4).** Five templates averaged per class (taxonomic string, taxonomic string with common name, scientific name, common name, "a caught fish" plus scientific name) replace the single template `a photo of {genus} {species}.`. All are fixed before evaluation. Per-template results are not planned.
6. **Perturbation suite (section 5).** The implemented suite has eight families and different values from the table in section 5: illumination, colour cast, Gaussian blur, motion blur, JPEG, rotation, background replacement and occlusion (values in `configs/robustness.yaml`). Gaussian noise, brightness as a separate family and perspective tilt are not implemented. Blur and motion kernels scale with image width (reference 128 px) instead of 224 px. The table in section 5 is superseded by `configs/robustness.yaml`. H4 is evaluated with these families: occlusion and background replacement against Gaussian blur and illumination.
7. **Background replacement (section 5).** It needs a foreground mask. DeepFish records have none in the default run, so it is not reported for real images.
8. **DINOv2 input.** Run at 224 x 224 px rather than the 518 x 518 px default.
9. **Preprocessing.** Fish are padded to a square instead of being centre-cropped (`resize_mode: pad`).
10. **Length estimation (section 6).** The segmenter is MobileSAM (ViT-Tiny) or a classical background-model segmenter. SAM 2 is not used. Length is the longest axis of the mask (minimum-area rectangle, principal axis or Feret diameter). Snout-to-fork length is not implemented. Real-image length labels are homography estimates from the dataset authors, not ruler measurements, and the dataset has no pixel scale. MAE in cm on real tray pictures is therefore not computable and is reported as not available. On those pictures the report gives the mask length in pixels and the spread of the scale implied by the labels within a picture (`src/size/tray.py`). No real image has an ArUco marker, so the scale step is evaluated on synthetic renders only.
11. **H5.** The comparison of length error with and without a scale reference can be made on synthetic renders only. The statement about real images is not testable with the available data.

### 2026-11-30 (before any experiment): amendments after independent review

12. **Validation partition (sections 3 and 4).** The validation partition (444 instances, 56 tray pictures) is written to the split file but no step in the current code reads it. All classifier settings are fixed in `configs/species.yaml` (logistic regression C = 1, k-NN k = 5, five prompt templates) and nothing is tuned on any partition. If a setting is changed after seeing results, it must be chosen on the validation partition and the change recorded here. The test partition is evaluated once per configuration, after the configuration is fixed.
13. **Confidence intervals (section 4).** The bootstrap in `src/common/metrics.py` resamples fish crops, not tray pictures. Fish in one tray share a photograph, a catch and lighting, so the crops are not independent and the intervals will be narrower than a tray-level (cluster) bootstrap would give. Intervals are reported as lower bounds on the uncertainty. A tray-level bootstrap is not implemented.
14. **Class imbalance (section 4).** Test instances per species range from 12 to 112. Top-1 accuracy is dominated by `Mullus surmuletus` (112 of 449 test crops). Top-1 accuracy stays the primary outcome for H1 and H2 as in section 8. Macro-F1 and per-species recall are always reported next to it, and a difference that appears in accuracy but not in macro-F1 is stated as such.
15. **Length ground truth (section 6).** The only length label is the dataset authors' homography estimate. Agreement with it measures consistency with another image-based method. It does not measure accuracy against a ruler.
16. **Perturbation classifier (section 5).** `src.train.fit_kshot` fits one logistic regression (C = 1) on all unperturbed training crops and scores every perturbed test feature set with it. The protocol text refers to support images. Perturbation results are therefore for the full-data classifier.
17. **Cross-setting evaluation (section 4).** `fit_kshot` writes no cross-setting file when only one capture setting is present. The function `cross_setting` splits the diagonal by image, which would leak across trays, so it is not used on the tray data.

### 2026-11-30 (before any experiment): length evaluation entry point

18. **Length on tray pictures (section 6).** The entry point `scripts/evaluate_length.py` (module `src/size/evaluate.py`) scores the tray pictures with a leave-one-fish-out scale per picture and the Spearman correlation between mask length and label, because the pictures have no pixel scale. This is a consistency measure and not an error in cm. Absolute cm error is reported on synthetic renders and, when such data exist, on field pictures with a marker.

### 2026-12-01 (before any experiment): second capture setting, AutoFish

19. **Data (section 3).** One group (`group_01`) of AutoFish (CC BY 4.0, Hugging Face `vapaau/autofish`, 452.5 MB with annotations) is registered as `autofish`, setting `lab_conveyor_belt`. Splits group by specimen (`fish_id`), 60/20/20, seed 0, with the same class filter. The split has 4 species, 560 instances and 14 fish (train 7, validation 3, test 4 fish). Verified counts and differences from the dataset card are in `docs/data_card.md`.
20. **What AutoFish makes testable.** (a) Species identification and k-shot learning (H1, H2) on a second dataset with a different capture setting, restricted to its 4 species, with fish as the unit of resampling. (b) Length labels measured by hand in cm, which allow the scale-free consistency check of mask length against label that is used for the tray pictures. (c) The measured shift between the two settings in feature space or in zero-shot accuracy of BioCLIP on each, as a descriptive comparison and not as a test of H3.
21. **What AutoFish does not make testable.** (a) H3 on real images: the ten kept market-tray species and the four AutoFish species do not overlap, so no classifier can be trained in one setting and tested in the other on the same classes. E5 stays not runnable. (b) Length error in cm by segmentation: the pixel scale is not in the files, and the checkerboard pictures that would give it were not downloaded. (c) Any statement on the length definition (total, fork or standard): unverified. (d) Per-species conclusions: two to five fish per species in one group. Differences between encoders on AutoFish are exploratory.
22. **Hake.** `Merluccius merluccius` occurs in both datasets (12 market-tray instances, 3 AutoFish fish). It is below the class filter in the market-tray data. A one-species cross-setting comparison is therefore not defined and is not planned.

### 2026-12-28 (before any experiment): engineering changes with no effect on results

23. **Decode-once crop cache.** `src/data/crop_cache.py` decodes each tray picture once through the same path as `FishDataset` (picture store read, `.convert('RGB')`), crops every instance with the same box rule (`crop_box`, now also used by `FishDataset._open`) and stores the crops as raw uint8 arrays under `data/cache/crops/` (git-ignored). `get_dataset(..., crop_cache=True)` returns these crops. No experiment definition changes: the crops are equal pixel for pixel. Tests: `test_cached_crops_equal_live_crops_synthetic` (no data needed) and `test_cached_crops_equal_live_crops_real_data` (every test-split instance and 150 random train instances, `np.array_equal`).
24. **Single-process perturbation loop (E4).** `extract_features --perturb-all` loads the model once per backbone, takes the cached clean test crops once and applies `apply_perturbation` with the documented seed (`perturbation.seed` in `configs/species.yaml`) for every family and severity, instead of one process per family, severity and backbone. Model, precision (fp32), preprocessing (`resize_mode: pad`), batch size and image order are unchanged, so the features are equal to those of one run per family and severity. Tests: `test_perturbation_grid_equals_per_run_path` (synthetic) and `test_real_backbone_features_identical_on_8_crops_old_path_vs_cache_and_grid` (BioCLIP, 8 test crops, clean and two perturbations, `np.array_equal`).
25. **Skip logic.** `extract_features` skips an output file that exists, has the number of rows of the split and contains no NaN, and writes files through a temporary name so that an interrupted run leaves no partial file. `--overwrite` forces a recomputation. `fit_kshot --perturbation-only` scores the perturbed features without rewriting the k-shot files. `scripts/run_all_experiments.sh` runs the steps in protocol order and skips a step whose outputs are complete. Test: `test_extraction_skips_complete_files_and_overwrite_forces`, `test_features_complete_checks_rows_and_nan`.
26. **E5b configuration.** `configs/species_autofish.yaml` is the copy of `configs/species.yaml` with `dataset: autofish` and its own `results_dir`, as described in the README. Experiment definitions E1 to E6b are not changed.
27. **Per-species results (2026-12-28, before the first full run).** k-shot and perturbation result rows now keep `per_class_recall` and `confusion_matrix`, which section 4 requires; before this change only the zero-shot file kept them. Test: `tests/test_result_keys.py`. Each step of `scripts/run_all_experiments.sh` now also fails when its outputs are incomplete after it ends.
28. **H5 arm without a scale reference (2026-12-28, before the first full run).** The no-reference condition of H5 is defined on synthetic renders as one fixed scale for every render: the median true px/cm over the evaluated renders, applied to each mask length (`no_reference_fixed_scale` in `src/size/evaluate.py`). This is the best possible single scale, so it favours the no-reference arm and makes the H5 comparison conservative. Test: `tests/test_length_eval.py`.

### 2026-12-28 (after the first full run): results note and deviations

The full run of `scripts/run_all_experiments.sh` finished on 2026-12-28 (E1 to E4, E5b, E6, E6b; E5 not runnable). Results and the decision for each hypothesis are in `docs/results.md`: H1, H2 and H4 not supported, H3 not testable, H5 supported on synthetic renders only. The protocol and the code of E1 to E6b were not changed after the run.

29. **Summary script.** `scripts/summarise_results.py` reads the result files and writes tables to `results/summary/` and figures to `figures/results/`. It computes means and standard deviations over seeds and paired per-seed differences. It runs no model. Tests: `tests/test_summarise_results.py`.
30. **Intervals for seed-averaged accuracy (section 4).** The result files hold one bootstrap interval per seed (over test crops). No interval for the seed-averaged accuracy was computed. The tables report the mean of the per-seed bounds and the standard deviation over seeds. With all training data the three seeds give an identical classifier, so the standard deviation there is 0.
31. **Decision rules.** The protocol gives no numeric thresholds for H1 to H4. They were decided as follows, after seeing the results and using only the statements of section 2. H1 and H2: logistic regression, paired differences per seed against DINOv2 ViT-S/14 (and against the other baselines for H2), averaged over the two datasets for H1. H4: occlusion against Gaussian blur and illumination at severity 5 for each encoder, as in deviation 6. H5: the 5% MAPE threshold of the protocol and the fixed-scale arm of deviation 28. This choice of operationalisation was not fixed before the run.
32. **Not run.** Background replacement (deviation 7), the cross-setting evaluation (deviation 17), zero-shot on AutoFish (not part of E5b), the second prompt run with common names only (section 4; deviation 5 replaces it), the tray-level bootstrap (deviation 13) and snout-to-fork length (deviation 10).
33. **Real-image length.** Absolute length error in cm on real images is not available (deviations 10 and 15). The length results on real tray pictures are consistency measures only.
