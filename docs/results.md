# Results

Run date: 2026-12-28, one pass of `scripts/run_all_experiments.sh` on one machine (RTX 4060 8 GB). Raw result files are in `results/species/`, `results/species_autofish/` and `results/length/`. `python scripts/summarise_results.py` writes the tables below to `results/summary/` (CSV) and the figures to `figures/results/`. Every number here is read from those files.

Reading notes.

- Intervals on a single accuracy are 95% percentile bootstrap intervals over test crops. Crops from one tray picture (or one fish) are correlated, so these intervals are lower bounds on the uncertainty (deviation 13). Protocol section 4 asks for an interval on the seed-averaged accuracy. The result files hold one interval per seed, so the tables give the mean of the per-seed bounds and the standard deviation of the accuracy over the three seeds.
- With k = all (the full training pool) the three seeds give the same classifier, so the standard deviation over seeds is 0.
- Differences between encoders are paired per seed (BioCLIP minus the other encoder, same support images). Differences are given as paired per-seed values. "Per-seed values" are listed so the reader can see the sign pattern.
- The primary classifier for the hypotheses is logistic regression (C = 1). Nearest class mean and k-NN tables are in `results/summary/`.
- Test sets: 449 crops (DeepFish market trays, 10 species, 57 pictures) and 160 crops (AutoFish, 4 species, 4 fish).

## Species identification, DeepFish market trays

Zero-shot BioCLIP (E2, five fixed prompt templates): top-1 60.4% (95% CI 55.9 to 64.8), macro-F1 57.8% (52.5 to 62.2). Weakest species: `Diplodus annularis` (recall 0.26, 18 of 54 test crops assigned to `Symphodus tinca`) and `Pagrus pagrus` (0.28; 44 of 64 assigned to `Pagellus erythrinus`).

Logistic regression on frozen features (E3), top-1 accuracy in %, mean (SD) over 3 seeds. The bracket is the mean of the per-seed bootstrap bounds.

| Backbone | k = 1 | k = 5 | k = 10 | k = 25 | all (1,298 crops) |
| --- | --- | --- | --- | --- | --- |
| BioCLIP | 58.1 (4.2) [53.7, 62.5] | 82.4 (1.7) [78.8, 85.8] | 85.8 (2.6) [82.6, 89.0] | 89.3 (1.6) [86.5, 92.1] | 92.9 [90.4, 95.1] |
| DINOv2 ViT-S/14 | 53.1 (13.1) [48.8, 57.5] | 80.5 (1.8) [76.6, 84.0] | 83.1 (0.6) [79.5, 86.5] | 87.1 (0.8) [84.0, 90.2] | 90.9 [88.0, 93.5] |
| ImageNet ViT-S/16 | 55.2 (11.5) [50.8, 59.7] | 82.4 (3.4) [78.8, 85.7] | 86.1 (1.6) [83.0, 89.2] | 87.7 (2.5) [84.5, 90.6] | 90.0 [86.9, 92.7] |
| ResNet-50 | 41.5 (18.9) [37.3, 45.7] | 71.5 (1.6) [67.4, 75.7] | 76.0 (1.3) [72.1, 79.8] | 84.1 (1.3) [80.7, 87.4] | 89.3 [86.4, 92.0] |

Macro-F1 follows the same order (BioCLIP, all data: 91.7%; DINOv2 88.3%; ViT-S/16 85.8%; ResNet-50 86.2%). Per-species recall at full data (logistic regression, `per_species_recall_full_data.csv`): BioCLIP is lowest on `Diplodus sargus` (0.75) and `Pagellus erythrinus` (0.74), the other species are 0.88 to 1.00. `Mullus surmuletus` (112 of 449 test crops) has recall 1.00 for all four encoders.

Paired difference, BioCLIP minus DINOv2 (logistic regression), percentage points, mean over seeds with the per-seed values:

| k | Mean | Per-seed values |
| --- | --- | --- |
| 1 | +5.0 | -4.9, +19.6, +0.4 |
| 5 | +1.9 | +1.6, +0.2, +3.8 |
| 10 | +2.7 | -0.7, +5.3, +3.6 |
| 25 | +2.2 | +0.4, +3.1, +3.1 |
| all | +2.0 | |

## Species identification, AutoFish (E5b)

E5b as defined in the protocol (deviations 19 to 21): the same extraction and classifiers with `dataset: autofish`, within one setting, four species, split by fish (train 7, validation 3, test 4 fish; 160 test crops). The unit of resampling is the fish, and the bootstrap here is over crops, so its intervals are far too narrow. Encoder differences on this set are exploratory (deviation 21d). No cross-setting result exists, since the two datasets share no species. Zero-shot classification is not part of E5b.

Logistic regression, top-1 accuracy in %, mean (SD) over 3 seeds:

| Backbone | k = 1 | k = 5 | k = 10 | k = 25 | all (280 crops) |
| --- | --- | --- | --- | --- | --- |
| BioCLIP | 31.5 (2.8) | 42.7 (5.0) | 54.0 (2.5) | 62.1 (3.1) | 65.0 |
| DINOv2 ViT-S/14 | 34.8 (3.1) | 56.0 (10.9) | 66.5 (12.3) | 75.0 (5.1) | 80.0 |
| ImageNet ViT-S/16 | 38.1 (5.7) | 68.1 (1.7) | 75.0 (1.7) | 79.6 (1.6) | 75.6 |
| ResNet-50 | 28.5 (2.4) | 42.3 (7.8) | 49.8 (10.5) | 61.0 (1.8) | 65.6 |

Paired difference BioCLIP minus DINOv2 (logistic regression): -3.3, -13.3, -12.5, -12.9 and -15.0 percentage points at k = 1, 5, 10, 25 and all. Per-seed values at k = 5: -19.4, -13.1, -7.5. BioCLIP is below DINOv2 and ViT-S/16 at every k and level with ResNet-50. Chance level for four classes is 25%.

## Perturbations (E4)

Accuracy drop in percentage points on the 449 test crops, relative to the unperturbed test set, for the full-data logistic-regression classifier (deviation 16). Clean accuracy: BioCLIP 92.9%, DINOv2 90.9%, ViT-S/16 90.0%, ResNet-50 89.3%. Seven families were run. Background replacement needs a foreground mask, which the data lack, so it is excluded (deviation 7). Drops at all severities are in `results/summary/perturbation_drop.csv`.

Severity 5:

| Family | BioCLIP | DINOv2 | ViT-S/16 | ResNet-50 |
| --- | --- | --- | --- | --- |
| Gaussian blur | 66.4 | 67.3 | 48.6 | 68.6 |
| Motion blur | 55.0 | 60.8 | 41.9 | 50.8 |
| Colour cast | 23.8 | 11.6 | 8.5 | 33.4 |
| Illumination | 35.4 | 10.0 | 10.0 | 12.7 |
| Occlusion | 31.0 | 10.2 | 12.9 | 12.2 |
| Rotation | 28.1 | 14.7 | 9.8 | 7.1 |
| JPEG | 28.7 | 7.8 | 5.6 | 15.8 |

![Top-1 accuracy drop at severity 5 by perturbation family and encoder](../figures/results/perturbation_severity5.png)

*Top-1 accuracy drop at severity 5, in percentage points, for seven perturbation families and four encoders (full-data logistic regression, 449 test crops). Made by `scripts/summarise_results.py`; values in `results/summary/perturbation_severity5.csv`.*

At severity 5 BioCLIP loses more accuracy than the other encoders under illumination, occlusion, rotation and JPEG, and the drops start from the highest clean accuracy. Blur is the most damaging family for every encoder. Small negative drops (down to -0.9 points) at severities 1 to 3 are within the noise of a 449-crop test set.

## Length (E6, E6b)

Synthetic renders (50 requested, seeds 0 to 49, plain background, flat ArUco marker in the fish plane). One render had no detected marker and is counted as a failure (failure rate 2%, 1 of 50; 49 evaluated). MAE and MAPE are over those 49.

| Quantity | Classical segmenter | MobileSAM (box prompt) |
| --- | --- | --- |
| Full pipeline, MAE (cm) / MAPE | 0.24 / 0.80% | 0.26 / 0.91% |
| Full pipeline, bias (cm), max relative error | -0.21, 1.7% | -0.26, 1.9% |
| Mask step only (true scale given), MAE (cm) / MAPE | 0.53 / 1.69% | 0.57 / 1.84% |
| Scale step only (marker against true px per cm), MAPE | 0.96% (max 2.4%) | 0.96% (max 2.4%) |
| No reference, one fixed scale (16.8 px/cm, the median true scale), MAE (cm) / MAPE | 7.03 / 26.2% | 7.01 / 26.1% |

The scale step does not depend on the segmenter, so both files hold the same value. The mask step underestimates length by 0.5 to 0.6 cm on average (all signed errors negative in the bias term). The no-reference arm uses the best single scale, so its error is a lower bound for that condition (deviation 28).

Tray pictures, test split (E6b, MobileSAM with annotated boxes, 31 pictures, 206 labelled fish). These are scale-free consistency measures against homography-based labels, not errors in cm against true length (deviations 10, 15, 18). Leave-one-fish-out MAE 1.32 cm, MAPE 8.5% (95% CI over pictures 6.0 to 11.5%), maximum relative error 55%. Spearman correlation of mask length (px) with the label: 0.86 pooled, 0.61 mean and 0.68 median within pictures (29 pictures with at least 3 labelled fish).

## Hypothesis decisions

The protocol states each hypothesis as a testable expectation and gives no numeric threshold except the 5% MAPE in H5. The decision rule used below is the sentence of the protocol, applied to the quantities named in it. Where the protocol leaves a choice (classifier, averaging), the choice is stated.

**H1.** Rule: "At k = 1 and k = 5 labelled images per species, frozen BioCLIP features give higher top-1 accuracy than frozen DINOv2 ViT-S/14 features, averaged over datasets and seeds." Logistic regression, paired by seed. DeepFish: +5.0 pp at k = 1 (per seed -4.9, +19.6, +0.4) and +1.9 pp at k = 5 (+1.6, +0.2, +3.8). AutoFish: -3.3 pp at k = 1 and -13.3 pp at k = 5. Averaged over the two datasets and three seeds: +0.9 pp at k = 1 and -5.7 pp at k = 5. **Not supported.** The sign depends on the dataset. On DeepFish BioCLIP leads at k = 5 in all three seeds by a small margin (the per-seed bootstrap intervals of the two encoders overlap), on AutoFish it is behind in all three seeds. The nearest-class-mean results have the same pattern.

**H2.** Rule: "The advantage of BioCLIP over each baseline in H1 shrinks as k grows from 1 to 25." On DeepFish the advantage over DINOv2 goes from +5.0 pp (k = 1) to +2.2 pp (k = 25), over ViT-S/16 from +2.9 to +1.6, over ResNet-50 from +16.6 to +5.2. The pattern is monotone only for ResNet-50 (+16.6, +10.9, +9.8, +5.2 pp at k = 1, 5, 10, 25). The k = 1 differences have a standard deviation over seeds of 9.7 to 19.3 pp. On AutoFish BioCLIP has no advantage over DINOv2 or ViT-S/16 at any k (-3.3 to -25.4 pp), so there is nothing to shrink; the gap to ResNet-50 is +2.9 pp at k = 1 and +1.0 pp at k = 25. **Not supported.** The condition holds on DeepFish at the end points for all three baselines, and clearly only against ResNet-50. It does not hold on AutoFish against the two encoders that beat BioCLIP there.

**H3.** Rule: accuracy is lower when train and test capture contexts differ. **Not testable.** The two datasets share no species among the kept classes and each has one setting (deviations 1, 21a). No cross-setting result exists. Nothing in the results supports or contradicts H3.

**H4.** Rule: "Among the perturbation families, occlusion and background replacement cause larger accuracy drops at severity 5 than blur and brightness changes, for the same encoder." Background replacement is excluded (deviation 7), so the statement is tested for occlusion only, against Gaussian blur and illumination as in deviation 6. Occlusion drop at severity 5 against Gaussian blur: 31.0 vs 66.4 (BioCLIP), 10.2 vs 67.3 (DINOv2), 12.9 vs 48.6 (ViT-S/16), 12.2 vs 68.6 pp (ResNet-50). Occlusion is smaller than blur for all four encoders. Against illumination: 31.0 vs 35.4 (BioCLIP, smaller), 10.2 vs 10.0 (DINOv2), 12.9 vs 10.0 (ViT-S/16), 12.2 vs 12.7 pp (ResNet-50); the occlusion minus illumination differences are -4.4, +0.2, +2.9 and -0.5 pp, which is within about 3 pp of zero for three encoders on a 449-crop test set. **Not supported.** Occlusion caused smaller drops than blur for every encoder, and clearly larger drops than illumination for none.

**H5.** Rule: "With a visible marker or board, length error in cm is lower than without a scale reference, and the error from the scale conversion step alone is under 5% (MAPE) on synthetic renders." On 49 synthetic renders with the classical segmenter: full pipeline with marker MAE 0.24 cm (MAPE 0.80%) against 7.03 cm (26.2%) with one fixed scale; scale step alone MAPE 0.96% with a maximum of 2.4%. MobileSAM gives the same ordering (0.91% against 26.1%). **Supported on synthetic renders only.** The no-reference arm applies one scale to renders whose true scale varies, so a large error is expected by construction. The renders are easy cases, there is no interval beyond the maximum relative error, and no real image has a marker, so the statement is not testable on real images (deviation 11).

## Exploratory notes (not in the protocol)

- Zero-shot BioCLIP (60.4%) is close to its own 1-shot logistic regression (58.1%) and below 5-shot (82.4%) on DeepFish. Zero-shot recall differs strongly by species (0.26 to 0.88).
- The ranking of encoders on AutoFish differs from DeepFish. A possible reason is the number of fish (4 test fish), not the encoders.
