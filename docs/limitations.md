# Scope of the results

The first full run was done on 2026-12-28 (results in `results.md`). Items below describe the scope of the design, the code and, where stated, the results.

## Data

1. **Two real capture settings without a common species.** The data are fish-market trays photographed from above and one group of the AutoFish laboratory conveyor belt (16 fish, 4 species after the filter). The two settings share no species among the ten kept ones, so a classifier cannot be trained in one and tested in the other on the same classes. Setting shift is studied through the perturbations. AutoFish also differs from the trays in species, region, background, resolution and light at once. Perturbations are a synthetic substitute for setting shift and do not reproduce real changes in viewpoint, background or lighting.
2. **Two of five picture archives.** Only 1.08 GB of the 3.3 GB of pictures was used, because of a download budget. Species counts are lower than for the full record.
3. **Length labels are estimates and the annotations carry no scale.** They come from a homography of the known tray size. On real tray pictures the length results are the consistency of the implied scale within a picture (`src/size/tray.py`). Which of the four annotated measurements the label holds is UNVERIFIED.
4. **Marker-based scale on renders.** The real images carry no marker, so marker-based scale conversion is evaluated on synthetic renders. The hypothesis on scale references (H5) is therefore evaluated on renders.
5. **Geography and species.** Mediterranean species from one market. Results should not be transferred to other regions or to fish photographed in water.
6. **Few species and class imbalance.** The filter leaves 10 species. Instances per species range from 59 to 552 in the split. Results apply to these 10 species only, and a 10-way task is easier than an open catch.
7. **Dependent samples.** Confidence intervals come from a bootstrap over fish crops. Crops from one tray picture are correlated, so the intervals are narrower than a tray-level bootstrap would give (protocol deviation 13). The validation partition is not used for any selection at present (deviation 12).
8. **Leakage.** Splits group by tray picture. Fish from the same catch or the same tray conditions can appear in different trays and different partitions.
9. **Label quality.** Species spellings were corrected for three variants.

10. **AutoFish group size.** The AutoFish split has 7, 3 and 4 fish in train, validation and test, and cod has two fish. Each fish gives 40 correlated instances, so the effective sample size is the number of fish. Its length definition is unverified and its pixel scale is not in the files used.

## Species identification

1. The results come from frozen features with simple classifiers.
2. Three seeds give a rough estimate of support-set variance, reported as the SD over seeds.
3. DINOv2 is run at 224 x 224 px, while its pretraining resolution is 518 x 518 px (timm default). The pad resize mode is used throughout.
4. Zero-shot prompts depend on `configs/species_taxa.yaml`, taken from WoRMS only. Taxonomy comes from WoRMS, which places `Spicara maena` in Sparidae.
5. The results use the first BioCLIP release.
6. Fish are cropped to boxes. Crops can contain parts of neighbouring fish.

## Perturbations

1. Eight families with fixed values. The values were chosen before any evaluation and are not calibrated to real field conditions.
2. Blur severities scale with image width (reference 128 px). On large images, strong blur removes an ArUco marker, so the scale must be measured on the clean image or passed in.
3. Background replacement and mask-placed occlusion need a foreground mask. DeepFish records carry none, so the default run omits them.
4. Output is deterministic on one machine and library version.

## Length estimation

1. The length measure is the longest axis of the mask, which differs from fork length and standard length.
2. A bent fish gives a shorter longest axis than its true length. The skeleton path length follows the curved body and can exceed the true length of a straight fish, so it is not a lower bound either.
3. ArUco detection needs a visible, mostly sharp marker with a white margin.
4. The scale is valid only if the marker lies in the plane of the fish. The scale applies to the plane of the marker.
5. The classical segmenter assumes a plain background.
6. The synthetic renders are easy cases (plain background, flat colours, no occlusion, no water). Agreement on them does not predict accuracy on real images.

## Compute

All runs use frozen models on one 8 GB GPU. Throughput figures are measured on random tensors without data loading, so real run times will be longer.

## Limits shown by the first run

1. **Crop-level intervals.** The bootstrap intervals resample crops. With 449 test crops from 57 pictures, and 160 crops from 4 fish in AutoFish, they understate the uncertainty. Differences of 2 to 3 points between encoders on DeepFish are inside this uncertainty.
2. **Seed spread at k = 1.** The standard deviation over three seeds of the top-1 accuracy at k = 1 is 4.2 to 18.9 points on DeepFish. A single k = 1 comparison between encoders is not reliable.
3. **AutoFish is four fish in the test split.** The encoder ranking on AutoFish (ViT-S/16 and DINOv2 above BioCLIP and ResNet-50) is exploratory and does not transfer to other fish.
4. **Perturbation results use the full-data classifier** (deviation 16) and seven families. Background replacement is excluded because it needs a fish mask, so H4 is evaluated for occlusion against blur and illumination. The perturbation scores are single values per condition.
5. **Synthetic length.** 49 renders with a plain background and a flat marker. The mask step underestimates length by 0.5 cm on average (negative bias in every render). The no-reference arm of H5 is a single fixed scale, which is a weak comparison by construction.
6. **Real-image length results.** The tray results are leave-one-fish-out consistency against homography-based labels (MAPE 8.5%, 95% CI over pictures 6.0 to 11.5%). They measure consistency with homography-based labels.
7. **Single run.** Each experiment was run once on one machine.
