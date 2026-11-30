# Validity and limitations

No experiment has been run, so these are limits of the design and the code, not of results.

## Data

1. **Two real capture settings without a common species.** The data are fish-market trays photographed from above and one group of the AutoFish laboratory conveyor belt (16 fish, 4 species after the filter). The two settings share no species among the ten kept ones, so a classifier cannot be trained in one and tested in the other on the same classes. The research question on setting shift cannot be answered with real images. AutoFish also differs from the trays in species, region, background, resolution and light at once. Perturbations are a synthetic substitute for setting shift and do not reproduce real changes in viewpoint, background or lighting.
2. **Two of five picture archives.** Only 1.08 GB of the 3.3 GB of pictures was used, because of a download budget. Species counts are lower than for the full record.
3. **Length labels are estimates and there is no scale.** They come from a homography of the known tray size, not from a ruler. The pixel scale and the tray size in cm are not available, so absolute length error in cm cannot be computed on real tray pictures. Only the consistency of the implied scale within a picture can be reported (`src/size/tray.py`). Which of the four annotated measurements the label holds is UNVERIFIED.
4. **No marker in real images.** Marker-based scale conversion is tested on synthetic renders only. The hypothesis on scale references (H5) can therefore be tested on renders only with the data at hand.
5. **Geography and species.** Mediterranean species from one market. Results should not be transferred to other regions or to fish photographed in water.
6. **Few species and class imbalance.** The filter leaves 10 species. Instances per species range from 59 to 552 in the split. Results apply to these 10 species only, and a 10-way task is easier than an open catch.
7. **Dependent samples.** Confidence intervals come from a bootstrap over fish crops. Crops from one tray picture are correlated, so the intervals are narrower than a tray-level bootstrap would give (protocol deviation 13). The validation partition is not used for any selection at present (deviation 12).
8. **Leakage.** Splits group by tray picture. Fish from the same catch or the same tray conditions can appear in different trays and different partitions.
9. **Label quality.** Species spellings were corrected for three variants. Names were not checked against a taxonomic database.

10. **AutoFish group size.** The AutoFish split has 7, 3 and 4 fish in train, validation and test, and cod has two fish. Each fish gives 40 correlated instances, so the effective sample size is the number of fish. Its length definition is unverified and its pixel scale was not derived.

## Species identification

1. Frozen features with simple classifiers only. The results are not an upper bound for fine-tuned models.
2. Three seeds give a rough estimate of support-set variance. No significance test is planned for seed variation.
3. DINOv2 is run at 224 x 224 px, not at its pretraining resolution of 518 x 518 px (timm default). Pad and native resizing are not ablated.
4. Zero-shot prompts depend on `configs/species_taxa.yaml`, taken from WoRMS only. FishBase was not consulted, and WoRMS places `Spicara maena` in Sparidae.
5. The BioCLIP release used is the first one. Larger releases were not run.
6. Fish are cropped to boxes. Crops can contain parts of neighbouring fish.

## Perturbations

1. Eight families with fixed values. The values were chosen before any evaluation and are not calibrated to real field conditions.
2. Blur severities scale with image width (reference 128 px). On large images, strong blur removes an ArUco marker, so the scale must be measured on the clean image or passed in.
3. Background replacement and mask-placed occlusion need a foreground mask. DeepFish records have none in the default run.
4. Output is deterministic on one machine and library version. Bit-exact output across OpenCV or Pillow versions was not tested.

## Length estimation

1. Longest-axis length is not fork length or standard length. Snout-to-fork length is not implemented.
2. A bent fish gives a shorter longest axis than its true length. The skeleton path length follows the curved body and can exceed the true length of a straight fish, so it is not a lower bound either. No measured ratio is reported here.
3. ArUco detection needs a visible, mostly sharp marker with a white margin. Water, glare and a bent marker were not tested.
4. The scale is valid only if the marker lies in the plane of the fish. No perspective correction exists.
5. The classical segmenter assumes a plain background.
6. The synthetic renders are easy cases (plain background, flat colours, no occlusion, no water). Agreement on them does not predict accuracy on real images.

## Compute

All planned runs use frozen models on one 8 GB GPU. Throughput figures are measured on random tensors without data loading, so real run times will be longer.
