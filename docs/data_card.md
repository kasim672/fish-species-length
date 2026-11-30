# Data card

## Dataset used: DeepFish fish-market trays (Alicante)

| Item | Value |
| --- | --- |
| Name | DeepFish Dataset (April 2022 update), fish-tray images |
| Record | https://doi.org/10.5281/zenodo.6475675 (version v3.1, published 2022-04-21) |
| Paper | Garcia-d'Urso et al., "The DeepFish computer vision dataset for fish instance segmentation, classification, and size estimation", Scientific Data 9, 287 (2022), https://doi.org/10.1038/s41597-022-01416-0 |
| Licence | CC BY 4.0 (read from the Zenodo record metadata on 2026-11-30) |
| Content | Photographs of fish trays from a wholesale fish market in El Campello (Alicante, Spain), taken in 2021. Each fish has a polygon, a species label and, for part of the fish, a size estimate |
| Setting | One: fish lying in market trays, photographed from above (`market_tray`) |

### Files downloaded

The files were downloaded with `scripts/download_data.py`, which checks the byte count and the MD5 value against `configs/data.yaml`. Sizes and MD5 values come from the Zenodo file listing, and `python scripts/download_data.py verify deepfish_market` returned `ok` for all five files.

| File | Bytes | MD5 |
| --- | --- | --- |
| `coco_format_fish_data.json` | 43,458,322 | be99b7db4a7ce4b5597841652d609257 |
| `size_estimation_homography_DeepFish.csv` | 659,727 | 9ffe5c95f6e3d6831e36da91518a1941 |
| `fish_tray_json_labels.zip` | 28,389,788 | 978fb02457c66942955af14e69fd76a3 |
| `fish_tray_images_2021_06-09.zip` | 391,399,863 | b278122f6cbc8cab84c798d5806e77f6 |
| `fish_tray_images_2021_04_20.zip` | 690,065,843 | 557a92830953cbd28210f65dd867e233 |

The full record has three further picture archives (`2021_04_01`, `2021_05_01`, `2021_05_17`), about 2.2 GB in total, that were not downloaded. The two archives were chosen for the number of species per megabyte, within a 1.2 GB download budget. The restriction to two archives means the species counts below are smaller than those of the full record.

### Counts

Counts for the two downloaded archives, computed by `src.data.deepfish_market.load_records` (instances with a species label; tray and "Species N" placeholder labels removed):

| Quantity | Value |
| --- | --- |
| Picture files in the two archives | 435 (277 in `2021_04_20`, 158 in `2021_06-09`) |
| Fish instances whose picture is in the archives | 2,579 |
| Tray pictures containing them | 382 |
| Species labels | 43 |
| Species with at least 10 instances | 20 |
| Species with at least 30 instances | 15 |
| Instances with a length label | 1,156 |
| Instances with a length label in the split (train / val / test) | 657 / 236 / 211 |

The numbers above are before the species filter and before the exclusion of the cuttlefish. After the filter (at least 30 instances and at least 30 training instances per species), the split in `data/splits/deepfish_market_split.json` has 10 species, 2,191 instances and 294 tray pictures:

| Partition | Instances | Tray pictures |
| --- | --- | --- |
| Train | 1,298 | 181 |
| Validation | 444 | 56 |
| Test | 449 | 57 |

| Species | Train | Val | Test |
| --- | --- | --- | --- |
| Diplodus annularis | 155 | 52 | 54 |
| Diplodus sargus | 35 | 12 | 12 |
| Mullus surmuletus | 328 | 112 | 112 |
| Pagellus acarne | 184 | 66 | 66 |
| Pagellus erythrinus | 126 | 42 | 43 |
| Pagrus pagrus | 191 | 64 | 64 |
| Scorpaena porcus | 44 | 14 | 17 |
| Serranus scriba | 121 | 42 | 41 |
| Spicara maena | 46 | 16 | 16 |
| Symphodus tinca | 68 | 24 | 24 |

32 species with 304 instances were dropped by the filter (counts per dropped species are in the `dropped_species_below_min` field of the split file). The filter is applied repeatedly until every kept species has 30 training instances. `Diplodus sargus` has 12 test instances, so its per-class recall will have a wide interval. No tray picture appears in two partitions (tested in `tests/test_integration.py`). Picture sizes are 4032 x 3024, 3648 x 2736 and 3264 x 2448 px and the portrait versions, taken with an iPhone 8 held parallel to the tray (the paper states an iPhone 8 and a shot as perpendicular to the tray as possible).

### Label handling

- Species names are corrected for three spelling variants in the source (`Mullus surmulentus`, `Diplodus anularis`, `Merlucius merlucius`). The corrected names were not checked against a taxonomic database.
- `Symphodus tinca H` and `Symphodus tinca M` are merged into one species. The suffix is kept as a `variant` field.
- `Sepia officinalis` is a cuttlefish and is excluded from classification.
- Species with fewer than 30 instances, or fewer than 30 training instances, are dropped (`configs/data.yaml`, `min_instances_per_species` and `min_train_per_species`). Every retained species can therefore supply a k = 25 support set.
- Images are the fish bounding box plus a 5% margin, cropped from the tray picture.
- Splits are 60/20/20 by tray picture, stratified by species, seed 0. All fish of one tray are in one partition. Different trays can still contain fish of the same catch, so leakage through shared catches or shared tray conditions cannot be excluded.

### Length label

The only length labels are in `size_estimation_homography_DeepFish.csv` (column `size (cm)`, 5,712 rows; 3,999 instances in the whole record match a COCO box, 1,156 in the downloaded pictures). The dataset authors computed them by homography from the known tray size, converting pixel units to centimetres. They are estimates, not ruler measurements of every fish. The paper (checked against the open-access text on 2026-11-30) says: "individual sizes were automatically derived from the calculated image homography, using the size of the tray (which is known)", and "a small subset of specimens was taken and physically measured by the expert team using an ictiometer (a fish-measuring device). When compared to the actual measurements, the homography-derived sizes show an average error of around 2 to 3%." The comparison is shown for a few sample fish (Table 3 of the paper). The 2 to 3% figure is therefore verified as a mean error on a small subset, not as an error bound for every label. The tray size in cm is not given in the text read. A length is attached to an instance only when the CSV bounding box equals the COCO bounding box within 0.01 px.

Consequences:

- Comparisons with these labels measure consistency with another image-based method, not accuracy against true length.
- The paper annotates four measurements per fish (eye diameter, width at the waist, length to the tail base, total length), each to millimetre accuracy. Its Figure 4 caption says that "the ground truth 'total size' used for size estimation from homography is shown as green line segments". This suggests that the homography size is the total length, but the text does not name the CSV column `size (cm)`, so that the column holds the total length remains UNVERIFIED. The paper also does not say whether the total length is measured along the body axis or as a straight line, so agreement with the longest-axis definition used here is not established.
- The size of the tray in cm was not found, and the CSV gives no pixel scale, so `px_per_cm` is empty in the registry metadata. Absolute length error in cm cannot be computed on this dataset. `src/size/tray.py` reports the pixel length of the mask and the scale each label implies (`length_px / length_cm`). The spread of the implied scale within one tray picture is a consistency check of mask and label, not an accuracy figure.
- No ArUco marker is visible in these images. The marker-based scale step is tested on synthetic renders only.

### Limits of this dataset

1. One capture setting (market tray, top view). Cross-setting hypothesis H3 cannot be tested on real data with it.
2. Mediterranean species. Results do not carry over to other regions.
3. The paper reports 1,291 labelled pictures, 7,339 specimens and 59 species. The COCO file holds 1,320 pictures and 7,339 annotations, 17 of which are not species labels. The reason for the difference of 29 pictures was not investigated.
4. Many fish per tray, partly overlapping. Crops can contain parts of neighbouring fish. The `occlusion_frac` field in the metadata gives the share of a box covered by other boxes.
5. Strongly unbalanced classes. In the released split, `Mullus surmuletus` has 552 instances and `Diplodus sargus` 59.

## Dataset used as a second capture setting: AutoFish (laboratory conveyor belt)

Checked on 2026-12-01 against the Hugging Face dataset card, the file list of the repository and the paper text (arXiv 2501.03767, read from the PDF).

| Item | Value |
| --- | --- |
| Name | AutoFish |
| Source | https://huggingface.co/datasets/vapaau/autofish (revision `5ab6e688f7cd73864ed5349fa97de5f52afa946e`) |
| Paper | Bengtson, Lehotsky, Ismiroglou, Madsen, Moeslund, Pedersen, "AutoFish: Dataset and Benchmark for Fine-grained Analysis of Fish", arXiv:2501.03767 (2025) |
| Licence | CC BY 4.0 (field `license: cc-by-4.0` of the dataset card) |
| Capture setting | `lab_conveyor_belt`: dead fish on a white conveyor belt (100 x 100 cm section), camera 1.5 m above the belt, Jai GO-5100C-USB camera with a Kowa LM12HC lens, 2464 x 2056 px RGB, partly natural light (paper, section 3.2 and section 3.3) |
| Origin of the fish | Danish commercial trawl catch from the North Sea, Skagerrak and Kattegat (paper, section 3.1) |
| Whole dataset (card and paper) | 1,500 pictures, 454 fish, 25 groups of 14 to 24 fish, 18,160 instance masks; classes cod, haddock, whiting, hake, horse mackerel, other |
| Contents of one group | 60 pictures: Set1 (pictures 1 to 20) and Set2 (21 to 40) each hold half of the fish without touching; All (41 to 60) holds all fish with strong overlap. Each fish appears 40 times, 20 times per side |
| Labels | Instance polygon, bounding box, category, fish identifier (`fish_id`), length in cm (`length`), visible side (`side_up`) |
| Scale | No pixel scale in the annotations. The paper describes 20 checkerboard pictures per group (squares 20.0 x 20.0 mm) used for a homography and for lens-distortion correction. These pictures are in `camera_calibration/` and were not downloaded |

### Files downloaded

`hf_safe_download.py vapaau/autofish --repo-type dataset --max-gb 0.6 --include "group_01/*" annotations.json metadata.csv` fetched 62 files, 452.5 MB. They are linked as `data/raw/autofish/` and are git-ignored.

| File | Bytes |
| --- | --- |
| `group_01/00001.png` to `00060.png` | 439,863,171 in total |
| `annotations.json` | 12,575,555 |
| `metadata.csv` | 55,035 |

### Counts

Whole annotation file (`annotations.json`, read with `json`) compared with the card and the paper:

| Quantity | Card or paper | Measured |
| --- | --- | --- |
| Pictures | 1,500 | 1,500 |
| Fish identifiers | 454 | 454 |
| Annotations (instance masks) | 18,160 | 18,158 (difference of 2, cause not investigated) |
| Categories in the file | six classes on the card | seven: horse_mackerel, whiting, haddock, cod, hake, saithe, other |
| Fish per category | not given as numbers in the text read | haddock 119, whiting 103, cod 102, hake 52, horse_mackerel 49, other 16, saithe 13 |
| Fish identifiers present in two groups | each fish appears in one group (card) | 1 (`fish_id` 113, in groups 5 and 22) |
| Length range | not stated | 21.5 to 56.0 cm |

The card lists six classes and does not name saithe. The annotation file has a category `saithe` and `metadata.csv` has a saithe column. This document keeps it as a separate label named `saithe`. Its scientific name is not given in the text read and is not assumed.

Downloaded group (`group_01`), counted by `src.data.autofish.load_records` and by `tests/test_autofish.py`:

| Quantity | Value |
| --- | --- |
| Pictures | 60 (Set1 20, Set2 20, All 20) |
| Fish | 16, each in 40 pictures |
| Instances (fish per picture, summed) | 640 (Set1 160, Set2 160, All 320) |
| Instances per species | whiting 200 (5 fish), haddock 160 (4), hake 120 (3), horse mackerel 80 (2), cod 80 (2) |
| Length of the 16 fish | 30.5 to 41.0 cm |
| Instances with a length label | 640 |

The counts agree with the structure stated on the card (60 pictures and 40 appearances per fish). The totals of the whole file differ from the card by 2 annotations as shown above.

### Split

Splits are by specimen: the group key is `fish_id`, so all 40 pictures of one fish are in one partition (`data/splits/autofish_split.json`, 60/20/20, seed 0, same filter as above). Splitting by picture would put the same fish in train and test with a different position and side. The filter (30 instances and 30 training instances per species) removes horse mackerel, which has two fish and no fish left for training after the split. Result:

| Species | Fish | Train | Val | Test |
| --- | --- | --- | --- | --- |
| Gadus morhua | 2 | 40 | 0 | 40 |
| Melanogrammus aeglefinus | 4 | 80 | 40 | 40 |
| Merlangius merlangus | 5 | 120 | 40 | 40 |
| Merluccius merluccius | 3 | 40 | 40 | 40 |

560 instances in total (train 280, val 120, test 160; 7, 3 and 4 fish). Dropped: `Trachurus trachurus` (80 instances). Each count is a multiple of 40 because one fish gives 40 instances. With three or four test fish, the species-level recall of this split can only take a few values, and the instances of one fish are strongly correlated, so a bootstrap over instances would understate the uncertainty. A fish-level resample is the appropriate unit.

### Length label

- Unit: centimetres. Values such as 35.5 occur in the file, and the paper's Figure 1 prints lengths with a "cm" suffix.
- Method (paper, section 3.3): before the pictures were taken, an experienced marine biologist measured every fish, rounding to the nearest 5 mm. The label is therefore a manual measurement, not an image-based estimate, and it is the same for all 40 pictures of a fish.
- Definition (total, fork or standard length): not stated in the text read. UNVERIFIED. The paper's baselines compare image-based lengths with these labels (mean absolute error 0.62 cm without occlusion and 1.38 cm with occlusion for the best regression model, as reported in the abstract).
- Scale: the annotation file has no px_per_cm, and `px_per_cm` is empty in the registry. A scale can be derived from the checkerboard pictures of the group, which were not downloaded. The paper states a 100 cm belt section and a 2464 px wide image, which gives only a nominal figure and is not used as a label. Until the calibration pictures are used, the same consistency check as for the market trays applies: the scale implied by each label (`length_px / length_cm`) and its spread.

### Species overlap with the market-tray data

The ten species kept in `configs/species_taxa.yaml` are Mediterranean (Sparidae, Mullidae, Scorpaenidae, Serranidae, Labridae). AutoFish has five North Sea species (Gadus morhua, Melanogrammus aeglefinus, Merlangius merlangus, Merluccius merluccius, Trachurus trachurus, plus the labels `saithe` and `other`). **The overlap with the ten kept species is empty.** `Merluccius merluccius` is in the market-tray labels with 12 instances (below the 30-instance filter), and the market-tray `Trachurus mediterraneus` (5 instances) is a different species from `Trachurus trachurus`. Counts are from `dropped_species_below_min` in `data/splits/deepfish_market_split.json`.

### Limits of this dataset

1. One group: 16 fish, four species with two to five fish each. Per-species estimates rest on very few specimens.
2. Dead fish on a plain belt under controlled geometry. It differs from the market trays in background, viewpoint, resolution and species, so the two settings differ in several factors at once and a difference cannot be assigned to one of them.
3. North Sea fish, mostly cod-family species with similar appearance. Results do not carry over to the Red Sea or the Mediterranean.
4. Length definition and the pixel scale are not available from the files downloaded (see above).
5. Pictures of the same fish repeat 40 times with different positions. The number of independent samples is the number of fish, not the number of instances.

## Survey of candidate datasets

Checked on 2026-11-30. "Deferred" means not downloaded because of size or access; the manual steps are listed after the table.

| Dataset | Size | Licence | Settings and labels | Decision |
| --- | --- | --- | --- | --- |
| DeepFish market trays (Zenodo 6475675) | 3.3 GB of pictures in 5 archives, 2 used (1.08 GB) | CC BY 4.0 | One setting; species polygons; homography length estimates | Used |
| AutoFish (`vapaau/autofish`, Hugging Face) | 11.2 GB in 25 groups of about 450 MB | CC BY 4.0 (dataset card) | Fish on a laboratory conveyor belt; species, specimen identifier, manual length in cm, instance masks | One group (group_01, 452.5 MB with annotations) used as a second capture setting; see the AutoFish section |
| Fish-Vista (`imageomics/fish-vista`) | 11.9 GB, 69k images | Not recorded here | Museum specimen images | Deferred: above the cap; not a catch setting |
| QUT fish dataset | 3,960 images, 468 species per the cited papers | UNVERIFIED | Not checked | Not obtained: the host returned HTTP 403 and no web archive snapshot was found. A manual browser download is needed |
| DeepFish (Saleh et al., underwater habitats) | 7.1 GB single tar | CC BY 4.0 | Underwater habitat images with classification, point and segmentation labels; not species-labelled catch images | Deferred: above the cap; not the same dataset as the market trays |
| FishNet, FishNet++, WildFish, WildFish++, Fishnet Open Images, Fish4Knowledge | Not checked beyond abstracts | Not checked | See `docs/literature_review.md` | Not downloaded. Licences and contents not verified |

### Deferred downloads and manual steps

| Dataset | Size | Manual steps |
| --- | --- | --- |
| Three remaining DeepFish market archives (`2021_04_01` 506 MB, `2021_05_01` 818 MB, `2021_05_17` 894 MB) | 2.2 GB | Add entries with URL, byte count and MD5 from the Zenodo listing of record 6475675 to `configs/data.yaml`, run `python scripts/download_data.py fetch deepfish_market`, then rebuild the splits with `python -m src.data.registry build deepfish_market`. Rebuilding changes every count in these documents |
| Remaining 24 AutoFish groups, calibration pictures and unlabelled groups | 10.7 GB in total | Fetch with `huggingface_hub.snapshot_download("vapaau/autofish", repo_type="dataset", allow_patterns=["group_02/*"])` for one more group (about 450 MB); `camera_calibration/group_<n>/*` holds 20 checkerboard pictures per group (about 140 MB). Then rebuild with `python -m src.data.registry build autofish`. Rebuilding changes every AutoFish count |
| Fish-Vista (`imageomics/fish-vista`) | 11.9 GB | Download with `huggingface_hub.snapshot_download` and `allow_patterns` for the part needed. Not a catch setting |
| DeepFish habitat dataset (Saleh et al.) | 7.1 GB, single tar | Download the archive from its record page in a browser or with a command-line client. Not the same dataset as the market trays |
| QUT fish dataset | Not known | Manual download from a browser. The host returned HTTP 403 to the scripted request |

Reasons for the choice. Of the candidates, DeepFish market trays was the one that was downloadable within the size cap and carried both species labels and length values. Its single setting is the main cost of that choice. No dataset in the survey was found that labels one species under several catch-image settings with ground-truth length.

## Synthetic renders

`scripts/render_synthetic_fish.py` draws a fish outline with a known longest-axis length and a rendered ArUco marker (DICT_4X4_50, 50 mm side) on a plain background. They are used for tests and for the scale-step check, not as a substitute for real images. Parameters are in `configs/size.yaml`.

## Citation of the data

Garcia-d'Urso, N. E., Galan-Cuenca, A., Pérez-Sánchez, P., Climent-Pérez, P., Fuster-Guillo, A., Azorin-Lopez, J., Saval-Calvo, M., Guillén-Nieto, J. E., Soler-Capdepón, G. (2022). The DeepFish computer vision dataset for fish instance segmentation, classification, and size estimation. Scientific Data 9, 287. BibTeX: `garciadurso2022deepfish` in `docs/references.bib` (fields checked against Crossref).
