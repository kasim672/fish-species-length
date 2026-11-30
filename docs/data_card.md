# Data card

## Dataset used: DeepFish fish-market trays (Alicante)

| Item | Value |
| --- | --- |
| Name | DeepFish Dataset (April 2022 update), fish-tray images |
| Record | https://doi.org/10.5281/zenodo.6475675 (version v3.1, published 2022-04-21) |
| Paper | Garcia-d'Urso et al., "The DeepFish computer vision dataset for fish instance segmentation, classification, and size estimation", Scientific Data 9, 287 (2022), https://doi.org/10.1038/s41597-022-01416-0 |
| Licence | CC BY 4.0 (read from the Zenodo record metadata on 2026-11-30) |
| Content | Photographs of fish trays from a wholesale fish market in El Campello (Alicante, Spain), taken in 2021. Each fish has a polygon, a species label and, for part of the fish, a size estimate |
| Setting | One: fish lying in market trays, photographed from above |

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

## Survey of candidate datasets

Checked on 2026-11-30. "Deferred" means not downloaded because of size or access; the manual steps are listed after the table.

| Dataset | Size | Licence | Settings and labels | Decision |
| --- | --- | --- | --- | --- |
| DeepFish market trays (Zenodo 6475675) | 3.3 GB of pictures in 5 archives, 2 used (1.08 GB) | CC BY 4.0 | One setting; species polygons; homography length estimates | Used |
| AutoFish (`vapaau/autofish`, Hugging Face) | 11.2 GB | CC BY 4.0 | Conveyor-belt fish with identifiers and measured lengths | Deferred: above the 3 GB cap. One group of about 450 MB can be fetched later |
| Fish-Vista (`imageomics/fish-vista`) | 11.9 GB, 69k images | Not recorded here | Museum specimen images | Deferred: above the cap; not a catch setting |
| QUT fish dataset | 3,960 images, 468 species per the cited papers | UNVERIFIED | Not checked | Not obtained: the host returned HTTP 403 and no web archive snapshot was found. A manual browser download is needed |
| DeepFish (Saleh et al., underwater habitats) | 7.1 GB single tar | CC BY 4.0 | Underwater habitat images with classification, point and segmentation labels; not species-labelled catch images | Deferred: above the cap; not the same dataset as the market trays |
| FishNet, FishNet++, WildFish, WildFish++, Fishnet Open Images, Fish4Knowledge | Not checked beyond abstracts | Not checked | See `docs/literature_review.md` | Not downloaded. Licences and contents not verified |

### Deferred downloads and manual steps

| Dataset | Size | Manual steps |
| --- | --- | --- |
| Three remaining DeepFish market archives (`2021_04_01` 506 MB, `2021_05_01` 818 MB, `2021_05_17` 894 MB) | 2.2 GB | Add entries with URL, byte count and MD5 from the Zenodo listing of record 6475675 to `configs/data.yaml`, run `python scripts/download_data.py fetch deepfish_market`, then rebuild the splits with `python -m src.data.registry build deepfish_market`. Rebuilding changes every count in these documents |
| AutoFish (`vapaau/autofish`) | 11.2 GB in total, about 450 MB per group | Use `huggingface_hub.snapshot_download("vapaau/autofish", repo_type="dataset", allow_patterns=["group_01/*", "annotations.json", "metadata.csv"])`. A loader in `src/data/` does not exist yet. It would give a second setting with measured length |
| Fish-Vista (`imageomics/fish-vista`) | 11.9 GB | Download with `huggingface_hub.snapshot_download` and `allow_patterns` for the part needed. Not a catch setting |
| DeepFish habitat dataset (Saleh et al.) | 7.1 GB, single tar | Download the archive from its record page in a browser or with a command-line client. Not the same dataset as the market trays |
| QUT fish dataset | Not known | Manual download from a browser. The host returned HTTP 403 to the scripted request |

Reasons for the choice. Of the candidates, DeepFish market trays was the one that was downloadable within the size cap and carried both species labels and length values. Its single setting is the main cost of that choice. No dataset in the survey was found that labels one species under several catch-image settings with ground-truth length.

## Synthetic renders

`scripts/render_synthetic_fish.py` draws a fish outline with a known longest-axis length and a rendered ArUco marker (DICT_4X4_50, 50 mm side) on a plain background. They are used for tests and for the scale-step check, not as a substitute for real images. Parameters are in `configs/size.yaml`.

## Citation of the data

Garcia-d'Urso, N. E., Galan-Cuenca, A., Pérez-Sánchez, P., Climent-Pérez, P., Fuster-Guillo, A., Azorin-Lopez, J., Saval-Calvo, M., Guillén-Nieto, J. E., Soler-Capdepón, G. (2022). The DeepFish computer vision dataset for fish instance segmentation, classification, and size estimation. Scientific Data 9, 287. BibTeX: `garciadurso2022deepfish` in `docs/references.bib` (fields checked against Crossref).
