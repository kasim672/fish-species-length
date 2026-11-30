# Literature review: species identification and length estimation from catch images

Date written: 2026-11-30. Review type: narrative scoping review, not a systematic review. Search window: sources were looked up on 2026-11-30 through the arXiv API, the Crossref API and publisher or proceedings pages. No pre-registered search protocol was used, so the review does not claim complete coverage.

Citation keys refer to `references.bib`. Every entry was checked against arXiv or Crossref metadata (title, authors, year, DOI or arXiv number). Statements about content were checked against the abstract only, not the full text. Items that could not be confirmed are marked UNVERIFIED in the text.

## 1. Scope and question

Catch monitoring needs two measurements per fish: the species and the length. Cameras can supply both, but the images come from many settings: a fish on a measuring board, a fish held by a fisher, a fish in a basket on a boat deck, or a fish underwater. This review asks what is known about (a) automated monitoring from images, (b) public datasets for fish recognition, (c) biodiversity and general foundation models as feature extractors, (d) length estimation from images, and (e) the sensitivity of vision models to acquisition settings. It ends with the gap that this repository addresses.

## 2. Automated and electronic monitoring of fisheries

Electronic monitoring (EM) places cameras on fishing vessels to record catch and bycatch. Khokher et al. [khokher2022em] state that EM video is still reviewed manually, which adds to management costs. They describe a detector trained to find and classify target and bycatch species groups on an industry vessel, with a tracker that produces counts. Their multiclass detector reached a mean average precision of 53.42%. They report that cameras were mounted under cover, so weather and lighting were largely controlled. This is a useful data point: a detector tuned to one vessel and one lighting condition is a reasonable starting point, but the result says little about other vessels.

Tseng and Kuo [tseng2020em] applied Mask R-CNN to EM video. The pipeline detects harvested fish, counts them with time and distance thresholds, and derives fish type and body length from the predicted masks. Length is therefore a by-product of segmentation in this line of work, which is also the design used in the length component of this repository.

Mots'oehli et al. [motsoehli2024fishnet] describe a low-cost system for stock assessment. A Mask R-CNN separates individual fish in an image, and separate models predict species and length. Their training set has 300,000 hand-labelled images with 1.2 million fish of 163 species, with lengths from 10 cm to 250 cm. The abstract is truncated in the source I read, so I do not quote its accuracy figures. This paper is unrelated to the FishNet dataset of Khan et al. [khan2023fishnet] despite the shared name.

Saleh et al. [saleh2022survey] survey computer-vision studies from 2003 to 2021 on fish classification in underwater habitats. Their scope is underwater video, which differs from catch images taken on land or on a deck.

## 3. Fish species classification datasets

The public datasets differ in what they photograph, which matters for the cross-setting question of this repository.

- **FishNet** (Khan et al. [khan2023fishnet]): 94,532 images of 17,357 aquatic species organised by taxonomy, with recognition, detection and functional-trait prediction tasks. A later extension, FishNet++ [khan2025fishnetpp], adds 35,133 text descriptions, 706,426 key-point annotations and 119,399 bounding boxes according to its abstract. The same abstract reports that the best open-source multimodal language models reach under 10% accuracy on fine-grained fish species recognition.
- **Fishnet Open Images Database** (Kay and Merrifield [kay2021fishnetopenimages]): 86,029 images with 34 object classes from EM cameras on commercial vessels. The abstract lists visual similarity between species, skewed class distributions, harsh weather and chaotic crew activity as characteristic difficulties.
- **WildFish and WildFish++** (Zhuang et al. [zhuang2018wildfish; zhuang2021wildfishpp]): benchmarks for fish recognition. I did not read the abstracts, so I give no image or class counts here. UNVERIFIED: the number of images, number of species and image sources.
- **DeepFish** (Saleh et al. [saleh2020deepfish]): about 40 thousand underwater images from 20 habitats in tropical Australia, with classification, point-level and segmentation labels. The authors note that earlier fish datasets focus on classification in constrained, plain environments.
- **FathomNet** (Katija et al. [katija2022fathomnet]): an open image database that standardises and aggregates expert-labelled marine imagery, including animals, equipment and debris.
- **Fish4Knowledge** (Boom et al. [boom2014fish4knowledge]): a research tool for long-term analysis of fish assemblages in coral reefs from underwater camera footage.
- **QUT fish**: commonly attributed to Anantharajah et al. [anantharajah2014qut]. UNVERIFIED: that this paper is the primary reference for the dataset and what it contains. I confirmed only that the paper exists.

Most of these datasets are underwater or onboard-camera imagery. A dataset that labels the same species under several catch-image settings (board, hand-held, deck, in water) with known length was not found in the sources checked. This statement describes my search, not the whole literature.

## 4. Biodiversity foundation models and general self-supervised features

CLIP [radford2021clip] trains an image encoder and a text encoder jointly, which allows classification by comparing an image with text prompts without task-specific training. BioCLIP [stevens2024bioclip] applies this training to biology. Its authors curated TreeOfLife-10M, which they describe as the largest and most diverse machine-learning-ready dataset of biology images, and used the taxonomic hierarchy as structured text. BioCLIP 2 [gu2025bioclip2] trains on TreeOfLife-200M, which has 214 million images of living organisms, and reports that the embedding space reflects functional and ecological properties and keeps intra-species variation such as life stage and sex.

Two consequences for fish catch images follow from the abstracts. First, the training data are mostly photographs of organisms in many settings, so some tolerance to setting is plausible but unmeasured for fish on boards or decks. Second, zero-shot use needs scientific or common names as prompts, so the label vocabulary must be mapped to taxonomy. I have not verified fish-specific accuracy figures for either model, so the experiments here will measure them.

DINOv2 [oquab2023dinov2] provides self-supervised image features without text. It is a natural comparison because it has no biological supervision. ImageNet-supervised ViT-S/16 and ResNet-50 features are the usual baselines for transfer.

## 5. Fish length estimation from images

The literature I verified contains four approaches.

1. **Fiducial marker or measuring board.** Monkman et al. [monkman2019length] photographed European sea bass next to a fiducial marker with three non-specialist cameras. They undistorted images with the camera intrinsics, used regional convolutional networks to detect fish and marker, and estimated total length. The reported percent mean bias error was 2.2% with a 95% interval of 2.0 to 2.4. The authors state that manual extraction of lengths with a marker is slow and that estimates are inaccurate without control over the imaging system. ArUco markers [garrido2014aruco] provide a generation and detection method for fiducial markers that tolerates occlusion, which is the marker family planned for this repository.
2. **Segmentation then conversion.** Tseng and Kuo [tseng2020em] and Mots'oehli et al. [motsoehli2024fishnet] derive length from instance masks or from a separate length model. Promptable segmenters such as Segment Anything [kirillov2023sam] and SAM 2 [ravi2024sam2] could replace trained instance segmenters. I have not found a verified evaluation of either model on fish length.
3. **Stereo cameras.** Silva et al. [silva2026sizeestimation] state that current methods often rely on physical reference objects or stereo-camera systems that are not always available. I did not locate a verified primary stereo reference, so none is cited.
4. **Key points.** FishNet++ [khan2025fishnetpp] releases 706,426 key-point annotations, which could support snout-to-fork measurement. I have not verified any length results obtained with them.

Silva et al. [silva2026sizeestimation] also review fish size estimation and name three barriers: few high-quality public datasets, image variability, and generalisation across species. Their own monocular method, which uses no reference object, gives most estimated lengths within 10% of the true length on a dataset from an angling app. The abstract does not state the dataset size or the error distribution, so these remain unchecked.

## 6. Sensitivity to acquisition settings

General results on distribution shift apply to catch images, but none of the papers below is about fish catch images.

- Hendrycks and Dietterich [hendrycks2019imagenetc] define ImageNet-C, a benchmark of common corruptions at several severities. The controlled perturbation suite in this repository follows that design (blur, noise, brightness, occlusion, at graded severities) applied to fish images.
- Beery et al. [beery2018terra] built a camera-trap dataset to test generalisation to new locations. They report that models perform well at training locations and generalise poorly to new locations, especially for classification. A setting such as a new landing site or a new vessel plays the same role as a camera location.
- WILDS [koh2021wilds] is a benchmark of distribution shifts that occur in real deployments. Its title states this scope; I did not check which domains it covers.

For fish, a reasonable expectation is that background, lighting, viewpoint and hand or net occlusion shift the features of a frozen encoder. How much each factor matters, and whether a biodiversity encoder is less sensitive than a general one, is not answered by these sources.

## 7. Reef fisheries context

Zamborain-Mason et al. [zamborainmason2023reference] combined reef fish biomass data from more than 2,000 coral reefs to estimate site-specific sustainable reference points and assess the status of global reef fish stocks. A follow-up in PNAS [zamborainmason2025yield] estimates potential yield and food provisioning gains from rebuilding reef fish stocks. A third paper [zamborainmason2025downscaling] states that multispecies reef fisheries are typically managed by local communities who often lack research and monitoring capacity, and shows how global reference points can be downscaled for a small-scale fishery in Papua New Guinea. These papers show why catch data matter: reference points are most useful when local catch composition and sizes can be measured cheaply.

Local species lists, catch statistics and image archives for a given region would need to be sourced separately. No source on regional catch monitoring was verified for this review.

## 8. Gap and contribution

The sources above give detectors and classifiers for EM video, large fish image datasets, foundation models for biological images, and length methods based on markers, segmentation or a separate regression model. I found no study in the verified set that does all of the following in one reproducible protocol:

1. Measures how much species identification and length estimation degrade when only the image setting changes (controlled, out-of-water, in situ) and when single factors change (lighting, viewpoint, background, blur, occlusion, scale reference).
2. Compares a biodiversity foundation model (BioCLIP) with a self-supervised model (DINOv2) and ImageNet baselines at 1, 5, 10 and 25 labelled images per species, with three seeds.
3. Reports length error in centimetres with a scale reference, using synthetic renders of known length to separate segmentation error from scale error.
4. Provides a field protocol so that a local case-study dataset can be collected in a form that the same code reads.

This repository implements that protocol. The scope is limited to frozen features and k-shot classifiers; it does not train detectors or segmenters. At the time of writing no experiment has been run and there are no results. The pre-registered protocol is in `experimental_protocol.md`.

## References

The full list with DOIs and arXiv numbers is in `references.bib`. Preprints are the entries with an `eprint` field (CLIP, DINOv2, BioCLIP, BioCLIP 2, SAM, SAM 2, ImageNet-C, Terra Incognita, WILDS, Fishnet Open Images, FishNet++, and the FishNet of Mots'oehli et al.). The remaining entries are journal or proceedings papers according to their Crossref records. Some of the preprints may have been published in a venue later; this was not checked.
