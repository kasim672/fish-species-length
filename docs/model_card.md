# Model card

All models are used frozen. Nothing in this repository is trained or fine-tuned. Parameter counts come from `results/benchmarks/model_parameters.json` (produced by `scripts/count_parameters.py`). Throughput and memory come from `results/benchmarks/throughput_species_backbones.json` and are measured on random tensors (64 x 3 x 224 x 224, 30 timed batches after 3 warm-up batches, RTX 4060 8 GB, torch 2.11.0+cu128, no data loading). They are speed measurements only and say nothing about accuracy. Measured end-to-end speeds from the full run are given in the section below.

## Species identification backbones

| Name | Checkpoint | Parameters (total / image encoder) | Feature dim | Input | Licence | fp32 img/s, VRAM | fp16 autocast img/s, VRAM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BioCLIP | `imageomics/bioclip` via open_clip (ViT-B/16) | 149.6 M / 86.2 M | 512 | 224 x 224 | MIT | 177.0, 1063 MB | 490.8, 841 MB |
| DINOv2 ViT-S/14 | timm `vit_small_patch14_dinov2.lvd142m` | 21.6 M | 384 | 224 x 224 | Apache-2.0 | 404.4, 418 MB | 898.0, 322 MB |
| ImageNet ViT-S/16 | timm `vit_small_patch16_224.augreg_in21k_ft_in1k` | 21.7 M | 384 | 224 x 224 | Apache-2.0 | 551.3, 351 MB | 1245.7, 277 MB |
| ResNet-50 | timm `resnet50.a1_in1k` | 23.5 M | 2048 | 224 x 224 | Apache-2.0 | 487.7, 773 MB | 842.2, 454 MB |

Notes:

- BioCLIP total parameters include the text tower, which is used for zero-shot classification. The throughput measurement loaded the text tower too. Peak VRAM is `torch.cuda.max_memory_allocated` and includes the weights.
- DINOv2 is run at 224 x 224 to limit cost. The timm default is 518 x 518. Position embeddings are resampled by timm.
- Features are extracted in fp32 for reference results.
- Real throughput is lower when image input is included. Reading and cropping one fish from the zip archives took 101.7 ms and the resize 6.6 ms in one process (`results/benchmarks/input_cost.json`), which is 9 times the summed model time of the four backbones per instance.
- Preprocessing: the default `resize_mode: pad` resizes the longer side to 224 px and pads to a square with the mean colour, so that elongated fish are not centre-cropped. `native` applies each model's own resize and centre crop.
- Checkpoint revisions (Hugging Face commit hashes): the BioCLIP snapshot used is `ce901ab3c6a913f9e9ef94ce6d27761069f4f01c` and the DINOv2 snapshot is `4610ca143709d58a633b6397a74412c2c3842454`.
- Larger BioCLIP releases exist (`imageomics/bioclip-2`, 1.71 GB; `imageomics/bioclip-2.5-vith14`, 3.94 GB, both MIT per the Hugging Face API on 2026-11-30). The results use the first release, because of size limits.

### Citations

- BioCLIP: Stevens et al., CVPR 2024.
- DINOv2: Oquab et al., TMLR 2024.
- ViT augreg weights (`vit_small_patch16_224.augreg_in21k_ft_in1k`): Steiner et al., "How to train your ViT? Data, Augmentation, and Regularization in Vision Transformers", Transactions on Machine Learning Research (2022), arXiv:2106.10270 (`steiner2021augreg`).
- ResNet-50 a1 weights (`resnet50.a1_in1k`): Wightman, Touvron and Jégou, "ResNet strikes back: An improved training procedure in timm", arXiv:2110.00476 (2021) (`wightman2021resnet`).
- Title, authors and arXiv number of both papers were checked against the arXiv abstract pages on 2026-11-30.
- All four entries are in `docs/references.bib`.

## Measured speeds in the experiment run (2026-12-28, RTX 4060 8 GB, fp32)

These include image input, cropping, preprocessing and writing features, and come from the step times in `outputs/logs/run_all.log` (not tracked). They are totals over the four backbones, not per-backbone speeds.

| Step | Images | Wall time | Overall speed |
| --- | --- | --- | --- |
| E1 features (train and test crops from the crop cache) | 4 x 1,747 = 6,988 | 2 min 32 s | about 46 images/s |
| E4 perturbed test features (35 perturbation settings, plus scoring) | 4 x 35 x 449 = 62,860 | 34 min 48 s | about 30 images/s |
| E5b AutoFish features (280 + 120 + 160 crops per backbone) and classifiers | 4 x 560 = 2,240 | 1 min 8 s | about 33 images/s |
| E6b MobileSAM with annotated boxes, 31 tray pictures (206 fish) | 31 pictures | 50 s | about 1.6 s per picture, including picture decoding and model loading |
| E6 synthetic renders, 50 classical plus 50 MobileSAM | 100 renders | 33 s | |

E1 and E4 are well below the summed model throughput of the four backbones (83 images/s, 1/0.01199 s) because image decoding, perturbation on the CPU and feature writing dominate.

## Length estimation segmenter

| Name | Weights | Parameters (total / image encoder) | Input | Licence | Speed |
| --- | --- | --- | --- | --- | --- |
| MobileSAM (ViT-Tiny) | `mobile_sam.pt`, 40.7 MB, sha256 `6dbb9052...6d2c` | 10.1 M / 6.07 M | 1024 x 1024 | Apache-2.0 | image encoder 33.5 ms per image (29.9 images/s), peak 275 MB (random 1 x 3 x 1024 x 1024 tensor, fp32), from `results/benchmarks/throughput_mobilesam_encoder.json` |

Citation: Zhang et al., "Faster Segment Anything: Towards Lightweight SAM for Mobile Applications", arXiv:2306.14289 (2023) (title and first authors checked against the arXiv API; the author list in the bib file is shortened with "and others").

The source code of MobileSAM is not packaged on PyPI. It is fetched into `data/vendor/mobile_sam/` (git-ignored, with its licence file) by the commands in `docs/reproducibility.md`.

## Classical segmenter

A background-model segmenter (no learned weights) for plain backgrounds, in `src/size/segment_classical.py`. It estimates the background colour from the outer 5% of the image, masks pixels that differ, excludes a 12 px zone around the detected marker, and keeps connected components above 0.2% of the image area. It is not suitable for cluttered scenes.

## Intended use and out-of-scope use

Intended: controlled comparison of frozen features and mask-based length under image perturbations and capture settings. Out of scope: fisheries management decisions, species identification of taxa not present in the evaluation data, and length estimation without a scale reference in the same plane as the fish.
