# Research plan (6 months)

Status at time of writing (2026-11-30): the code skeleton, literature review and pre-registered protocol exist. No experiment has been run and there are no results.

## Aims

1. Quantify how image settings change species identification accuracy for frozen foundation-model features, and how many labelled images per species are needed (protocol sections 4 and 5).
2. Quantify length estimation error from a segmented fish and a scale reference, on real images where ground truth exists and on synthetic renders (protocol section 6).
3. Define and test a field protocol for collecting catch images with known species and length in a form that the same code reads.

## Monthly tasks

| Month | Tasks | Deliverables |
| --- | --- | --- |
| 1 | Select public datasets under the rule in the protocol; record licences and citations; implement the dataset registry, split files and metrics; unit tests. | `docs/data_card.md`, split JSON files, test suite passing. |
| 2 | Extract frozen features for the four encoders; run zero-shot and k-shot experiments (k = 1, 5, 10, 25; seeds 0 to 2) in matched settings. | Results table for H1 and H2; per-species recall files. |
| 3 | Cross-setting evaluation; perturbation suite at five severities; accuracy-drop figures. | Results for H3 and H4; figures in `figures/`. |
| 4 | Length pipeline: segmentation, longest-axis and key-point variants, marker and board scale conversion; synthetic renders with known length. | Length MAE and MAPE table on synthetic renders; scale failure rate; results for H5 on real images where ground truth exists. |
| 5 | Write the field protocol (camera height, board and marker placement, lighting, background, species and length recording, consent and data-sharing terms); run a small pilot with a few hundred images; apply the pipeline to the pilot data. | `docs/field_protocol.md`; pilot dataset card; pilot error report. |
| 6 | Repeat analyses on pilot data where possible; revise the protocol with a dated deviation log; write the final report and clean the repository. | Final report; reproducible run scripts; README with results and limitations. |

A 3-month version keeps months 1 to 4 and compresses month 5 into a protocol document without a pilot.

## Deliverables

- Reproducible code with tests and configuration files.
- Split files and result tables with commit hashes.
- Figures for accuracy against k, accuracy drop against severity, and length error against setting.
- A field protocol and, if the pilot is run, a documented pilot dataset.
- A report that lists every hypothesis from the protocol as supported, rejected or untested.

## Risks and mitigations

| Risk | Effect | Mitigation |
| --- | --- | --- |
| No public dataset has both capture-context labels and species overlap across contexts. | Cross-setting evaluation (H3) cannot be run on real data. | Use the perturbation suite as the main setting-shift test; report that context transfer is untested; use the pilot data. |
| No public set has ground-truth length with a scale reference. | No real-image length MAE. | Report synthetic results only and say so; use the pilot data for a real-image estimate. |
| Licence or access limits on candidate datasets. | Smaller data pool. | Record the restriction; replace the dataset or defer it; do not use data with an unclear licence. |
| Few species have 30 or more images. | Small species count. | Report the filter and the species count; add a lower-k analysis for the dropped species. |
| Label noise or taxonomic changes across datasets. | Inflated or deflated accuracy. | Map labels to one taxonomy version and record the version; report unmatched labels. |
| Segmenter fails on occluded or stacked fish. | Length errors. | Report per-condition error and failure rate; use box prompts from ground truth to separate segmentation from detection error. |
| Field pilot depends on site access, permission and weather. | Pilot delayed or small. | Plan the pilot in month 5 with a fallback of a controlled-setting set photographed with purchased fish or museum specimens, subject to permission. |
| Limited GPU memory (8 GB) and time. | Slower feature extraction. | Use frozen small encoders, cache features, and run in batches under the memory limit. |
| Seed variance with only three seeds. | Wide uncertainty. | Report intervals and avoid significance claims from three seeds. |
