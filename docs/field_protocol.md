# Field protocol: collecting a catch-image dataset at a landing site or fish market

Purpose: collect a local case-study dataset in which image settings are varied on purpose and logged, so that the loss in species identification and length accuracy caused by each setting can be measured. The protocol is written to be run by two people with one smartphone each and a printed marker. Nothing in it has been field-tested yet.

This document does not describe local laws. Section 9 lists what to check with the site authority before starting.

## 1. What to vary

Each fish (one individual) is photographed under a planned set of conditions. Record every factor in the metadata (section 5), including factors that were not planned.

| Factor | Levels | How to set it |
|---|---|---|
| Context | `controlled`: fish on a grey board inside a light tent or a shaded box with diffuse light. `market`: fish out of water on the table, tray or crate where it is normally displayed. `catch`: fish as caught, in a basket, on a deck or in a pile | The three contexts correspond to the three settings in the registry field `setting` |
| Lighting | `shade`, `overcast`, `direct_sun`, `artificial` | Record by eye and with a phone light meter app if available (lux, optional) |
| Viewpoint | `top` (optical axis within 5 degrees of the surface normal), `oblique_30`, `oblique_60` (angle between the optical axis and the surface normal) | Use a 30 degree and 60 degree cardboard wedge, or a phone inclinometer |
| Background | `grey_board`, `wood_or_plastic`, `ice`, `other_fish` | Record what is visible around the fish |
| Occlusion | `none`, `partial` (another object or fish covers less than 30% of the fish outline), `heavy` (30% or more) | Estimate by eye, then confirm on the photograph |
| Scale reference | `aruco` (marker in frame), `board` (measuring board in frame), `none` | See section 3 |
| Blur | Not set on purpose by default. Record the Laplacian variance of the fish crop after capture. For a deliberate subset, use a shutter of 1/30 s handheld | Computed in post-processing |
| Fish state | `fresh`, `iced`, `wet`, `dry_surface` | Record at capture |

Full factorial coverage is not needed. Use the design in section 6.

## 2. Equipment

- One smartphone per photographer with a fixed main lens. Disable digital zoom, beauty filters, HDR merging and portrait mode. Record phone model and lens in the session sheet.
- Printed ArUco marker, dictionary `DICT_4X4_50`, ids 0 and 1 (each on its own card, with spare cards). The black outer square measures 50 mm per side (measured with a ruler after printing, record the measured value). Print at 100% scale with no fit-to-page. Matte paper glued on a flat rigid card, white margin of at least 10 mm around the black square.
- Measuring board with a millimetre scale (fish measuring board with a stop at zero) for ground-truth length.
- Grey card (18% grey) for white balance and a light tent or a folding box with a diffuse white or grey lining for the controlled context.
- Cardboard wedges (30 and 60 degrees) or a phone inclinometer.
- Waterproof label cards or a whiteboard with the fish id written in large digits.
- Digital scale (optional), for weight with a length-weight check. Record the scale resolution.
- A checkerboard (printed, squares of known size) for lens calibration, photographed once per phone at the start of each session.

## 3. Scale reference and ArUco marker placement

1. Place the marker flat on the same surface as the fish, with its plane parallel to the fish plane, at a distance of one marker width or less from the fish outline. Do not place it on the fish.
2. Fish have thickness. The top surface of a fish lies above the table, so a marker on the table slightly under-estimates the pixels per centimetre at the fish top. The relative scale error is about `h / d`, where `h` is the height of the fish top above the marker plane and `d` is the camera-to-marker distance. For `h` = 4 cm and `d` = 80 cm the error is about 5%. Reduce it by photographing from at least 70 cm and by placing the marker on a board of thickness similar to the fish body (a 3 to 4 cm foam block under the marker card is enough for most fish).
3. Keep the whole marker inside the frame and at least one marker width away from the image border. Avoid glare on the marker: tilt the card away from the sun and do not use a glossy print.
4. Take every image with the marker visible for the `aruco` condition. For the `board` condition, put the measuring board next to the fish and keep the millimetre scale visible. For the `none` condition, take the same fish without any reference (used to test models that infer length from the fish outline alone).
5. Detect the marker with OpenCV `cv2.aruco.ArucoDetector` using `DICT_4X4_50`. Pixels per centimetre is the mean side length of the detected marker in pixels divided by 5.0 cm. Store the four corner coordinates in the metadata so that the calculation can be repeated.
6. Check the scale once per session: photograph the measuring board next to the marker and compare the length of a 20 cm stretch measured through the marker scale with the board reading. Record the difference in percent.

## 4. Capture procedure per fish

1. Assign the fish id (`F` plus a running number) and write it on the label card. Place the fish on its right side, head pointing left, mouth closed, fins not folded over the body where possible.
2. Measure and record the ground-truth lengths on the measuring board: total length (tip of the snout to the end of the longest caudal lobe, with the tail lobes closed) and fork length (tip of the snout to the fork of the tail), to the nearest millimetre. Weight in grams if a scale is available. Species name as given by the fisher or trader (local name), and the scientific name assigned by a trained observer who checks the fish directly. Record both. If the species cannot be determined, record `unknown` and do not use the fish for species labels.
3. Take the photographs of the plan in section 6 for that fish. Keep the lens at the same zoom setting. Lock exposure and focus on the fish.
4. Take one photograph of the fish with the label card in frame (the identification photograph). The remaining photographs do not need the card if the file order is preserved. Use the session log to map files to fish ids, or read the id from the card.
5. Turn the fish over and repeat the controlled-context photographs (`top`, marker visible) for the other side. This gives the second-side images used to test left-right bias.

## 5. Metadata schema

One row per image, in `metadata.csv`. Fields marked required must not be empty.

| Field | Type | Required | Description |
|---|---|---|---|
| `image_id` | string | yes | File stem, unique |
| `fish_id` | string | yes | Individual fish. All images of one fish share this id, and the dataset is split by `fish_id` |
| `species` | string | yes | Scientific name (observer assigned) or `unknown` |
| `local_name` | string | no | Name given by the fisher or trader |
| `setting` | enum | yes | `controlled`, `market`, `catch` |
| `lighting` | enum | yes | `shade`, `overcast`, `direct_sun`, `artificial` |
| `viewpoint` | enum | yes | `top`, `oblique_30`, `oblique_60` |
| `background` | enum | yes | `grey_board`, `wood_or_plastic`, `ice`, `other_fish` |
| `occlusion` | enum | yes | `none`, `partial`, `heavy` |
| `scale_reference` | enum | yes | `aruco`, `board`, `none` |
| `fish_state` | enum | yes | `fresh`, `iced`, `wet`, `dry_surface` |
| `side` | enum | yes | `left`, `right` (the side facing the camera) |
| `length_total_mm` | int | yes | Ground-truth total length from the measuring board |
| `length_fork_mm` | int | no | Ground-truth fork length (not defined for fish without a forked tail) |
| `weight_g` | number | no | Weight |
| `marker_side_mm_measured` | number | if `aruco` | Measured side of the printed marker |
| `marker_corners_px` | string | if `aruco` | Eight numbers: x1,y1,...,x4,y4 from the detector |
| `camera_model` | string | yes | Phone model |
| `lens` | string | yes | Main, ultrawide or telephoto, with focal length from EXIF |
| `camera_height_cm` | number | yes | Estimated distance from the lens to the surface |
| `iso`, `shutter_s`, `aperture`, `focal_length_mm` | number | yes | Copied from EXIF |
| `capture_time` | ISO 8601 | yes | Local time with offset |
| `site_code` | string | yes | Coarse site label such as `site_A`. Do not store exact coordinates for private landing sites |
| `photographer` | string | yes | Initials or code |
| `blur_laplacian_var` | number | no | Filled in during post-processing |
| `notes` | string | no | Free text, no personal names |

Keep the original files unchanged. Store derived files (crops, masks) in a separate folder. Remove GPS tags from files before they leave the project machines.

## 6. Photographs per fish and target sample sizes

Plan per fish (21 photographs, about 4 minutes, a planning estimate):

- Controlled context: `top` with marker, `top` with board, `top` without reference, `oblique_30` with marker, `oblique_60` with marker, other side `top` with marker (6 images).
- Market context: `top` with marker in `shade` and in `direct_sun` (2), `oblique_30` with marker (1), `top` without reference (1), `top` with marker on a cluttered background `other_fish` with `partial` occlusion (1), `heavy` occlusion (1) (6 images).
- Catch context: the fish in the catch container with the marker beside the container (`top`, 1), the fish partly covered (`partial`, 1), the fish under direct sun (1), under artificial light if working at night (1), and 3 further images from the working distance of the photographer without special positioning (3) (7 images).
- Deliberate blur: 1 image at 1/30 s handheld in the market context and 1 in the catch context (2 images).

Target sample sizes and the reasoning:

- Species identification: 12 species with at least 40 individuals each, so about 480 individuals. A k-shot classifier uses up to 25 labelled images per species; 40 individuals leave at least 15 per species for validation and test after splitting by `fish_id`. Species with fewer than 40 individuals are kept and reported as a separate low-count group.
- Comparing two settings: to detect a drop in top-1 accuracy from 0.80 to 0.70 with 80% power at a two-sided 5% level, an unpaired comparison needs about 294 images per setting (two-proportion formula with the pooled proportion 0.75). Paired images of the same fish need fewer, so 480 individuals photographed in all three contexts satisfy this with margin.
- Length: for each setting the target is at least 100 fish with ground-truth length. If the standard deviation of the signed length error is 1.0 cm, the standard error of the mean error with n = 100 is 0.1 cm. Choose the size range so that the observed lengths cover a factor of at least 3 between the shortest and longest fish in the sample, otherwise percentage errors and absolute errors cannot be separated.
- Pilot first: run 30 fish with all conditions, fit the analysis pipeline, and use the observed variance to revise the targets above before the main collection.

These sizes are planning values, not results. Revise them after the pilot.

## 7. Quality checks in the field

- After each 10 fish, open three random photographs on the phone and check focus, marker visibility, label legibility and overexposure.
- Check the phone clock against a reference once per session. Record the offset.
- Re-measure 5% of the fish with a second observer. Record the differences. If more than 10% of the differences exceed 5 mm, retrain the observers.
- Back up the photographs to two storage devices at the end of each day.

## 8. Analysis hooks

- Split the dataset by `fish_id` (all images of one fish in one partition). Splitting by image leaks the identity of the individual across partitions.
- Report accuracy and length error per level of every factor, with bootstrap confidence intervals that resample fish, not images.
- Report the marker detection rate per setting. A failed detection must count as a missing length prediction, not as an error of zero.

## 9. Consent, permits and ethics

Check the following with the relevant authority or the site manager before the first day. This list names the questions; it does not state what any local regulation requires.

- Permission to photograph at the landing site or market from the site manager or cooperative, in writing where possible.
- Whether a research or data-collection permit, or an institutional ethics review, is needed for photographing people's catch, for measuring landed fish and for storing the data. Ask your institution's ethics committee and the fisheries authority.
- Informed consent from each fisher or trader whose catch is photographed: explain the purpose, what will be recorded, how the images will be stored and shared, and that they may refuse or withdraw at any time. Record consent (signed or verbal, as the institution accepts) without storing names in the image metadata.
- Do not photograph faces, boats' registration marks, or other personal identifiers. Crop or blur if they appear.
- Use landed dead fish only. Do not buy or keep fish beyond what the site arrangements allow; return fish to the owner after measurement and do not delay sales.
- Protected or regulated species: ask the authority what must be reported if such a species appears, and agree the procedure before starting. Do not handle live protected animals.
- Decide who owns the data and under which licence it will be shared, and tell the participants before collection. Do not release exact landing-site coordinates or the names of vessels or individuals.
- Safety: wet decks, sun exposure and sharp fins. Wear closed shoes and gloves.
