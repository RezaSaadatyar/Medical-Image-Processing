# Volumetric Medical Image Analysis: Research Methods and Evidence

This document defines the experiment implemented in the [module README](README.md). Original-data execution and empirical outcomes are pending.

## 1. Research Objective and Scope

Compare the four configured approaches to binary volumetric spleen segmentation: single-slice 2D U-Net, three-slice 2.5D U-Net, patch-based 3D U-Net and compact 3D UNETR. Examine native-grid mask agreement and physical volume/boundary errors alongside resource use. The comparison is a bounded educational experiment on one source, not a diagnostic or clinical validation study.

## 2. Data Sources, Cohort and Target Definitions

Medical Segmentation Decathlon Task09 Spleen contains 61 source-reported portal-venous CT volumes, comprising 41 labelled Training and 20 unlabelled challenge Test volumes. Use the official AWS mirror distributed through MONAI; archive MD5 410d4a301da4e5b2f6f86ec3ddba524e. The actual source metadata and licence are recorded during acquisition. Only manifest-listed image/label pairs from the labelled partition are extracted. Each voxel label is background (0) or spleen (1). The actual file identities, native shapes, spatial units, geometry, finite values and binary nonempty labels are checked. The challenge Test remains unscored.

Group exact canonical decoded image content (shape and values) before assignment. Use seed 17 to split these groups 70/15/15, expecting 28/6/7 volumes if all 41 are distinct. All derived slices and patches inherit volume membership. No patient identifiers or repeated-scan linkage have been verified; exact duplicate grouping cannot prove patient independence. The observational unit for reporting is a source volume.

## 3. Data Preparation and Representations

NIfTI image and reference mask must have matching three-dimensional shapes and affines. Spatial units are millimetres or unspecified in this MSD convention; other explicitly declared units are rejected. Affine column norms give axis spacings; non-orthogonal (sheared) grids are rejected for this physical-distance implementation. Canonical orientation reorders or flips axes without pretending to remove obliquity. Construct a fixed 128 × 128 × 96 xyz grid spanning the first-to-last canonical voxel centres; preserve origin and directions, update spacing to the case-specific extent. Resample images with linear interpolation and masks with nearest-neighbour interpolation. CT values are clipped to [-150,250] HU and mapped to [0,1] by a fixed formula. No cohort-fitted normalisation, label-derived field of view or Test-based tuning is used. Store prepared arrays in zyx order. Native predictions are nearest-neighbour reprojections of the final hard prepared-grid segmentation.

The reference-mask round-trip diagnostic uses a known synthetic ellipsoid and Validation references to quantify the effects of the chosen grid and reprojection. It is not a model result or a guaranteed upper bound. Source geometries and split metadata are recorded; labelled Test images are not visualised or used for selection in development.

## 4. Experimental Design and Evaluation

Train on Training volumes only. Each model uses a fixed twelve-epoch schedule. Select the first epoch with the greatest mean native-grid Validation Dice; save its state and exact configuration. Restore it for complete-volume Validation scoring. Before Test, select the primary model by mean Validation native Dice with declared model order as the tie breaker. Score every frozen candidate on every internal Test volume. No Test label influences weights, thresholds, sampling or candidate selection.

The 2D and 2.5D candidates sample the same 24 centre slices per Training volume per epoch: twelve sampled from foreground-containing slices and twelve uniformly sampled from all slices, with replacement. The 3D candidates sample four 64³ patches per volume per epoch: two centred on a random foreground voxel and two on uniformly sampled grid coordinates, clamped to a valid patch start. The labels guide Training sampling only. Every slice or sliding window is predicted at inference independently of labels. No random spatial augmentation is used for this initial benchmark.

Final native metrics are Dice, IoU, foreground precision/recall, discrete voxel-surface ASD (mean of two directed means), HD95 (maximum of the two directed 95th percentiles), reference and predicted volume (mL), absolute volume error and signed relative volume error. ASD/HD95 use native orthogonal physical spacings. Surface computation uses the union bounding box plus a one-voxel margin where available to reduce memory; this does not change the distances between surfaces. Empty predictions are retained as Dice zero, undefined surface distances/precision and zero predicted volume. Defined-case counts accompany summaries. Prepared-grid Dice is reported separately. Volume-level aggregation weights every volume equally, not every voxel.

## 5. Methods, Models and Configurations

| Candidate | Architecture and inference |
| --- | --- |
| 2D U-Net | MONAI residual UNet, one input channel, channels (16,32,64,128), strides (2,2,2), two residual units, two logits; whole-volume inference in eight-slice batches |
| 2.5D U-Net | Same 2D configuration with three neighbouring-slice input channels; edge slice replication; centre-slice target; whole-volume inference |
| 3D U-Net | MONAI residual 3D UNet, channels (8,16,32,64), strides (2,2,2), two residual units; 64³ patches |
| 3D UNETR | MONAI UNETR, 64³ input, feature size 8, hidden size 96, MLP 192, four heads, instance normalisation, residual decoder; trained from random initialisation |

Both volumetric candidates use complete-volume Gaussian-weighted logit aggregation via MONAI sliding_window_inference, window 64³, 50% overlap, window batch size one. Argmax is applied after accumulation. Slice candidates apply argmax per central slice and stack masks; all use nearest-neighbour native reprojection. No post-processing tuned on Validation or Test is applied.

All models optimise MONAI DiceCELoss (foreground Dice with softmax/one-hot plus cross-entropy across classes) using AdamW, learning rate 0.001, weight decay 0.0001, gradient clipping norm one, seed 17, twelve epochs. Slice training batch size four; 3D patch batch size one. Models are not parameter matched and slice/patch sample and arithmetic budgets differ. The 3D comparison uses the same sampling and inference recipe, while the 2D/2.5D comparison differs principally in input channels.

## 6. Results and Comparative Analysis

No original-data results exist for this implementation. Report complete observed source counts, selected epochs, learning curves, matched per-volume native/processed metrics, empty predictions and measured resource costs after execution. No leaderboard or model superiority claim is made.

Training durations exclude Validation inference; inference durations include prepared-volume prediction and CPU transfer but exclude model loading, native reprojection and metrics. CUDA synchronisation brackets timing; peak allocated GPU memory includes the model and tensors, not total device usage. CPU memory measurements are not inferred from unavailable GPU values. Report model parameters, elapsed training time, sample counts and peak memory from actual histories. Comparisons are descriptive, not matched-compute causal experiments.

## 7. Robustness, Uncertainty and Additional Analyses

Evaluate the Validation-selected primary model on the same held-out volumes under two predeclared prepared-image perturbations: contrast compression 0.8x + 0.1 and Gaussian blur sigma one voxel. Do not change weights, masks, decision rule or partition. Report paired Dice changes and other recorded metrics. The first held-out case is visualised in manifest order, rather than choosing a favourable example. These stress tests are not clinical scanner simulations. The small internal Test and unverified patient linkage do not establish independent patient-population uncertainty or clinical robustness.

## 8. Current Outputs and Reproducibility

| Stage | Evidence generated on execution |
| --- | --- |
| 01 | Volume manifest, actual source properties, partition counts, development geometry/volume summaries, synthetic plane and reprojection exercises, Validation round-trip diagnostic, versions |
| 02 | 2D and 2.5D parameter counts, learning histories, matched native-grid Validation evidence, plots and versions |
| 03 | 3D model parameter counts, synthetic sliding-window check, histories, matched Validation evidence, plots and versions |
| 04 | Frozen Validation ranking, paired Test metrics, native boundary and volume comparisons, resource trade-offs, training resources, perturbations, versions |

The source archive, extracted labels/CTs, prepared arrays and learned weights remain in the runtime cache. Stage-owned outputs have explicit filenames. Consumers check model and case identities, split, clean condition and defined Dice. The added numerical tests are not a substitute for full Colab execution. Current implementation has not been independently reproduced.

## 9. Discussion, Limitations and Future Work

The whole-volume reduced-grid protocol avoids reference-derived cropping but sacrifices spatial detail. Native-grid evaluation does not undo this loss. The source population and target are limited, and patient linkage is not independently verified. The experiment uses one seed and a small Test, so stronger claims need an independent, adequately sized evaluation. Later work may evaluate isotropic physical resampling, higher-resolution patch pipelines, nnU-Net, Swin UNETR, multi-organ segmentation and other modalities on appropriately governed data. These are future directions, not implemented methods or permission to tune on the current Test.

**Sources and further reading:** [Medical Segmentation Decathlon](https://medicaldecathlon.com/), [Antonelli et al., The Medical Segmentation Decathlon](https://doi.org/10.1038/s41467-022-30695-9), [AWS open data registry](https://registry.opendata.aws/msd/), [MONAI dataset URL and checksum](https://github.com/Project-MONAI/MONAI/blob/dev/monai/apps/datasets.py), [NiBabel coordinate systems](https://nipy.org/nibabel/coordinate_systems.html), [MONAI networks](https://monai.readthedocs.io/en/stable/networks.html), [MONAI inference methods](https://monai.readthedocs.io/en/stable/inferers.html), [MONAI losses](https://monai.readthedocs.io/en/stable/losses.html), [U-Net](https://arxiv.org/abs/1505.04597) and [UNETR](https://arxiv.org/abs/2103.10504). Follow the source dataset licence and attribution requirements (the MSD release is CC BY-SA 4.0); the repository code licence does not replace those terms.
