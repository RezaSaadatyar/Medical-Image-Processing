> Historical recorded evidence, preceding the source-only refactor. The current notebook structure, shared model interfaces and reporting were revised without executing any notebook, model or test. Recorded scores below are not results of this revision.

# Medical Image Segmentation — Research Methods and Evidence

**MIP03 | Blueprint V9 | Development, independent microscopy and frozen held-out evidence**

This document describes the active PyTorch programme. The [original Keras study](../tensorflow_keras/README.md) remains historical evidence, not output of this programme. Useful standalone volumetric methods are incorporated into the active V9 programme without importing historical results or replacing its protocol.

## 1. Research Objective and Scope

Study spatial prediction from classical image-derived foreground proposals through encoder–decoder, residual, attention, nested, volumetric and transformer architectures. Compare semantic candidates using the same reference geometry and case assignment. Separately investigate object-level matching and simulated annotation-efficient learning in microscopy fields. Evaluate loss choice, uncertainty, boundary accuracy, topology and controlled distribution stress without conflating educational simulation and clinical validation.

The [study overview](images/study_overview.svg) explains the scientific flow. Seven notebook diagrams pair schematic methods with selected recorded results. Five additional diagrams detail the implemented architectures.

## 2. Data Sources, Cohort and Target Definitions

| Route | Source and target | Independent unit |
| --- | --- | --- |
| Semantic numerical checks | 30 seeded ellipsoid-based 3D phantoms; binary foreground, simulated physical affine | Synthetic case |
| Semantic primary | MSD Task09 Spleen labelled training volumes; spleen foreground vs background; provider Test labels unavailable | Source-volume case; exact decoded-image group for splitting and paired inference, not independently established patient |
| Instance numerical checks | 60 generated microscopy fields; discrete instance IDs and derived semantic foreground | Synthetic image field |
| Instance/label budget primary | BBBC038v1 stage-1 labelled fields; individual binary object masks reconstructed as integer IDs; all labelled stage-1 fields by default; exact decoded grayscale groups assigned together before splitting; native pixel grid | Image field, not confirmed patient/donor |

MSD is selected for aligned volumetric comparison rather than mixing unmatched 2D and 3D datasets. See [MSD](https://medicaldecathlon.com/), [AWS registry](https://registry.opendata.aws/msd/) and [MONAI DecathlonDataset](https://monai.readthedocs.io/en/1.5.2/apps.html#monai.apps.DecathlonDataset). MSD is distributed under CC BY-SA 4.0; verify access and source-specific conditions. [BBBC038v1](https://bbbc.broadinstitute.org/BBBC038) is supplied under CC0. It is selected for explicit instance masks. Inspect actual source metadata, licence and cloud-processing terms before use. MSD Task06 Lung is a separate labelled CT tumour protocol with independent case splits. AMOS22 CT is an optional frozen-model external spleen evaluation using explicitly verified local image/label pairs (see README and [official release](https://zenodo.org/records/7262581)). BraTS, ACDC, retinal segmentation and Kvasir-SEG are not pooled or treated as acquired; a future source-specific protocol may extend the study with independently verified labels and units. Historical data counts and training logs are not imported.

## 3. Data Preparation and Representations

The data module creates a seeded case manifest before any slice or patch extraction. Task06 Lung uses a separate 96 × 192 × 192 grid, fixed [-1000, 400] HU clipping and source-specific binary tumour targets. Source label mapping is read from the provider JSON. Validation reference round trips reveal downsampling effects; final tumour metrics use native reference geometry. The phantom intensity is a noisy heterogeneous field with known foreground ellipsoids; some phantoms contain a small disconnected object. Its spacing is simulated. MSD image and label are reoriented to canonical NIfTI coordinates, checked for matching shape and affine, and require explicit millimetre units. The working grid preserves the centre-to-centre extent of voxel axes. Intensities use linear interpolation and fixed CT clipping to [-150, 250] HU followed by scaling to [0, 1]. Labels use nearest-neighbour interpolation and binary-value checks. Arrays are ZYX; the affine remains XYZ. Physical spacing is obtained from affine axis norms; non-orthogonal geometry is rejected for spacing-only Euclidean distances.

Training samples cases uniformly, may centre patches or slices on Train foreground, applies joint spatial flips and intensity-only perturbation. No reference-derived seeds are supplied to classical inference. 2D uses one slice; 2.5D uses the previous, central and next slices with clamped boundary indices and predicts the central target; 3D uses 32 × 64 × 64 patches and overlapping Gaussian-weighted sliding-window logit inference. Every semantic prediction returns to the common working grid. For MSD, source alignment and units are validated on the original image and label before canonicalisation. The final hard working-grid mask is also reprojected to the native annotation using nearest-neighbour interpolation and the pullback i_work = inverse(A_work) A_native i_native. The Validation reference-mask round trip is a diagnostic of resampling loss, not a model result or upper bound.

Microscopy masks retain their native pixel grid and integer object IDs; reference masks are not resized. No physical spacing is inferred. Scribbles and boxes are simulated from selected training references, not manually timed annotations.

## 4. Experimental Design and Evaluation

The semantic split is approximately 60/20/20 (Train/Validation/Test), deterministic seed 2026. Synthetic cases are independent generated examples; MSD groups exact decoded canonical image shape and content before assignment. Exact-image grouping does not establish patient independence. Stage 01 stores the protocol and classical Validation evidence. Stages 02–05 train on Train and select checkpoint by case-mean Validation Dice; raw probability threshold is selected on Validation from {0.3, 0.4, 0.5, 0.6, 0.7}. Test is not used for tuning. Stage 07 checks and restores model configurations and weights, fits the loss candidates, then freezes the benchmark before evaluating Test. Calibration and alarm thresholds use Validation only.

For binary reference R and prediction P, Dice = 2TP/(2TP+FP+FN), IoU = TP/(TP+FP+FN), sensitivity = TP/(TP+FN), specificity = TN/(TN+FP). Undefined denominators remain NaN; empty reference/prediction flags and a surface-defined flag accompany scores. Save TP, FP, FN, TN, reference and prediction volumes, signed and absolute volume errors and signed relative size error; summaries retain defined-case counts. HD95 uses the maximum of the two directed 95th-percentile surface voxel-centre distances; ASSD is the equal-weight mean of the directed means. Valid spacing permits mm and, for 3D, absolute volume error in mm³. Primary results and Validation selection are on the declared working grid. For MSD, secondary native-grid metrics include overlap, precision, sensitivity, HD95 and ASSD in mm, reference and prediction volumes in mL, absolute and signed relative volume errors, and empty-prediction flags. Surface distances use the union bounding box with a one-voxel margin where available to reduce memory without changing voxel-surface distances.

Instance evaluation uses one-to-one assignment maximising valid-match cardinality and then IoU, at IoU ≥ 0.5. Report object sensitivity, precision, F1 and panoptic quality; unmatched objects are false positives/negatives. The field split is disjoint by source field, not verified patient/donor. Weak-supervision comparisons use the same initial labelled fields; active versus random acquisition uses equal additional field counts. Pixel and box counts describe simulated supervision, not equivalent labour costs.

## 5. Methods, Models and Configurations

| Stage | Implemented methods and design |
| --- | --- |
| 01 | Otsu threshold, image-derived region-growing seed, watershed, contrast-sensitive binary graph cut, morphological Chan–Vese and morphology; annotation erosion/dilation and geometry QC. |
| 02 | FCN and compact U-Net, no-skip ablation, pixel BCE/softmax CE equivalence, soft Dice and combined objective; validation-selected inference. |
| 03 | U-Net++, deep supervision ablation, ResUNet, Attention U-Net, ResUNet++-inspired SE/ASPP and context ablation; approximate width matching using convolution/linear MAC proxy. |
| 04 | 2D, 2.5D and 3D U-Net, sliding-window identity check and optional official nnU-Net v2 export, planning and fold-0 training. Official planning uses the development partition only; NB07 predicts with the best-validation fold-0 checkpoint and records a separate hard-mask comparison. No official score is assumed. |
| 05 | MONAI UNETR with global token attention, compact Swin UNETR, a CNN–Transformer bottleneck and a 3D CNN reference use the same target grid. With depths (1, 1, 1, 1), each Swin stage contains only its first, unshifted window-attention block. |
| 06 | Watershed instances, PyTorch star-convex radial/objectness teaching model and polygon NMS; optional pretrained Cellpose 3, dense/scribble/box supervision, EMA teacher–student pseudo-label consistency and entropy acquisition vs random. Native pixel grids and instance IDs are retained. Radial training uses native crops up to 256 × 256, excluding crop-truncated objects from ray loss; Gaussian-blended tiled inference reconstructs continuous predictions before polygon decoding. The radial cap is 64 pixels. Weak-label arms use reference-independent crops; incomplete boxes mark ambiguous regions without enforcing projections, empty-scribble crops skip updates, and realised optimiser updates are recorded. Nested dense budgets use approximately 5/10/20/25/40/50/100% of training fields; report actual labelled IDs, annotation counts and the single-seed case-mean learning curve. Teacher pseudo-label coverage is separated into foreground and background fractions. Native object area bins report component sensitivity with denominator counts. Official StarDist is not installed because it relies on TensorFlow; [MIP11.05](../../medical_vision_foundation_models/code/notebooks/05_promptable_segmentation_2d_3d_foundation_models.ipynb) owns promptable segmentation. |
| 07 | Dice, Tversky, focal and normalised signed-distance boundary-assisted objectives; frozen benchmark, calibration, case alarms, topology and QC mask exports. |

All new trainable models are PyTorch. Synthetic smoke-test semantic training uses AdamW, seed 2026, 3 epochs × 24 steps, learning rate 0.001, usually batch 2 for 2D and batch 1 for 3D. The dimensionality comparison uses batch 1 throughout; primary MSD configurations use 12 epochs × 80 steps. Exact candidate specifications are defined by each notebook and saved with model configurations, parameter counts, measured training duration, peak CUDA allocation when applicable, checkpoint, source/grid/case assignments, Git commit and software versions. CUDA AMP is used only on CUDA. These are bounded teaching runs, not claims of convergence or optimal hyperparameter search. Variants use compact channels; ResUNet++ and radial methods are adaptations rather than exact published architectures. MAC proxy excludes attention products, interpolation and normalisation; it is not an exact equal-FLOP comparison.

## 6. Results and Comparative Analysis

**MIP03.01 — Recorded MSD Spleen development run.** The manifest contains 41 source volumes and 41 exact-image groups (25 Train, 8 Validation, 8 Test), without group overlap. The working-grid shape is 64 × 128 × 128 (ZYX); across Train, mean foreground fraction is 0.495% and mean spacing is 5.35 × 3.23 × 3.23 mm. All six classical methods have eight defined case-level scores, with no empty predictions. The following means are recomputed from [saved Validation metrics](https://github.com/RezaSaadatyar/Medical-Image-Processing/blob/cd3616f20694659f85b2e5f076ca30151b80837a/medical_image_segmentation/pytorch/output/historical/01_classical_validation_metrics.csv), not from a new segmentation run.

| Method | Dice | IoU | HD95 (mm) | ASSD (mm) |
| --- | ---: | ---: | ---: | ---: |
| Otsu | 0.03583 | 0.01828 | 278.26 | 75.59 |
| Region growing | 0.00008 | 0.00004 | 260.36 | 98.79 |
| Watershed | 0.03591 | 0.01833 | 277.32 | 75.26 |
| Graph cut | 0.03490 | 0.01780 | 284.30 | 76.47 |
| Active contour | 0.03583 | 0.01828 | 278.76 | 75.63 |
| Morphology | 0.03496 | 0.01783 | 279.99 | 76.24 |

Watershed is selected by mean Validation Dice for the later classical comparison, not by Test. Its sensitivity (0.982) and precision (0.0183) indicate widespread false-positive tissue; mean native Dice remains 0.03580. The near tie with Otsu follows from the implementation. Watershed uses markers inside the Otsu foreground and scores the union of its labelled basins as a single binary mask. Foreground regions without a marker can be lost. Differences between the near-tied methods do not establish superiority.

In [annotation sensitivity](https://github.com/RezaSaadatyar/Medical-Image-Processing/blob/cd3616f20694659f85b2e5f076ca30151b80837a/medical_image_segmentation/pytorch/output/historical/01_annotation_sensitivity.csv), a 2 mm perturbation changes no Validation voxels because the working grid is too coarse to resolve this displacement. At 5 mm, mean Dice is 0.808 (erosion) and 0.845 (dilation), with mean signed volume changes of −80.0 and +90.7 mL. No reader-disagreement evidence is inferred. [Reference round-trip](https://github.com/RezaSaadatyar/Medical-Image-Processing/blob/cd3616f20694659f85b2e5f076ca30151b80837a/medical_image_segmentation/pytorch/output/historical/01_validation_native_roundtrip.csv) means: native Dice 0.956 (range 0.936–0.973), HD95 2.57 mm, ASSD 0.51 mm, absolute volume error 4.12 mL (n = 8). These describe resampling loss, not model accuracy.

**MIP03.02 — Recorded encoder–decoder development comparison.** The three model records match all 41 stage-01 case assignments and the common grid. Each model was trained on a Tesla T4 with 12 epochs, 80 batch iterations per epoch, batch size 2, width 12, AdamW learning rate 0.001, BCE + Dice and seed 2026. The [history](https://github.com/RezaSaadatyar/Medical-Image-Processing/blob/cd3616f20694659f85b2e5f076ca30151b80837a/medical_image_segmentation/pytorch/output/historical/02_training_history.csv) has 36 rows and the [Validation table](https://github.com/RezaSaadatyar/Medical-Image-Processing/blob/cd3616f20694659f85b2e5f076ca30151b80837a/medical_image_segmentation/pytorch/output/historical/02_validation_metrics.csv) has 24 rows (eight cases per model), all with defined overlap and surfaces and non-empty final predictions. Means are recomputed from the saved tables.

| Model | Dice | IoU | Precision | Sensitivity | HD95 (mm) | ASSD (mm) | Native Dice | Native absolute volume error (mL) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FCN | 0.5400 | 0.3758 | 0.5496 | 0.5577 | 219.36 | 32.31 | 0.5409 | 72.31 |
| U-Net | 0.4504 | 0.2988 | 0.3254 | 0.7487 | 263.06 | 55.27 | 0.4471 | 340.89 |
| U-Net without skips | 0.2862 | 0.1691 | 0.2010 | 0.5366 | 285.19 | 69.56 | 0.2859 | 422.53 |

FCN has 40,837 parameters, U-Net 275,161 and no-skip U-Net 247,945. All select threshold 0.5. FCN peaks at epoch 11, then declines at epoch 12; both U-Net variants first reach non-zero mean Dice at epoch 12 at threshold 0.5. This does not establish empty predictions at earlier epochs. FCN exceeds U-Net on six of eight cases; U-Net exceeds its no-skip ablation on seven of eight cases (mean difference 0.1641). These are descriptive comparisons, not evidence of statistical or architectural superiority. U-Net's higher sensitivity but lower precision indicates over-segmentation; large surface and volume errors remain despite improved overlap over classical proposals. One seed and the brief budget limit convergence and generalisation claims. The elapsed fit-and-Validation times are 75.0, 79.0 and 85.3 s, not isolated inference latency. The saved [configurations](https://github.com/RezaSaadatyar/Medical-Image-Processing/blob/cd3616f20694659f85b2e5f076ca30151b80837a/medical_image_segmentation/pytorch/output/historical/02_model_config.json) record checkout HEAD `80a5c7e`, but deferred synchronisation messages mean a clean working tree is not independently established. The three recorded stage-02 weights are retained in output/model_weights/ for NB07.

**MIP03.03 — Recorded advanced CNN comparison.** All seven configurations reproduce the stage-01 case assignments and grid, with 12 epochs × 80 batch iterations, batch size 2, AdamW learning rate 0.001, BCE + Dice and seed 2026. The [compute proxy](https://github.com/RezaSaadatyar/Medical-Image-Processing/blob/cd3616f20694659f85b2e5f076ca30151b80837a/medical_image_segmentation/pytorch/output/historical/03_compute_proxy.csv) uses evaluation-mode convolution/linear MACs for one 128 × 128 slice. Widths 8 (nested) and 12 (others) yield parent-model MAC ratios of 0.851–1.285 relative to U-Net, not exact training-compute equality. The two ablations retain their parent widths; separate ablation MACs are not recorded. The [history](https://github.com/RezaSaadatyar/Medical-Image-Processing/blob/cd3616f20694659f85b2e5f076ca30151b80837a/medical_image_segmentation/pytorch/output/historical/03_training_history.csv) contains 84 rows and the [Validation table](https://github.com/RezaSaadatyar/Medical-Image-Processing/blob/cd3616f20694659f85b2e5f076ca30151b80837a/medical_image_segmentation/pytorch/output/historical/03_validation_metrics.csv) contains 56 rows, all with defined overlap and surface measures and non-empty final predictions.

| Model | Dice | IoU | Precision | Sensitivity | HD95 (mm) | ASSD (mm) | Native Dice | Native absolute volume error (mL) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| U-Net | 0.3477 | 0.2139 | 0.2341 | 0.7125 | 281.63 | 67.14 | 0.3491 | 532.66 |
| U-Net++ | 0.4223 | 0.2716 | 0.3888 | 0.5007 | 250.75 | 53.02 | 0.4218 | 116.01 |
| U-Net++ without DS | 0.5042 | 0.3428 | 0.3863 | 0.7741 | 237.70 | 49.30 | 0.5028 | 249.20 |
| ResUNet | 0.6528 | 0.4934 | 0.7014 | 0.6231 | 210.76 | 26.14 | 0.6529 | 48.58 |
| Attention U-Net | 0.4527 | 0.2970 | 0.3514 | 0.6673 | 272.49 | 55.78 | 0.4526 | 233.49 |
| ResUNet++ | 0.5608 | 0.3937 | 0.4609 | 0.7291 | 281.61 | 51.81 | 0.5616 | 135.26 |
| ResUNet++ without ASPP | 0.5758 | 0.4104 | 0.5219 | 0.6606 | 214.79 | 36.30 | 0.5772 | 79.71 |

ResUNet exceeds the stage-03 U-Net on all eight cases (mean paired difference 0.3051). Attention U-Net also exceeds it on all eight (0.1050). Removing deep supervision increases mean Dice by 0.0819 (six of eight cases); removing ASPP increases it by 0.0150 (four of eight cases), reducing parameter count from 580,048 to 303,184. The ablations are descriptive; neither significance nor general superiority is established. At fixed threshold 0.5, ResUNet peaks at epoch 11 (0.6493); its final score is 0.6528 after selecting threshold 0.3. U-Net selects epoch 12; all other candidates select epoch 11. Final thresholds are 0.5 for U-Net and Attention U-Net and 0.7 for both U-Net++ and both ResUNet++ variants. Fit-and-Validation elapsed times are 80.8–94.8 s on Tesla T4. The qualitative example is the stage-03 U-Net, not ResUNet. The stage-03 U-Net score differs from the stage-02 U-Net (0.3477 versus 0.4504) despite identical nominal settings; the cause is not established. The configuration HEAD is `80a5c7e`, with deferred synchronisation reported. Keep the two runs distinct, retain all actual stage-03 weights and interpret the short-budget comparisons within stage. The predefined NB07 reference remains `02_unet`.

**MIP03.04 — Recorded dimensionality comparison.** Three candidates share the stage-01 assignments and grid, 12 epochs × 80 planned iterations, batch size 1, AdamW 0.001, BCE + Dice and seed 2026. Widths are 12, 12 and 8 for 2D, 2.5D and 3D. The [history](https://github.com/RezaSaadatyar/Medical-Image-Processing/blob/cd3616f20694659f85b2e5f076ca30151b80837a/medical_image_segmentation/pytorch/output/historical/04_training_history.csv) has 36 rows and the [Validation table](https://github.com/RezaSaadatyar/Medical-Image-Processing/blob/cd3616f20694659f85b2e5f076ca30151b80837a/medical_image_segmentation/pytorch/output/historical/04_validation_metrics.csv) has 24 rows. The actual CUDA identity-reconstruction test reports maximum absolute error 2.98e-7. Official nnU-Net export and training were disabled.

| Model | Dice | IoU | Precision | Sensitivity | HD95 (mm) | ASSD (mm) | Native Dice | Native absolute volume error (mL) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2D U-Net | 0.0000 | 0.0000 | Undefined | 0.0000 | Undefined | Undefined | 0.0000 | 258.31 |
| 2.5D U-Net | 0.1857 | 0.1026 | 0.1070 | 0.7273 | 266.02 | 60.70 | 0.1833 | 1498.39 |
| 3D U-Net | 0.2763 | 0.1644 | 0.2135 | 0.4527 | 184.24 | 60.68 | 0.2760 | 241.32 |

All eight 2D predictions are empty against non-empty reference masks. The positive reference counts give sensitivity and Dice of zero. Precision has a zero denominator in every case, and neither surface distance can be calculated. The other 16 rows have defined surface scores. The 2D history has zero Dice for all 12 epochs at threshold 0.5, and the first tied epoch is selected. Both other candidates first have non-zero Dice at epoch 4; the selected epochs are 12 and 11 and thresholds 0.5 and 0.7 respectively. The 2D failure is visible in the saved example. The 3D result leads this comparison but capacity, voxel exposure, sampling and effective compute differ. Fit-and-Validation times are 52.9, 89.0 and 92.2 s on Tesla T4. Recorded HEAD `80a5c7e` with deferred synchronisation does not establish a clean working tree. Retain the three actual checkpoints. No held-out performance is implied.

**MIP03.05 — Recorded volumetric transformer comparison.** All four candidates complete the revised FP32 protocol with global gradient-norm clipping at 1.0, using the same 41 stage-01 assignments, patch 32 × 64 × 64, 12 epochs × 80 planned batch iterations, batch size 1, AdamW learning rate 0.001, BCE + Dice and seed 2026. The [configuration records](https://github.com/RezaSaadatyar/Medical-Image-Processing/blob/cd3616f20694659f85b2e5f076ca30151b80837a/medical_image_segmentation/pytorch/output/historical/05_model_config.json) identify HEAD `189a0e2`. The [history](https://github.com/RezaSaadatyar/Medical-Image-Processing/blob/cd3616f20694659f85b2e5f076ca30151b80837a/medical_image_segmentation/pytorch/output/historical/05_training_history.csv) contains 48 rows with finite losses; the [Validation table](https://github.com/RezaSaadatyar/Medical-Image-Processing/blob/cd3616f20694659f85b2e5f076ca30151b80837a/medical_image_segmentation/pytorch/output/historical/05_validation_metrics.csv) contains 32 rows (eight cases per model), all with defined overlap and surface metrics and non-empty final masks. No independent cause of the original numerical failure is established.

| Model | Dice | IoU | Precision | Sensitivity | HD95 (mm) | ASSD (mm) | Native Dice | Native absolute volume error (mL) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3D CNN reference | 0.1433 | 0.0808 | 0.1026 | 0.2650 | 239.75 | 74.44 | 0.1429 | 350.93 |
| UNETR | 0.2602 | 0.1639 | 0.2562 | 0.3565 | 203.64 | 62.21 | 0.2607 | 203.29 |
| Swin UNETR | 0.3794 | 0.2540 | 0.4332 | 0.3662 | 192.62 | 59.47 | 0.3807 | 117.38 |
| Hybrid3D | 0.1242 | 0.0668 | 0.0704 | 0.6495 | 239.07 | 64.63 | 0.1236 | 2207.94 |

Swin UNETR leads on mean overlap and surface scores in this configured comparison. The hybrid's high sensitivity and low precision accompany extensive false-positive volume. The CNN and hybrid retain zero Dice across all epochs at threshold 0.5; the first tied epoch is selected, then the threshold 0.4 yields non-empty final predictions. UNETR peaks at epoch 7 (fixed-threshold Dice 0.2590), selecting threshold 0.4. Swin UNETR peaks at epoch 11 (0.3638), selecting threshold 0.6. These two-step Validation selections explain the differences between the plotted histories and final scores. The stage-04 3D U-Net score of 0.2763 and the FP32 reference score of 0.1433 arise from different training conditions, not a controlled precision ablation.

The models have 365,889, 6,968,489, 3,748,864 and 105,625 parameters in the above order. Recorded Tesla T4 fit-and-Validation times are 119.25, 157.30, 178.44 and 139.81 s; these are not inference latency. The qualitative panel depicts the CNN reference, not the best candidate. The attention figure is an independent random-tensor example, not learned model attention. All four weights must be retained for the held-out evaluation. This single-seed development study does not establish convergence, statistical superiority, external generalisation or clinical suitability.

**MIP03.06 — Recorded independent microscopy experiment.** The [manifest](https://github.com/RezaSaadatyar/Medical-Image-Processing/blob/cd3616f20694659f85b2e5f076ca30151b80837a/medical_image_segmentation/pytorch/output/historical/06_field_manifest.csv) contains 670 fields and distinct decoded-image groups (402/134/134); no exact group crosses partitions. All acquisition assignments are within Train. The radial model selects epoch 5 (Validation object F1 0.5109). The recorded [instance metrics](https://github.com/RezaSaadatyar/Medical-Image-Processing/blob/cd3616f20694659f85b2e5f076ca30151b80837a/medical_image_segmentation/pytorch/output/historical/06_instance_test_metrics.csv) contain 268 rows; [semantic metrics](https://github.com/RezaSaadatyar/Medical-Image-Processing/blob/cd3616f20694659f85b2e5f076ca30151b80837a/medical_image_segmentation/pytorch/output/historical/06_weak_test_metrics.csv) contain 1,474 rows, all conditions covering the same Test fields.

| Method | Test field-mean object F1 | Panoptic quality |
| --- | ---: | ---: |
| Watershed | 0.5588 | 0.4539 |
| Radial teaching model | 0.5202 | 0.3373 |

| Condition | Labelled Train fields | Annotation count (unit) | Test field-mean Dice |
| --- | ---: | --- | ---: |
| Dense 5% | 20 | 1,849,920 pixels | 0.8011 |
| Dense 10% | 40 | 4,067,116 pixels | 0.6715 |
| Dense 20% | 80 | 12,476,436 pixels | 0.7710 |
| Scribble | 80 | 62,908 pixels | 0.6719 |
| Box | 80 | 3,486 boxes | 0.7368 |
| Teacher | 80 | 12,476,436 pixels | 0.7443 |
| Dense 25% | 100 | 17,394,580 pixels | 0.7642 |
| Active dense | 160 | 23,679,808 pixels | 0.7522 |
| Random dense | 160 | 28,770,876 pixels | 0.7617 |
| Dense 50% | 201 | 35,882,828 pixels | 0.7966 |
| Dense 100% | 402 | 65,460,788 pixels | 0.8057 |

All comparisons use the same 134 reserved fields. The size strata contain 1,179 (≤100), 3,073 (101–500) and 1,948 (>500) annotated nuclei, 6,200 in total. Radial detection sensitivity is 0.3791, 0.5913 and 0.7977; Watershed sensitivity is 0.4249, 0.5783 and 0.6668, respectively. For objects above 500 square pixels, the radial model detects a larger fraction than Watershed (0.7977 versus 0.6668). Watershed has the higher field-mean F1 and PQ across the 134 Test fields. The example shows dark nuclei on a bright background; the intensity-based Watershed partitions much of the bright background, while radial proposals are approximately circular and miss or distort some annotated shapes. Colours are arbitrary instance IDs, not matched identities across panels.

The budget curve is non-monotonic: 20 labelled fields score 0.8011 but 40 score 0.6715. All 11 semantic conditions record 32 optimiser updates per epoch for four epochs (128 each). The random and active arms use equal field counts but unequal pixel counts, and random exceeds active by 0.0095 Dice. Teacher consistency does not improve the dense reference; confident foreground pseudo-label fractions rise to only 0.00525 by epoch 4 and confident background fractions remain zero during pseudo-label use. These single-seed, fixed-update experiments do not establish an optimal label budget or observed annotation-time savings. The 100% dense arm has the highest observed semantic Dice, not a prospectively selected deployment model.

**MIP03.07 — Recorded loss comparison and frozen held-out benchmark.** The recorded native Spleen source restoration and all 17 upstream weight loads complete. The four new configurations identify checkout `c6e3846`; their 48 history rows and 32 Validation rows are retained.

| Objective | Mean Validation Dice | Selected epoch | Raw threshold |
| --- | ---: | ---: | ---: |
| Dice | 0.5668 | 11 | 0.7 |
| Tversky | 0.2900 | 11 | 0.7 |
| Focal | 0.0938 | 1 | 0.4 |
| BCE + Dice + boundary | 0.2832 | 12 | 0.5 |

The recorded four-candidate run uses the original 41 case assignments, 12 epochs × 80 iterations, AdamW and CUDA AMP, distinct from NB05's FP32 condition. All six toy objectives have finite losses and gradients in the recorded notebook. Focal has zero fixed-threshold (0.5) mean Validation Dice throughout training; epoch 1 is the first tied checkpoint. Its final threshold-selected score is not the fixed-threshold curve.

| Candidate | Clean Test Dice | Contrast-noise Dice | Clean native Dice |
| --- | ---: | ---: | ---: |
| 01 Watershed | 0.0309 | 0.0300 | 0.0308 |
| 02 FCN | 0.5198 | 0.0029 | 0.5097 |
| 02 U-Net (reference) | 0.4231 | 0.0265 | 0.4193 |
| 02 U-Net no skip | 0.2614 | 0.1476 | 0.2594 |
| 03 U-Net | 0.3083 | 0.0000 | 0.3058 |
| 03 U-Net++ | 0.4451 | 0.0949 | 0.4391 |
| 03 U-Net++ no DS | 0.4291 | 0.0824 | 0.4194 |
| 03 ResUNet | 0.5395 | 0.2446 | 0.5278 |
| 03 Attention U-Net | 0.4164 | 0.1794 | 0.4138 |
| 03 ResUNet++ | 0.5356 | 0.1535 | 0.5307 |
| 03 ResUNet++ no ASPP | 0.4980 | 0.0915 | 0.4893 |
| 04 2D U-Net | 0.0000 | 0.0000 | 0.0000 |
| 04 2.5D U-Net | 0.1731 | 0.1413 | 0.1726 |
| 04 3D U-Net | 0.2275 | 0.0000 | 0.2258 |
| 05 CNN reference | 0.1481 | 0.0535 | 0.1470 |
| 05 UNETR | 0.1985 | 0.0041 | 0.1942 |
| 05 Swin UNETR | 0.3562 | 0.0000 | 0.3470 |
| 05 Hybrid3D | 0.0782 | 0.0466 | 0.0770 |
| 07 Dice loss | 0.5575 | 0.1748 | 0.5476 |
| 07 Tversky | 0.2546 | 0.1784 | 0.2528 |
| 07 Focal | 0.0775 | 0.0106 | 0.0768 |
| 07 Boundary | 0.2420 | 0.0418 | 0.2388 |

All 21 neural candidates and the Validation-selected Watershed comparator have eight case rows in each condition (352 total), matching the reserved manifest. The 02_unet baseline remains predefined. Dice loss gives the highest observed clean mean (0.5575), while ResUNet has the highest observed perturbed mean (0.2446); neither is selected retrospectively on Test. ResUNet++ has the fewest clean failures among the prior models (3/8); Dice loss has 2/8. Every neural candidate fails on all eight perturbed cases at the prespecified Dice < 0.6 rule. The 2D U-Net has empty masks on all clean and perturbed cases, so surface errors and precision are undefined. Clean Dice loss minus the reference is 0.1344 (exploratory 95% paired group-bootstrap interval 0.0515–0.2328; eight pairs/groups); ResUNet minus reference is 0.1165 (0.0417–0.2067). These intervals are conditional on fitted models, unadjusted for multiple comparisons and not independent clinical validation.

Temperature scaling does not change the raw-threshold masks. For example, clean 2D U-Net Brier decreases from 0.03732 to 0.00348 and ECE from 0.18192 to 0.00184 although all masks are empty. Clean Dice-loss ECE increases from 0.00285 to 0.00605 despite lower Brier. Low calibration error can reflect the predominance of background voxels; it does not establish useful segmentation. The reference U-Net has seven clean failures, six silent; eight stressed failures, all silent. Dice loss has two clean failures, both silent. Failure AUROC/AUPRC are undefined where only one failure class occurs, including every stressed neural candidate. The risk–coverage figure uses four named clean candidates and eight cases per curve; non-monotonic error and low-entropy failures limit selective prediction.

See [case rows](https://github.com/RezaSaadatyar/Medical-Image-Processing/blob/cd3616f20694659f85b2e5f076ca30151b80837a/medical_image_segmentation/pytorch/output/historical/07_test_metrics.csv), [frozen candidates](https://github.com/RezaSaadatyar/Medical-Image-Processing/blob/cd3616f20694659f85b2e5f076ca30151b80837a/medical_image_segmentation/pytorch/output/historical/07_frozen_benchmark.json), [paired differences](https://github.com/RezaSaadatyar/Medical-Image-Processing/blob/cd3616f20694659f85b2e5f076ca30151b80837a/medical_image_segmentation/pytorch/output/historical/07_paired_dice_intervals.csv), [calibrators](https://github.com/RezaSaadatyar/Medical-Image-Processing/blob/cd3616f20694659f85b2e5f076ca30151b80837a/medical_image_segmentation/pytorch/output/historical/07_validation_calibrators.csv) and [failure counts](https://github.com/RezaSaadatyar/Medical-Image-Processing/blob/cd3616f20694659f85b2e5f076ca30151b80837a/medical_image_segmentation/pytorch/output/historical/07_failure_summary.csv).

**Independent Lung arm.** The independent Task06 Lung manifest contains 63 labelled volumes (37 Train, 13 Validation, 13 Test). The 12-epoch training history has decreasing loss (1.2681 to 0.9345) but zero mean fixed-threshold Validation Dice at every epoch. The 13 native Test masks are all empty, with Dice 0, no matched or false-positive components and 38 missed annotated components (25 ≤1 mL, 8 in 1–10 mL and 5 >10 mL). HD95, ASSD and precision are undefined, not zero; mean absolute volume error is 32.53 mL. The component sensitivity plot has zero-height bars in every stratum: it is a recorded complete detection failure, not missing data. The 13 Validation reference round trips have mean Dice 0.8687 and mean HD95 1.74 mm; their mean case-level component sensitivity is 0.6170, quantifying geometry-related loss separately from model failure. All 13 Test reference masks contain tumour foreground. This arm provides no estimate of the false-positive case rate on tumour-free scans. Do not tune the model after seeing this Test result and present the same Test as an untouched evaluation. Official nnU-Net, pretrained Cellpose and optional AMOS22 were not executed. See [native case metrics](https://github.com/RezaSaadatyar/Medical-Image-Processing/blob/cd3616f20694659f85b2e5f076ca30151b80837a/medical_image_segmentation/pytorch/output/historical/07_lung_native_case_metrics.csv), [component rows](https://github.com/RezaSaadatyar/Medical-Image-Processing/blob/cd3616f20694659f85b2e5f076ca30151b80837a/medical_image_segmentation/pytorch/output/historical/07_lung_native_lesion_components.csv) and [size summary](https://github.com/RezaSaadatyar/Medical-Image-Processing/blob/cd3616f20694659f85b2e5f076ca30151b80837a/medical_image_segmentation/pytorch/output/historical/07_lung_component_size_summary.csv).

## 7. Robustness, Uncertainty and Additional Analyses

Stage 07 applies a seeded contrast/noise perturbation to the same held-out cases; this is controlled stress, not observed site or scanner shift. Scalar temperature is fitted by minimising binary NLL on Validation logits and a bounded equal-size sample per case. Brier and fixed-bin ECE describe raw and calibrated probabilities. Segmentation masks retain the previously selected raw threshold. Entropy is summarised by the 95th percentile within each volume; alarms use Validation p80. Failure is a predeclared teaching proxy (Dice below 0.6), not a clinical threshold. AUROC/AUPRC require both failure classes. Risk–coverage and silent-failure counts expose uncertainty limitations. Connected components and Euler characteristic describe topology. NB07 independently trains a 3D U-Net on Task06 Lung, reprojects hard masks to native coordinates, and matches six-connected components of annotated tumour masks at IoU ≥ 0.1. Report missed and false-positive components, case-wise overlap and volume, and component sensitivity by physical size (≤1, 1–10, >10 mL). The masks do not encode distinct clinical lesion identities. AMOS22 external transfer reuses the frozen spleen checkpoint and raw threshold without adaptation, excludes exact decoded overlaps and does not establish patient-level independence.

Paired bootstrap intervals average case differences within exact-image groups, then resample groups rather than voxels, conditional on trained models, with 2,000 draws. Report case-pair and group counts. Held-out prepared-volume inference time excludes checkpoint loading, native reprojection and metrics; CUDA peak allocated memory is measured with synchronisation, including resident model and tensors. CPU-based classical baselines have no CUDA memory measurement. Small cohorts, multiple comparisons, selection effects and limited repetitions restrict interpretation. Clinical generalisation, site shift, true reader disagreement and independent lesion-level validation remain unestablished.

## 8. Current Outputs and Reproducibility

The current notebook source follows the MIP02 NB02 structural standard with task-specific adaptations: independent editable candidate cells, shared model summary, callbacks and history plots, case-level Validation selection and held-out reports aligned with recorded development metrics. Current records retain the actual candidate configuration and selected checkpoint identity; independent microscopy fits also retain their label budget and active-acquisition parent identity. No historical result is substituted for a missing current output. The Spleen comparison, BBBC038 fields and Lung arm remain separate scientific protocols.

Run [the seven notebooks](code/notebooks/) in order with the [study guide](README.md#4-running-and-reviewing-the-study). The shared setup, plotting, device, stage output restore and ZIP utilities are reused without duplicated core files. Stage 06 is independent. Data manifests and model configurations make the provenance explicit. Preserve an authorised checkout revision and the matching environment for final runs; the shared sync mechanism is not a substitute for a pinned experimental revision.

**Independent checks on the saved results.** Using the study code at `344831c`, PyTorch 2.8.0 (CPU) and MONAI 1.5.2, a separate inference run reproduced all 48 classical working-grid Validation Dice values and all 17 upstream neural Dice values on the first Validation volume (`spleen_14`) to the reported precision. For the predefined `02_unet` reference, voxel confusion counts matched the archived counts on all eight Test volumes under both clean and contrast-noise conditions. Repeating microscopy Watershed on the 134 Test fields reproduced every field’s matched, missed and false-positive object counts. The other neural scores and the independent Lung arm are reported from their recorded experiments.

| Stage | Main generated artefacts (after execution) |
| --- | --- |
| 01 | Case manifest with exact-image groups, protocol CSV, geometry QC, 01_annotation_sensitivity.csv, 01_validation_native_roundtrip.csv for MSD, classical Validation metrics, example figures |
| 02–05 | Model configurations, histories, Validation metrics (including secondary native-grid MSD columns), learning curves and predictions/examples |
| 06 | Field manifest, radial/weak histories, annotation budgets, acquisition assignments, independent instance and weak Test metrics |
| 07 | Frozen benchmark CSV, Test metrics including optional native-grid columns and inference resources, calibration bins and calibrators, failure/risk–coverage tables, paired intervals, synthetic component metrics only in an explicit smoke run, QC mask index, independent 07_lung_* native case/component outputs, optional 07_nnunet_* and 07_external_amos_* tables |

Local files are flat and stage-prefixed in `output/`. The local cache under `data/processed/mip03/<profile>/` contains source arrays and validation/QC masks. Per-candidate checkpoints live in `pytorch/checkpoints/`. Keep resume states private. The four stage-07 spleen loss checkpoints and the separate Lung checkpoint are generated during training and are absent from the tracked weight collection. Their tables can be inspected directly. Repeating their inference requires the matching runtime checkpoints, or a new fit reported as a separate run. The 17 recorded MSD stage-02–05 weights are tracked separately in [output/model_weights/](https://github.com/RezaSaadatyar/Medical-Image-Processing/tree/cd3616f20694659f85b2e5f076ca30151b80837a/medical_image_segmentation/pytorch/output/historical/model_weights/); NB07 restores them to the local MSD cache and checks for conflicting local files before loading. Other profiles require matching checkpoints from permitted persistent storage or their producing stages. QC exports include model/source, case ID, working-grid affine, threshold and uncertainty metadata; reference-dependent topology disagreement is an audit signal, not a prospective inference flag.

## 9. Discussion, Limitations and Future Work

All seven core notebooks have recorded outputs, including the independent microscopy and final held-out experiments. The severe stress failures, incomplete entropy-based failure detection and complete Lung segmentation failure preclude clinical readiness. Optional nnU-Net, Cellpose and AMOS22 were not executed. Synthetic objects are not patients; BBBC field separation, even with exact-image grouping, does not establish donor independence. Microscopy fields retain their native resolution; patch-boundary effects, finite radial cap, variable staining and pretrained data overlap remain limitations; a single spleen task does not represent all segmentation problems. Resampling can suppress small structures; the primary physical distances describe the working grid, and native-grid reprojection scores do not restore lost resolution. Compact models and brief training budgets may underfit. Model and library compatibility, GPU memory, source metadata and optional package routes require runtime checks. Pretrained Cellpose introduces different training provenance; its results must be interpreted separately. Official StarDist and promptable medical foundation models are not executed by this programme. Real tumour-component scoring is distinct from independent clinical lesion identification. Physical annotation perturbations at 2 and 5 mm quantify sensitivity, not observed inter-reader agreement. The AMOS22 route requires verified CT/label pairs and source-specific permissions; true patient independence and actual reader-repeat data remain unverified. No prospective or clinical claims are justified.

### Scientific references

- [Ronneberger et al., U-Net (2015)](https://arxiv.org/abs/1505.04597)
- [Zhou et al., UNet++](https://arxiv.org/abs/1807.10165)
- [Oktay et al., Attention U-Net](https://arxiv.org/abs/1804.03999)
- [Jha et al., ResUNet++](https://arxiv.org/abs/1911.07067)
- [Isensee et al., nnU-Net](https://doi.org/10.1038/s41592-020-01008-z); [official v2 implementation](https://github.com/MIC-DKFZ/nnUNet)
- [Hatamizadeh et al., UNETR](https://arxiv.org/abs/2103.10504); [Swin UNETR](https://arxiv.org/abs/2201.01266)
- [Schmidt et al., StarDist](https://arxiv.org/abs/1806.03535); [official StarDist](https://github.com/stardist/stardist)
- [Stringer et al., Cellpose](https://doi.org/10.1038/s41592-020-01018-x); [Cellpose v3 documentation](https://cellpose.readthedocs.io/en/v3.1.1.1/)
- [Tarvainen and Valpola, Mean Teacher](https://arxiv.org/abs/1703.01780)
- [Kervadec et al., Boundary loss](https://arxiv.org/abs/1812.07032)
- [Guo et al., Calibration of modern neural networks](https://proceedings.mlr.press/v70/guo17a.html)
- [MONAI documentation](https://monai.readthedocs.io/en/1.5.2/)

References motivate the methods; published performance figures are not reproduced or claimed.

