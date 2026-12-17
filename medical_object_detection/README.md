# Medical Object Detection and Localisation

![Scientific study workflow](images/study_overview.svg)

*Figure 1. Conceptual learning progression and independent experimental branches. The diagram does not report measured results.*

The V9 study develops object localisation from classical geometry and image descriptors to two-stage, one-stage and query-based detectors, followed by independent point and volumetric localisation and governed evaluation. It is an educational and reproducible research implementation, not a clinical diagnostic system.

**Status:** Five notebooks and supporting modules are implemented and checked with synthetic inputs on CPU. Notebook 04 has a recorded run at its default study settings. The Kvasir-SEG benchmark and original-data external-volume runs are pending.

**Detailed scientific protocol:** [Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md).

## 1. Dataset and Experimental Protocol

The common 2D benchmark uses the official [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) release, reported by its authors to contain 1,000 polyp-containing endoscopy images with masks and boxes. The count is a source claim until acquisition and QC are executed. Official supplied boxes are the detection references; mask-derived union and component boxes support annotation QC, not additional independently verified targets. Exact decoded RGB image groups remain intact in a seeded 70/15/15 Training/Validation/Test split. Patient and procedure identifiers are unavailable in the selected source fields; near-duplicate and patient dependence cannot be excluded. The common grid is 384 × 384 RGB, with explicit anisotropic scaling. Test is reserved for final evaluation.

Notebook 04 separately generates known-reference 2D landmarks, anisotropic 3D anatomical-style phantoms and sparse rare-particle phantoms. It provides optional readers for authorised [VerSe](https://github.com/anjany/verse) NIfTI CT/mask cases and [CryoET Data Portal](https://cryoetdataportal.czscience.com/) point-annotated tomogram crops. These sources are not automatically downloaded; verify release terms, crop provenance, coordinate frame and completeness before preparing a local manifest. Notebook 05 also provides independent synthetic negative-frame, rarity and gaze-supervision controls. None are substitutes for an independent clinical cohort.

## 2. Experimental Programme

| Stage | Notebook | Main topics | Figure |
| --- | --- | --- | --- |
| 01 | [Object Detection Foundations and Classical Localisation Methods](code/notebooks/01_detection_foundations_and_classical_localisation.ipynb) | Box geometry, IoU, NMS, masks, grouped manifest, HOG and classical localisation | [SVG](images/01_detection_foundations_and_classical_localisation.svg) |
| 02 | [Two-stage and Region-based Object Detection](code/notebooks/02_two_stage_and_region_based_detection.ipynb) | R-CNN family, ROI Pooling/Align, FPN, RPN and proposal recall | [SVG](images/02_two_stage_and_region_based_detection.svg) · [Faster R-CNN with a MobileNetV3 feature pyramid](images/02_faster_rcnn_architecture.svg) |
| 03 | [One-stage and Transformer-based Detection](code/notebooks/03_one_stage_and_transformer_detection.ipynb) | SSD300, RetinaNet, YOLO11n, DETR, focal loss and Hungarian matching | [SVG](images/03_one_stage_and_transformer_detection.svg) · [DETR object queries and set prediction](images/03_detr_architecture.svg) · [Dense one-stage detection models](images/03_dense_detector_architectures.svg) |
| 04 | [Anatomical Landmarks, Keypoints and Volumetric Object Detection](code/notebooks/04_landmarks_keypoints_and_volumetric_detection.ipynb) | Heatmaps, direct coordinates, physical geometry, 3D templates and rare particles | [SVG](images/04_landmarks_keypoints_and_volumetric_detection.svg) · [Heatmap and coordinate landmark networks](images/04_landmark_model_architectures.svg) |
| 05 | [Small-object Detection, Robustness and Comparative Evaluation](code/notebooks/05_small_object_robustness_and_comparative_evaluation.ipynb) | Frozen comparison, AP, PR/FROC, tiled inference, errors, shift, gaze controls and governed export | [SVG](images/05_small_object_robustness_and_comparative_evaluation.svg) |

The ranked 2D candidates are HOG, Faster R-CNN, SSD300, RetinaNet, YOLO11n and DETR. The primary model is selected by common Validation AP50:95, and operating thresholds by Validation lesion F1. Stage 04 is independent; 05 consumes only the compatible 01–03 2D artefacts, and generates its own synthetic controls. Tiling is an additional inference configuration, not another fitted architecture.

## 3. Main Results

Notebook 04 ran its three independent phantom experiments at the specified training budgets. The tables below describe their synthetic Test sets.

| Task | Test reference | Observed result | Evidence |
| --- | --- | --- | --- |
| Ordered 2D landmarks | 48 points in 24 phantoms | Mean error was 7.25 px for direct coordinates and 35.79 px for the heatmap model. PCK within 3 px was 16.7% and 0%, respectively. | [Landmark metrics](output/04_landmark_metrics.csv) |
| 3D anatomical phantoms | 32 targets in 16 volumes | Both the template and the neural heatmap detector matched 32/32 targets within 4 mm, with zero unmatched predictions. | [Anatomical metrics](output/04_anatomical_metrics.csv) |
| Sparse 3D particle phantoms | Nine targets in 16 volumes, including 10 empty volumes | The template matched 9/9 and the neural heatmap detector matched 8/9 within 24 Å, with zero unmatched predictions for either method. | [Particle metrics](output/04_rare_particle_metrics.csv) |

The [synthetic case manifest](output/04_spatial_manifest.csv) and [run settings](output/04_spatial_settings.json) record the splits, configuration and software. Kvasir-SEG model scores are pending. The workflow check for those 2D detectors used generated images and reduced training budgets.

## 4. Running and Reviewing the Study

Local kernels save ordinary files in `output/` without creating a ZIP. Colab uses temporary storage and exports one ZIP per notebook to `/content`. See [output locations and recovery](../NOTEBOOK_GUIDE.md#where-outputs-go).

### Configuration and resume

- Notebooks 02/03 use independent model cells with explicit architecture, native optimiser and loss, metrics, callbacks, training budget and precision. AP50:95 remains the checkpoint criterion for the custom detection loops. Train and Validation metrics cover the full development splits. The Torchvision Validation loss uses a no-gradient training-mode pass with normalisation and dropout frozen and RNG and buffers restored.
- Notebook 01 HOG is a batch estimator: its independent candidate cell exposes the classifier parameters and completed-artifact reuse. No fictitious epoch history is manufactured.
- Notebooks 04/05 expose each spatial model's channel widths, normalisation, dropout, objective, optimiser and training budget directly in its own cell. The portable models are in `python_modules/models/spatial.py`; the portable Torchvision builders are in `python_modules/models/detection.py`. Both are independent of study data. The default architecture and objective are unchanged. Coordinate error and PCK are pixel-grid metrics; volumetric Dice/IoU are voxel diagnostics, not lesion sensitivity or physical localization error. Native point-level metrics remain in the separate final evaluation. Gaze monitoring uses the primary channel only.
- Scientific explanations are organised in closed Markdown details with bold headings. Custom learning curves use the shared history function with one in-axes legend, compact title and selected-epoch marker; native YOLO retains its own metric channels. Validation previews default to first/last newly completed epochs. Test displays actual input/reference/prediction panels and comparable scalar metrics, without duplicating per-model metric bar charts. The held-out Test stage only uses frozen Validation selections. Detection has no meaningful pixel-level accuracy or specificity; use AP, precision, recall, F1 and FROC.
- Set `resume_training=True` with a compatible trusted latest checkpoint. Custom PyTorch loops restore model, optimiser, scaler, callback state, complete history and global and DataLoader RNG. `epochs` is the total planned count. Keep the runtime cache in persistent storage to retain both selected inference weights and resumable training state.
- YOLO uses its native trainer, native metrics and native callbacks. Every fresh run gets its own local directory and the resume record points to that directory. Use `resume_training=True` in the YOLO cell for a compatible interrupted native checkpoint that still contains optimizer state. Exact RNG recovery is unavailable for native YOLO.
- Validation exports from Notebooks 01–03 include a companion `.checkpoint.json` file with the digests of the predictions and fitted checkpoint. Notebook 05 checks the pair before choosing operating thresholds. Missing or mismatched current fit provenance is rejected; rerun the producing stage rather than substituting historical results. Current per-model Test records also retain inference settings. The metric profile is restored for each Test table; native detector loss components are explicitly unavailable under the frozen box-only scoring protocol.
- Defaults leave early stopping and scheduling disabled, and retain original training budgets. Additional full development-set inference at each epoch increases runtime. Changing model settings creates a different experiment; record them and regenerate upstream/downstream evidence.
Open [Notebook 01 in Colab](https://colab.research.google.com/github/RezaSaadatyar/Medical-Image-Processing/blob/main/medical_object_detection/code/notebooks/01_detection_foundations_and_classical_localisation.ipynb) or VS Code attached to Colab. Execute 01, 02, 03, 04 and 05 in learning order; 04 may also be executed independently. Use a compatible PyTorch/Torchvision pair; specialist dependencies are in [requirements.txt](requirements.txt). A GPU is recommended for neural fitting. The modest initial training budgets are educational configurations, not convergence guarantees.

In Colab the 2D cache defaults to `/content/medical_image_cache/kvasir_seg_detection_refactored/`. Set `MEDICAL_IMAGE_CACHE` before setup to use authorised persistent storage. The cache holds the source archive, prepared images, framework labels and pretrained weights. Locally, fitted models use `checkpoints/` with `runs/` for YOLO and `spatial/` for Notebook 04. Colab keeps its original cache paths. If Simula's server is temporarily unavailable, place an authorised copy of the same official archive at `kvasir-seg.zip` in this cache. Notebook 01 validates its decoded images, masks and supplied boxes before preparing the cohort.

After resetting Colab, restore the matching runtime cache, including the DETR configuration directory. Upload current ZIPs to `/content` before running consumers. Notebooks 02 and 03 can restore the Notebook 01 manifest. Notebook 05 can restore the required Notebook 01–03 prediction files, checkpoint metadata and YOLO history. The ZIPs contain flat, stage-prefixed outputs. Fitted weights and prepared data are recovered from the runtime cache. Use files from the same run.

For the final benchmark, record the checked-out Git revision and software versions. To hold the revision fixed across notebook cells, use `setup_environment` with `sync_mode="off"` for that run.

Notebook 04 uses synthetic data by default. Optional local external cases require `MIP04_EXTERNAL_VOLUME_MANIFEST`, a JSON list with the fields documented in its notebook and validated by the reader. No access restriction may be bypassed. Review source terms and avoid exporting identifiable information. For numerical regression checks, run `python -m unittest discover -s medical_object_detection/tests` from the repository root after installing the compatible requirements. These checks are not full notebook execution.

## 5. Files and Saved Outputs

| Location | Responsibility |
| --- | --- |
| [code/notebooks/](code/notebooks/) | Five scientific notebooks |
| [code/src/](code/src/) | Study-specific acquisition, geometry, modelling, spatial localisation and evaluation |
| [images/](images/) | Six editable conceptual SVGs |
| [tests/](tests/) | Offline synthetic numerical tests |
| `output/` | Named stage-prefixed JSON, CSV and PNG evidence generated during execution |

The shared repository core provides setup, synchronisation, device selection, plotting and stage packaging. The export retains source identifiers, coordinate frame, raw confidence, model and protocol provenance; missing clinical identifiers remain null. Do not treat an export as permission to transfer restricted data.

## 6. Interpretation and Scope

AP, proposal recall, PCK and physical-distance metrics answer distinct questions and cannot be pooled. On Kvasir-SEG, false positives per image are unmatched boxes within positive frames, not screening specificity. Perturbations and exact-group paired intervals describe limited conditional variability, not real-world clinical robustness. The 3D support boxes are geometrical proxies, not segmented anatomy. Synthetic rare-target and gaze experiments test methodology only; genuine external and clinical validation remain pending. Unequal model budgets and initialisations constrain architecture comparisons.

Data and third-party weights remain subject to their own terms. Kvasir-SEG is intended for research and education; seek appropriate permission for other uses. Ultralytics software/weights have separate [AGPL-3.0 or enterprise licensing](https://www.ultralytics.com/license). Do not redistribute third-party assets by default. See the [scientific document](RESEARCH_METHODS_AND_EVIDENCE.md) for references.

## Notebook run order and dependencies

Read the notebooks in the order below. For an individual notebook, run its shared setup cells first and restore the listed upstream artefacts from the matching run. Each independent model has its own method cell. Comparison cells require all of their named candidates.

| Notebook | Required upstream inputs | Main output or downstream use |
| --- | --- | --- |
| [01. Detection foundations and classical localisation](code/notebooks/01_detection_foundations_and_classical_localisation.ipynb) | None | 2D box manifest, fitted HOG artefact and Validation predictions |
| [02. Two-stage detection](code/notebooks/02_two_stage_and_region_based_detection.ipynb) | 01 · box manifest and prepared data | Faster R-CNN weights and Validation predictions with metric profile |
| [03. One-stage and transformer detection](code/notebooks/03_one_stage_and_transformer_detection.ipynb) | 01 · box manifest and prepared data | SSD, RetinaNet, YOLO and DETR weights and Validation predictions with metric profiles |
| [04. Landmarks and volumetric detection](code/notebooks/04_landmarks_keypoints_and_volumetric_detection.ipynb) | None for the synthetic 2D and 3D studies | Landmark and volume Test predictions and metrics |
| [05. Robustness and final comparison](code/notebooks/05_small_object_robustness_and_comparative_evaluation.ipynb) | 01–03 · box manifest, matching Validation predictions and fitted weights; gaze controls are independent | Frozen box Test and synthetic gaze Test reports |

### Training metrics in held-out reports

Notebook 05 inherits the live detector metric list and confidence threshold from the matching Validation prediction metadata. Its original operating points remain frozen on Validation. The spatial and gaze reports reuse their corresponding Validation objective and metric calculations. Native YOLO losses and fixed post-processing metrics remain in their own reports.
