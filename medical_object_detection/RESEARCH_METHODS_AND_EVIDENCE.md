# Medical Object Detection and Localisation: Research Methods and Evidence

This document describes the implemented comparison of classical, region-based, dense and transformer-based detectors. The [module README](README.md) provides the learning and execution sequence. The pipeline has been checked with synthetic inputs. The original-data benchmark is pending.

## 1. Research Objective and Scope

Investigate whether six configured detectors differ in their ability to localise polyps on held-out endoscopic frames. Establish interpretable teaching foundations before fitting deep models. The task is single-class bounding-box localisation conditional on the selected polyp-containing source collection, not a binary screening or patient diagnosis problem. Separate 2D and 3D spatial tasks investigate point localisation and volumetric candidate matching; independent rare-target and gaze controls are synthetic.

## 2. Data Sources, Cohort and Target Definitions

Kvasir-SEG supplies 1,000 published polyp images with corresponding masks and bounding-box JSON. The original boxes are the detection targets. Semantic-mask foreground is thresholded at 128 in decoded grayscale; connected components and union envelopes are audited against supplied boxes, not treated as independent lesion truth. The source archive is acquired directly from Simula and retained in runtime storage. The parser requires identical image and annotation key sets, matching dimensions, polyp labels and finite positive-area source boxes. Original source coordinates are interpreted as continuous xyxy edges as supplied. Annotation conventions and actual counts will be inspected on first execution; any inconsistent record stops preparation rather than being silently omitted.

The independent observational unit used for metrics is an image/annotated object, not a patient. Identical decoded RGB images of the same dimensions are grouped before splitting; no patient or procedure identifier is established. A 70/15/15 split over exact-image groups uses seed 17; image counts can differ slightly from target proportions because groups remain intact. Near-duplicate and patient overlap cannot be excluded.

## 3. Data Preparation and Representations

The same 384 × 384 RGB grid is used by all candidates; bilinear resizing scales x coordinates by 384/original width and y coordinates by 384/original height. This can alter aspect ratio and appearance; it is a deliberate baseline simplification. Source geometry and the scaled boxes are recorded in a single current manifest. YOLO reads resized PNGs and normalised xywh annotations; its training YAML names only Training and Validation. Torchvision receives unit-range tensors and absolute xyxy boxes. RetinaNet uses foreground class index 0, SSD300 and Faster R-CNN use foreground class index 1 with background class 0. DETR receives COCO xywh objects with category 0 and converts to the required model representation. Evaluation uses the common grid and a single COCO category ID 1.

## 4. Experimental Design and Evaluation

Training estimates fitted parameters. Validation selects the first highest common AP50:95 checkpoint for Faster R-CNN, SSD300, RetinaNet and DETR; YOLO's built-in best checkpoint follows its own framework Validation fitness and is rescored using the common evaluator. HOG logistic learning uses a fixed recipe. The primary candidate is chosen across all six Validation prediction files by common AP50:95, ties resolved by the declared candidate order. For each model, the operating threshold maximises lesion F1 on Validation over the fixed grid in [detection_evaluation.py](code/src/detection_evaluation.py), favouring a higher threshold on ties. No model weights or thresholds are chosen from Test. Test is scored by restoring the saved fitted models.

COCO AP50:95, AP50, AP75 and AR100 use pycocotools on matched per-image detections with a 0.001 confidence floor and at most 100 detections per image. This is the AP of one foreground class, not an average over diseases. The implementation clips predicted boxes to the evaluation grid, drops degenerate boxes and retains scores in descending order. Model-native proposal generation and NMS differ; DETR uses set prediction without additional NMS. For threshold-dependent metrics, detections are greedily matched in descending confidence order to an unmatched reference box at IoU ≥ 0.50. Report lesion sensitivity, precision and unmatched detections per image. Precision is NaN when no detections remain. Fixed-grid PR and FROC-style curves are descriptive and do not substitute for COCO AP.

## 5. Methods, Models and Configurations

| Candidate | Configuration |
| --- | --- |
| HOG sliding window | Fixed search shapes 96 × 96, 192 × 192, 288 × 288, 192 × 96 and 96 × 192; half-window stride and border coverage; 64-pixel grayscale HOG, 9 orientations, 8 × 8 cells, 2 × 2 blocks; Training box positives and up to 12 sampled windows with IoU ≤ 0.10; StandardScaler + SGDClassifier logistic loss, alpha 0.0001, max_iter 40 |
| Faster R-CNN | COCO-pretrained MobileNetV3-Large 320 FPN; new ROI head for background and polyp; 6 epochs, batch 2, LR 0.0001 |
| SSD300 | VGG16 ImageNet feature initialisation, new two-class SSD head, internal 300 × 300 grid with predictions remapped to common grid; 6 epochs, batch 1, LR 0.0001 |
| RetinaNet | ImageNet-pretrained ResNet-50 backbone, randomly initialised detection head, sigmoid focal loss; 6 epochs, batch 2, LR 0.0001 |
| YOLO11n | Official v8.3.0 pretrained asset; 10 epochs, batch 8, AdamW LR0 0.001; fixed augmentation settings; framework best checkpoint |
| DETR | facebook/detr-resnet-50 pretrained model, new one-class head; 6 epochs, batch 2, LR 0.00001; actual upstream revision resolved and saved at acquisition |

The custom neural loops use AdamW, weight decay 0.0001 and gradient clipping at norm 1. Training time is recorded per epoch (excluding Validation inference). Seed 17 is used; complete hardware-level determinism is not guaranteed. The source image is not randomly augmented in the custom loops. Classical template matching using an annotation crop from the same Training frame and connected intensity components are illustrative demonstrations, not independent detector results. These practical pipelines do not match parameter counts, pretrained data or optimisation budgets.

### 5.1 Geometry and proposal evidence

For boxes A and B, IoU is intersection area divided by union area. Half-open edges permit width = x2 − x1 and height = y2 − y1. Resizing scales each axis independently; horizontal reflection maps x1 to W − x2 and x2 to W − x1. A mask-derived union box encloses all foreground pixels; component boxes may represent disconnected fragments rather than distinct lesions. NMS iteratively keeps the highest scoring box and removes overlapping alternatives. The teaching anchor assignment distinguishes positive, negative and ignored anchors; Faster R-CNN native RPN evidence is obtained from its own matching and proposal logic. Proposal recall measures the fraction of references covered by at least one proposal at budgets 10, 50, 100 and 300 and IoU 0.50/0.75. It is distinct from final detection AP.

ROI Pooling quantises boundaries; ROI Align interpolates features at fractional locations. RPN objectness and regression produce candidate regions; the ROI classifier and regressor refine them. SSD evaluates default boxes across feature scales; RetinaNet focal loss suppresses easy examples; YOLO uses its native dense head and post-processing. DETR matches queries to reference objects with bipartite assignment and predicts an unordered set with a no-object category.

### 5.2 Independent point and volumetric tasks

The 48 × 48 2D phantom contains spatially separated bright and dark structures, with ordered reference coordinates. Separate seeds create 96 Training, 24 Validation and 24 Test cases. The convolutional heatmap baseline predicts two maps with weighted soft-target BCE; a direct coordinate model minimises MSE. A Gaussian target centred at p uses exp(−d²/(2σ²)) on the discrete grid. Heatmap peak decoding, local spread, Euclidean error, PCK at 3/5 pixels and orientation error are reported. Spread and peak score are not calibrated uncertainty.

Two independent 3D phantom tasks use 48/16/16 volumes, distinct seed families and 8-epoch heatmap fitting. The anatomical-style experiment uses spacing (0.8, 0.8, 2) mm and a 4 mm matching tolerance. The rare-particle experiment uses 8 Å isotropic spacing, a 24 Å tolerance, sparse targets, empty volumes and a Fourier missing-wedge proxy. Template correlation is the classical baseline. Match candidate peaks one-to-one in physical coordinates. For affine A and homogeneous voxel coordinate q, physical point = A q; use Euclidean distance after transformation, not raw voxel distance. Report sensitivity, unmatched detections per volume, matched distances and fixed-radius support-box IoU. Support boxes do not estimate lesion extent.

Optional authorised external case adapters provide a classical template baseline for VerSe CT/mask-derived class-agnostic centres and point-annotated cryo-ET crops. The source-specific geometry, grouping, annotation completeness, release and licence are checked through a declared manifest. External results cannot be pooled with phantoms or across incompatible units. Real-volume deep training and clinical validation are not established.

## 6. Results and Comparative Analysis

There are no recorded Kvasir-SEG benchmark results. In CPU workflow verification, a synthetic archive with the Kvasir-SEG file layout exercised acquisition parsing, preparation, fitting, Validation selection, frozen Test scoring and export. Neural detector training used one epoch, locally initialised weights and a compact local DETR configuration for that check. These settings verified data flow and model interfaces. They provide no estimates for the Kvasir-SEG comparison.

In a separate check, the official DETR-ResNet-50 checkpoint supplied all 528 matching tensors. The adapted polyp head, one optimisation step, Validation scoring and restoration of the fitted detector were exercised on generated frames. The restored and pre-export Validation predictions matched.

**Notebook 04 default synthetic run.** On 24 held-out 2D phantoms (48 reference points), the direct model had a mean error of 7.25 px and the heatmap model had a mean error of 35.79 px. PCK within 3 px was 16.7% and 0%, respectively. The results describe the observed failures under these fixed configurations and a single seed. See the [2D metrics](output/04_landmark_metrics.csv).

On the 16 anatomical-style volumes, both the template and heatmap detector matched 32/32 targets within 4 mm, with zero unmatched predictions for either method. On the separate 16 rare-particle volumes, including 10 zero-target volumes, the template matched 9/9 targets and the neural heatmap detector matched 8/9 within 24 Å. Neither produced unmatched predictions at its Validation-selected operating point. These outcomes are conditional on the known generators, physical tolerance and frozen thresholds. See the [anatomical metrics](output/04_anatomical_metrics.csv) and [particle metrics](output/04_rare_particle_metrics.csv).

## 7. Robustness, Uncertainty and Additional Analyses

Use the Validation-selected primary candidate to score brightness multiplier 0.65 and Gaussian blur radius 2 on the prepared Test images. Preserve the operating threshold and compare paired image predictions against the same references. Report per-image TP, FP and FN; visual inspection uses a fixed sample. The positive-frame FROC-style curve varies a fixed confidence grid without choosing a threshold on Test. It does not estimate screening specificity, false alarm rates on normal examinations or clinical referral utility. Patient-level confidence intervals cannot be obtained from unlinked frame identifiers. No formal superiority claim follows from a single split/seed.

### 7.1 Size, tiling and paired analysis

Reference areas relative to the prepared grid are partitioned into ≤1%, >1–10% and >10%; these are teaching bins, not clinical sizes. A fixed tile size of 192 pixels with overlap 48 covers the shared 384-pixel grid. Local predictions are rescaled to the tile, translated to global coordinates and globally suppressed. The primary model and separate tiled threshold are selected only on Validation. Tiled inference is not additional training and does not recover native acquisition detail. Error tables distinguish matched references, missed targets, duplicate predictions, localisation errors and unmatched candidates. Annotation incompleteness constrains interpretation; a missed box is not a confirmed missed diagnosis.

Paired percentile bootstrap intervals use exact decoded-image groups and preserve paired predictions. They are conditional on fitted weights and the chosen split; they are not patient-cluster or retraining uncertainty. Runtime and peak allocated CUDA memory are recorded with explicit scope.

### 7.2 Independent synthetic controls

A noisy image generator with known small targets and true empty references provides a difference-of-Gaussians detector baseline. A frozen Validation threshold is tested under controlled prevalence/noise shift. An independent ordered-landmark phantom experiment compares no-gaze, noisy aligned gaze, shuffled gaze and random gaze auxiliary supervision. The primary label task, seed and budget are unchanged. The primary Validation loss selects the checkpoint and Test has no gaze input. Gaze is a weak behavioural proxy, not ground truth. These synthetic controls do not establish clinical rare-lesion or gaze-guided detection performance.

## 8. Current Outputs and Reproducibility

The notebooks use independent experiment cells, collapsible scientific explanations, shared PyTorch callbacks, model summaries and learning curves. YOLO uses the native Ultralytics lifecycle. Current predictions are matched to their selected checkpoints before comparative evaluation. Test reporting reads the producing candidate's development metric profile and explicitly marks objectives that the frozen scorer cannot compute. Operating-point comparisons use thresholds frozen on Validation.

| Stage | Outputs created during execution |
| --- | --- |
| 01 | Current manifest, annotation/geometry QC, split support, fitted classical checkpoint, Validation predictions and metrics |
| 02 | Faster R-CNN Validation predictions, histories, RPN anchor assignment and proposal recall, localisation evidence |
| 03 | Four Validation prediction sets, model histories, PR, timing/memory, DETR revision and metrics |
| 04 | Separate phantom and optional authorised external task manifests, spatial metrics, reference/prediction records and figures |
| 05 | Frozen selection, six Test prediction sets plus tiled variant, AP/PR/FROC, size/error analysis, perturbations, paired intervals, synthetic rare/gaze controls and governed JSON export |

Data, prepared images and pretrained weights stay in the runtime cache. The [README](README.md) describes local and Colab checkpoint storage. In a fresh session, the named stage ZIPs restore the current manifest, prediction files and supporting metadata. The corresponding fitted weights and prepared data must be available in the matching runtime cache. Restore locally trained joblib and YOLO checkpoints from trusted storage. The governed JSON records source and prepared coordinates, raw scores, model identity, version and provenance. Unavailable patient and acquisition fields remain null. Cross-view stability describes prediction changes under the specified transforms.

The selected Notebook 04 tables come from a local CPU run at revision `d1b7423f9f1d0247c40c33d323f01a1efb5e2ad1`. The notebook's scientific cells ran with their specified case counts, seeds and training budgets. Local setup supplied the checkout and redirected stage outputs. The optional VerSe-format and cryo-ET-format readers were checked separately on generated fixtures. See the [recorded settings](output/04_spatial_settings.json) and [case manifest](output/04_spatial_manifest.csv).

## 9. Discussion, Limitations and Future Work

Single-source positive-frame data, possible patient/procedure dependencies, anisotropic resizing and unequal practical model configurations limit generalisability. A later research study could introduce a verified independent dataset with negative frames, patient/procedure-aware splits, native-resolution and clinically defined lesion-size strata, more rigorous pretrained adaptation comparisons and uncertainty analyses. First establish the current implementation and inspect actual failures; do not use the existing Test to tune these extensions.

**Sources and further reading:** Jha et al., *Kvasir-SEG: A Segmented Polyp Dataset*, [dataset paper](https://doi.org/10.1007/978-3-030-37734-2_37) and [official data and terms](https://datasets.simula.no/kvasir-seg/); [Torchvision object detection](https://docs.pytorch.org/vision/stable/models.html), [Faster R-CNN](https://arxiv.org/abs/1506.01497), [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002), [YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/), [Ultralytics licensing](https://www.ultralytics.com/license), [DETR paper](https://arxiv.org/abs/2005.12872), [DETR model card](https://huggingface.co/facebook/detr-resnet-50), and [COCO detection evaluation](https://cocodataset.org/#detection-eval). Third-party data and weights retain their respective terms. Kvasir-SEG is for research and educational use; commercial use requires the relevant permissions. Do not redistribute source images or weights by default.

Additional references: [R-CNN](https://arxiv.org/abs/1311.2524), [Fast R-CNN](https://arxiv.org/abs/1504.08083), [Feature Pyramid Networks](https://arxiv.org/abs/1612.03144), [Mask R-CNN / ROI Align](https://arxiv.org/abs/1703.06870), [SSD](https://arxiv.org/abs/1512.02325), [VerSe source and annotations](https://github.com/anjany/verse), and [CryoET Data Portal](https://cryoetdataportal.czscience.com/). Check the particular source and annotation release before using real volumes.

