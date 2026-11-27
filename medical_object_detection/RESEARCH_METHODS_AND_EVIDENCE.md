# Medical Object Detection and Localisation: Research Methods and Evidence

This document describes the implemented comparison of classical, region-based, dense and transformer-based detectors. The [module README](README.md) provides the learning and execution sequence. Original-data execution and recorded results are pending.

## 1. Research Objective and Scope

Investigate whether five configured detectors differ in their ability to localise polyps on held-out endoscopic frames. Establish interpretable teaching foundations before fitting deep models. The task is single-class bounding-box localisation conditional on the selected polyp-containing source collection, not a binary screening or patient diagnosis problem.

## 2. Data Sources, Cohort and Target Definitions

Kvasir-SEG supplies 1,000 published polyp images with corresponding masks and bounding-box JSON. The original boxes are the detection targets. The source archive is acquired directly from Simula and retained in runtime storage. The parser requires identical image and annotation key sets, matching dimensions, polyp labels and finite positive-area source boxes. Original source coordinates are interpreted as continuous xyxy edges as supplied. Annotation conventions and actual counts will be inspected on first execution; any inconsistent record stops preparation rather than being silently omitted.

The independent observational unit used for metrics is an image/annotated object, not a patient. Identical decoded RGB images of the same dimensions are grouped before splitting; no patient or procedure identifier is established. A 70/15/15 split over exact-image groups uses seed 17; image counts can differ slightly from target proportions because groups remain intact. Near-duplicate and patient overlap cannot be excluded.

## 3. Data Preparation and Representations

The same 384 × 384 RGB grid is used by all candidates; bilinear resizing scales x coordinates by 384/original width and y coordinates by 384/original height. This can alter aspect ratio and appearance; it is a deliberate baseline simplification. Source geometry and the scaled boxes are recorded in a single current manifest. YOLO reads resized PNGs and normalised xywh annotations; its training YAML names only Training and Validation. Torchvision receives unit-range tensors and absolute xyxy boxes. RetinaNet uses foreground class index 0, Faster R-CNN uses foreground index 1 with background class 0. DETR receives COCO xywh objects with category 0 and converts to the required model representation. Evaluation uses the common grid and a single COCO category ID 1.

## 4. Experimental Design and Evaluation

Training estimates fitted parameters. Validation selects the first highest common AP50:95 checkpoint for Faster R-CNN, RetinaNet and DETR; YOLO's built-in best checkpoint follows its own framework Validation fitness and is rescored using the common evaluator. HOG logistic learning uses a fixed recipe. The primary candidate is chosen across all five Validation prediction files by common AP50:95, ties resolved by the declared candidate order. For each model, the operating threshold maximises lesion F1 on Validation over the fixed grid in [detection_evaluation.py](code/src/detection_evaluation.py), favouring a higher threshold on ties. No model weights or thresholds are chosen from Test. Test is scored by restoring the saved fitted models.

COCO AP50:95, AP50, AP75 and AR100 use pycocotools on matched per-image detections with a 0.001 confidence floor and at most 100 detections per image. This is the AP of one foreground class, not an average over diseases. The implementation clips predicted boxes to the evaluation grid, drops degenerate boxes and retains scores in descending order. Model-native proposal generation and NMS differ; DETR uses set prediction without additional NMS. For threshold-dependent metrics, detections are greedily matched in descending confidence order to an unmatched reference box at IoU ≥ 0.50. Report lesion sensitivity, precision and unmatched detections per image. Precision is NaN when no detections remain. Fixed-grid PR and FROC-style curves are descriptive and do not substitute for COCO AP.

## 5. Methods, Models and Configurations

| Candidate | Configuration |
| --- | --- |
| HOG sliding window | Fixed search shapes 96 × 96, 192 × 192, 288 × 288, 192 × 96 and 96 × 192; half-window stride and border coverage; 64-pixel grayscale HOG, 9 orientations, 8 × 8 cells, 2 × 2 blocks; Training box positives and up to 12 sampled windows with IoU ≤ 0.10; StandardScaler + SGDClassifier logistic loss, alpha 0.0001, max_iter 40 |
| Faster R-CNN | COCO-pretrained MobileNetV3-Large 320 FPN; new ROI head for background and polyp; 6 epochs, batch 2, LR 0.0001 |
| RetinaNet | ImageNet-pretrained ResNet-50 backbone, randomly initialised detection head, sigmoid focal loss; 6 epochs, batch 2, LR 0.0001 |
| YOLO11n | Official v8.3.0 pretrained asset; 10 epochs, batch 8, AdamW LR0 0.001; fixed augmentation settings; framework best checkpoint |
| DETR | facebook/detr-resnet-50 pretrained model, new one-class head; 6 epochs, batch 2, LR 0.00001; actual upstream revision resolved and saved at acquisition |

The custom neural loops use AdamW, weight decay 0.0001 and gradient clipping at norm 1. Training time is recorded per epoch (excluding Validation inference). Seed 17 is used; complete hardware-level determinism is not guaranteed. The source image is not randomly augmented in the custom loops. Classical template matching using an annotation crop from the same Training frame and connected intensity components are illustrative demonstrations, not independent detector results. These practical pipelines do not match parameter counts, pretrained data or optimisation budgets.

## 6. Results and Comparative Analysis

No recorded original-data results exist. Stage 02 and 03 will save complete Validation predictions, histories and metrics. Stage 04 will record frozen selection, Test predictions and common metrics. No outcome or superiority is asserted.

## 7. Robustness, Uncertainty and Additional Analyses

Use the Validation-selected primary candidate to score brightness multiplier 0.65 and Gaussian blur radius 2 on the prepared Test images. Preserve the operating threshold and compare paired image predictions against the same references. Report per-image TP, FP and FN; visual inspection uses a fixed sample. The positive-frame FROC-style curve varies a fixed confidence grid without choosing a threshold on Test. It does not estimate screening specificity, false alarm rates on normal examinations or clinical referral utility. Patient-level confidence intervals cannot be obtained from unlinked frame identifiers. No formal superiority claim follows from a single split/seed.

## 8. Current Outputs and Reproducibility

| Stage | Outputs created during execution |
| --- | --- |
| 01 | Current manifest and source geometry, split support, development box-size summaries, synthetic coordinate and NMS plots, software versions |
| 02 | HOG Training support, two Validation prediction JSONs, Faster R-CNN history, common Validation metrics, curves and versions |
| 03 | Three Validation prediction JSONs, RetinaNet/YOLO/DETR histories, actual DETR source revision, common metrics, plots and versions |
| 04 | Validation selection and thresholds, five held-out prediction JSONs, COCO and threshold metrics, PR/FROC-style curves, per-image errors, fixed perturbation predictions/metrics, versions |

Data, prepared images, pretrained weights and checkpoints stay in the runtime cache documented in the [README](README.md). Subsequent notebooks use the named current manifest and prediction files, not historical or newest-file discovery. Locally trained joblib and YOLO checkpoints must come from trusted storage. No dataset or trained weights are included in Git. The added synthetic tests have not yet been executed. No independent reproducibility or completed Colab run is claimed.

## 9. Discussion, Limitations and Future Work

Single-source positive-frame data, possible patient/procedure dependencies, anisotropic resizing and unequal practical model configurations limit generalisability. A later research study could introduce a verified independent dataset with negative frames, patient/procedure-aware splits, lesion-size strata, more rigorous pretrained adaptation comparisons and uncertainty analyses. First establish the current implementation and inspect actual failures; do not use the existing Test to tune these extensions.

**Sources and further reading:** Jha et al., *Kvasir-SEG: A Segmented Polyp Dataset*, [dataset paper](https://doi.org/10.1007/978-3-030-37734-2_37) and [official data and terms](https://datasets.simula.no/kvasir-seg/); [Torchvision object detection](https://docs.pytorch.org/vision/stable/models.html), [Faster R-CNN](https://arxiv.org/abs/1506.01497), [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002), [YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/), [Ultralytics licensing](https://www.ultralytics.com/license), [DETR paper](https://arxiv.org/abs/2005.12872), [DETR model card](https://huggingface.co/facebook/detr-resnet-50), and [COCO detection evaluation](https://cocodataset.org/#detection-eval). Third-party data and weights retain their respective terms. Kvasir-SEG is for research and educational use; commercial use requires the relevant permissions. Do not redistribute source images or weights by default.
