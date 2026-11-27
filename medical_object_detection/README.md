# Medical Object Detection and Localisation

![Conceptual study workflow](images/study_overview.svg)

*Figure 1. Planned progression from box geometry to classical, convolutional and transformer detection. The diagram is schematic, not measured performance.*

This module introduces object detection through gastrointestinal polyp localisation. It links image features from Medical Imaging Foundations and Classification to increasingly advanced detectors, then evaluates the fitted candidates with the same box-matching protocol.

**Status:** Four notebooks and supporting methods implemented; original-data Colab execution, dependency smoke tests and empirical results pending.

**Detailed methods and evidence:** [RESEARCH_METHODS_AND_EVIDENCE.md](RESEARCH_METHODS_AND_EVIDENCE.md).

## 1. Dataset and Experimental Protocol

Use the official [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) release, described by the authors as 1,000 polyp-containing endoscopy images and corresponding masks/boxes (approximately 46 MB archive). These are published source properties, not independently observed counts in this implementation. The supplied bounding boxes are used, not boxes reconstructed from masks. Notebook 01 verifies image identities, dimensions, class and coordinates.

A seeded 70/15/15 partition groups exact identical decoded RGB images to prevent those copies crossing splits. No patient or procedure identity is available in the chosen release fields; near-duplicate or procedure-level dependence may remain. This is a single-source held-out image-level comparison on positive frames, not clinical screening, external validation or patient-level diagnosis. Every candidate receives the same prepared 384 × 384 RGB image grid. Anisotropic resizing is an explicit simplification.

## 2. Experimental Programme

| Stage | Notebook | Main topics |
| --- | --- | --- |
| 01 | [Detection foundations and data protocol](code/notebooks/01_detection_foundations_and_data_protocol.ipynb) | Bounding boxes, coordinate conversions, IoU, NMS, acquisition, annotation checks and partitions |
| 02 | [Classical and region-based detection](code/notebooks/02_classical_and_region_based_detection.ipynb) | Assisted template matching, intensity blobs, HOG sliding windows and Faster R-CNN |
| 03 | [Single-stage and transformer detection](code/notebooks/03_single_stage_and_transformer_detection.ipynb) | RetinaNet, YOLO11n, DETR and common Validation evaluation |
| 04 | [Comparative evaluation and robustness](code/notebooks/04_comparative_evaluation_and_robustness.ipynb) | Validation-only selection, held-out detection, COCO AP, precision–recall, FROC-style curves, errors and perturbations |

The ranked candidate roster is HOG sliding window, Faster R-CNN, RetinaNet, YOLO11n and DETR. Template matching and intensity blobs are teaching demonstrations, not independently trained or ranked detectors. The primary candidate is selected by common Validation COCO AP50:95. Operating confidence thresholds are selected by Validation lesion F1 on a fixed grid and never retuned on Test.

## 3. Main Results

No original-data experiment has been executed for this version. Actual source counts, learning curves, predictions and performance will be reported from the saved evidence. Negative or mixed findings will be retained.

## 4. Running and Reviewing the Study

Open Notebook 01 in VS Code connected to Colab, or web Colab. Execute stages 01–04 in order. A GPU is strongly recommended for neural training and inference; the number of epochs is a modest initial budget rather than a convergence claim. The checkout uses sparse paths and the existing shared setup helper, avoiding checkout of large legacy segmentation assets. An existing sparse checkout is extended without deleting tracked local changes.

The official archive, prepared images, YOLO labels, pretrained weights, model checkpoints and framework runs stay in `/content/medical_image_cache/kvasir_seg_detection/`. Set `MEDICAL_IMAGE_CACHE` before setup to change the base directory, for example to an authorised mounted Drive. There is no requirement to download the dataset to your own computer. The first stage acquires the source and writes `01_manifest.json` into the study's `output/`. Subsequent stages require that manifest and the prepared runtime images; stage 04 additionally requires the five fitted artefacts and current Validation predictions. If a runtime resets, restore the cache and stage files or rerun the required producing notebooks. ZIP output packaging excludes runtime weights and original images.

The imports cell installs missing specialist packages. Use a compatible Colab torch/torchvision pair and restart the kernel if a package version must change after import. See [requirements.txt](requirements.txt). YOLO and DETR dependencies are only required in the relevant stages. The data download and full runtime dependencies have not been tested here. Any acquisition or schema failure must be resolved before fitting.

## 5. Files and Saved Outputs

| Location | Contents |
| --- | --- |
| [code/notebooks/](code/notebooks/) | Four sequential notebooks |
| [code/src/](code/src/) | Shared study configuration, data, classical and neural detectors, YOLO and evaluation |
| [images/](images/) | Five editable conceptual SVGs |
| [tests/](tests/) | Offline numerical smoke tests; no dataset acquisition |
| `output/` | Current stage-prefixed JSON, CSV and PNG files created at execution |

Medical source frames are displayed inline only. Do not commit raw images, model weights or unreviewed notebook outputs. The common evaluator uses one prediction record for every image, even if no boxes survive the confidence floor.

## 6. Interpretation and Scope

COCO AP and lesion-level matching measure localisation performance on the held-out positive frames. False positives per image are unmatched boxes in that collection and do not measure false alarms on disease-negative patients. The FROC-style curve is descriptive. Brightness and blur tests assess sensitivity to two fixed perturbations, not real-world robustness. Different architectures, initialisations, losses and optimisation budgets prevent attribution of differences solely to model family.

**Sources and further reading:** Jha et al., *Kvasir-SEG: A Segmented Polyp Dataset*, [dataset paper](https://doi.org/10.1007/978-3-030-37734-2_37) and [official data and terms](https://datasets.simula.no/kvasir-seg/); [Torchvision object detection](https://docs.pytorch.org/vision/stable/models.html), [Faster R-CNN](https://arxiv.org/abs/1506.01497), [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002), [YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/), [Ultralytics licensing](https://www.ultralytics.com/license), [DETR paper](https://arxiv.org/abs/2005.12872), [DETR model card](https://huggingface.co/facebook/detr-resnet-50), and [COCO detection evaluation](https://cocodataset.org/#detection-eval). Third-party data and weights retain their respective terms. Kvasir-SEG is for research and educational use; commercial use requires the relevant permissions. Do not redistribute source images or weights by default.
