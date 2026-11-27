# Medical Image Processing

A research and learning programme in medical imaging, from image formation and classical computer vision to segmentation, classification, object detection, registration, volumetric analysis, temporal imaging and computational pathology. Each module combines explanatory notebooks, reusable code and evidence-based evaluation.

## Research and learning modules

| Study | Current status | Start here |
| --- | --- | --- |
| 01 · Medical Imaging Foundations | Four teaching notebooks implemented; Colab execution pending | [Module README](medical_imaging_foundations/README.md) · [Methods and evidence](medical_imaging_foundations/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](medical_imaging_foundations/images/study_overview.svg) |
| 02 · Medical Image Classification | Six PathMNIST candidates from class prior and HOG/colour to CNN, ResNet-18, ViT and DINOv2; Colab execution pending | [Study README](medical_image_classification/README.md) · [Research methods](medical_image_classification/RESEARCH_METHODS_AND_EVIDENCE.md) · [Study workflow](medical_image_classification/images/study_overview.svg) |
| 03 · Medical Image Segmentation | Existing U-Net-family notebooks, datasets and model artefacts preserved; portable migration pending | [Study README](medical_image_segmentation/README.md) · [Research methods](medical_image_segmentation/RESEARCH_METHODS_AND_EVIDENCE.md) |
| 04 · Medical Object Detection | Five Kvasir-SEG detectors from HOG sliding windows to Faster R-CNN, RetinaNet, YOLO11n and DETR; Colab execution pending | [Study README](medical_object_detection/README.md) · [Research methods](medical_object_detection/RESEARCH_METHODS_AND_EVIDENCE.md) · [Study workflow](medical_object_detection/images/study_overview.svg) |
| 05 · Medical Image Registration | Seven paired lung CT candidates from identity and classical optimisation to CNN and attention-based dense fields; Colab execution pending | [Study README](medical_image_registration/README.md) · [Research methods](medical_image_registration/RESEARCH_METHODS_AND_EVIDENCE.md) · [Study workflow](medical_image_registration/images/study_overview.svg) |
| 06 · Volumetric Medical Image Analysis | Four MSD spleen CT candidates comparing 2D, 2.5D, 3D U-Net and UNETR with native-grid metrics; Colab execution pending | [Study README](volumetric_medical_image_analysis/README.md) · [Research methods](volumetric_medical_image_analysis/RESEARCH_METHODS_AND_EVIDENCE.md) · [Study workflow](volumetric_medical_image_analysis/images/study_overview.svg) |
| 07 · Temporal and Longitudinal Medical Imaging | Eight CAMUS EF estimation candidates and separate synthetic irregular-visit forecasting; Colab execution pending | [Study README](temporal_and_longitudinal_medical_imaging/README.md) · [Research methods](temporal_and_longitudinal_medical_imaging/RESEARCH_METHODS_AND_EVIDENCE.md) · [Study workflow](temporal_and_longitudinal_medical_imaging/images/study_overview.svg) |
| 08 · Computational Pathology | Four patch classifiers and four controlled same-slide bag models; Colab execution pending | [Study README](computational_pathology/README.md) · [Research methods](computational_pathology/RESEARCH_METHODS_AND_EVIDENCE.md) · [Study workflow](computational_pathology/images/study_overview.svg) |
| 09 · Medical Vision Foundation Models | Six notebooks on SSL, few-shot probing, adaptation, cross-plane CT transfer and a pathology-pretrained encoder; Colab execution pending | [Study README](medical_vision_foundation_models/README.md) · [Methods and evidence](medical_vision_foundation_models/RESEARCH_METHODS_AND_EVIDENCE.md) |
| 10 · Trustworthy and Generalisable Medical Imaging AI | Calibration, selective prediction, OOD, robustness and subgroup audit; Colab execution pending | [Study README](trustworthy_medical_imaging_ai/README.md) · [Methods and evidence](trustworthy_medical_imaging_ai/RESEARCH_METHODS_AND_EVIDENCE.md) |

## Repository structure

```text
Medical-Image-Processing/
├── Code/                         # Existing segmentation notebooks and functions
├── Data/                         # Existing datasets (unchanged)
├── Image/                        # Existing segmentation assets
├── Results/                      # Existing models and training logs
├── medical_imaging_foundations/  # Modality, physics, classical methods and features
├── medical_image_segmentation/   # Study documentation and original README
├── medical_image_classification/
│   ├── README.md
│   ├── RESEARCH_METHODS_AND_EVIDENCE.md
│   ├── code/notebooks/
│   ├── code/src/
│   ├── images/
│   └── output/                   # Created on execution
├── medical_object_detection/     # Polyp localisation and detection evaluation
├── medical_image_registration/  # Physical geometry and paired CT alignment
├── volumetric_medical_image_analysis/  # Slice and volumetric CT segmentation
├── temporal_and_longitudinal_medical_imaging/  # Cine analysis and synthetic follow-up
├── computational_pathology/     # H&E patch analysis and controlled MIL
├── medical_vision_foundation_models/  # CT representation and transfer experiments
├── trustworthy_medical_imaging_ai/  # Confidence, referral, shift and subgroup evaluation
├── python_modules/core/          # Shared research utilities
├── requirements.txt              # Classification environment
└── LICENSE
```

## Getting started

Start with [Medical Imaging Foundations Notebook 01](medical_imaging_foundations/code/notebooks/01_imaging_modalities_and_data_formats.ipynb) to learn the fundamentals. For new classification work, open [Notebook 01](medical_image_classification/code/notebooks/01_data_inspection_and_protocol.ipynb) in Colab or VS Code connected to Colab. The sparse checkout avoids downloading existing large segmentation assets. PathMNIST and new checkpoints are cached in the Colab runtime, not Git. Follow the classification README for storage and execution guidance. For detection, start with [Medical Object Detection Notebook 01](medical_object_detection/code/notebooks/01_detection_foundations_and_data_protocol.ipynb); Kvasir-SEG images and checkpoints are cached only in the runtime. For registration, start with [Medical Image Registration Notebook 01](medical_image_registration/code/notebooks/01_registration_foundations_and_data_protocol.ipynb); paired CT and checkpoints stay in the runtime cache. For volumetric analysis, start with [Notebook 01](volumetric_medical_image_analysis/code/notebooks/01_volumetric_geometry_and_data_protocol.ipynb); the MSD source and checkpoints stay in the runtime cache. For temporal imaging, start with [Notebook 01](temporal_and_longitudinal_medical_imaging/code/notebooks/01_temporal_imaging_foundations_and_protocol.ipynb); review CAMUS terms and preserve the private runtime cache. For computational pathology, start with [Notebook 01](computational_pathology/code/notebooks/01_histopathology_foundations_and_data_protocol.ipynb); the labelled CAMELYON17-WILDS archive and selected files stay in the runtime. Existing TensorFlow/Keras segmentation notebooks retain their original paths and environment.

Repository code licence: [LICENSE](LICENSE). Dataset and pretrained model terms are separate.
