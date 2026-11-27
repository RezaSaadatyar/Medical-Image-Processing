# Medical Image Processing

A research and learning programme in medical imaging, from image formation and classical computer vision to segmentation and image classification. Each module combines explanatory notebooks, reusable code and evidence-based evaluation.

## Research and learning modules

| Study | Current status | Start here |
| --- | --- | --- |
| 01 · Medical Imaging Foundations | Four teaching notebooks implemented; Colab execution pending | [Module README](medical_imaging_foundations/README.md) · [Methods and evidence](medical_imaging_foundations/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](medical_imaging_foundations/images/study_overview.svg) |
| 02 · Medical Image Classification | Six PathMNIST candidates from class prior and HOG/colour to CNN, ResNet-18, ViT and DINOv2; Colab execution pending | [Study README](medical_image_classification/README.md) · [Research methods](medical_image_classification/RESEARCH_METHODS_AND_EVIDENCE.md) · [Study workflow](medical_image_classification/images/study_overview.svg) |
| 03 · Medical Image Segmentation | Existing U-Net-family notebooks, datasets and model artefacts preserved; portable migration pending | [Study README](medical_image_segmentation/README.md) · [Research methods](medical_image_segmentation/RESEARCH_METHODS_AND_EVIDENCE.md) |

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
├── python_modules/core/          # Shared research utilities
├── requirements.txt              # Classification environment
└── LICENSE
```

## Getting started

Start with [Medical Imaging Foundations Notebook 01](medical_imaging_foundations/code/notebooks/01_imaging_modalities_and_data_formats.ipynb) to learn the fundamentals. For new classification work, open [Notebook 01](medical_image_classification/code/notebooks/01_data_inspection_and_protocol.ipynb) in Colab or VS Code connected to Colab. The sparse checkout avoids downloading existing large segmentation assets. PathMNIST and new checkpoints are cached in the Colab runtime, not Git. Follow the classification README for storage and execution guidance. Existing TensorFlow/Keras segmentation notebooks retain their original paths and environment.

Repository code licence: [LICENSE](LICENSE). Dataset and pretrained model terms are separate.
