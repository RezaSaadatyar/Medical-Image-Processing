# Medical Image Processing

A research and learning programme in medical imaging, from first principles of image formation and classical computer vision to advanced recognition, registration, temporal imaging, inverse problems, reconstruction, quantitative imaging, scientific modelling, computational pathology, foundation models and trustworthy AI. The programme combines mathematical and biomedical foundations, explanatory notebooks, reusable Python code and task-specific scientific evaluation.

The programme comprises 12 studies and 77 planned notebooks. Begin with [Medical Imaging Foundations](medical_imaging_foundations/README.md), where seven notebooks use synthetic phantoms and analytical references to connect image formation, processing and quantitative evaluation.

## Research and learning programme

| ID | Study | Planned notebooks | Study materials | Study documentation |
| --- | --- | ---: | --- | --- |
| MIP01 | Medical Imaging Foundations | 7 | Seven notebooks and 83 outputs covering imaging physics, geometry, filtering, classical features and image quality. | [README](medical_imaging_foundations/README.md) · [Methods](medical_imaging_foundations/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](medical_imaging_foundations/images/study_overview.svg) |
| MIP02 | Medical Image Classification | 5 | Four notebooks; PathMNIST class prior, HOG/colour, CNN, ResNet-18, ViT and DINOv2 candidates. | [README](medical_image_classification/README.md) · [Methods](medical_image_classification/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](medical_image_classification/images/study_overview.svg) |
| MIP03 | Medical Image Segmentation | 7 | Nine original Keras notebooks and a study plan for PyTorch segmentation. | [README](medical_image_segmentation/README.md) · [Methods](medical_image_segmentation/RESEARCH_METHODS_AND_EVIDENCE.md) |
| MIP04 | Medical Object Detection & Landmark Localisation | 5 | Four notebooks; Kvasir-SEG HOG, Faster R-CNN, RetinaNet, YOLO11n and DETR candidates. | [README](medical_object_detection/README.md) · [Methods](medical_object_detection/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](medical_object_detection/images/study_overview.svg) |
| MIP05 | Medical Image Registration & Volumetric Analysis | 6 | Four notebooks; paired lung CT identity, classical optimisation, CNN and attention-based dense fields. | [README](medical_image_registration/README.md) · [Methods](medical_image_registration/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](medical_image_registration/images/study_overview.svg) |
| MIP06 | Temporal & Longitudinal Medical Imaging | 7 | Four notebooks; CAMUS EF candidates and separate synthetic irregular-visit forecasting. | [README](temporal_and_longitudinal_medical_imaging/README.md) · [Methods](temporal_and_longitudinal_medical_imaging/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](temporal_and_longitudinal_medical_imaging/images/study_overview.svg) |
| MIP07 | Computational Imaging, Reconstruction & Generative AI | 8 | Study outline and methods guide. | [README](computational_imaging_reconstruction/README.md) · [Methods](computational_imaging_reconstruction/RESEARCH_METHODS_AND_EVIDENCE.md) |
| MIP08 | Quantitative Medical Imaging & Physiological Analysis | 7 | Study outline and methods guide. | [README](quantitative_medical_imaging/README.md) · [Methods](quantitative_medical_imaging/RESEARCH_METHODS_AND_EVIDENCE.md) |
| MIP09 | Biophysical, Biomechanical & Scientific Modelling | 6 | Study outline and methods guide. | [README](biophysical_scientific_modelling/README.md) · [Methods](biophysical_scientific_modelling/RESEARCH_METHODS_AND_EVIDENCE.md) |
| MIP10 | Computational Pathology & Spatial Bioimaging | 7 | Four notebooks; patch classification and controlled same-slide bag models. | [README](computational_pathology/README.md) · [Methods](computational_pathology/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](computational_pathology/images/study_overview.svg) |
| MIP11 | Medical Vision Foundation Models | 6 | Six notebooks; SSL, few-shot probing, adaptation, cross-plane CT transfer and pathology-pretrained encoder. | [README](medical_vision_foundation_models/README.md) · [Methods](medical_vision_foundation_models/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](medical_vision_foundation_models/images/study_overview.svg) |
| MIP12 | Trustworthy & Explainable Medical Imaging AI | 6 | Five notebooks; calibration, selective prediction, OOD, robustness and subgroup audit. | [README](trustworthy_medical_imaging_ai/README.md) · [Methods](trustworthy_medical_imaging_ai/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](trustworthy_medical_imaging_ai/images/study_overview.svg) |

**Total: 12 active studies / 77 planned notebooks.** Learning begins with foundations; subsequent studies have task-specific dependencies rather than a mandatory single linear pipeline. Each study guide identifies its available notebooks and datasets.

## Preserved independent implementations

- The [original segmentation notebooks](Code/) are accompanied by [functions](Code/Functions/), an [original README](medical_image_segmentation/ORIGINAL_README.md), [illustrations](Image/), a [data inventory](data/README.md) and [training logs](Results/). The logs describe the original segmentation experiments.
- [Volumetric Medical Image Analysis](volumetric_medical_image_analysis/README.md) describes 2D, 2.5D, 3D U-Net and UNETR approaches to spleen CT segmentation with native-grid metrics. See the [methods](volumetric_medical_image_analysis/RESEARCH_METHODS_AND_EVIDENCE.md) and [workflow](volumetric_medical_image_analysis/images/study_overview.svg).
- Each study lists its dependencies. When reusing outputs, check the producing notebook, filenames and array conventions.

## Repository structure

```text
Medical-Image-Processing/
├── Code/                         # Original segmentation notebooks and functions
├── data/                         # Historical inventory and runtime data guidance
├── Image/                        # Original segmentation graphics
├── Results/                      # Historical training logs
├── python_modules/core/          # Shared setup, sync, device, plotting, ZIP helpers
├── medical_imaging_foundations/  # MIP01
├── medical_image_classification/  # MIP02
├── medical_image_segmentation/  # MIP03
├── medical_object_detection/  # MIP04
├── medical_image_registration/  # MIP05
├── temporal_and_longitudinal_medical_imaging/  # MIP06
├── computational_imaging_reconstruction/  # MIP07
├── quantitative_medical_imaging/  # MIP08
├── biophysical_scientific_modelling/  # MIP09
├── computational_pathology/  # MIP10
├── medical_vision_foundation_models/  # MIP11
├── trustworthy_medical_imaging_ai/  # MIP12
├── volumetric_medical_image_analysis/  # Independently preserved
├── requirements.txt              # Common scientific and notebook environment
└── LICENSE
```

Each active study has a README and a research methods and evidence document. Study folders group notebooks in `code/notebooks/`, reusable functions in `code/src/`, explanatory diagrams in `images/` and experimental results in `output/`.

## Getting started

Start with the first foundations notebook, or choose a study below for its introductory notebook.

- MIP01: [Mathematical and Computational Foundations of Digital Images](medical_imaging_foundations/code/notebooks/01_mathematical_computational_foundations.ipynb).
- MIP02: [Medical Image Classification, Notebook 01](medical_image_classification/code/notebooks/01_data_inspection_and_protocol.ipynb).
- MIP04: [Medical Object Detection & Landmark Localisation, Notebook 01](medical_object_detection/code/notebooks/01_detection_foundations_and_data_protocol.ipynb).
- MIP05: [Medical Image Registration & Volumetric Analysis, Notebook 01](medical_image_registration/code/notebooks/01_registration_foundations_and_data_protocol.ipynb).
- MIP06: [Temporal & Longitudinal Medical Imaging, Notebook 01](temporal_and_longitudinal_medical_imaging/code/notebooks/01_temporal_imaging_foundations_and_protocol.ipynb).
- MIP10: [Computational Pathology & Spatial Bioimaging, Notebook 01](computational_pathology/code/notebooks/01_histopathology_foundations_and_data_protocol.ipynb).
- MIP11: [Medical Vision Foundation Models, Notebook 01](medical_vision_foundation_models/code/notebooks/01_protocol.ipynb).
- MIP12: [Trustworthy & Explainable Medical Imaging AI, Notebook 01](trustworthy_medical_imaging_ai/code/notebooks/01_protocol_and_reference.ipynb).
- Preserved volumetric reference: [Notebook 01](volumetric_medical_image_analysis/code/notebooks/01_volumetric_geometry_and_data_protocol.ipynb).

Run the foundations notebooks on a CPU in Colab or in VS Code connected to a Colab runtime. The notebooks use [shared setup and plotting utilities](python_modules/core/). Consult the [common requirements](requirements.txt) and each study’s requirements when setting up an environment. New neural models use PyTorch. The original Keras segmentation notebooks use their own environment.

The [data guide](data/README.md) describes runtime storage and access. Check the source licence and permitted processing environment for each dataset. Keep patient-identifiable data, restricted files, credentials and model checkpoints outside Git. Individual files published in this repository are limited to 50,000,000 bytes.

## Related programme and scientific boundary

[Multimodal Medical AI](https://github.com/RezaSaadatyar/Multimodal-Medical-AI) owns matched image–text, image–clinical and image–omics fusion, language, outcome/state modelling, evidence and agent orchestration. MIP owns imaging physics, image-only models and encoders, geometry, reconstruction and quantitative imaging. Planned versioned exports will carry permitted study/subject keys, modality, acquisition and available-at times, physical frames and units, feature/model/data versions, QC, uncertainty and observed/estimated/simulated status. These interfaces are part of the research plan.

Repository code licence: [LICENSE](LICENSE). Dataset and pretrained model terms are separate.
