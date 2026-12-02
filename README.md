# Medical Image Processing

A research and learning programme in medical imaging, from first principles of image formation and classical computer vision to advanced recognition, registration, temporal imaging, inverse problems, reconstruction, quantitative imaging, scientific modelling, computational pathology, foundation models and trustworthy AI. The programme combines mathematical and biomedical foundations, explanatory notebooks, reusable Python code and task-specific scientific evaluation.

**Status:** Blueprint V9 defines 12 active studies and 77 planned notebooks. MIP01 — Medical Imaging Foundations is complete within its bounded educational and methodological scope: seven executed notebooks, 83 current scientific output files and finalised study documentation. Its saved synthetic evidence and focused numerical tests support the specified examples, not clinical validation or independent end-to-end reproduction. Other V9 studies retain their own development status; preserved earlier notebooks are implementation references, not automatically V9 evidence.

## Research and learning programme

| ID | Approved study | Planned notebooks | Existing material / status | Study documentation |
| --- | --- | ---: | --- | --- |
| MIP01 | Medical Imaging Foundations | 7 | Completed (7/7); 83 saved outputs, reviewed scientific documentation and focused numerical tests; controlled synthetic foundations programme. | [README](medical_imaging_foundations/README.md) · [Methods](medical_imaging_foundations/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](medical_imaging_foundations/images/study_overview.svg) |
| MIP02 | Medical Image Classification | 5 | Four preserved notebooks; PathMNIST class prior, HOG/colour, CNN, ResNet-18, ViT and DINOv2 candidates. | [README](medical_image_classification/README.md) · [Methods](medical_image_classification/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](medical_image_classification/images/study_overview.svg) |
| MIP03 | Medical Image Segmentation | 7 | Original nine Keras notebooks preserved independently; new PyTorch programme planned. | [README](medical_image_segmentation/README.md) · [Methods](medical_image_segmentation/RESEARCH_METHODS_AND_EVIDENCE.md) |
| MIP04 | Medical Object Detection & Landmark Localisation | 5 | Four preserved notebooks; Kvasir-SEG HOG, Faster R-CNN, RetinaNet, YOLO11n and DETR candidates. | [README](medical_object_detection/README.md) · [Methods](medical_object_detection/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](medical_object_detection/images/study_overview.svg) |
| MIP05 | Medical Image Registration & Volumetric Analysis | 6 | Four preserved notebooks; paired lung CT identity, classical optimisation, CNN and attention-based dense fields. | [README](medical_image_registration/README.md) · [Methods](medical_image_registration/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](medical_image_registration/images/study_overview.svg) |
| MIP06 | Temporal & Longitudinal Medical Imaging | 7 | Four preserved notebooks; CAMUS EF candidates and separate synthetic irregular-visit forecasting. | [README](temporal_and_longitudinal_medical_imaging/README.md) · [Methods](temporal_and_longitudinal_medical_imaging/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](temporal_and_longitudinal_medical_imaging/images/study_overview.svg) |
| MIP07 | Computational Imaging, Reconstruction & Generative AI | 8 | New scaffold; no scientific implementation. | [README](computational_imaging_reconstruction/README.md) · [Methods](computational_imaging_reconstruction/RESEARCH_METHODS_AND_EVIDENCE.md) |
| MIP08 | Quantitative Medical Imaging & Physiological Analysis | 7 | New scaffold; no scientific implementation. | [README](quantitative_medical_imaging/README.md) · [Methods](quantitative_medical_imaging/RESEARCH_METHODS_AND_EVIDENCE.md) |
| MIP09 | Biophysical, Biomechanical & Scientific Modelling | 6 | New scaffold; no scientific implementation. | [README](biophysical_scientific_modelling/README.md) · [Methods](biophysical_scientific_modelling/RESEARCH_METHODS_AND_EVIDENCE.md) |
| MIP10 | Computational Pathology & Spatial Bioimaging | 7 | Four preserved notebooks; patch classification and controlled same-slide bag models. | [README](computational_pathology/README.md) · [Methods](computational_pathology/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](computational_pathology/images/study_overview.svg) |
| MIP11 | Medical Vision Foundation Models | 6 | Six preserved notebooks; SSL, few-shot probing, adaptation, cross-plane CT transfer and pathology-pretrained encoder. | [README](medical_vision_foundation_models/README.md) · [Methods](medical_vision_foundation_models/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](medical_vision_foundation_models/images/study_overview.svg) |
| MIP12 | Trustworthy & Explainable Medical Imaging AI | 6 | Five preserved notebooks; calibration, selective prediction, OOD, robustness and subgroup audit. | [README](trustworthy_medical_imaging_ai/README.md) · [Methods](trustworthy_medical_imaging_ai/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](trustworthy_medical_imaging_ai/images/study_overview.svg) |

**Total: 12 active studies / 77 planned notebooks.** Learning begins with foundations; subsequent studies have task-specific dependencies rather than a mandatory single linear pipeline. MIP01 documentation reflects the completed V9 study; documents in other existing folders retain their earlier implementation descriptions pending authorised study-specific reconciliation with V9.

## Preserved independent implementations

- [Original segmentation notebooks](Code/), [functions](Code/Functions/), [original README](medical_image_segmentation/ORIGINAL_README.md), [original images](Image/), [historical data inventory](data/README.md) and [historical training logs](Results/) stay in place. The remote baseline contains the historical CSV logs, not tracked raw datasets or model weights. Historical outputs are not results of V9 protocols.
- [Volumetric Medical Image Analysis](volumetric_medical_image_analysis/README.md) ([methods](volumetric_medical_image_analysis/RESEARCH_METHODS_AND_EVIDENCE.md), [workflow](volumetric_medical_image_analysis/images/study_overview.svg)) remains a separate preserved implementation: four MSD spleen CT candidates comparing 2D, 2.5D, 3D U-Net and UNETR with native-grid metrics; execution pending at Stage A. Its science may later inform MIP03 and MIP05; it is not a thirteenth active V9 study.
- Existing study notebooks, source modules, tests, figures and documentation are retained in place, with only necessary data-path and infrastructure documentation corrections. Study-specific requirements are separated from the common environment. Do not treat matching stage numbers as compatible output contracts. Review dependencies and avoid overlapping output/ZIP prefixes before developing corresponding V9 notebooks.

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

Each active study has a README and principal research methods and evidence document, with `code/notebooks/`, `code/src/`, `images/` and `output/` for development. Existing `tests/` or `code/tests/` locations are retained; new study tests are added when useful. Empty directory markers do not represent completed implementation. Notebook paths and stage-specific outputs are governed by the approved V9 plan; no placeholder notebooks are created.

## Getting started

The V9 programme is developed study by study rather than as a single pipeline. Begin with the foundations notebooks; the remaining links identify existing implementations or planned study entry points according to each study's current documentation.

- MIP01: [Mathematical and Computational Foundations of Digital Images](medical_imaging_foundations/code/notebooks/01_mathematical_computational_foundations.ipynb).
- MIP02: [Medical Image Classification, existing Notebook 01](medical_image_classification/code/notebooks/01_data_inspection_and_protocol.ipynb).
- MIP04: [Medical Object Detection & Landmark Localisation, existing Notebook 01](medical_object_detection/code/notebooks/01_detection_foundations_and_data_protocol.ipynb).
- MIP05: [Medical Image Registration & Volumetric Analysis, existing Notebook 01](medical_image_registration/code/notebooks/01_registration_foundations_and_data_protocol.ipynb).
- MIP06: [Temporal & Longitudinal Medical Imaging, existing Notebook 01](temporal_and_longitudinal_medical_imaging/code/notebooks/01_temporal_imaging_foundations_and_protocol.ipynb).
- MIP10: [Computational Pathology & Spatial Bioimaging, existing Notebook 01](computational_pathology/code/notebooks/01_histopathology_foundations_and_data_protocol.ipynb).
- MIP11: [Medical Vision Foundation Models, existing Notebook 01](medical_vision_foundation_models/code/notebooks/01_protocol.ipynb).
- MIP12: [Trustworthy & Explainable Medical Imaging AI, existing Notebook 01](trustworthy_medical_imaging_ai/code/notebooks/01_protocol_and_reference.ipynb).
- Preserved volumetric reference: [existing Notebook 01](volumetric_medical_image_analysis/code/notebooks/01_volumetric_geometry_and_data_protocol.ipynb).

For future authorised development, use Colab or VS Code connected to Colab, with separate repository setup and grouped imports. Select CPU or GPU according to the actual computation. Infrastructure harmonisation alone did not establish runtime compatibility. MIP01 has recorded notebook executions; GPU compatibility for subsequent studies remains to be established where relevant. Reuse the seven shared modules from the pinned [engineering reference](https://github.com/RezaSaadatyar/Eye-Tracking-Neurocognitive-Intelligence/tree/a65444782cf109d041eebadd7a364aa703f34ab2/python_modules/core). Use `setup_colab` from `python_modules.core.colab_setup` and the established helper imports; keep one import namespace per module, especially the stateful setup/synchronisation helpers. Use the [common requirements](requirements.txt) and existing study-specific requirements where needed. Preserve compatible Colab PyTorch/CUDA and torchvision installations; install only missing compatible packages required by the current stage, without routine upgrades. PyTorch is the exclusive framework for new deep learning; appropriate NumPy, SciPy, pandas, scikit-learn, OpenCV, SimpleITK, NiBabel and other scientific libraries remain valid for classical methods. Original TensorFlow/Keras implementations retain their historical environment.

Acquire verified, licensed data at runtime; use compatible shared raw caches and distinct task-specific splits and preprocessing. Existing PathMNIST, Kvasir-SEG, paired CT, MSD, CAMUS and CAMELYON17-WILDS examples require their respective source terms, access and storage checks. Use lowercase `data/`; see the [data guide](data/README.md). Keep original and processed datasets, patient-identifiable information, restricted artefacts, credentials, checkpoints and temporary ZIPs out of Git. Colab access is not permission to process restricted data. Keep flat stage-prefixed restorable outputs; use permitted caches for large or multi-file assets and publish eligible figures, tables, metrics and derived features only after checking actual content, permissions, privacy, relevance and size. Every newly committed or updated file must be at most **50,000,000 bytes** (inclusive); review actual staged sizes before commit and push. Larger files remain in permitted storage. Git ignore rules do not enforce size or grant publication permission. Reruns replace owned current outputs; downstream stages read compatible files explicitly.

## Related programme and scientific boundary

Complete Medical Image Processing, then perform its final scientific and repository review, before beginning scientific development of Multimodal Medical AI. Reuse suitable validated imaging methods and artefacts under the agreed interface; no speculative integration pipeline is created. The historical Keras segmentation implementation remains independent until its relevant PyTorch replacements are completed and verified; any later removal needs separate approval.

[Multimodal Medical AI](https://github.com/RezaSaadatyar/Multimodal-Medical-AI) owns matched image–text, image–clinical and image–omics fusion, language, outcome/state modelling, evidence and agent orchestration. MIP owns imaging physics, image-only models and encoders, geometry, reconstruction and quantitative imaging. Planned versioned exports will carry permitted study/subject keys, modality, acquisition and available-at times, physical frames and units, feature/model/data versions, QC, uncertainty and observed/estimated/simulated status. No interface exporter, consumer or clinical pipeline is implemented by the scaffold.

Repository code licence: [LICENSE](LICENSE). Dataset and pretrained model terms are separate.
