# Medical Image Processing

**Imaging physics, image analysis and biomedical AI**

A Python research and learning programme on how medical images are formed, represented and measured. The first study, Medical Imaging Foundations, uses seven notebooks to follow an image from its physical and mathematical representation through processing to quantitative evaluation. The wider roadmap covers 12 studies and 77 planned notebooks.

## Research projects

**Suggested reading order.** Start with the Study 01 overview for the notebook sequence. Follow the workflow to see how the experiments fit together, or open Methods and evidence for equations, measurement definitions and results.

| Study | Dataset and research scope | Explore |
| --- | --- | --- |
| **01. Medical Imaging Foundations** | Analytical signals, synthetic phantoms and generated medical-image files. Seven notebooks cover digital image mathematics, modality physics, file formats and coordinates, spatial filters, Fourier and wavelet methods, morphology and classical features, and image-quality statistics. | [Overview](medical_imaging_foundations/README.md) · [Methods and evidence](medical_imaging_foundations/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](medical_imaging_foundations/images/study_overview.svg) |
| **02. Medical Image Classification** | PathMNIST patch classification, classical descriptors, CNNs, transfer learning, frozen vision encoders and hybrid features; independent binary, multilabel and ordinal proxy tasks. Five notebooks implemented; experimental execution pending. | [Overview](medical_image_classification/README.md) · [Methods and evidence](medical_image_classification/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](medical_image_classification/images/study_overview.svg) |
| **03. Medical Image Segmentation** | Classical masks, U-Net variants, 2D/2.5D/3D and transformer segmentation, independent instance and label-efficiency experiments, and reliability analysis. Seven notebooks implemented; experimental execution pending. | [Overview](medical_image_segmentation/README.md) · [Methods and evidence](medical_image_segmentation/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](medical_image_segmentation/images/study_overview.svg) |
| **04. Medical Object Detection and Localisation** | Classical HOG, Faster R-CNN, SSD, RetinaNet, YOLO and DETR; independent 2D/3D landmark and rare-target localisation; size-stratified evaluation, tiling and reliability. Five notebooks implemented; experimental execution pending. | [Overview](medical_object_detection/README.md) · [Methods and evidence](medical_object_detection/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](medical_object_detection/images/study_overview.svg) |
| **05. Medical Image Registration & Volumetric Analysis** | Known-transform geometry, paired Learn2Reg respiratory CT, rigid/affine/deformable and PyTorch registration; physical surfaces, synthetic atlas and spatial QC. Six notebooks implemented; experimental execution pending. | [Overview](medical_image_registration/README.md) · [Methods and evidence](medical_image_registration/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](medical_image_registration/images/study_overview.svg) |
| **06. Temporal & Longitudinal Medical Imaging** | Seven V9 notebooks covering timebase, motion, temporal video learning, cardiac cine, functional connectivity, longitudinal change and gaze-guided reliability; initial implementation, execution pending. | [Study](temporal_and_longitudinal_medical_imaging/README.md) · [Methods](temporal_and_longitudinal_medical_imaging/RESEARCH_METHODS_AND_EVIDENCE.md) |
| **07. Computational Imaging, Reconstruction & Generative AI** | Eight V9 notebooks covering inverse operators, MRI/CT/spectral/PET, restoration, learned and generative reconstruction, sparse 3D+t geometry and offline bounded acquisition; initial implementation, experimental execution pending. | [Overview](computational_imaging_reconstruction/README.md) · [Methods and evidence](computational_imaging_reconstruction/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](computational_imaging_reconstruction/images/study_overview.svg) |
| **08. Quantitative Medical Imaging & Physiological Analysis** | Seven V9 notebooks covering quantitative features, qMRI, diffusion MRI, PET kinetics, perfusion and CVR, retinal and spectral measurement, normative anatomy and reliability; initial implementation, experimental execution pending. | [Overview](quantitative_medical_imaging/README.md) · [Methods and evidence](quantitative_medical_imaging/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](quantitative_medical_imaging/images/study_overview.svg) |
| **09. Biophysical, Biomechanical & Scientific Modelling** | Six V9 notebooks covering numerical verification, statistical shapes and tetrahedral geometry, FEM, reduced CFD, scientific surrogates and radiotherapy/inverse calibration; initial implementation, full notebook execution pending. | [Overview](biophysical_scientific_modelling/README.md) · [Methods and evidence](biophysical_scientific_modelling/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](biophysical_scientific_modelling/images/study_overview.svg) |
| **10. Computational Pathology & Spatial Bioimaging** | Seven V9 notebooks covering microscopy and WSI geometry, tiling and QC, cell instances, patch/MIL, spatial graphs, independent spectral/volumetric references and tissue representation export; initial implementation, experimental execution pending. | [Overview](computational_pathology/README.md) · [Methods and evidence](computational_pathology/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](computational_pathology/images/study_overview.svg) |
| **11. Medical Vision Foundation Models** | Six V9 notebooks covering representation learning, masked image modelling, contrast and distillation, efficient adaptation, independent promptable segmentation and label-budget/transfer benchmarking; initial code prepared, experimental execution pending. | [Overview](medical_vision_foundation_models/README.md) · [Methods and evidence](medical_vision_foundation_models/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](medical_vision_foundation_models/images/study_overview.svg) |
| **12. Trustworthy & Explainable Medical Imaging AI** | Six V9 notebooks covering task metrics, statistical inference, calibration and selective prediction, Bayesian/conformal uncertainty, domain generalisation, silent failures, attribution, controlled causal interventions and imaging fidelity; initial implementation, full experimental execution pending. | [Overview](trustworthy_medical_imaging_ai/README.md) · [Methods and evidence](trustworthy_medical_imaging_ai/RESEARCH_METHODS_AND_EVIDENCE.md) · [Workflow](trustworthy_medical_imaging_ai/images/study_overview.svg) |

## Key findings

| Study 01 experiment | Experimental material | Main evidence |
| --- | --- | --- |
| CT reconstruction | One synthetic phantom, reconstructed from 15, 45 and 180 noiseless projection views | With filtered backprojection, mean squared error (MSE) fell from **0.01797** at 15 views to **0.00101** at 180 views. [Reconstruction measurements](medical_imaging_foundations/output/02_physical_parameter_errors.csv) |
| DICOM and NIfTI alignment | One generated volume with 12 slices and 48 × 64 voxels per slice | After alignment, the maximum absolute intensity difference between formats was **0**. The voxel volume was 0.8 mm³ and the foreground mask occupied 4,051.2 mm³. [Geometry measurements](medical_imaging_foundations/output/03_geometry_qc.csv) |
| Spatial filtering | Gaussian and median filters applied to the same 60 simulated acquisitions of one phantom | The Gaussian filter had lower global MSE. The mean paired difference (Gaussian minus median) was **−0.00026718**, with a 95% paired t interval of −0.00027232 to −0.00026204. [Paired estimates](medical_imaging_foundations/output/07_repeatability_intervals.csv) |

## Repository structure

```text
Medical-Image-Processing/
├── medical_imaging_foundations/                 # Study 01: start here
├── medical_image_classification/
├── medical_image_segmentation/
├── medical_object_detection/
├── medical_image_registration/
├── temporal_and_longitudinal_medical_imaging/
├── computational_imaging_reconstruction/
├── quantitative_medical_imaging/
├── biophysical_scientific_modelling/
├── computational_pathology/
├── medical_vision_foundation_models/
├── trustworthy_medical_imaging_ai/
├── Code/                                        # Original segmentation notebooks and functions
├── Image/                                       # Illustrations for the original implementation
├── Results/                                     # Original segmentation training logs
├── data/                                        # Data sources and access guidance
├── python_modules/core/                         # Shared notebook utilities
├── README.md
├── requirements.txt
└── LICENSE
```

The study directories contain their own guides. The [original Keras segmentation notebooks](medical_image_segmentation/ORIGINAL_README.md) retain their separate historical methods and results. The former standalone volumetric spleen CT methods are incorporated into [Study 03](medical_image_segmentation/README.md), including optional native-grid evaluation.

## Explore and reproduce the research

Open the [first notebook](medical_imaging_foundations/code/notebooks/01_mathematical_computational_foundations.ipynb) to work through image sampling, convolution and numerical optimisation, or browse the [saved tables, arrays and figures](medical_imaging_foundations/output/) to inspect a result directly.

To run Study 01, clone the repository and open a notebook in Colab or in VS Code connected to Colab. A CPU is sufficient. The [study requirements](medical_imaging_foundations/requirements.txt) include the [common requirements](requirements.txt). Notebooks 02 and 03 generate their own inputs. Notebooks 04–06 use reference arrays from Notebook 01. Notebook 07 uses arrays from both 01 and 04. These inputs are included with the saved results. The [study guide](medical_imaging_foundations/README.md#4-running-and-reviewing-the-study) explains how to regenerate them.

## Scientific scope and future directions

Study 01 uses known inputs so that errors can be measured directly. The geometry result applies to the generated volume, and the filter interval describes repeated acquisitions of one simulated object. Patient variability, scanner performance and diagnostic accuracy require independent clinical data.

The roadmap extends from these foundations to classification, segmentation, detection, registration, longitudinal imaging, reconstruction, quantitative imaging, biophysical modelling, computational pathology, foundation models and trustworthy AI. The related [Multimodal Medical AI programme](https://github.com/RezaSaadatyar/Multimodal-Medical-AI) explores how imaging information can be combined with text and other clinical data.

## References and licensing

The repository uses the [MIT licence](LICENSE). Consult the [data guide](data/README.md) for source-specific access and reuse terms. Scientific references for Study 01, including the DICOM and BIDS specifications, are listed in [Methods and evidence](medical_imaging_foundations/RESEARCH_METHODS_AND_EVIDENCE.md).

## Project contact

Reza Saadatyar · [R.Saadatyar90@gmail.com](mailto:R.Saadatyar90@gmail.com)
