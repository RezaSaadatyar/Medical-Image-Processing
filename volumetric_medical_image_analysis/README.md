# Volumetric Medical Image Analysis

![Conceptual volumetric imaging workflow](images/study_overview.svg)

*Figure 1. From physical volume geometry to slice-based and 3D segmentation with native-grid evaluation. Schematic illustrations, not measured results.*

This module studies the accuracy and resource trade-offs of medical image segmentation with different spatial contexts. It builds on the Foundations and existing Segmentation modules, but focuses specifically on complete three-dimensional image geometry, reconstruction of dense predictions and physical quantitative evaluation.

**Status:** Four educational and research notebooks implemented; source acquisition, runtime tests, model training and empirical results pending.

**Detailed methods and evidence:** [RESEARCH_METHODS_AND_EVIDENCE.md](RESEARCH_METHODS_AND_EVIDENCE.md).

## 1. Dataset and Experimental Protocol

Use Medical Segmentation Decathlon Task09 Spleen, which is described by the source as 61 portal-venous abdominal CT volumes: 41 labelled Training volumes and 20 challenge Test volumes with withheld labels. The official archive is acquired from the AWS mirror used by MONAI (approximately 1.6 GB). Only official labelled pairs are extracted. Counts, licence and annotation properties are checked during Notebook 01; the original challenge Test is not evaluated.

A fixed seeded 70/15/15 internal split is made over exact canonical image-content groups (expected 28/6/7 if all 41 volumes are distinct). Slices and patches of a volume stay together. Patient linkage and independence of repeat scans are not verified, so the split is described as volume-level, not patient-disjoint. All four candidates use the same 128 × 128 × 96 xyz processing grid and binary spleen target. Native physical geometry is preserved for label reprojection and final scoring. The prepared grid has case-specific spacing and deliberately reduces fine detail. There is no annotation-based crop at inference.

## 2. Experimental Programme

| Stage | Notebook | Main topics |
| --- | --- | --- |
| 01 | [Volumetric geometry and data protocol](code/notebooks/01_volumetric_geometry_and_data_protocol.ipynb) | NIfTI affine, physical spacing, planes, interpolation, source audit, volume partition and mask round-trip diagnostic |
| 02 | [Slice-based and 2.5D segmentation](code/notebooks/02_slice_based_and_25d_segmentation.ipynb) | Adjacent-slice context, residual 2D U-Net, Dice plus cross-entropy, whole-volume reconstruction |
| 03 | [3D CNN and transformer segmentation](code/notebooks/03_3d_cnn_and_transformer_segmentation.ipynb) | 3D convolution, patch sampling, MONAI 3D U-Net and compact UNETR, overlapping Gaussian sliding windows |
| 04 | [Comparative evaluation and robustness](code/notebooks/04_comparative_evaluation_and_robustness.ipynb) | Validation-only selection, native-grid Test, physical boundary/volume errors, time/memory, paired perturbations |

All four models are fitted from scratch. The two 3D candidates share the same patch training and inference recipe. UNETR is the MONAI implementation with reduced hidden dimensions; it is not Swin UNETR, a foundation model or nnU-Net.

## 3. Main Results

No original-data results are recorded for this version. Actual source counts, geometry checks, training histories, matched per-volume predictions/metrics and resource measurements will be reported after execution. No candidate is claimed to outperform another.

## 4. Running and Reviewing the Study

Open Notebook 01 in VS Code connected to Colab or web Colab. Execute 01–04 in order. A GPU is strongly recommended for training and 3D sliding-window inference. The sparse checkout avoids retrieving the large legacy segmentation assets and reuses the shared environment utilities.

Data, extracted NIfTI files, prepared NPZ arrays and learned checkpoints stay under `/content/medical_image_cache/msd_spleen_volumetric/`. Set `MEDICAL_IMAGE_CACHE` before setup to select another authorised runtime location, including mounted Drive if desired. Allow disk space for the approximately 1.6 GB source archive, extracted labelled volumes and prepared arrays. The loader validates the published MD5 and extracts only the manifest-listed labelled pairs. No manual download to a personal computer or storage of raw data in Git is required.

Notebook 01 creates `01_volume_manifest.json`; Notebook 02 and 03 produce their named Validation tables, histories and local model checkpoints. Notebook 04 consumes these files and restores weights rather than retraining. A runtime reset requires restoration of the cache and current stage outputs or rerunning their producer. Stage ZIPs contain current tables and plots, not CT images or trained weights. See [requirements](requirements.txt); retain a compatible Colab PyTorch build and restart the kernel if a loaded dependency changes.

## 5. Files and Saved Outputs

| Location | Purpose |
| --- | --- |
| [code/notebooks/](code/notebooks/) | Four educational and experimental notebooks |
| [code/src/](code/src/) | Acquisition, physical geometry, models, training, evaluation and metrics |
| [images/](images/) | Five editable conceptual SVGs |
| [tests/](tests/) | Focused synthetic numerical and model tests |
| `output/` | Stage-owned JSON, CSV and PNG results created during execution |

Real CT and mask examples are displayed inline. No original scan, label or fitted checkpoint is intentionally committed to Git. Review notebook outputs before public commits.

## 6. Interpretation and Scope

This is single-organ segmentation on one source, not a study of splenic disease or a diagnostic classifier. Native-grid evaluation measures agreement with the provided reference masks; it cannot recover lost resolution or establish clinical measurement accuracy. The small internal Test, absence of verified patient linkage and differing architecture/sampling budgets constrain inference. No external validation, clinical deployment, leaderboard result or causal claim about dimensionality is established.

**Sources and further reading:** [Medical Segmentation Decathlon](https://medicaldecathlon.com/), [Antonelli et al., The Medical Segmentation Decathlon](https://doi.org/10.1038/s41467-022-30695-9), [AWS open data registry](https://registry.opendata.aws/msd/), [MONAI dataset URL and checksum](https://github.com/Project-MONAI/MONAI/blob/dev/monai/apps/datasets.py), [NiBabel coordinate systems](https://nipy.org/nibabel/coordinate_systems.html), [MONAI networks](https://monai.readthedocs.io/en/stable/networks.html), [MONAI inference methods](https://monai.readthedocs.io/en/stable/inferers.html), [MONAI losses](https://monai.readthedocs.io/en/stable/losses.html), [U-Net](https://arxiv.org/abs/1505.04597) and [UNETR](https://arxiv.org/abs/2103.10504). Follow the source dataset licence and attribution requirements (the MSD release is CC BY-SA 4.0); the repository code licence does not replace those terms.
