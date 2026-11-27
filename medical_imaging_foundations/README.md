# Medical Imaging Foundations

![Conceptual foundations workflow](images/study_overview.svg)

*Figure 1. Conceptual learning sequence, from acquisition and geometry to classical image processing and quantitative descriptors. Illustrations are schematic; the notebooks produce actual evidence during execution.*

This module introduces medical imaging to readers with basic Python knowledge. It connects physical measurement, image representation and classical computer vision through worked examples, mathematical definitions and reproducible code. Its aim is to establish the concepts needed for later segmentation, classification and foundation-model studies, rather than to build a diagnostic classifier.

**Status:** Four notebooks implemented; source acquisition and full Colab execution pending.

**Detailed methods and evidence:** [RESEARCH_METHODS_AND_EVIDENCE.md](RESEARCH_METHODS_AND_EVIDENCE.md).

## 1. Dataset and Experimental Protocol

| Source | Educational purpose |
| --- | --- |
| pydicom CT_small and MR_small | DICOM pixel values, modality transforms and technical metadata |
| NiBabel example4d.nii.gz | NIfTI dimensions, affine and orientation |
| PneumoniaMNIST and BreastMNIST (64 pixels) | Chest X-ray and breast ultrasound representations |
| PathMNIST (28 pixels, or cached 64-pixel archive) | Histopathology and RGB data |
| Shepp–Logan phantom and two-region synthetic phantom | Known reference for reconstruction, filtering, segmentation and quality exercises |

The MedMNIST teaching examples use Training images only; there is no model fitting or Test evaluation. The pydicom and NiBabel files are small documentation examples, not representative cohorts. Synthetic images have known reference values or masks and are explicitly labelled. No clinical diagnostic claims are intended.

## 2. Experimental Programme

| Module stage | Notebook | Main topics |
| --- | --- | --- |
| 01 | [Imaging modalities and data formats](code/notebooks/01_imaging_modalities_and_data_formats.ipynb) | DICOM, NIfTI, PNG, TIFF, HDF5, image physics, bit depth, spacing and interpolation |
| 02 | [Image enhancement and filtering](code/notebooks/02_image_enhancement_and_filtering.ipynb) | Histogram, CLAHE, gamma, convolution, Gaussian, median, bilateral, edges and FFT |
| 03 | [Morphology and classical segmentation](code/notebooks/03_morphology_and_classical_segmentation.ipynb) | Erosion, dilation, thresholding, region growing, connected components, watershed and overlap |
| 04 | [Feature extraction, radiomics and quality](code/notebooks/04_feature_extraction_radiomics_and_quality.ipynb) | ROI statistics, HOG, LBP, masked GLCM, radiomics-style features, SNR, PSNR and SSIM |

Each notebook starts with a stage overview, mathematical or scientific context and a separate Colab setup. Scientific sections pair explanatory Markdown with code. The fixed phantom generator supports comparable demonstrations across stages; the notebooks can reconstruct their own inputs, so a prior stage's CSV is not an artificial runtime prerequisite.

## 3. Main Results

No recorded execution results are available yet. The exercises will produce observed source properties, reconstruction errors, contrast summaries, filtering quality, synthetic mask overlap and feature sensitivity. Real-image displays are exploratory.

## 4. Running and Reviewing the Study

Open Notebook 01 in VS Code connected to Colab or in web Colab. Run the setup and imports cells first. The checkout uses sparse Git paths to avoid downloading large legacy segmentation assets. An existing sparse checkout is extended to include this module; local tracked changes are preserved by the existing setup helper. A CPU runtime is sufficient for the intended demonstrations.

The small documentation examples come with their libraries. MedMNIST downloads the relevant official archives into `/content/medical_image_cache/<dataset>/`. The PathMNIST helper reuses the 64-pixel archive if already present in the classification cache; otherwise it acquires the lightweight 28-pixel archive. Set `MEDICAL_IMAGE_CACHE` to a different accessible runtime directory if needed. No local computer data download is required. The runtime cache is ephemeral; disconnected sessions may need to reacquire data. Do not commit raw source archives.

Notebook imports install missing specialist dependencies; see [requirements](requirements.txt). They do not force upgrades to an already loaded numerical stack. If an installed package is incompatible, restart with a compatible environment rather than ignoring import failures. Run the stages in order for learning, or reconstruct the examples independently in the later notebooks.

Each stage saves its current tables and plots under `output/` and packages files with its own numeric prefix. ZIPs are outside the repository for manual retrieval if desired. No model weights or large generated arrays are needed for this module.

## 5. Files and Saved Outputs

| Location | Purpose |
| --- | --- |
| [code/notebooks/](code/notebooks/) | Four educational notebooks |
| [code/src/](code/src/) | Reusable acquisition, processing, segmentation and feature helpers |
| [images/](images/) | Editable conceptual SVGs |
| `output/` | Created on execution; stage-specific CSVs and synthetic plots |
| [requirements.txt](requirements.txt) | Module-specific dependencies |

Raw medical-image examples are displayed inline. The module does not intentionally export copies of original medical images into its saved figures or tables. Review notebook outputs, source terms and metadata before public commits.

## 6. Interpretation and Scope

The known synthetic reference permits controlled numerical comparisons, not inference about patients. The illustrative CT masks are not labelled anatomical regions. Radiomics-style features are transparent teaching definitions, not a certified IBSI implementation. A later supervised study must establish dataset provenance, independent partitions, valid targets and task-specific evaluation.

**Sources and further reading:** [MedMNIST](https://medmnist.com/), [MedMNIST v2 publication](https://doi.org/10.1038/s41597-022-01721-8), [pydicom example datasets](https://pydicom.github.io/pydicom/stable/reference/examples.html), [NiBabel NIfTI documentation](https://nipy.org/nibabel/nifti_images.html), [scikit-image documentation](https://scikit-image.org/docs/stable/), [PyRadiomics documentation](https://pyradiomics.readthedocs.io/en/stable/), and [IBSI](https://theibsi.github.io/). Follow the individual source terms and attribution requirements; the repository code licence does not license third-party data.
