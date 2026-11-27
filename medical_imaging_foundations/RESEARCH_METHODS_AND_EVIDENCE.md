# Medical Imaging Foundations: Research Methods and Evidence

This account documents the scientific teaching examples, transformations and numerical definitions implemented in four notebooks. The [module README](README.md) provides the running order. Full execution and recorded findings are pending.

## 1. Research Objective and Scope

The module examines how medical images are represented and transformed, how classical methods produce masks and descriptors, and how a known reference supports bounded quantitative assessment. The aim is methodological learning and reproducible demonstrations rather than a hypothesis about clinical populations. No classifier is trained and no Test partition is required.

## 2. Data Sources, Cohort and Target Definitions

The public pydicom CT_small and MR_small examples provide two-dimensional pixel arrays and technical fields. The NiBabel documentation example supplies a small NIfTI array with an affine. MedMNIST supplies one Training example per selected source (PneumoniaMNIST, BreastMNIST and PathMNIST). These are not sampled research cohorts. The actual indices, array shapes, class labels and archive Training counts are recorded in stage 01. MedMNIST's resized arrays do not establish original pixel spacing or patient identity.

Synthetic experiments use a resized Shepp–Logan mathematical phantom for simplified imaging physics and a deterministic 192 × 192 two-region phantom for filtering, segmentation and features. The latter has a known foreground union, textured intensities and controlled noise generated with seed 17. Neither phantom represents an actual patient or validated anatomical model.

## 3. Data Preparation and Representations

DICOM pixels are decoded and the modality LUT is applied; the result retains the documented unit when available. Display windows are explicitly approximate continuous intensity mappings. The NIfTI affine and orientation codes are inspected; closest-canonical axis reordering does not resample or remove obliquity. The first indexed 3D volume of a 4D example is used for display, without interpreting the extra axis as clinical visits.

Raster demonstrations use an artificial ramp for bit-depth quantisation and in-memory PNG, TIFF and HDF5 round-trips. Downsampling and nearest-neighbour/bilinear resizing illustrate loss of spatial information. Real images are displayed without pooling incompatible modality intensity scales.

## 4. Experimental Design and Evaluation

Comparisons use the same synthetic reference wherever a full-reference metric is reported. The CT reconstruction example uses 15, 45 and 180 uniformly spaced projections with a ramp-filtered inverse Radon transform. Reconstruction error is measured relative to the mathematical image. The Fourier and speckle demonstrations are simplified acquisition analogues.

Denoising compares input, Gaussian, median and bilateral filtering at fixed settings, separately for Gaussian and impulse noise. Segmentation compares a fixed threshold, Otsu, local thresholding, one-seed flood and morphologically cleaned Otsu masks on the known synthetic target. The one-seed condition intentionally has different information and region coverage. The unannotated CT example is not scored against ground truth. No parameter tuning, model selection or statistical population inference is attempted.

## 5. Methods, Models and Configurations

| Stage | Implemented methods and key settings |
| --- | --- |
| 01 | Modality transform, affine inspection, 4/8/12-bit quantisation, 128-to-32-pixel downsampling, 15/45/180-view CT demonstration, central Fourier mask and synthetic multiplicative noise |
| 02 | Histogram equalisation, CLAHE, gamma 0.6/1.6, symmetric 3 × 3 kernel, Gaussian sigma 1, median 3, bilateral sigma colour 0.10 / spatial 2, Sobel, Laplacian, Canny sigma 1.5, frequency cutoff 0.04/0.12/0.25 cycles per pixel |
| 03 | Fixed threshold 0.45, Gaussian sigma 1 then Otsu, local window 35 with offset -0.08, flood tolerance 0.16, radius-2 morphology, remove components below 32 pixels, watershed from distance maxima |
| 04 | ROI intensity statistics, pixel-grid eccentricity, HOG 9 orientations / 8 × 8 cells / 2 × 2 blocks, uniform LBP P=8 R=1, masked GLCM 8/16/32 bins with horizontal/vertical offsets, quality and sensitivity analysis |

Dice and IoU use explicit foreground intersection and union counts. Precision and recall use positive-pixel denominators; undefined ratios remain NaN. The masked GLCM counts only pairs whose two endpoints are inside the ROI. Matrix symmetrisation and normalisation precede contrast, homogeneity and angular second moment. Features are teaching definitions rather than a complete PyRadiomics pipeline.

MSE and PSNR use aligned unit-range reference arrays; reference SNR uses mean squared reference intensity divided by error power. SSIM uses an explicit data range of one. Physical area is calculated only when valid source spacing is available.

## 6. Results and Comparative Analysis

No results have been generated for the published implementation. Stage-owned numerical tables and plots will support interpretation after execution. The module will retain negative and mixed outcomes and distinguish real-image observations from synthetic experiments.

## 7. Robustness, Uncertainty and Additional Analyses

The planned controlled comparisons vary noise type, frequency cutoff, discretisation, direction, blur and noise magnitude. These demonstrate sensitivity to specific transformations, not clinical robustness. No confidence interval across synthetic pixels or patient population is claimed. The module is a teaching study without an external evaluation or fitted model.

## 8. Current Outputs and Reproducibility

| Stage | Evidence generated on execution |
| --- | --- |
| 01 | Source example metadata, DICOM and NIfTI geometry, quantisation, reconstruction error, conceptual physics plots, software versions |
| 02 | Contrast statistics, frequency summary, Gaussian/impulse-noise quality and synthetic filter plots |
| 03 | Morphological areas, synthetic overlap metrics, masks and error maps |
| 04 | ROI statistics, HOG/LBP summaries, masked texture, feature sensitivity, reference quality and software versions |

Each stage uses explicit source examples or the shared deterministic phantom generator. Outputs are written with numeric prefixes to the study's current `output/` directory. The Colab cache is outside Git. See the [README](README.md) for acquisition and storage. The actual Colab package versions and execution results are not yet recorded.

## 9. Discussion, Limitations and Future Work

The exercises connect physical image formation, geometry, processing, region extraction and quantitative representation. The selected public examples are too small and unrepresentative for diagnostic evaluation. Synthetic perturbations do not capture the full physics of medical scanners. A central CT rectangle or a synthetic mask does not establish an imaging biomarker. Full radiomics standardisation, larger annotated datasets, three-dimensional methods, deep learning and multimodal evaluation belong to later modules with their own questions and protocols.

**Sources and further reading:** [MedMNIST](https://medmnist.com/), [MedMNIST v2 publication](https://doi.org/10.1038/s41597-022-01721-8), [pydicom example datasets](https://pydicom.github.io/pydicom/stable/reference/examples.html), [NiBabel NIfTI documentation](https://nipy.org/nibabel/nifti_images.html), [scikit-image documentation](https://scikit-image.org/docs/stable/), [PyRadiomics documentation](https://pyradiomics.readthedocs.io/en/stable/), and [IBSI](https://theibsi.github.io/). Follow the individual source terms and attribution requirements; the repository code licence does not license third-party data.
