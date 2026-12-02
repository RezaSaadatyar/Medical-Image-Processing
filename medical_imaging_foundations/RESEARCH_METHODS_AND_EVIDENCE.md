# Medical Imaging Foundations: Research Methods and Evidence

**Study:** Medical Imaging Foundations (MIP01), the first study in Medical Image Processing. **Evaluated material:** analytical arrays, controlled synthetic phantoms, generated medical-format examples and simulated acquisitions. **Maintained implementation:** [Notebooks 01–07](code/notebooks/). This document provides the scientific definitions, representations, configurations, comparative numerical evidence, conditional uncertainty and reproducibility boundaries. See the [study README](README.md), [study-wide workflow](images/study_overview.svg) and [execution guidance](README.md#4-running-and-reviewing-the-study).

**Evidence status:** All seven notebooks have recorded executions and 83 stage-owned output files. The 72 specified known-reference comparisons in Notebook 01 meet their recorded tolerances; Notebook 03 records zero DICOM–NIfTI intensity discrepancy. The remaining stages evaluate conditional processing, reconstruction, feature and quality trade-offs. The study is not clinical validation, supervised prediction or independent full reproduction.

## 1. Research Objective and Scope

The programme connects numerical representation, physical image formation, medical-format geometry, enhancement, transform methods, classical descriptors and quantitative evaluation. The central methodological question is **whether a documented sequence of known-reference calculations, controlled perturbations and explicit measurement conventions can establish interpretable foundations for medical image processing.**

The seven notebooks address distinct responsibilities: mathematical representation and numerical operators (01), modality-specific physical forward models (02), formats and physical coordinates (03), spatial enhancement (04), frequency and multiscale representations (05), region descriptors (06), and quality, repeatability and evaluation (07). Computational dependencies follow compatible shared outputs rather than learning order alone.

The programme assesses numerical correctness and conditional method trade-offs, not disease outcomes, clinical segmentation validity, scanner performance or diagnostic prediction. Later studies require their own task-specific experimental protocols.

## 2. Data Sources, Cohort and Target Definitions

### 2.1 Constructed sources and physical references

MIP01.01 uses deterministic analytical arrays, a 192 × 192 synthetic two-region phantom and an independent 3D ellipsoid. The phantom has dimensionless intensities, a constructed Boolean foreground and seeded additive noise with clipping. The ellipsoid uses explicitly defined anisotropic physical spacing. MIP01.02 uses mathematical phantoms, material and relaxation parameters, simulated echoes, count measurements and optical profiles. These are separate modality analogues, not paired patient acquisitions.

The 2D foreground is the union of two overlapping ellipses forming one connected component. Its intensities are dimensionless; the separate 3D examples have explicitly defined physical grids.

### 2.2 Medical-format examples and optional public sources

MIP01.03 constructs DICOM slices, NIfTI volumes, raster arrays, masks, synthetic identities and metadata. An optional independent exercise reads technical metadata from pydicom CT/MR and NiBabel example files and the resized Training proxies PneumoniaMNIST, BreastMNIST and PathMNIST. These public examples do not establish an original clinical sampling frame, patient identity or scanner geometry. Source terms and permissions govern acquisition; the exercise exports technical metadata, not third-party image files.

The optional public metadata exercise is disabled in the recorded run. Generated medical-format files are not de-identified clinical scans, and no patient-level performance is inferred from teaching proxies.

### 2.3 Analytical quantities and independent units

Stages 04–07 consume the stage 01 synthetic phantom when appropriate; stage 07 additionally uses aligned stage 04 filter outputs. Generated repeated acquisitions and subject groups are explicitly synthetic. No clinical labels, patient cohort or clinical ground truth are represented.

| Experimental material | Recorded support | Reference or independent unit |
| --- | --- | --- |
| Common 2D phantom | 192 × 192; 6,371 foreground pixels | Clean image and constructed mask |
| Independent ellipsoid (01) | 21 × 51 × 81; 7,853 foreground voxels | Analytical physical volume |
| Imaging physics (02) | 42 numerical records | Analytical, population, generating or descriptive reference |
| Format geometry (03) | 12 × 48 × 64; 5,064 foreground voxels | Generated physical geometry and mask |
| Identity example (03) | 12 subjects, 24 studies, 48 series | Synthetic subject ID |
| Spatial filters (04) | 12 method-condition rows | Matched reference and corruption |
| Transform experiments (05) | 25 numerical records | Transform or reconstruction reference |
| Feature experiments (06) | 13 morphology, 18 invariance and 9 reconstruction rows | Constructed foreground and specified perturbation |
| Quality and evaluation (07) | 40 repeat pairs, 60 paired filter acquisitions, 20 artificial subjects / 60 records | Simulation pair/acquisition or synthetic identity |

No simulated subject is a human participant. Repeatability and paired intervals concern the specified simulation object, not biological population variability.

## 3. Data Preparation and Representations

### 3.1 Discrete image and physical-coordinate representations

Stage 01 distinguishes row/column indexing, channel ordering, volume axes, numerical precision, spatial sampling and physical units. Its NPZ interface includes clean/noisy arrays, a Boolean mask, source convention, seed, independent ellipsoid geometry and software metadata. The phantom is not assigned a fabricated physical calibration. Stage 03 verifies DICOM modality transformations and physical slice ordering, NIfTI affine conventions, orientation and round trips, raster/container representations, annotation geometry and grouped identity.

The generated DICOM example uses depth/row/column array order, while the NIfTI affine operates on column/row/depth indices. Study, series and frame-of-reference identities are checked; the round-trip checks preserve intensity, mask and affine information. The example RAS affine has diagonal (−0.5, −0.8, 2, 1) and translation (−10, −20, 30) mm; it describes the specified regular grid, not arbitrary scanner acquisitions.

### 3.2 Aligned intensity, mask and feature representations

Processing retains aligned grids and explicit intensity ranges. Nearest-neighbour interpolation preserves discrete label identities, whereas continuous interpolation is appropriate for scalar intensities. A display window is not a replacement for the source modality transform. For comparisons requiring a fitted normalisation, parameters are estimated only from the training partition.

The reference, noisy image and mask are reused on the same grid. Notebook 04 uses a boundary band defined by the exclusive OR of twice-dilated and twice-eroded masks, whereas Notebooks 05 and 07 use inner-boundary measures. Their supports must not be treated as interchangeable. HOG and LBP describe the image (LBP excludes a two-pixel margin); Gabor energy is averaged inside the ROI; masked GLCM includes within-ROI pairs and run lengths terminate at mask boundaries.

### 3.3 Identity and fitting boundaries

The 12-subject format manifest and 20-subject scaling example are distinct. The latter fits standardisation only on Train and uses the same parameters on Validation and Test. Neither artificial identity set is a clinical cohort.

## 4. Experimental Design and Evaluation

### 4.1 Known-reference and matched-condition comparisons

Analytical examples and independent numerical implementations are used to verify known-reference calculations. Model-specific modality outputs are compared only with compatible reference quantities and units. Controlled filtering uses the same clean phantom and separate Gaussian and impulse perturbations; global errors and edge-band measures answer different questions. Transform identities are separated from deliberate frequency or basis truncation.

The 192 × 192 phantom uses base seed 17; the spatial comparison uses Gaussian pre-clipping SD 0.10 and expected impulse replacement probability 5%. Conditions are not matched for noise power.

### 4.2 Mask, descriptor and transform evaluation

Classical candidate masks are evaluated against a constructed foreground with overlap and spatial error maps. Fixed, global and local thresholds, flood filling and watershed have different assumptions; their information and preprocessing conditions are stated rather than treated as interchangeable methods. Moment and texture sensitivity is examined using controlled transformations, fixed descriptor settings and known region support. No unannotated clinical image is scored as anatomical ground truth.

### 4.3 Simulation-level uncertainty and evaluation boundaries

Quality experiments use matched synthetic acquisitions and independent simulation units for paired confidence intervals. Pixels are not treated as independent patient observations. Group-disjoint partitions protect repeated records from leakage.

| Evaluation quantity | Role and interpretation |
| --- | --- |
| MSE, RMSE, PSNR and reference SNR | Known-reference intensity error; observe data range and units. |
| SSIM, boundary MSE and gradient ratio | Structure or boundary fidelity on the specified support. |
| Dice, IoU, precision and recall | Binary foreground agreement; not instance separation. |
| Relative descriptor L2 change | Sensitivity to the implemented transform relative to original descriptor norm. |
| Repeatability and agreement limits | Variation of repeat ROI mean measurements on the same object. |
| Paired t and percentile-bootstrap intervals | Uncertainty of the mean Gaussian-minus-median MSE difference over matched acquisitions. |
| Grouped partitions and standardisation | Demonstration of identity isolation and training-only fitting. |

Limits of agreement for 40 repeat pairs describe the distribution of repeat differences. Confidence intervals for the 60 paired filter acquisitions describe uncertainty of their mean difference. These are distinct statistical quantities.

## 5. Methods, Models and Configurations

The following table links the implemented scientific configurations to the producing notebooks, where theory, equations, settings and worked examples are recorded.

| Notebook | Implemented methods and configurations |
| --- | --- |
| [01 — Mathematical and Computational Foundations of Digital Images](code/notebooks/01_mathematical_computational_foundations.ipynb) | Python and NumPy operations, image and tensor representations, sampling/quantisation/interpolation, linear systems, SVD, finite differences, probability and noise, manual convolution and correlation, gradient descent, regularised least squares and PyTorch autograd |
| [02 — Medical Imaging Physics, Modalities and Image Formation](code/notebooks/02_imaging_physics_and_formation.ipynb) | Gaussian PSF half-maximum interpolation, Beer–Lambert attenuation and Poisson counts, Radon projections and filtered back projection, MRI relaxation and conjugate-symmetric Fourier encoding, ultrasound time-of-flight/Doppler and sampled echo peaks, Rayleigh surrogate, PET/SPECT count models, OCT/OCTA and optical point-spread demonstrations |
| [03 — Medical Image Formats, Coordinate Systems and Data Engineering](code/notebooks/03_image_formats_coordinates_and_data.ipynb) | Synthetic DICOM and NIfTI encoding/decoding, modality transformation, LPS/RAS and affine geometry, raster/HDF5, annotation coordinates, BIDS-style organisation, grouped splits and optional public metadata inspection |
| [04 — Intensity Transformations, Spatial Filtering and Image Enhancement](code/notebooks/04_intensity_filtering_and_enhancement.ipynb) | Fixed intensity interval, display window, standardisation, gamma 0.6/1.6, histogram equalisation, CLAHE, 8-bit OpenCV interface comparison, mean/Gaussian/median/bilateral filters, Sobel, signed Laplacian, Canny and unsharp masking |
| [05 — Fourier, Wavelet and Multiscale Image Processing](code/notebooks/05_fourier_wavelet_multiscale.ipynb) | Direct DFT and FFT, Nyquist/aliasing and leakage, amplitude and phase, frequency filtering, DCT, discrete wavelets, Gaussian/Laplacian pyramids and reconstruction checks |
| [06 — Mathematical Morphology, Image Moments and Classical Features](code/notebooks/06_morphology_moments_classical_features.ipynb) | Erosion/dilation and derived operations, fixed threshold 0.45, Otsu and local threshold on a smoothed image (window 35, offset −0.08), connected components and watershed, geometric/central/normalised moments, Hu, Zernike and pseudo-Zernike, orthogonal polynomial bases, HOG/LBP/Gabor, masked GLCM and horizontal run lengths |
| [07 — Image Quality, Statistical Analysis and Reproducibility](code/notebooks/07_image_quality_statistics_reproducibility.ipynb) | Full-reference error, SSIM, explicit ROI SNR/CNR, paired repeats and agreement, noise/blur severity sweep, paired t and bootstrap intervals, grouped splits, training-only fitting and focused numerical QC |

Feature definitions use explicit axes, masks, quantisation and direction. The masked GLCM includes only pairs with both endpoints inside the ROI. Run lengths terminate at mask boundaries. The educational definitions do not constitute an IBSI-certified radiomics implementation. PyTorch autograd is used for a mathematical example in Notebook 01; no neural diagnostic predictor is fitted.

## 6. Results and Comparative Analysis

### MIP01.01 — Mathematical and computational foundations

The 15 output files comprise 13 plots, the [numerical table](output/01_numerical_examples.csv) and the [array archive](output/01_synthetic_images.npz). Direct inspection of the 99 distinct CSV rows confirms that all 72 known-reference values satisfy the row-specific absolute and relative tolerances; the remaining 27 observations have no acceptance threshold. The manual valid correlation matrix is [[0, 2], [6, 8]] and the convolution matrix is [[12, 14], [18, 20]], with zero recorded maximum differences from their corresponding library calculations. The fitted slope and intercept approximate 1.499975 and −0.199987 for known targets 1.5 and −0.2. The regularised solution has a maximum absolute reference difference of approximately 1.22 × 10⁻¹⁰.

The archived Boolean foreground contains 6,371 pixels on the 192 × 192 grid. The independent 21 × 51 × 81 volume contains 7,853 foreground voxels with spacing (2, 0.8, 0.5) mm in depth/row/column order. Its sampled volume is 6,282.40 mm³ versus 6,333.45 mm³ analytically (0.806% relative discretisation error). Bilinear mask interpolation produces 3,584 fractional pixels. Rank-4 and rank-16 SVD squared approximation errors are 154.56 and 21.89, respectively. The mean gradient magnitude rises 11.65-fold under the defined Gaussian perturbation. Mean filtering reduces MSE by 78.77%, but the output exhibits softened boundaries. These findings are limited to the constructed arrays and specified experimental conditions.

The stage 01 NPZ was decoded: all 18 named entries were read, the numerical image arrays are finite, and the mask counts, spacing, affine and source convention agree with the documented interface. The noisy-reference MSE calculated directly from the stored arrays is 0.00884035, consistent with the CSV.

### MIP01.02 — Imaging physics and image formation

The 10 output files comprise eight plots, the [physical parameter table](output/02_physical_parameter_errors.csv) and the [phantom measurement archive](output/02_phantom_measurements.npz). The CSV contains 42 distinct records: 13 analytical comparisons, six population comparisons, five generating-parameter comparisons and 18 descriptive observations. These categories have different scientific meanings and are not combined into a universal pass count.

The Gaussian PSF FWHM is 2.355336 mm, differing from its analytical value by 0.000516 mm (0.0219%). Transmission for the specified attenuation example is 0.367879. Observed relative count standard deviations fall from 16.63% to 5.25% and 1.65% as the incident expectation increases. CT reconstruction MSE for 15, 45 and 180 views is 0.0179681, 0.00163161 and 0.00101076, respectively. The 94.37% reduction between 15 and 180 views is specific to the noiseless dimensionless phantom and FBP settings. MRI signed A-minus-B contrast is +0.213123, −0.023352 and +0.159455 for the three specified TR/TE pairs. The full inverse Fourier reconstruction has maximum absolute error 5.70 × 10⁻¹⁶; the symmetric central 33 × 33 mask retains 6.65% of the coefficients and yields a maximum imaginary residual of 1.61 × 10⁻¹⁶ and MSE 0.00835605. The restricted image exhibits loss of detail and ringing.

The ultrasound depth estimates are 15.0300, 29.9830 and 45.0130 mm, with errors smaller than the 0.03854 mm half-grid interval. The Doppler example yields 649.35065 Hz. The PET and SPECT count means are 315.375 and 89.326, respectively, for different simplified projection models, not directly comparable scanner sensitivity estimates. OCT peak depths are 31.41593 and 76.29582 µm; both localisation errors are smaller than half the 4.48799 µm depth-grid increment. The OCTA decorrelation map represents a constructed frame perturbation rather than blood flow. The analytical microscopy resolution is not a calibration of the blurred phantom.

The stage 02 NPZ was decoded: all 30 named entries were read and stored numerical values are finite in this run. Inspection of the archived arrays confirms the CT/MRI reconstruction MSEs, the conjugate-symmetric MRI mask, count means, and sampled ultrasound and OCT peak locations. These observations support the specified synthetic forward models and numerical comparisons, not scanner accuracy or clinical performance.

### MIP01.03 — Medical formats and physical geometry

The [geometry QC](output/03_geometry_qc.csv) reports a 12 × 48 × 64 synthetic voxel grid with spacing (2, 0.8, 0.5) mm in depth/row/column order. The voxel volume is 0.8 mm³; 5,064 foreground voxels occupy 4,051.2 mm³. The [DICOM slice table](output/03_geometry_dicom_slices.csv) gives positions 30–52 mm at 2 mm intervals and stored codes 100/520 corresponding to artificial modality values −800/40. The recorded DICOM–NIfTI maximum intensity difference is zero. The original NIfTI affine maps column/row/depth indices to RAS world coordinates; the array uses a different axis ordering from DICOM. The [annotation table](output/03_geometry_annotations.csv) records a half-open box (12, 9, 52, 39) with 40 × 30 pixel extent. The independent [grouped manifest](output/03_split_examples.csv) contains 12 subjects, 24 studies and 48 series, assigned 6/3/3 subjects to Train/Validation/Test without overlap. Optional public teaching examples are not part of the recorded evidence.

### MIP01.04 — Spatial enhancement and filtering

The [filter table](output/04_filter_quality.csv) records six methods including input under each of two corruptions on the same 192 × 192 reference. Gaussian-noise input MSE is 0.00884035. Gaussian σ=1 reduces it to 0.00157186, but boundary-band MSE increases from 0.00919774 to 0.02374543. Bilateral filtering minimises boundary-band MSE (0.00306452). Gaussian σ=2 gives the highest SSIM (0.865224) but boundary gradient ratio 0.565057. For impulse noise, median filtering reduces MSE from 0.01871265 to 0.000287297 and gives SSIM 0.995134. The corruption types are not matched for noise power.

| Corruption | Method | Global MSE | SSIM | Boundary-band MSE |
| --- | --- | ---: | ---: | ---: |
| Gaussian | Input | 0.008840 | 0.163000 | 0.009198 |
| Gaussian | Gaussian σ = 1 | 0.001572 | 0.635894 | 0.023745 |
| Gaussian | Bilateral | 0.002445 | 0.360481 | 0.003065 |
| Gaussian | Gaussian σ = 2 | 0.002003 | 0.865224 | 0.045752 |
| Impulse | Input | 0.018713 | 0.280051 | 0.016111 |
| Impulse | Median 3 × 3 | 0.000287 | 0.995134 | 0.007913 |

The table highlights selected trade-offs; the linked CSV retains all 12 method-condition rows.

![Recorded spatial filtering comparison](output/04_enhancement_filters.png)

*Spatial filter results for the specified synthetic perturbations; see the filter table for quantitative comparisons.*

The [contrast table](output/04_enhancement_contrast.csv) shows changes in display-scale foreground–background mean difference from 0.613996 (input) to 0.229186 (scikit-image CLAHE) and background SD from 0.095504 to 0.276637. OpenCV and scikit-image parameters differ. The [edge table](output/04_enhancement_edge_checks.csv) gives Canny boundary coverage 1.0 and outside-tolerance fraction 0.605357; the tolerance is two axis-connected grid steps, not a physical Euclidean distance.

### MIP01.05 — Frequency and multiscale representations

The [25-row comparison](output/05_reconstruction_errors.csv) gives direct-DFT versus FFT maximum error 3.67 × 10⁻¹⁶ and residual modulation SD 0.349097 before versus 0.000406984 after anti-alias filtering for the specified decimation pattern. Gaussian cutoff 0.12 cycles/pixel minimises global MSE (0.00159634), while cutoff 0.25 minimises inner-boundary MSE (0.0245125). The inner boundary differs from MIP01.04's wider band. DCT truncation on the 24 × 24 reference gives MSE 0.0148996, 0.00357890 and 0.000396802 for 16, 64 and 256 retained coefficients. With the three-level periodised wavelet procedure, Haar, db2 and sym4 give MSE 0.00204577, 0.00215672 and 0.00196838. Retaining all pyramid residuals yields maximum reconstruction error 5.55 × 10⁻¹⁷. Exact inversion and deliberately lossy filtering are different experiments.

| Retained DCT coefficients | Global MSE |
| ---: | ---: |
| 16 | 0.01489957 |
| 64 | 0.00357890 |
| 256 | 0.00039680 |

![Recorded frequency filter comparison](output/05_multiscale_frequency_filters.png)

*Frequency-filter comparison on the synthetic reference and noisy image; global and inner-boundary error have different minimisers.*

### MIP01.06 — Morphology, moments and classical features

The [morphology table](output/06_features_morphology.csv) gives Dice 0.979697 after corruption and 0.994179 after combined cleaning. Otsu yields Dice 0.998902, fixed threshold 0.996086 and local threshold 0.516906 (recall 0.350337). Cleaned Otsu yields one connected region of 6,389 pixels; its binary overlap equals the watershed foreground overlap, which cannot establish instance separation. Flood filling is reference-assisted because its seed comes from the known mask.

The [invariance table](output/06_invariance_metrics.csv) gives relative raw-Hu L2 changes of 9.12 × 10⁻¹⁸ (translation), 0.00043225 (rotation), 0.00708956 (scale) and 0.00507717 (boundary noise). Reflection reverses the seventh Hu sign. Fixed-disc Zernike/pseudo-Zernike magnitude changes are 0.00030153/0.00073588 for rotation and 0.577646/0.710062 for translation. The descriptors do not remove translation or scaling in the fixed-disc experiment.

| Transform | Hu raw relative L2 change (%) | Zernike magnitude (%) | Pseudo-Zernike magnitude (%) |
| --- | ---: | ---: | ---: |
| Translation | ≈ 0 | 57.7646 | 71.0062 |
| Rotation | 0.0432 | 0.0302 | 0.0736 |
| Scaling | 0.7090 | 26.7715 | 34.7484 |
| Boundary noise | 0.5077 | 0.3369 | 0.5780 |

In the [orthogonal reconstruction comparison](output/06_features_orthogonal_errors.csv), Hahn minimises global MSE at 64 coefficients (0.00433979), while Krawtchouk minimises ROI MSE (0.00600059). At 256 coefficients Krawtchouk gives global MSE 0.000493028 and ROI MSE 0.00156844. The QR-derived functions are low-order teaching constructions. The [long-form feature table](output/06_classical_features.csv) contains 1,142 values; HOG length is 19,044, horizontal 16-level GLCM contrast changes from 0.048847 to 5.030750 under noise, and horizontal run count from 432 to 5,269. HOG and LBP are computed over the image, not confined to the ROI; masked GLCM and ROI statistics retain their specific support.

### MIP01.07 — Quality, repeatability and statistical evaluation

The [quality table](output/07_quality_metrics.csv) records 26 conditions across direct perturbations, reused filters and strength sweeps. Identity MSE is zero and SSIM one. Increasing Gaussian noise SD from 0.02 to 0.20 reduces PSNR from 33.9717 to 15.6153 dB and SSIM from 0.724729 to 0.091746. Blur σ=1 retains SSIM 0.975048 but inner-boundary MSE 0.042345. Adding 0.08 to the reference raises ROI SNR from 31.4172 to 34.7325, while CNR remains 27.2039 and MSE is 0.0064. These proxy ratios cannot replace reference fidelity.

The [repeat measurements](output/07_quality_repeat_measurements.csv) and [interval table](output/07_repeatability_intervals.csv) give 40 pairs, mean difference −0.000273921, within-object SD 0.00130226, repeatability coefficient 0.00360967 and descriptive agreement limits [−0.00388359, 0.00333575]. The [60 paired filter comparisons](output/07_quality_paired_comparisons.csv) give mean Gaussian MSE 0.00159745 and median MSE 0.00186463. Mean paired difference is −0.000267182, 95% t interval [−0.000272320, −0.000262045], percentile-bootstrap interval [−0.000272154, −0.000262261]; all 60 differences favour Gaussian global MSE for this fixed simulation. These intervals quantify simulation uncertainty conditional on one object, not uncertainty across patients.

| Repeatability or paired comparison | Recorded result |
| --- | ---: |
| Repeat pairs / acquisitions | 40 / 80 |
| Within-object SD | 0.00130226 |
| Repeatability coefficient | 0.00360967 |
| CV | 0.1718% |
| Agreement limits | [−0.00388359, 0.00333575] |
| Paired filter acquisitions | 60 |
| Mean Gaussian minus median MSE | −0.000267182 |
| 95% paired t interval | [−0.000272320, −0.000262045] |
| 95% percentile-bootstrap interval | [−0.000272154, −0.000262261] |

![Recorded paired-filter intervals](output/07_quality_paired_intervals.png)

*Paired global MSE comparison for the simulated acquisitions; uncertainty is conditional on the specified object and noise model.*

The [group assignments](output/07_quality_group_splits.csv) comprise 20 artificial subjects with 60 records (12/4/4 subjects in Train/Validation/Test, no overlap). The [scaling table](output/07_quality_train_scaling.csv) gives training mean 0.279557 and SD 0.257396, applied unchanged to each partition. Validation and Test retain different transformed means and SDs as expected. The six [QC rows](output/07_quality_image_qc.csv) contain finite 192 × 192 arrays in the declared intensity range.

## 7. Robustness, Uncertainty and Additional Analyses

### 7.1 Numerical correctness, sampling and boundary effects

The synthetic experiments distinguish representation error, numerical round-off, boundary effects, spatial discretisation and loss of detail. The filtering and feature comparisons vary controlled noise, blur, intensity transformation and relevant settings. Noise-severity comparisons share a random field and are paired, not independent replicates. Repeatability and paired uncertainty in MIP01.07 refer to independent synthetic acquisition simulations of a specified object.

Exact transform checks do not establish fidelity after coefficient truncation. A method can improve MSE while worsening boundary localisation. The two boundary definitions used in stages 04 and 05/07 differ; a single global ranking is inappropriate across incompatible supports.

### 7.2 Descriptor sensitivity and controlled comparisons

The fixed-disc moment comparisons distinguish theoretical invariance from numerical behaviour under translation, rotation, scale and noise. Discrete resampling changes the support and values. The candidate mask comparison includes a reference-assisted flood seed, which is not a fully independent segmentation baseline. The binary watershed overlap does not establish separation of instances. The low-order polynomial reconstructions are teaching demonstrations, not a certified radiomics benchmark.

### 7.3 Repeatability, paired uncertainty and grouping

The repeatability limits and paired intervals concern a defined synthetic object. They do not quantify variability across patients or scanners. Random record splitting illustrates potential overlap (10 artificial identifiers), while group splitting retains distinct identities; training-only fitting preserves the information boundary. No predictive generalisation metric is calculated for the split demonstration.

### 7.4 Reproduction limits

The named saved evidence supports inspection and targeted numerical verification. The full sequence has recorded executions, but an independent end-to-end reproduction in a fresh Colab runtime is not established. No external cohort, expert clinical annotation, prospective or deployment evaluation was performed. Negative and mixed outcomes remain visible.

## 8. Current Outputs and Reproducibility

The seven notebooks provide **83 current output files** in [`output/`](output/): 25 CSV tables, seven NPZ archives and 51 experimental PNGs. All numerical tables and arrays are listed below by producing notebook; the figures retain the same stage prefix.

| Producing notebook | Current named evidence | Producer-to-consumer relationship |
| --- | --- | --- |
| [01 — Mathematical and Computational Foundations of Digital Images](code/notebooks/01_mathematical_computational_foundations.ipynb) (15 files) | `01_numerical_examples.csv`, `01_synthetic_images.npz`; 13 computed PNGs | Generated analytical arrays and phantom; downstream reference for 04–07. |
| [02 — Medical Imaging Physics, Modalities and Image Formation](code/notebooks/02_imaging_physics_and_formation.ipynb) (10 files) | `02_phantom_measurements.npz`, `02_physical_parameter_errors.csv`; 8 computed PNGs | Independent modality phantoms; no preceding saved array required. |
| [03 — Medical Image Formats, Coordinate Systems and Data Engineering](code/notebooks/03_image_formats_coordinates_and_data.ipynb) (8 files) | `03_data_manifest.csv`, `03_geometry_aligned_arrays.npz`, `03_geometry_annotations.csv`, `03_geometry_dicom_slices.csv`, `03_geometry_qc.csv`, `03_split_examples.csv`; 2 computed PNGs | Independent generated medical-format geometry and synthetic identity exercise. |
| [04 — Intensity Transformations, Spatial Filtering and Image Enhancement](code/notebooks/04_intensity_filtering_and_enhancement.ipynb) (12 files) | `04_enhancement_contrast.csv`, `04_enhancement_edge_checks.csv`, `04_enhancement_histograms.csv`, `04_filter_quality.csv`, `04_filtered_images.npz`; 7 computed PNGs | Reads stage 01 phantom; provides `04_filtered_images.npz` to 07. The quality CSV supplies comparison evidence, not a required runtime input. |
| [05 — Fourier, Wavelet and Multiscale Image Processing](code/notebooks/05_fourier_wavelet_multiscale.ipynb) (8 files) | `05_reconstruction_errors.csv`, `05_spectra.npz`; 6 computed PNGs | Reads stage 01 phantom; separate analytical transform examples. |
| [06 — Mathematical Morphology, Image Moments and Classical Features](code/notebooks/06_morphology_moments_classical_features.ipynb) (16 files) | `06_classical_features.csv`, `06_features_components.csv`, `06_features_morphology.csv`, `06_features_orthogonal_errors.csv`, `06_invariance_metrics.csv`, `06_morphology_masks.npz`; 10 computed PNGs | Reads stage 01 phantom and mask; feature/mask teaching outputs. |
| [07 — Image Quality, Statistical Analysis and Reproducibility](code/notebooks/07_image_quality_statistics_reproducibility.ipynb) (14 files) | `07_quality_group_splits.csv`, `07_quality_image_qc.csv`, `07_quality_metrics.csv`, `07_quality_paired_comparisons.csv`, `07_quality_reference_arrays.npz`, `07_quality_repeat_measurements.csv`, `07_quality_software_versions.csv`, `07_quality_train_scaling.csv`, `07_repeatability_intervals.csv`; 5 computed PNGs | Reads `01_synthetic_images.npz` and `04_filtered_images.npz`, checks the shared reference and mask, and recomputes quality metrics; separate simulation and grouping examples. |

Each stage owns its flat, stage-prefixed files. Reruns replace the stage's own current artefacts; downstream notebooks read compatible inputs. Curated [stage SVGs](images/) and the [study overview](images/study_overview.svg) are distinct from computed experimental figures. The shared [core utilities](../python_modules/core/) manage runtime setup, synchronisation, output download and restoration. Temporary archives and raw or restricted data are not committed.

Review existing tables and plots without running scientific cells. For re-execution, follow the [README execution guidance](README.md#4-running-and-reviewing-the-study), [study requirements](requirements.txt) and [repository requirements](../requirements.txt). In a fresh Colab runtime, retrieve the committed upstream files or restore their appropriate stage ZIP; the runtime checkout and local editor remain distinct.

Known-reference assertions, units, source conventions, deterministic seeds, compatible downstream checks and [focused numerical tests](tests/test_foundation_methods.py) are retained. The [software table](output/07_quality_software_versions.csv) records the Notebook 07 base seed and observed package versions, not a guarantee of identical behaviour across environments. The optional public metadata exercise remains separate. At study closure, the five existing foundation-method unit tests passed in a separate CPU Python environment using source files identical to the reviewed repository versions. The 12 shared filter conditions also agreed across the stage 04 and stage 07 saved metrics (MSE, PSNR, reference SNR and SSIM). Both synthetic grouped-split examples had zero subject overlap, and recalculation of the recorded repeat and paired-filter differences agreed with the saved summaries. These targeted checks and the recorded notebook executions do not establish independent end-to-end Colab reproduction.

## 9. Discussion, Limitations and Future Work

The learning programme establishes mathematical and computational foundations for later modality, recognition, geometry, reconstruction and quantitative-imaging tasks. Simplified forward models omit important scanner effects; resized public proxies do not retain original acquisition geometry; synthetic masks are not annotated patient anatomy. Spatial similarity or descriptor invariance is not evidence of clinical usefulness. Task-specific studies must establish their own data permissions, target definitions, independence, operating conditions and evaluation.

| Source of limitation | Consequence for interpretation |
| --- | --- |
| Synthetic objects and known masks | No evidence of clinical diagnostic or segmentation validity. |
| Simplified modality forward models | Numerical or analytical agreement does not establish actual scanner accuracy. |
| Finite grids and interpolation | Sampled geometry, boundaries and moment estimates depend on discretisation and support. |
| Corruption-specific and metric-specific comparisons | No universal best filter or descriptor follows from the observed rankings. |
| Conditional simulation uncertainty | Intervals do not generalise to patients or acquisition sites. |
| Optional public teaching examples | Not evaluated in the recorded run; no original clinical cohort is claimed. |
| Reproduction evidence | Recorded runs and targeted checks are distinct from independent full runtime reproduction. |

The seven-notebook programme is complete for its bounded educational and methodological scope. Independent scanner measurements, clinically annotated data, other objects/noise models or external acquisition conditions would constitute separately specified extensions. Subsequent studies should establish their own targets, permissions, physical conventions and independent evaluation. Finalising the current presentation does not close the wider Medical Image Processing programme.

**Sources:** [MedMNIST v2](https://doi.org/10.1038/s41597-022-01721-8), [DICOM standard](https://www.dicomstandard.org/current), [pydicom teaching examples](https://pydicom.github.io/pydicom/stable/reference/examples.html), [NiBabel NIfTI documentation](https://nipy.org/nibabel/nifti_images.html), [BIDS specification](https://bids-specification.readthedocs.io/), and [IBSI](https://theibsi.github.io/).
