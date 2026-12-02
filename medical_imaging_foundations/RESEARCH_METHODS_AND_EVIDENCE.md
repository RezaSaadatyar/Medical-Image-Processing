# Medical Imaging Foundations: Research Methods and Evidence

This document defines the scientific methods and evidence boundaries of the seven-stage V9 foundations programme. The [README](README.md) provides the current notebook navigation and running order.

## 1. Research Objective and Scope

The programme connects numerical representation, physical image formation, medical-format geometry, enhancement, transform methods, classical descriptors and quantitative evaluation. It uses controlled examples to establish mathematical correctness and explain limitations rather than test a hypothesis about disease or clinical outcomes. No supervised diagnostic model is trained.

## 2. Data Sources, Cohort and Target Definitions

MIP01.01 uses deterministic analytical arrays, a 192 × 192 synthetic two-region phantom and an independent 3D ellipsoid. The phantom has dimensionless intensities, a constructed Boolean foreground and seeded additive noise with clipping. The ellipsoid uses explicitly defined anisotropic physical spacing. MIP01.02 uses mathematical phantoms, material and relaxation parameters, simulated echoes, count measurements and optical profiles. These are separate modality analogues, not paired patient acquisitions.

MIP01.03 constructs DICOM slices, NIfTI volumes, raster arrays, masks, synthetic identities and metadata. An optional independent exercise reads technical metadata from pydicom CT/MR and NiBabel example files and the resized Training proxies PneumoniaMNIST, BreastMNIST and PathMNIST. These public examples do not establish an original clinical sampling frame, patient identity or scanner geometry. Source terms and permissions govern acquisition; the exercise exports technical metadata, not third-party image files.

Stages 04–07 consume the stage 01 synthetic phantom when appropriate; stage 07 additionally uses aligned stage 04 filter outputs. Generated repeated acquisitions and subject groups are explicitly synthetic. No clinical labels, patient cohort or clinical ground truth are represented.

## 3. Data Preparation and Representations

Stage 01 distinguishes row/column indexing, channel ordering, volume axes, numerical precision, spatial sampling and physical units. Its NPZ interface includes clean/noisy arrays, a Boolean mask, source convention, seed, independent ellipsoid geometry and software metadata. The phantom is not assigned a fabricated physical calibration. Stage 03 verifies DICOM modality transformations and physical slice ordering, NIfTI affine conventions, orientation and round trips, raster/container representations, annotation geometry and grouped identity.

Processing retains aligned grids and explicit intensity ranges. Nearest-neighbour interpolation preserves discrete label identities, whereas continuous interpolation is appropriate for scalar intensities. A display window is not a replacement for the source modality transform. For comparisons requiring a fitted normalisation, parameters are estimated only from the training partition.

## 4. Experimental Design and Evaluation

Analytical examples and independent numerical implementations are used to verify known-reference calculations. Model-specific modality outputs are compared only with compatible reference quantities and units. Controlled filtering uses the same clean phantom and separate Gaussian and impulse perturbations; global errors and edge-band measures answer different questions. Transform identities are separated from deliberate frequency or basis truncation.

Classical candidate masks are evaluated against a constructed foreground with overlap and spatial error maps. Fixed, global and local thresholds, flood filling and watershed have different assumptions; their information and preprocessing conditions are stated rather than treated as interchangeable methods. Moment and texture sensitivity is examined using controlled transformations, fixed descriptor settings and known region support. No unannotated clinical image is scored as anatomical ground truth.

Quality experiments use matched synthetic acquisitions and independent simulation units for paired confidence intervals. Pixels are not treated as independent patient observations. Group-disjoint partitions protect repeated records from leakage.

## 5. Methods, Models and Configurations

| Stage | Implemented methods and configurations |
| --- | --- |
| 01 | Python and NumPy operations, image and tensor representations, sampling/quantisation/interpolation, linear systems, SVD, finite differences, probability and noise, manual convolution and correlation, gradient descent, regularised least squares and PyTorch autograd |
| 02 | Gaussian PSF half-maximum interpolation, Beer–Lambert attenuation and Poisson counts, Radon projections and filtered back projection, MRI relaxation and conjugate-symmetric Fourier encoding, ultrasound time-of-flight/Doppler and sampled echo peaks, Rayleigh surrogate, PET/SPECT count models, OCT/OCTA and optical point-spread demonstrations |
| 03 | Synthetic DICOM and NIfTI encoding/decoding, modality transformation, LPS/RAS and affine geometry, raster/HDF5, annotation coordinates, BIDS-style organisation, grouped splits and optional public metadata inspection |
| 04 | Fixed intensity interval, display window, standardisation, gamma 0.6/1.6, histogram equalisation, CLAHE, 8-bit OpenCV interface comparison, mean/Gaussian/median/bilateral filters, Sobel, signed Laplacian, Canny and unsharp masking |
| 05 | Direct DFT and FFT, Nyquist/aliasing and leakage, amplitude and phase, frequency filtering, DCT, discrete wavelets, Gaussian/Laplacian pyramids and reconstruction checks |
| 06 | Erosion/dilation and derived operations, fixed threshold 0.45, Otsu and local threshold on a smoothed image (window 35, offset −0.08), connected components and watershed, geometric/central/normalised moments, Hu, Zernike and pseudo-Zernike, orthogonal polynomial bases, HOG/LBP/Gabor, masked GLCM and horizontal run lengths |
| 07 | Full-reference error, SSIM, explicit ROI SNR/CNR, paired repeats and agreement, noise/blur severity sweep, paired t and bootstrap intervals, grouped splits, training-only fitting and focused numerical QC |

Feature definitions use explicit axes, masks, quantisation and direction. The masked GLCM includes only pairs with both endpoints inside the ROI. Run lengths terminate at mask boundaries. The educational definitions do not constitute an IBSI-certified radiomics implementation.

## 6. Results and Comparative Analysis

### MIP01.01 — Mathematical and computational foundations

The 15 output files comprise 13 plots, the [numerical table](output/01_numerical_examples.csv) and the [array archive](output/01_synthetic_images.npz). Direct inspection of the 99 distinct CSV rows confirms that all 72 known-reference values satisfy the row-specific absolute and relative tolerances; the remaining 27 observations have no acceptance threshold. The manual valid correlation matrix is [[0, 2], [6, 8]] and the convolution matrix is [[12, 14], [18, 20]], with zero recorded maximum differences from their corresponding library calculations. The fitted slope and intercept approximate 1.499975 and −0.199987 for known targets 1.5 and −0.2. The regularised solution has a maximum absolute reference difference of approximately 1.22 × 10⁻¹⁰.

The archived Boolean foreground contains 6,371 pixels on the 192 × 192 grid. The independent 21 × 51 × 81 volume contains 7,853 foreground voxels with spacing (2, 0.8, 0.5) mm in depth/row/column order. Its sampled volume is 6,282.40 mm³ versus 6,333.45 mm³ analytically (0.806% relative discretisation error). Bilinear mask interpolation produces 3,584 fractional pixels. Rank-4 and rank-16 SVD squared approximation errors are 154.56 and 21.89, respectively. The mean gradient magnitude rises 11.65-fold under the defined Gaussian perturbation. Mean filtering reduces MSE by 78.77%, but the output exhibits softened boundaries. These findings are limited to the constructed arrays and specified experimental conditions.

The stage 01 NPZ was decoded: all 18 named entries were read, the numerical image arrays are finite, and the mask counts, spacing, affine and source convention agree with the documented interface. The noisy-reference MSE calculated directly from the stored arrays is 0.00884035, consistent with the CSV.

### MIP01.02 — Imaging physics and image formation

The 10 output files comprise eight plots, the [physical parameter table](output/02_physical_parameter_errors.csv) and the [phantom measurement archive](output/02_phantom_measurements.npz). The CSV contains 42 distinct records: 13 analytical comparisons, six population comparisons, five generating-parameter comparisons and 18 descriptive observations. These categories have different scientific meanings and are not combined into a universal pass count.

The Gaussian PSF FWHM is 2.355336 mm, differing from its analytical value by 0.000516 mm (0.0219%). Transmission for the specified attenuation example is 0.367879. Observed relative count standard deviations fall from 16.63% to 5.25% and 1.65% as the incident expectation increases. CT reconstruction MSE for 15, 45 and 180 views is 0.0179681, 0.00163161 and 0.00101076, respectively. The 94.37% reduction between 15 and 180 views is specific to the noiseless dimensionless phantom and FBP settings. MRI signed A-minus-B contrast is +0.213123, −0.023352 and +0.159455 for the three specified TR/TE pairs. The full inverse Fourier reconstruction has maximum absolute error 5.70 × 10⁻¹⁶; the symmetric central 33 × 33 mask retains 6.65% of the coefficients and yields a maximum imaginary residual of 1.61 × 10⁻¹⁶ and MSE 0.00835605. The restricted image exhibits loss of detail and ringing.

The ultrasound depth estimates are 15.0300, 29.9830 and 45.0130 mm, with errors smaller than the 0.03854 mm half-grid interval. The Doppler example yields 649.35065 Hz. The PET and SPECT count means are 315.375 and 89.326, respectively, for different simplified projection models, not directly comparable scanner sensitivity estimates. OCT peak depths are 31.41593 and 76.29582 µm; both localisation errors are smaller than half the 4.48799 µm depth-grid increment. The OCTA decorrelation map represents a constructed frame perturbation rather than blood flow. The analytical microscopy resolution is not a calibration of the blurred phantom.

The stage 02 NPZ was decoded: all 30 named entries were read and stored numerical values are finite in this run. Inspection of the archived arrays confirms the CT/MRI reconstruction MSEs, the conjugate-symmetric MRI mask, count means, and sampled ultrasound and OCT peak locations. These observations support the specified synthetic forward models and numerical comparisons, not scanner accuracy or clinical performance. ### MIP01.03 — Medical formats and physical geometry

The [geometry QC](output/03_geometry_qc.csv) reports a 12 × 48 × 64 synthetic voxel grid with spacing (2, 0.8, 0.5) mm in depth/row/column order. The voxel volume is 0.8 mm³; 5,064 foreground voxels occupy 4,051.2 mm³. The [DICOM slice table](output/03_geometry_dicom_slices.csv) gives positions 30–52 mm at 2 mm intervals and stored codes 100/520 corresponding to artificial modality values −800/40. The recorded DICOM–NIfTI maximum intensity difference is zero. The original NIfTI affine maps column/row/depth indices to RAS world coordinates; the array uses a different axis ordering from DICOM. The [annotation table](output/03_geometry_annotations.csv) records a half-open box (12, 9, 52, 39) with 40 × 30 pixel extent. The independent [grouped manifest](output/03_split_examples.csv) contains 12 subjects, 24 studies and 48 series, assigned 6/3/3 subjects to Train/Validation/Test without overlap. Optional public teaching examples are not part of the recorded evidence.

### MIP01.04 — Spatial enhancement and filtering

The [filter table](output/04_filter_quality.csv) records six methods including input under each of two corruptions on the same 192 × 192 reference. Gaussian-noise input MSE is 0.00884035. Gaussian σ=1 reduces it to 0.00157186, but boundary-band MSE increases from 0.00919774 to 0.02374543. Bilateral filtering minimises boundary-band MSE (0.00306452). Gaussian σ=2 gives the highest SSIM (0.865224) but boundary gradient ratio 0.565057. For impulse noise, median filtering reduces MSE from 0.01871265 to 0.000287297 and gives SSIM 0.995134. The corruption types are not matched for noise power. The [contrast table](output/04_enhancement_contrast.csv) shows changes in display-scale foreground–background mean difference from 0.613996 (input) to 0.229186 (scikit-image CLAHE) and background SD from 0.095504 to 0.276637. OpenCV and scikit-image parameters differ. The [edge table](output/04_enhancement_edge_checks.csv) gives Canny boundary coverage 1.0 and outside-tolerance fraction 0.605357; the tolerance is two axis-connected grid steps, not a physical Euclidean distance.

### MIP01.05 — Frequency and multiscale representations

The [25-row comparison](output/05_reconstruction_errors.csv) gives direct-DFT versus FFT maximum error 3.67 × 10⁻¹⁶ and residual modulation SD 0.349097 before versus 0.000406984 after anti-alias filtering for the specified decimation pattern. Gaussian cutoff 0.12 cycles/pixel minimises global MSE (0.00159634), while cutoff 0.25 minimises inner-boundary MSE (0.0245125). The inner boundary differs from MIP01.04's wider band. DCT truncation on the 24 × 24 reference gives MSE 0.0148996, 0.00357890 and 0.000396802 for 16, 64 and 256 retained coefficients. With the three-level periodised wavelet procedure, Haar, db2 and sym4 give MSE 0.00204577, 0.00215672 and 0.00196838. Retaining all pyramid residuals yields maximum reconstruction error 5.55 × 10⁻¹⁷. Exact inversion and deliberately lossy filtering are different experiments.

### MIP01.06 — Morphology, moments and classical features

The [morphology table](output/06_features_morphology.csv) gives Dice 0.979697 after corruption and 0.994179 after combined cleaning. Otsu yields Dice 0.998902, fixed threshold 0.996086 and local threshold 0.516906 (recall 0.350337). Cleaned Otsu yields one connected region of 6,389 pixels; its binary overlap equals the watershed foreground overlap, which cannot establish instance separation. Flood filling is reference-assisted because its seed comes from the known mask.

The [invariance table](output/06_invariance_metrics.csv) gives relative raw-Hu L2 changes of 9.12 × 10⁻¹⁸ (translation), 0.00043225 (rotation), 0.00708956 (scale) and 0.00507717 (boundary noise). Reflection reverses the seventh Hu sign. Fixed-disc Zernike/pseudo-Zernike magnitude changes are 0.00030153/0.00073588 for rotation and 0.577646/0.710062 for translation. The descriptors do not remove translation or scaling in the fixed-disc experiment.

In the [orthogonal reconstruction comparison](output/06_features_orthogonal_errors.csv), Hahn minimises global MSE at 64 coefficients (0.00433979), while Krawtchouk minimises ROI MSE (0.00600059). At 256 coefficients Krawtchouk gives global MSE 0.000493028 and ROI MSE 0.00156844. The QR-derived functions are low-order teaching constructions. The [long-form feature table](output/06_classical_features.csv) contains 1,142 values; HOG length is 19,044, horizontal 16-level GLCM contrast changes from 0.048847 to 5.030750 under noise, and horizontal run count from 432 to 5,269. HOG and LBP are computed over the image, not confined to the ROI; masked GLCM and ROI statistics retain their specific support.

### MIP01.07 — Quality, repeatability and statistical evaluation

The [quality table](output/07_quality_metrics.csv) records 26 conditions across direct perturbations, reused filters and strength sweeps. Identity MSE is zero and SSIM one. Increasing Gaussian noise SD from 0.02 to 0.20 reduces PSNR from 33.9717 to 15.6153 dB and SSIM from 0.724729 to 0.091746. Blur σ=1 retains SSIM 0.975048 but inner-boundary MSE 0.042345. Adding 0.08 to the reference raises ROI SNR from 31.4172 to 34.7325, while CNR remains 27.2039 and MSE is 0.0064. These proxy ratios cannot replace reference fidelity.

The [repeat measurements](output/07_quality_repeat_measurements.csv) and [interval table](output/07_repeatability_intervals.csv) give 40 pairs, mean difference −0.000273921, within-object SD 0.00130226, repeatability coefficient 0.00360967 and descriptive agreement limits [−0.00388359, 0.00333575]. The [60 paired filter comparisons](output/07_quality_paired_comparisons.csv) give mean Gaussian MSE 0.00159745 and median MSE 0.00186463. Mean paired difference is −0.000267182, 95% t interval [−0.000272320, −0.000262045], percentile-bootstrap interval [−0.000272154, −0.000262261]; all 60 differences favour Gaussian global MSE for this fixed simulation. These intervals quantify simulation uncertainty conditional on one object, not uncertainty across patients.

The [group assignments](output/07_quality_group_splits.csv) comprise 20 artificial subjects with 60 records (12/4/4 subjects in Train/Validation/Test, no overlap). The [scaling table](output/07_quality_train_scaling.csv) gives training mean 0.279557 and SD 0.257396, applied unchanged to each partition. Validation and Test retain different transformed means and SDs as expected. The six [QC rows](output/07_quality_image_qc.csv) contain finite 192 × 192 arrays in the declared intensity range.

## 7. Robustness, Uncertainty and Additional Analyses

The synthetic experiments distinguish representation error, numerical round-off, boundary effects, spatial discretisation and loss of detail. The filtering and feature comparisons vary controlled noise, blur, intensity transformation and relevant settings. Noise-severity comparisons share a random field and are paired, not independent replicates. Repeatability and paired uncertainty in MIP01.07 refer to independent synthetic acquisition simulations of a specified object. The resulting intervals do not support clinical or population generalisation. Negative and mixed outcomes are retained when observed.

## 8. Current Outputs and Reproducibility

| Stage | Main named current outputs | Reference |
| --- | --- | --- |
| 01 | `01_synthetic_images.npz`, `01_numerical_examples.csv` | Synthetic mathematical references |
| 02 | `02_phantom_measurements.npz`, `02_physical_parameter_errors.csv` | Independent modality phantoms |
| 03 | `03_data_manifest.csv`, `03_geometry_qc.csv`, `03_split_examples.csv` | Generated medical-format files; optional public examples |
| 04 | `04_filtered_images.npz`, `04_filter_quality.csv` | Stage 01 phantom |
| 05 | `05_spectra.npz`, `05_reconstruction_errors.csv` | Stage 01 phantom and independent analytical signals |
| 06 | `06_classical_features.csv`, `06_invariance_metrics.csv`, `06_morphology_masks.npz` | Stage 01 phantom and mask |
| 07 | `07_quality_metrics.csv`, `07_repeatability_intervals.csv` | Stage 01 phantom and stage 04 filtered arrays |

Each stage owns its flat, stage-prefixed files. Reruns replace the stage's current files. Scientific figures are computed from the run; overview SVGs in [images/](images/) are separate conceptual representations unless identified as containing recorded evidence. The shared download and restoration utilities package and restore current compatible stage outputs. The runtime checkout, local checkout and remote Git branch are distinct environments. Temporary archives and raw or restricted data are not committed.

Known-reference assertions, units, source conventions, deterministic seeds and compatible downstream checks are retained. Software metadata may be stored with numerical arrays without printing routine version inventories. Confirm full runtime and output validity from the executed notebooks and actual artefacts.

## 9. Discussion, Limitations and Future Work

The learning programme establishes mathematical and computational foundations for later modality, recognition, geometry, reconstruction and quantitative-imaging tasks. Simplified forward models omit important scanner effects; resized public proxies do not retain original acquisition geometry; synthetic masks are not annotated patient anatomy. Spatial similarity or descriptor invariance is not evidence of clinical usefulness. Task-specific studies must establish their own data permissions, target definitions, independence, operating conditions and evaluation.

**Sources:** [MedMNIST v2](https://doi.org/10.1038/s41597-022-01721-8), [DICOM standard](https://www.dicomstandard.org/current), [pydicom teaching examples](https://pydicom.github.io/pydicom/stable/reference/examples.html), [NiBabel NIfTI documentation](https://nipy.org/nibabel/nifti_images.html), [BIDS specification](https://bids-specification.readthedocs.io/), and [IBSI](https://theibsi.github.io/).
