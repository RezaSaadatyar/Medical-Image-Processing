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

MIP01.01's final recorded execution and exports are in [commit 6fe52dd](https://github.com/RezaSaadatyar/Medical-Image-Processing/commit/6fe52dde9b89357955075e86076126d2837f541d). All 21 code cells have recorded execution counts without recorded errors. The 15 output files comprise 13 plots, the [numerical table](output/01_numerical_examples.csv) and the [array archive](output/01_synthetic_images.npz). Direct inspection of the 99 distinct CSV rows confirms that all 72 known-reference values satisfy the row-specific absolute and relative tolerances; the remaining 27 observations have no acceptance threshold. The manual valid correlation matrix is [[0, 2], [6, 8]] and the convolution matrix is [[12, 14], [18, 20]], with zero recorded maximum differences from their corresponding library calculations. The fitted slope and intercept approximate 1.499975 and −0.199987 for known targets 1.5 and −0.2. The regularised solution has a maximum absolute reference difference of approximately 1.22 × 10⁻¹⁰.

The archived Boolean foreground contains 6,371 pixels on the 192 × 192 grid. The independent 21 × 51 × 81 volume contains 7,853 foreground voxels with spacing (2, 0.8, 0.5) mm in depth/row/column order. Its sampled volume is 6,282.40 mm³ versus 6,333.45 mm³ analytically (0.806% relative discretisation error). Bilinear mask interpolation produces 3,584 fractional pixels. Rank-4 and rank-16 SVD squared approximation errors are 154.56 and 21.89, respectively. The mean gradient magnitude rises 11.65-fold under the defined Gaussian perturbation. Mean filtering reduces MSE by 78.77%, but the output exhibits softened boundaries. These findings are limited to the constructed arrays and specified experimental conditions.

The stage 01 NPZ was decoded: all 18 named entries were read, the numerical image arrays are finite, and the mask counts, spacing, affine and source convention agree with the documented interface. The noisy-reference MSE calculated directly from the stored arrays is 0.00884035, consistent with the CSV. The recorded code cells, execution counts and outputs are retained unchanged in the final presentation revision.

MIP01.02's recorded execution and exports are in [commit e5c95bb](https://github.com/RezaSaadatyar/Medical-Image-Processing/commit/e5c95bb57108a26418ee117c8b2777428c275f86). All 10 code cells have recorded execution counts without recorded errors. The 10 output files comprise eight plots, the [physical parameter table](output/02_physical_parameter_errors.csv) and the [phantom measurement archive](output/02_phantom_measurements.npz). The CSV contains 42 distinct records: 13 analytical comparisons, six population comparisons, five generating-parameter comparisons and 18 descriptive observations. These categories have different scientific meanings and are not combined into a universal pass count.

The Gaussian PSF FWHM is 2.355336 mm, differing from its analytical value by 0.000516 mm (0.0219%). Transmission for the specified attenuation example is 0.367879. Observed relative count standard deviations fall from 16.63% to 5.25% and 1.65% as the incident expectation increases. CT reconstruction MSE for 15, 45 and 180 views is 0.0179681, 0.00163161 and 0.00101076, respectively. The 94.37% reduction between 15 and 180 views is specific to the noiseless dimensionless phantom and FBP settings. MRI signed A-minus-B contrast is +0.213123, −0.023352 and +0.159455 for the three specified TR/TE pairs. The full inverse Fourier reconstruction has maximum absolute error 5.70 × 10⁻¹⁶; the symmetric central 33 × 33 mask retains 6.65% of the coefficients and yields a maximum imaginary residual of 1.61 × 10⁻¹⁶ and MSE 0.00835605. The restricted image exhibits loss of detail and ringing.

The ultrasound depth estimates are 15.0300, 29.9830 and 45.0130 mm, with errors smaller than the 0.03854 mm half-grid interval. The Doppler example yields 649.35065 Hz. The PET and SPECT count means are 315.375 and 89.326, respectively, for different simplified projection models, not directly comparable scanner sensitivity estimates. OCT peak depths are 31.41593 and 76.29582 µm; both localisation errors are smaller than half the 4.48799 µm depth-grid increment. The OCTA decorrelation map represents a constructed frame perturbation rather than blood flow. The analytical microscopy resolution is not a calibration of the blurred phantom.

The stage 02 NPZ was decoded: all 30 named entries were read and stored numerical values are finite in this run. Inspection of the archived arrays confirms the CT/MRI reconstruction MSEs, the conjugate-symmetric MRI mask, count means, and sampled ultrasound and OCT peak locations. These observations support the specified synthetic forward models and numerical comparisons, not scanner accuracy or clinical performance. The code and recorded outputs remain unchanged in the presentation revision. Evidence review for stages 01 and 02 is not an independent full notebook rerun. Stages 03–07 have not yet been executed; their proposed comparisons and conceptual figures must not be presented as observations.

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
