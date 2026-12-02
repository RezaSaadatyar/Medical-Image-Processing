# Medical Imaging Foundations

![Seven-stage scientific learning programme](images/study_overview.svg)

*Figure 1. Conceptual learning progression from mathematical image representation to physical models, processing, features and scientific evaluation.*

A reproducible educational reference for the mathematical, physical and computational foundations of medical imaging. Controlled synthetic examples provide known answers; optional public teaching files demonstrate real-world metadata and file conventions. The programme does not train a diagnostic model or establish clinical validity.

**Status:** All seven V9 notebooks contain scientific implementations and saved numerical evidence. The programme uses controlled synthetic examples; the optional public teaching exercise is separate from the recorded results.

**Detailed methods and evidence:** [RESEARCH_METHODS_AND_EVIDENCE.md](RESEARCH_METHODS_AND_EVIDENCE.md).

## 1. Dataset and Experimental Protocol

| Source | Scientific use |
| --- | --- |
| Analytical arrays and the seeded two-region phantom | Image representation, controlled perturbations and numerical verification |
| Independent ellipsoid and modality-specific phantoms | Physical units, geometry, forward operators and reconstruction |
| Generated DICOM, NIfTI, raster and HDF5 representations | File decoding, coordinate alignment, annotations and synthetic subject-level splits |
| Optional pydicom CT/MR, NiBabel and MedMNIST teaching examples | Source metadata and modality representation; access and publication permissions must be checked |

Synthetic data have no patient labels or scanner calibration unless explicitly constructed as a known-reference physical model. MedMNIST examples are resized Training proxies, not patient cohorts; no patient-level accuracy or original geometry is inferred. No third-party source image is exported by the optional metadata exercise.

## 2. Experimental Programme

| Stage | Notebook | Main methods | Evidence |
| --- | --- | --- | --- |
| 01 | [Mathematical and Computational Foundations of Digital Images](code/notebooks/01_mathematical_computational_foundations.ipynb) | Python/NumPy, arrays, geometry, sampling, linear algebra, calculus, probability, convolution and optimisation | Saved numerical evidence |
| 02 | [Medical Imaging Physics, Modalities and Image Formation](code/notebooks/02_imaging_physics_and_formation.ipynb) | X-ray/CT, MRI, ultrasound, PET/SPECT, OCT/OCTA and microscopy | Saved numerical evidence |
| 03 | [Medical Image Formats, Coordinate Systems and Data Engineering](code/notebooks/03_image_formats_coordinates_and_data.ipynb) | DICOM/NIfTI, raster formats, affines, annotations, metadata, identities and grouped splits | Saved numerical evidence |
| 04 | [Intensity Transformations, Spatial Filtering and Image Enhancement](code/notebooks/04_intensity_filtering_and_enhancement.ipynb) | Histogram, windowing, gamma, CLAHE, spatial filters, edges and noise-specific comparisons | Saved numerical evidence |
| 05 | [Fourier, Wavelet and Multiscale Image Processing](code/notebooks/05_fourier_wavelet_multiscale.ipynb) | Direct DFT, FFT, sampling, frequency filters, DCT, wavelets and pyramids | Saved numerical evidence |
| 06 | [Mathematical Morphology, Image Moments and Classical Features](code/notebooks/06_morphology_moments_classical_features.ipynb) | Morphology, candidate masks, geometric and orthogonal moments, HOG, LBP, Gabor, GLCM and run lengths | Saved numerical evidence |
| 07 | [Image Quality, Statistical Analysis and Reproducibility](code/notebooks/07_image_quality_statistics_reproducibility.ipynb) | MSE/PSNR/SSIM, SNR/CNR, repeatability, paired intervals, grouped splits and QC | Saved numerical evidence |

Each notebook begins with a scientific overview, a separate Colab setup, grouped imports, theory and worked numerical examples, implementation and interpretation. Stages 02 and 03 use independent examples; stages 04–07 require compatible stage 01 arrays, and stage 07 also consumes stage 04 filter arrays. The scientific learning order is not a requirement to rerun every preceding stage.

## 3. Main Results

MIP01.01 provides 15 saved files, including 13 computed plots, the [numerical table](output/01_numerical_examples.csv) and the [synthetic arrays](output/01_synthetic_images.npz). All 72 reference comparisons in the 99-row table satisfy their specified tolerances; 27 rows are descriptive. The stored arrays contain 6,371 foreground pixels on the 192 × 192 phantom grid and 7,853 foreground voxels in the independent ellipsoid. The ellipsoid volume differs from its analytical reference by 0.806%. Mean filtering reduces MSE from 0.00884035 to 0.00187678 (78.77%) under the defined synthetic noise condition, while visibly softening the boundaries. The recorded regularised solution agrees with its direct reference to a maximum component error of approximately 1.22 × 10⁻¹⁰. These are results of the specified mathematical examples, not clinical performance estimates.

MIP01.02 provides 10 saved files, including eight computed plots, the [physical parameter table](output/02_physical_parameter_errors.csv) and the [phantom measurement archive](output/02_phantom_measurements.npz). The 42 numerical records distinguish analytical references (13), population expectations (6), generating parameters (5) and descriptive observations (18). The sampled Gaussian PSF FWHM is 2.355336 mm versus 2.354820 mm analytically. For the dimensionless CT phantom, FBP MSE decreases from 0.0179681 (15 views) to 0.00101076 (180 views), a 94.37% reduction. The symmetric central MRI frequency mask retains 1,089 coefficients; its reconstructed image has MSE 0.00835605 and maximum imaginary residual 1.61 × 10⁻¹⁶. The three sampled ultrasound depth errors are at most 0.03003 mm, while the OCT peaks at 31.41593 and 76.29582 µm are consistent with the 4.48799 µm depth grid and prescribed search neighbourhoods. The archive contains 30 named entries. These are controlled synthetic results, not scanner or clinical validation.

The remaining stages provide complementary evidence:

| Stage | Selected recorded findings | Numerical evidence |
| --- | --- | --- |
| 03 | 12 × 48 × 64 voxel grid; 0.8 mm³ voxel volume; 4,051.2 mm³ mask volume; zero DICOM–NIfTI intensity difference; 12 synthetic subjects without partition overlap | [Geometry QC](output/03_geometry_qc.csv), [splits](output/03_split_examples.csv) |
| 04 | Gaussian σ=1 minimises global MSE (0.001572) for Gaussian noise; bilateral minimises boundary-band MSE (0.003065). Median minimises impulse-noise MSE (0.0002873) | [Filter quality](output/04_filter_quality.csv), [contrast](output/04_enhancement_contrast.csv), [edge checks](output/04_enhancement_edge_checks.csv) |
| 05 | DFT–FFT maximum difference 3.67 × 10⁻¹⁶; Gaussian low-pass before decimation reduces interior modulation SD from 0.34910 to 0.000407; pyramid reconstruction error 5.55 × 10⁻¹⁷ | [Reconstruction errors](output/05_reconstruction_errors.csv) |
| 06 | Otsu Dice 0.9989 versus local threshold 0.5169; Zernike magnitude relative change 0.0302% for rotation and 57.76% for translation on the fixed disc; Krawtchouk MSE 0.000493 at 256 coefficients | [Morphology](output/06_features_morphology.csv), [invariance](output/06_invariance_metrics.csv), [reconstruction](output/06_features_orthogonal_errors.csv) |
| 07 | 40 repeat pairs, within-object SD 0.001302; 60 paired Gaussian-minus-median MSE differences, mean −0.00026718 and 95% t interval [−0.00027232, −0.00026204]; grouped split 12/4/4 subjects without overlap | [Quality](output/07_quality_metrics.csv), [intervals](output/07_repeatability_intervals.csv), [scaling](output/07_quality_train_scaling.csv) |

The preferred method depends on the target quantity and perturbation. These synthetic results do not establish clinical validity or population generalisation.

## 4. Running and Reviewing the Study

Synchronise the repository in VS Code and open the numbered V9 notebook. Connect to Google Colab and run the setup and imports followed by the scientific cells. The setup clones the repository only if missing; shared core utilities manage imports and notebook synchronisation. Do not assume that a locally open notebook has refreshed merely because its remote runtime checkout has updated.

Each stage creates `medical_imaging_foundations/output/` under the runtime repository root and writes its owned stage-prefixed files. In Colab the repository normally resides at `/content/Medical-Image-Processing`. The final cell calls the shared download helper, which packages matching current files into `/content/medical_imaging_foundations_Notebook_XX_Outputs.zip` for manual retrieval through Colab Contents. It does not transfer files to the local machine automatically. Use the current archive contents and commit only reviewed, permitted outputs; the ZIP itself is not committed. Keep file sizes within the repository publication policy.

If a fresh runtime does not contain the upstream files, synchronise the committed outputs or upload their named stage ZIP to `/content`. The shared restoration helper reads current compatible artefacts without recomputing historical data. The optional public-source exercise in stage 03 is off by default; enable it only after confirming access and usage permissions. Temporary source data and caches remain outside published outputs.

## 5. Files and Saved Outputs

| Stage | Main named outputs | Input / reference |
| --- | --- | --- |
| 01 | `01_synthetic_images.npz`, `01_numerical_examples.csv` | Synthetic mathematical references |
| 02 | `02_phantom_measurements.npz`, `02_physical_parameter_errors.csv` | Independent modality phantoms |
| 03 | `03_data_manifest.csv`, `03_geometry_qc.csv`, `03_split_examples.csv` | Generated medical-format files; optional public examples |
| 04 | `04_filtered_images.npz`, `04_filter_quality.csv` | Stage 01 phantom |
| 05 | `05_spectra.npz`, `05_reconstruction_errors.csv` | Stage 01 phantom and independent analytical signals |
| 06 | `06_classical_features.csv`, `06_invariance_metrics.csv`, `06_morphology_masks.npz` | Stage 01 phantom and mask |
| 07 | `07_quality_metrics.csv`, `07_repeatability_intervals.csv` | Stage 01 phantom and stage 04 filtered arrays |

Supporting computed figures and scientifically useful numerical tables also use the producing stage prefix. NPZ retains numerical arrays, masks and associated geometry or settings; CSV stores tabular measurements and metadata. The archive and CSV of stage 01 are complementary, not interchangeable.

- [code/src/](code/src/): reusable source readers, processing, segmentation, features and quality utilities.
- [images/](images/): editable overview and stage SVGs.
- [requirements.txt](requirements.txt): study-specific dependencies.
- [tests/](tests/): retained focused foundation-method tests.

## 6. Interpretation and Scope

Known-reference tests establish correctness for defined examples, not scanner performance or diagnostic accuracy. Filtering may alter spatial detail; interpolation and orientation affect measurement; moment and texture invariance depends on discretisation and settings. Independent simulation units support conditional statistical comparisons, not clinical population inference. Later supervised and imaging studies must specify their own source access, targets, partition governance and evaluation.

**Sources:** [MedMNIST](https://medmnist.com/) and its [v2 paper](https://doi.org/10.1038/s41597-022-01721-8); [DICOM standard](https://www.dicomstandard.org/current); [NiBabel NIfTI examples](https://nipy.org/nibabel/nifti_images.html); [BIDS specification](https://bids-specification.readthedocs.io/); [IBSI](https://theibsi.github.io/). Verify original source terms before acquiring or publishing third-party material.
