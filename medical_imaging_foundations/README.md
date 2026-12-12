# Medical Imaging Foundations

![Seven-stage medical imaging foundations workflow](images/study_overview.svg)

*Figure 1. Seven-stage learning workflow: mathematical representations (01), physical image formation (02), medical formats and geometry (03), spatial enhancement (04), frequency and multiscale processing (05), morphology and classical features (06), and quality and reproducibility (07). The study-wide diagram is a conceptual method schematic; computed results are saved by the notebooks.*

**Aim:** Establish the mathematical, physical and computational foundations of medical imaging using known-reference calculations, controlled synthetic phantoms and explicit measurement conventions. The examples illustrate image-processing behaviour under controlled conditions.

**Main findings:** All 72 specified known-reference comparisons in Notebook 01 meet their recorded tolerances. The generated DICOM–NIfTI example records zero aligned intensity discrepancy. Spatial filtering shows metric-dependent trade-offs between global fidelity and boundary preservation. Gaussian filtering gave lower global MSE than median filtering in all 60 paired simulated acquisitions of one phantom. The mean paired difference (Gaussian minus median) was −0.00026718 (95% paired t interval −0.00027232 to −0.00026204).

**Study materials:** The seven notebooks provide **83 output files** containing measurements, reference arrays and plots. The common phantom is reused where appropriate; physical modality and medical-format examples have independent constructed references. No patient cohort or clinical labels are represented. Optional public metadata examples are separate from the reported synthetic evidence.

**Detailed scientific account:** [Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md). **Execution guidance:** [Running and Reviewing the Study](#4-running-and-reviewing-the-study).

## 1. Dataset and Experimental Protocol

| Item | Implemented definition and boundary |
| --- | --- |
| Mathematical and processing reference | 192 × 192 dimensionless phantom, 6,371 foreground pixels from two overlapping ellipses forming one connected component; seeded Gaussian and impulse perturbations are separate conditions. |
| Physical geometry | Independent 21 × 51 × 81 ellipsoid (01) and separate 12 × 48 × 64 generated DICOM/NIfTI volume (03), both with spacing (2, 0.8, 0.5) mm in depth/row/column order. |
| Imaging physics | Independent synthetic X-ray/CT, MRI, ultrasound, PET/SPECT, OCT/OCTA and microscopy examples, not paired clinical acquisitions. |
| Medical formats and identity | Generated DICOM, NIfTI, raster and HDF5 representations, annotations and a separate 12-subject, 24-study, 48-series manifest. |
| Statistical evaluation | 40 repeat pairs (80 simulated acquisitions), 60 paired filter acquisitions and a separate 20-subject/60-record grouped-split demonstration. |
| Optional public examples | pydicom CT/MR and NiBabel examples, plus resized MedMNIST Training proxies (PneumoniaMNIST, BreastMNIST, PathMNIST). The reported measurements use synthetic inputs. |
| Evaluation units | Analytical reference, aligned phantom condition, constructed mask, independent simulated acquisition or synthetic subject, depending on the question. Pixels are not independent people. |

Synthetic intensity values are not assigned a physical calibration unless explicitly defined by the relevant model. Public resized proxies do not establish original acquisition geometry, patient identity or patient-level accuracy. Source access and permissions must be checked before optional use; the metadata exercise exports no third-party images.

## 2. Experimental Programme

The seven notebooks form one learning sequence, with explicit computational dependencies rather than a requirement to rerun every preceding stage.

| Notebook | Scientific role and observed evidence | Output files |
| --- | --- | --- |
| [01 — Mathematical and Computational Foundations of Digital Images](code/notebooks/01_mathematical_computational_foundations.ipynb) | Discrete representation, operators, sampling, noise and optimisation; 72 known-reference checks meet recorded tolerances. | `01_numerical_examples.csv`, `01_synthetic_images.npz`; 13 plots |
| [02 — Medical Imaging Physics, Modalities and Image Formation](code/notebooks/02_imaging_physics_and_formation.ipynb) | Physical forward models and sampling limits across X-ray/CT, MRI, ultrasound, nuclear and optical imaging. | `02_phantom_measurements.npz`, `02_physical_parameter_errors.csv`; 8 plots |
| [03 — Medical Image Formats, Coordinate Systems and Data Engineering](code/notebooks/03_image_formats_coordinates_and_data.ipynb) | Generated formats, physical coordinates, annotations, identity and grouped splits. | `03_data_manifest.csv`, `03_geometry_aligned_arrays.npz`, `03_geometry_annotations.csv`, `03_geometry_dicom_slices.csv`, `03_geometry_qc.csv`, `03_split_examples.csv`; 2 plots |
| [04 — Intensity Transformations, Spatial Filtering and Image Enhancement](code/notebooks/04_intensity_filtering_and_enhancement.ipynb) | Contrast transformations, spatial filters and edges under Gaussian and impulse perturbations. | `04_enhancement_contrast.csv`, `04_enhancement_edge_checks.csv`, `04_enhancement_histograms.csv`, `04_filter_quality.csv`, `04_filtered_images.npz`; 7 plots |
| [05 — Fourier, Wavelet and Multiscale Image Processing](code/notebooks/05_fourier_wavelet_multiscale.ipynb) | DFT/FFT, aliasing, frequency filters, DCT, wavelets and pyramid reconstruction. | `05_reconstruction_errors.csv`, `05_spectra.npz`; 6 plots |
| [06 — Mathematical Morphology, Image Moments and Classical Features](code/notebooks/06_morphology_moments_classical_features.ipynb) | Morphology, candidate masks, geometric and orthogonal moments and classical image features. | `06_classical_features.csv`, `06_features_components.csv`, `06_features_morphology.csv`, `06_features_orthogonal_errors.csv`, `06_invariance_metrics.csv`, `06_morphology_masks.npz`; 10 plots |
| [07 — Image Quality, Statistical Analysis and Reproducibility](code/notebooks/07_image_quality_statistics_reproducibility.ipynb) | Quality metrics, simulated repeatability, paired comparisons, grouped splits and training-only scaling. | `07_quality_group_splits.csv`, `07_quality_image_qc.csv`, `07_quality_metrics.csv`, `07_quality_paired_comparisons.csv`, `07_quality_reference_arrays.npz`, `07_quality_repeat_measurements.csv`, `07_quality_software_versions.csv`, `07_quality_train_scaling.csv`, `07_repeatability_intervals.csv`; 5 plots |

Notebooks 02 and 03 use independent examples. Notebooks 04–07 reuse compatible stage 01 arrays; Notebook 07 reads stage 04 filtered arrays and recomputes reference-quality metrics; the stage 04 CSV is comparison evidence, not a runtime input. Before comparison, Notebook 07 checks the reference image, mask, Gaussian-noise input, phantom seed, intensity units and required filter arrays. The individual scientific SVGs explain the operations; computed PNGs show experimental evidence.

## 3. Main Results

### Numerical foundations, imaging physics and geometry

| Recorded evidence | Selected synthetic or analytical finding |
| --- | --- |
| Numerical comparisons (01) | 72/72 meet their row-specific numerical tolerances; 27 additional observations are descriptive. Manual convolution and correlation agree with the corresponding library results. |
| Geometry and optimisation (01) | Sampled ellipsoid volume 6,282.40 mm³ versus analytical 6,333.45 mm³ (0.806% discretisation error); regularised solution maximum component difference approximately 1.22 × 10⁻¹⁰. |
| Imaging physics (02) | Gaussian PSF FWHM 2.355336 mm versus analytical 2.354820 mm; CT FBP MSE falls from 0.0179681 (15 views) to 0.00101076 (180 views). |
| MRI, ultrasound and optical examples (02) | Full inverse Fourier error 5.70 × 10⁻¹⁶; central 33 × 33 MRI mask MSE 0.00835605; maximum ultrasound sampled-depth error 0.03003 mm; OCT depth grid 4.48799 µm. |
| Generated medical geometry (03) | 36,864 voxels, 0.8 mm³ per voxel, mask volume 4,051.2 mm³ and recorded DICOM–NIfTI intensity discrepancy 0. |
| Identity separation (03) | 6/3/3 synthetic Train/Validation/Test subjects, no subject overlap. |

Evidence: [numerical examples](output/01_numerical_examples.csv), [physical parameters](output/02_physical_parameter_errors.csv), [geometry QC](output/03_geometry_qc.csv) and [grouped split examples](output/03_split_examples.csv).

### Spatial filtering, frequency representations and features

| Experiment | Selected comparison | Interpretation |
| --- | --- | --- |
| Gaussian noise | Gaussian σ = 1 minimises global MSE (0.001572); bilateral minimises boundary-band MSE (0.003065); Gaussian σ = 2 maximises SSIM (0.865224) | Whole-image fidelity and boundary preservation are distinct. |
| Impulse noise | Median 3 × 3 gives minimum global MSE (0.0002873) and highest SSIM (0.995134) | Conditional on the specified corruption. |
| Edge detection | Canny covers 100% of the reference boundary; 60.54% of detected pixels lie outside the defined tolerance | Coverage alone cannot establish accurate localisation. |
| Frequency processing | Direct DFT–FFT maximum error 3.67 × 10⁻¹⁶; anti-aliasing reduces interior modulation SD from 0.349097 to 0.000407; full pyramid reconstruction error 5.55 × 10⁻¹⁷ | Exact inversion differs from deliberately lossy processing. |
| Candidate masks | Otsu Dice 0.9989; local threshold Dice 0.5169 and recall 0.3503 | Constructed foreground is not clinical ground truth. |
| Watershed partition | One cleaned component of 6,389 pixels divides into regions of 3,920 and 2,469 pixels. | The [label arrays](output/06_morphology_masks.npz) preserve the partition. Binary overlap measures only the combined foreground. |
| Moment invariance | Fixed-disc Zernike relative magnitude change 0.0302% for rotation and 57.76% for translation | Rotation robustness does not establish translation invariance. |
| Orthogonal reconstruction | At 64 coefficients Hahn minimises global MSE, Krawtchouk minimises ROI MSE; at 256 Krawtchouk minimises both (global MSE 0.000493) | Ranking depends on budget and metric. |

Evidence: [filter quality](output/04_filter_quality.csv), [contrast](output/04_enhancement_contrast.csv), [edge checks](output/04_enhancement_edge_checks.csv), [reconstruction errors](output/05_reconstruction_errors.csv), [morphology](output/06_features_morphology.csv), [invariance](output/06_invariance_metrics.csv) and [basis reconstruction](output/06_features_orthogonal_errors.csv).

### Quality, repeatability and reproducibility

| Recorded measure | Result |
| --- | ---: |
| Identity MSE / SSIM | 0 / 1 |
| Blur σ = 1: SSIM / inner-boundary MSE | 0.975048 / 0.042345 |
| Within-object SD (40 repeat pairs) | 0.00130226 |
| Repeatability coefficient | 0.00360967 |
| Gaussian mean MSE (60 paired acquisitions) | 0.00159745 |
| Median mean MSE (same acquisitions) | 0.00186463 |
| Paired mean Gaussian-minus-median difference | −0.00026718 |
| 95% paired t interval | [−0.00027232, −0.00026204] |
| 95% paired percentile-bootstrap interval | [−0.00027215, −0.00026226] |
| Grouped synthetic split | 12 Train / 4 Validation / 4 Test; zero overlap |

All 60 paired differences favour Gaussian filtering for global MSE in this fixed simulation. The uncertainty concerns repeated acquisitions of a specified object, not between-patient variation. High SSIM or ROI SNR can coexist with boundary damage or intensity bias. Scaling parameters fitted on Train are applied unchanged to Validation and Test.

Evidence: [quality metrics](output/07_quality_metrics.csv), [repeat measurements](output/07_quality_repeat_measurements.csv), [paired comparisons](output/07_quality_paired_comparisons.csv), [intervals](output/07_repeatability_intervals.csv), [grouped assignments](output/07_quality_group_splits.csv) and [training-only scaling](output/07_quality_train_scaling.csv).

## 4. Running and Reviewing the Study

### Reviewing saved evidence

The tables and plots in [output/](output/) can be read directly. Start with the [study overview](images/study_overview.svg) and [scientific account](RESEARCH_METHODS_AND_EVIDENCE.md), then inspect the notebook corresponding to the relevant question. The [final quality notebook](code/notebooks/07_image_quality_statistics_reproducibility.ipynb) integrates compatible spatial-filter evidence and illustrates repeatability and grouped evaluation. No original clinical data or model training is needed to inspect the saved tables and figures.

### Re-running the analysis

Synchronise the repository in VS Code and open the numbered notebook. Connect to Google Colab and run the setup and imports followed by the scientific cells. The setup clones the repository only if missing; shared core utilities manage imports and notebook synchronisation. Do not assume that a locally open notebook has refreshed merely because its remote runtime checkout has updated. The [study requirements](requirements.txt) include the [common requirements](../requirements.txt); the existing [shared core utilities](../python_modules/core/) manage runtime and stage outputs.

For a fresh run of the entire study, execute 01–07 in order in the same runtime so downstream notebooks use the newly generated arrays. A fresh checkout also contains the published arrays for readers who want to run a single stage. Notebooks 02 and 03 use independent constructed examples. Notebooks 04–06 require stage 01 arrays; Notebook 07 requires stage 01 arrays and the compatible stage 04 filtered-image NPZ. Restore the named files instead of rerunning a producer solely to inspect its results.

Each stage creates `medical_imaging_foundations/output/` under the runtime repository root and writes files with its stage prefix. In Colab the repository normally resides at `/content/Medical-Image-Processing`. The final cell calls the shared download helper, which packages files with that prefix into `/content/medical_imaging_foundations_Notebook_XX_Outputs.zip` for manual retrieval through Colab Contents. It does not transfer files to the local machine automatically. Extract the archive to access the tables, arrays and plots.

If a fresh runtime does not contain the upstream files, synchronise the committed outputs or upload their named stage ZIP to `/content`. The shared restoration helper reads the required input files without repeating the upstream calculations. The optional public-source exercise in stage 03 is off by default; enable it only after confirming access and usage permissions. With that exercise disabled, Notebook 03 packages the eight synthetic outputs. If an optional public-example CSV remains from an earlier run, the notebook moves it to the local cache before packaging.

## 5. Files and Saved Outputs

| Location | Role and availability |
| --- | --- |
| [`code/notebooks/`](code/notebooks/) | Seven notebooks with worked examples, calculations and interpretation. |
| [`code/src/`](code/src/) | Reusable data, processing, segmentation, descriptor and quality utilities. |
| [`images/study_overview.svg`](images/study_overview.svg) | Editable conceptual study-wide workflow. |
| [`images/`](images/) | Seven stage-specific SVGs and one overview SVG. |
| [`output/`](output/) | 83 files: 25 CSV tables, seven NPZ archives and 51 computed PNG figures. |
| [`requirements.txt`](requirements.txt) | Study-specific dependencies. |
| [`tests/`](tests/) | Numerical tests for foundation methods. |
| [`../python_modules/core/`](../python_modules/core/) | Shared runtime, synchronisation, plotting and output helpers. |
| [`../data/README.md`](../data/README.md) | Data access and storage guidance. |
| [`RESEARCH_METHODS_AND_EVIDENCE.md`](RESEARCH_METHODS_AND_EVIDENCE.md) | Scientific definitions, configurations, detailed results and limitations. |

NPZ preserves arrays, masks and relevant geometry or settings; CSV preserves measurements and metadata. Reruns replace the files with the producing notebook’s prefix. See [Current Outputs and Reproducibility](RESEARCH_METHODS_AND_EVIDENCE.md#8-current-outputs-and-reproducibility) for the stage inventory and dependencies.

## 6. Interpretation and Scope

Known-reference checks establish behaviour on the specified examples, not scanner performance, diagnostic accuracy or clinical validity. Simplified physical models omit acquisition effects; filtering and descriptor behaviour depends on perturbation, discretisation, support and metric. The synthetic foreground does not represent annotated patient anatomy.

The paired intervals quantify uncertainty conditional on the simulation, not a patient population. Grouped splits illustrate identity-disjoint evaluation and training-only fitting, not unseen-patient performance. The optional resized teaching proxies do not recover original scanner geometry or patient-level inference. Future task-specific studies must define their own source permissions, targets, physical units and independent evaluation.

See [Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md#9-discussion-limitations-and-future-work) for the assumptions behind each comparison.

**Sources:** [MedMNIST](https://medmnist.com/) and its [v2 paper](https://doi.org/10.1038/s41597-022-01721-8); [DICOM standard](https://www.dicomstandard.org/current); [NiBabel NIfTI examples](https://nipy.org/nibabel/nifti_images.html); [BIDS specification](https://bids-specification.readthedocs.io/); [IBSI](https://theibsi.github.io/). Verify original source terms before acquiring or publishing third-party material.

## Notebook run order and dependencies

Read the notebooks in the order below. For an individual notebook, run its shared setup cells first and restore the listed upstream artefacts from the matching run. Each independent model has its own method cell. Comparison cells require all of their named candidates.

| Notebook | Required upstream inputs | Main output or downstream use |
| --- | --- | --- |
| [01. Mathematical and computational foundations](code/notebooks/01_mathematical_computational_foundations.ipynb) | None | `01_synthetic_images.npz` for 04–07 |
| [02. Imaging physics and formation](code/notebooks/02_imaging_physics_and_formation.ipynb) | None | Independent modality examples and measurements |
| [03. Formats, coordinates and data](code/notebooks/03_image_formats_coordinates_and_data.ipynb) | None | Constructed image files and geometry checks |
| [04. Intensity, filtering and enhancement](code/notebooks/04_intensity_filtering_and_enhancement.ipynb) | 01 · `01_synthetic_images.npz` | `04_filtered_images.npz` for 07 |
| [05. Fourier, wavelets and multiscale analysis](code/notebooks/05_fourier_wavelet_multiscale.ipynb) | 01 · `01_synthetic_images.npz` | Spectra and reconstruction errors |
| [06. Morphology, moments and features](code/notebooks/06_morphology_moments_classical_features.ipynb) | 01 · `01_synthetic_images.npz` | Masks and feature measurements |
| [07. Image quality and reproducibility](code/notebooks/07_image_quality_statistics_reproducibility.ipynb) | 01 and 04 · compatible reference and filtered NPZ files | Quality, repeatability and split evidence |

### Training metrics in held-out reports

The notebooks use numerical references, fixed image-quality measurements and split demonstrations. They have no epoch-trained model with a matching held-out metric profile.
