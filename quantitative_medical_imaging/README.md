# MIP08 — Quantitative Medical Imaging & Physiological Analysis

**Research programme:** [Medical Image Processing](../README.md) · **Blueprint:** V9 · **Status:** verified synthetic workflows on CPU.

![Conceptual study workflow](images/study_overview.svg)

## 1. Dataset and Experimental Protocol

Seven independently designed teaching experiments generate deterministic synthetic reference images, signals, parameter maps and subject-level observations at runtime. They demonstrate measurement physics, inverse estimation and reliability rather than clinical diagnosis. Each stage defines its own geometry, units, acquisition protocol and reference; unlike modalities must not be pooled as a common patient cohort. Optional authorised local inputs are explicitly gated by acquisition and provenance metadata. No clinical dataset or patient-level output is distributed. See [methods and evidence](RESEARCH_METHODS_AND_EVIDENCE.md) for candidate sources, assumptions and access constraints.

## 2. Experimental Programme

| Stage | Notebook | Main implementation | Figure |
|---|---|---|---|
| MIP08.01 | [Quantitative Image Features, Radiomics and Measurement Principles](code/notebooks/01_quantitative_features_radiomics.ipynb) | Calibrated CT-like ROI geometry, intensity, texture and measurement perturbations | [SVG](images/01_quantitative_features_radiomics.svg) |
| MIP08.02 | [Quantitative MRI, MR Fingerprinting and Tissue Parameters](code/notebooks/02_quantitative_mri_fingerprinting.ipynb) | Relaxation simulation, dictionary matching, bounded fitting and PyTorch inverse estimation | [SVG](images/02_quantitative_mri_fingerprinting.svg) · [Learned MRI fingerprint inverse](images/02_fingerprint_inverse_architecture.svg) |
| MIP08.03 | [Diffusion MRI, Microstructure, Tractography and Connectomics](code/notebooks/03_diffusion_mri_tractography_connectomics.ipynb) | DTI and compartment models; optional DIPY CSD and tractography; graph QC | [SVG](images/03_diffusion_mri_tractography_connectomics.svg) |
| MIP08.04 | [PET Kinetics, Multi-tracer Imaging and Molecular Quantification](code/notebooks/04_pet_kinetics_multitracer.ipynb) | SUV/SUVR, dynamic compartment fitting, Poisson counts and multi-tracer identifiability | [SVG](images/04_pet_kinetics_multitracer.svg) |
| MIP08.05 | [Perfusion MRI, Haemodynamics and Vascular Reactivity](code/notebooks/05_perfusion_haemodynamics_reactivity.ipynb) | ASL, relative DSC, DCE Tofts models and CVR delay | [SVG](images/05_perfusion_haemodynamics_reactivity.svg) |
| MIP08.06 | [Quantitative Retinal, Microvascular and Spectral Imaging](code/notebooks/06_retinal_microvascular_spectral_quantification.ipynb) | Retinal layer and vessel geometry, dynamic response, spectral unmixing and area density | [SVG](images/06_retinal_microvascular_spectral_quantification.svg) |
| MIP08.07 | [Normative Anatomy, Quantitative Biomarkers and Measurement Reliability](code/notebooks/07_normative_anatomy_biomarker_reliability.ipynb) | Allometry, conditional reference intervals, GP and approximate site effects, repeatability | [SVG](images/07_normative_anatomy_biomarker_reliability.svg) |

## 3. Main Results

All seven default notebooks ran on generated reference data. The recorded results preserve the evaluation units and the conditions that produced each estimate.

| Stage | Result from the recorded run |
|---|---|
| 01 | At the original resolution, the synthetic ROI measured 5,120 mm³. Block averaging and the resulting binary coarse mask increased the estimate to 6,348.8 mm³. |
| 02 | Across 80 matched Test fingerprints, bounded fitting gave T1/T2 RMSE of 0.0108/0.0103 s. The PyTorch MLP gave 0.0637/0.0313 s. |
| 03 | The synthetic DTI map had FA RMSE of 0.0138 over 147 voxels. For both CSD tracking methods, three of four generated streamlines had valid distinct endpoints. |
| 04 | The one-tissue activity fit recovered K1 as 0.2503 against 0.2500. The two-tissue fit placed k4 at its bound, so local standard errors were withheld. |
| 05 | Matched DSC deconvolution recovered relative flow of 0.7046 against 0.7000. A 20% low input function raised the estimate to 0.8946. CVR recovered the 8 s lag in all 12 repeats with and without the motion regressor. |
| 06 | All three synthetic point targets matched their reference detections. A 20% low assumed spectral path length inflated both concentration estimates by 25% despite a negligible residual. |
| 07 | The spline location-scale model achieved 95.0% empirical coverage for nominal 95% intervals across 180 Test subjects. The paired repeatability study gave ICC(A,1) of 0.961. |

![T1 and T2 Test RMSE by estimator across acquisition perturbations](output/recorded_synthetic/02_protocol_comparison.png)

[Recorded synthetic results](output/recorded_synthetic/) · [Research methods and evidence](RESEARCH_METHODS_AND_EVIDENCE.md#6-results-and-comparative-analysis).

## 4. Running and Reviewing the Study

Local kernels save ordinary files in `output/` without creating a ZIP. Colab uses temporary storage and exports one ZIP per notebook to `/content`. See [output locations and recovery](../NOTEBOOK_GUIDE.md#where-outputs-go).

Use Google Colab or a suitable Python environment. Run notebooks 01–07 in order; each default scientific experiment can also run independently. In a fresh Colab runtime, run the repository setup cell, then install the study requirements once if necessary (`%pip install -r quantitative_medical_imaging/requirements.txt` from the repository root). Restart the kernel if an installed dependency requests it. Notebook 03 additionally uses DIPY and NiBabel for its optional library-based CSD/tracking exercise (`%pip install 'dipy>=1.10,<2' 'nibabel>=5,<6'`). Install these before enabling that exercise; `CONFIG["run_dipy"]=False` skips it explicitly. Notebook 02 uses the shared device helper and an editable PyTorch model, optimiser, objective and Validation checkpoint. To continue from a compatible trusted checkpoint, set `resume_training=True` and provide the total target epochs. The numerical solvers restart when interrupted. The random forest and normative estimators can reuse compatible completed fits.

All seven workflows, including CSD and both tracking modes in Notebook 03, ran locally with Python 3.12, CPU PyTorch 2.15.0 and DIPY 1.12.1. The seven optional NPZ input routes were checked with generated arrays and schema-matched sidecars. The hosted Colab, GPU and clinical-data paths remain unevaluated. The focused suite passed 21 tests.

[Open Notebook 01 in Colab](https://colab.research.google.com/github/RezaSaadatyar/Medical-Image-Processing/blob/main/quantitative_medical_imaging/code/notebooks/01_quantitative_features_radiomics.ipynb). Review the scientific interpretation and QC at each stage before advancing. Optional local input sections require the exact NPZ fields and JSON sidecar described in the notebook; they remain disabled by default. Stage 07 runs its normative analysis independently. For the optional catalogue, upload the Stage 01–06 ZIPs to `/content` and enable `AGGREGATE_PRIOR_REGISTRIES` in its catalogue cell. The archive restoration and catalogue were verified in a fresh runtime.

## 5. Files and Saved Outputs

- [`code/notebooks/`](code/notebooks/): seven teaching notebooks, numbered in scientific order.
- [Study adapters](code/src/) and [reusable fingerprint model](../python_modules/models/quantitative.py).
- [`images/`](images/): eight conceptual workflow SVGs; not empirical plots.
- [`tests/`](tests/): independent lightweight numerical and contract tests. Run `python -m pytest quantitative_medical_imaging/tests -q` from the repository root.
- [`requirements.txt`](requirements.txt): common requirements plus study dependencies.
- [`output/`](output/): runtime-generated stage-prefixed CSV, JSON, NPZ, plots and compatible archives. Only explicitly permitted synthetic outputs may be published; keep restricted inputs and local checkpoints outside tracked outputs. Stage-owned files are replaced on reruns. Download each stage's archive using the shared helper; retain it before resetting Colab. Do not treat outputs from other versions as interchangeable.

Each stage produces `NN_biomarkers.csv` with schema `mip08.biomarker.v1` and registry metadata. Physical units, reference, estimator, protocol, QC and uncertainty accompany values; missing uncertainty is not zero uncertainty. The optional stage 07 combined registry is a catalogue of separate synthetic measurement experiments, not a fused cohort.

## 6. Interpretation and Scope

A calibrated measurement, a model-derived parameter and a physiological interpretation are different evidence levels. Simulation recovery, repeatability and local inverse diagnostics cannot establish external validity. A predicted tissue parameter, tract, perfusion proxy or normative deviation is not a clinical endpoint. Real dataset acquisition and external validation require a separately verified protocol and reference. See [Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md) for methodological qualifications and references.
