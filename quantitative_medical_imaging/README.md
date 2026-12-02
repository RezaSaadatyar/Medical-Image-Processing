# Quantitative Medical Imaging & Physiological Analysis

**MIP08 | Blueprint V9 | Status: planned; Stage B scaffold only.**

Estimate calibrated quantitative imaging biomarkers and physiological parameters, separating measured references, fitted estimates and synthetic known-parameter exercises.

No scientific notebook, experiment or result has been produced for this study.

## 1. Dataset and Experimental Protocol

Synthetic calibrated maps and curves; candidate quantitative MRI, diffusion MRI, dynamic PET/MRI, retinal OCT/OCTA and labelled anatomy. Exact sources, reference parameters, permissions and measurement units remain to be established.

Compare known-parameter fitting and suitable learned estimators; evaluate recovery error, bias, RMSE, agreement, repeatability, ICC, identifiability and interval coverage. Fit any learned preprocessing and normative models on appropriate development data only.

## 2. Experimental Programme

The approved notebook sequence is listed below. Paths are planned, not executable links.

| Stage | Scientific title | Planned notebook path |
| --- | --- | --- |
| MIP08.01 | Quantitative Image Features, Radiomics and Measurement Principles | `code/notebooks/01_quantitative_features_radiomics.ipynb` |
| MIP08.02 | Quantitative MRI, MR Fingerprinting and Tissue Parameters | `code/notebooks/02_quantitative_mri_fingerprinting.ipynb` |
| MIP08.03 | Diffusion MRI, Microstructure, Tractography and Connectomics | `code/notebooks/03_diffusion_mri_tractography_connectomics.ipynb` |
| MIP08.04 | PET Kinetics, Multi-tracer Imaging and Molecular Quantification | `code/notebooks/04_pet_kinetics_multitracer.ipynb` |
| MIP08.05 | Perfusion MRI, Haemodynamics and Vascular Reactivity | `code/notebooks/05_perfusion_haemodynamics_reactivity.ipynb` |
| MIP08.06 | Quantitative Retinal, Microvascular and Spectral Imaging | `code/notebooks/06_retinal_microvascular_spectral_quantification.ipynb` |
| MIP08.07 | Normative Anatomy, Quantitative Biomarkers and Measurement Reliability | `code/notebooks/07_normative_anatomy_biomarker_reliability.ipynb` |

## 3. Main Results

No results are available; the experiments have not been implemented or executed.

## 4. Running and Reviewing the Study

Begin with [Medical Imaging Foundations](../medical_imaging_foundations/README.md). Future notebooks target Colab or VS Code attached to Colab, using the shared [core utilities](../python_modules/core/). Use only task-specific dependencies when implementation is authorised; PyTorch is the exclusive new deep learning framework. No execution command is provided before implementation.

## 5. Files and Saved Outputs

- [Research methods and evidence](RESEARCH_METHODS_AND_EVIDENCE.md): planned scientific design and limitations.
- `code/notebooks/` and `code/src/`: planned notebooks and study code.
- `images/` and `output/`: curated figures and stage-owned outputs when available; none generated yet.
- `tests/`: future study-specific checks.

Use flat, stage-prefixed restorable output files; keep restricted or large artefacts in permitted caches. See the [data guide](../data/README.md) for historical inventory, acquisition and publication policy and the [repository overview](../README.md) for current policy.

## 6. Interpretation and Scope

A model-derived parameter is not a direct measurement or diagnosis. BOLD alone does not establish absolute perfusion; acquisition-dependent tractography and normative deviation need qualified interpretation. No clinical validation or generalisation claim is made. Dataset licences and model licences are separate from the repository's [code licence](../LICENSE).
