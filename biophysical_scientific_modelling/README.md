# Biophysical, Biomechanical & Scientific Modelling

**MIP09 | Blueprint V9 | Status: planned; Stage B scaffold only.**

Develop scientific modelling from verified numerical solutions to image-derived geometries, physical solvers, neural surrogates and inverse calibration.

No scientific notebook, experiment or result has been produced for this study.

## 1. Dataset and Experimental Protocol

Analytic and manufactured solutions, synthetic geometries, VerSe segmentation as a candidate proxy, DICOM-RT candidates and independently verified physical references where available. No clinical dataset, cohort or solver has been established.

Establish analytic-versus-numerical reference and mesh/time convergence before surrogate training. Assess equilibrium, residuals, field/parameter errors, discrepancy, uncertainty and runtime under task-specific protocols.

## 2. Experimental Programme

The approved notebook sequence is listed below. Paths are planned, not executable links.

| Stage | Scientific title | Planned notebook path |
| --- | --- | --- |
| MIP09.01 | Mathematical Modelling, Differential Equations and Scientific Computing | `code/notebooks/01_mathematical_modelling_differential_equations.ipynb` |
| MIP09.02 | Statistical Shape Models, Meshes and Image-derived Geometry | `code/notebooks/02_statistical_shape_models_meshes.ipynb` |
| MIP09.03 | Finite Element Analysis and Computational Biomechanics | `code/notebooks/03_finite_element_biomechanics.ipynb` |
| MIP09.04 | Computational Fluid Dynamics and Image-based Physiology | `code/notebooks/04_computational_fluid_dynamics.ipynb` |
| MIP09.05 | Physics-informed Neural Networks, Neural Operators and Scientific Surrogates | `code/notebooks/05_pinn_neural_operators_surrogates.ipynb` |
| MIP09.06 | Computational Radiotherapy, Inverse Calibration and Model Validation | `code/notebooks/06_radiotherapy_inverse_calibration_validation.ipynb` |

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

Mechanical strength, physiological inference and treatment benefit require suitable independent references. DICOM-RT modelling does not establish causal treatment effects or clinical recommendations. No clinical validation or generalisation claim is made. Dataset licences and model licences are separate from the repository's [code licence](../LICENSE).
