# Biophysical, Biomechanical & Scientific Modelling (MIP09)

**Status:** Initial implementation; full notebook execution and empirical evaluation pending. Independent lightweight numerical and interface tests have been run locally. No clinical validation or patient-specific prediction is claimed.

![Conceptual study overview](images/study_overview.svg)

This V9 study introduces numerical verification, physically referenced geometry, mechanics, reduced flow, scientific machine learning and inverse modelling. These are distinct scientific tasks with distinct references, not a single clinical pipeline. The default pathways are synthetic and require no patient data. The [research methods and evidence](RESEARCH_METHODS_AND_EVIDENCE.md) document specifies the models, reference definitions, evaluation and limits.

## 1. Dataset and Experimental Protocol

- **Numerics:** analytic ODEs, manufactured Poisson fields, heat and advection; independent parameterised Poisson problems with exact reference fields and numerical labels.
- **Geometry and mechanics:** synthetic corresponded ellipsoids and image masks; a separate rectangular volumetric tetrahedral mesh and known axial/material conditions. VerSe is a candidate segmentation proxy, not a strength or fracture reference.
- **Flow:** independently specified rigid Newtonian tubes and channels, analytic Poiseuille and planar reference solutions, synthetic vessel geometry and sparse projected observations.
- **Scientific learning:** complete independent solver problems are the sampling units. Fit preprocessing on Train only, select checkpoints with Validation and assess Test and out-of-distribution (OOD) problems separately.
- **Radiotherapy and inverse modelling:** independent synthetic RT geometry/dose and reaction–diffusion simulations with known parameters and prescribed discrepancy. Neither branch establishes treatment benefit.

Optional readers accept explicitly permitted local data with compatible units, identity, geometry and provenance. No automatic clinical-data acquisition occurs. VerSe release terms and overlap must be checked, and controlled TCIA RT collections require authorised access. See the [data guide](../data/README.md).

## 2. Experimental Programme

| Stage | Notebook | Main scientific scope |
|---|---|---|
| 01 | [Mathematical Modelling, Differential Equations and Scientific Computing](code/notebooks/01_mathematical_modelling_differential_equations.ipynb) | ODE/PDE verification, convergence and reusable solver cases |
| 02 | [Statistical Shape Models, Meshes and Image-derived Geometry](code/notebooks/02_statistical_shape_models_meshes.ipynb) | Rigid correspondence, train-only PCA, physical surfaces and tetrahedra |
| 03 | [Finite Element Analysis and Computational Biomechanics](code/notebooks/03_finite_element_biomechanics.ipynb) | Linear elasticity, assembly, material calibration assumptions and nonlinear bar |
| 04 | [Computational Fluid Dynamics and Image-based Physiology](code/notebooks/04_computational_fluid_dynamics.ipynb) | Reduced radial FV, planar FD, flow/shear and sparse observation QC |
| 05 | [Physics-informed Neural Networks, Neural Operators and Scientific Surrogates](code/notebooks/05_pinn_neural_operators_surrogates.ipynb) | PINN, FNO, DeepONet, GNN, CNN, MLP, GP and baselines |
| 06 | [Computational Radiotherapy, Inverse Calibration and Model Validation](code/notebooks/06_radiotherapy_inverse_calibration_validation.ipynb) | DICOM-RT geometry, DVH, dosiomics, mechanistic inverse calibration, uncertainty |

Learning order is 01–06. File dependencies are only 02 → 03 (compatible mesh and metadata) and 01 → 05 (compatible solver family and configuration). Stages 04 and 06 have independent defaults; they do not use fabricated cross-domain patient pairs.

## 3. Main Results

**Pending full execution.** No trained-model performance, full-study numerical metrics, physiological estimates, treatment effects or experimental plots are reported. All seven curated SVGs are conceptual method illustrations. The independent tests cover analytic numerical references, mesh and elasticity checks, reduced flow, small PyTorch forward/backward and checkpoint operations without optimisation, synthetic RT geometry, DVH, inverse recovery and output contracts. They establish tested behaviour, not execution of the entire workflow.

## 4. Running and Reviewing the Study

Use Google Colab (including a VS Code connection to the Colab runtime). Open [Notebook 01 in Colab](https://colab.research.google.com/github/RezaSaadatyar/Medical-Image-Processing/blob/main/biophysical_scientific_modelling/code/notebooks/01_mathematical_modelling_differential_equations.ipynb). Follow the stage order and run the setup cells, then the scientific cells. The seven existing shared utilities remain unchanged. The default scientific code uses NumPy, SciPy, scikit-learn, scikit-image, pandas, Matplotlib and PyTorch. Use the compatible installed Colab environment; install missing dependencies using [requirements.txt](requirements.txt). NiBabel and pydicom are only needed for optional local readers. No commercial solver or heavy native meshing package is required by the default path.

Notebook 05 includes actual training code for subsequent execution; model training was not run during initial development. Save current outputs before runtime reset and restore only matching stage archives with the shared output helper. Do not mix incompatible reference definitions or reuse historical results. Optional lightweight tests from the repository root:

```bash
python -m pytest -q biophysical_scientific_modelling/tests
```

## 5. Files and Saved Outputs

- `code/notebooks/`: six ordered educational and experimental notebooks.
- `code/src/`: eight study-specific modules; no duplicate shared state.
- `images/`: six notebook SVGs and one study overview.
- `tests/test_mip09_science.py`: independent numerical and interface tests.
- `output/`: flat stage-owned `NN_` artefacts generated when the notebooks are run, including CSV, JSON, NPZ, plots and PyTorch checkpoints. Nothing in the current implementation represents a completed full run.

Stage 01 provides `01_solver_family.npz` and `01_solver_config.json`; stage 02 provides `02_volume_mesh.npz` and `02_geometry_interface.json`. Stage 03/04/06 provide bounded versioned physical-quantity exports; see the detailed [output contracts](RESEARCH_METHODS_AND_EVIDENCE.md#8-current-outputs-and-reproducibility). No raw medical data, identifiers, credentials or restricted patient-derived files should be committed.

## 6. Interpretation and Scope

Numerical agreement with analytic references demonstrates behaviour for the stated assumptions, not validity for real tissue, vessels or clinical dose decisions. The synthetic material relation is illustrative, not a scanner calibration. The flow models assume reduced rigid Newtonian geometry; the Poisson operator-learning family is not a validated clinical FEM/CFD surrogate. Optional clinical readers restrict geometry and dose semantics rather than silently repairing incompatible data. Dose quantification and tumour-growth calibration are distinct; causal treatment effects, clinical deployment, patient-specific strength, general haemodynamics, digital twins and treatment guidance are outside this implementation. See [repository licence](../LICENSE) for code terms; dataset permissions are separate.
