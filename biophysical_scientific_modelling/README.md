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
- `code/src/`: nine study-specific modules; no duplicate shared state.
- `images/`: six notebook SVGs and one study overview.
- `tests/test_mip09_science.py`: independent numerical and interface tests.
- `output/`: flat stage-owned `NN_` artefacts generated when the notebooks are run, including CSV, JSON, NPZ, plots and PyTorch checkpoints. Nothing in the current implementation represents a completed full run.

Stage 01 provides `01_solver_family.npz` and `01_solver_config.json`; stage 02 provides `02_volume_mesh.npz` and `02_geometry_interface.json`. Stage 03/04/06 provide bounded versioned physical-quantity exports; see the detailed [output contracts](RESEARCH_METHODS_AND_EVIDENCE.md#8-current-outputs-and-reproducibility). No raw medical data, identifiers, credentials or restricted patient-derived files should be committed.

## 6. Interpretation and Scope

Numerical agreement with analytic references demonstrates behaviour for the stated assumptions, not validity for real tissue, vessels or clinical dose decisions. The synthetic material relation is illustrative, not a scanner calibration. The flow models assume reduced rigid Newtonian geometry; the Poisson operator-learning family is not a validated clinical FEM/CFD surrogate. Optional clinical readers restrict geometry and dose semantics rather than silently repairing incompatible data. Dose quantification and tumour-growth calibration are distinct; causal treatment effects, clinical deployment, patient-specific strength, general haemodynamics, digital twins and treatment guidance are outside this implementation. See [repository licence](../LICENSE) for code terms; dataset permissions are separate.


## Configurable study and resumable scientific learning

Run setup and shared inputs first. Each method has an execution cell, and
comparison cells collect the results of the methods they name. Edit common
physical inputs and discretisations in `CONFIG` and each model's settings in
its own cell. The stage outputs record the configuration, physical units,
reference and split roles. Changes to stage 01 or 02 require a fresh compatible
input archive for stage 05 or 03 respectively.

Stage 05 uses [mip09_training.py](code/src/mip09_training.py) and the shared
repository `core.epoch_session.EpochSession`. The MLP, CNN, FNO, DeepONet,
chain GNN and both PINNs have independent cells. Each cell selects a model
on Validation and evaluates that selected model on Test and OOD. For example,
edit the CNN cell's dictionaries before constructing and fitting its model:

```python
architecture.update(width=48, depth=3, kernel_size=3,
                    normalization="batch", dropout=.1)
settings.update(
    epochs=60, optimizer="adamw", lr=.001, loss="mse",
    metrics=["rmse","relative_l2","bc_max_error"],
    early_stopping={"patience":8}, reduce_lr={"patience":4,"factor":.5})
```

Epochs report data loss, MSE and selected field metrics (case-level RMSE,
relative L2, maximum error, discrete PDE residual, boundary discrepancy and
integral error), time and LR. Relative L2 is undefined for zero reference
norms and averaged only over defined cases. Train loss is the weighted
optimization data loss; `train_mse` and the selected training metrics describe
the complete training set using the end-of-epoch model. Validation data
loss is used for default checkpoint selection; PINNs additionally log their
composite training objective, stochastic scaled collocation loss and
deterministic grid derivative residuals for train/validation. A PINN must
use smooth activations and point-local normalisation; dropout and AMP are
not exposed for the higher-derivative model. FNO FFT also disallows AMP.
Other compatible real-valued models can use CUDA AMP and gradient clipping.

Each method saves a history plot and CSV, best weights and latest training
state. History plots show all logged epochs under one shared Epoch label.
Previews show fixed Validation fields at the first and last completed epochs,
including an early stopping epoch. Set `preview_count=0` to hide them or
edit `preview_figsize`, `history_figsize`, and `test_figsize` to size the
figures in the model cell. An extended run updates the saved endpoint set
after successful training. Train, Validation and GP evaluation inputs use
distinct in-range case indices.
`TEST_METRICS` selects the summary while retaining comprehensive scientific
case-level evidence and analytic-vs-numerical comparisons.

Set `settings["resume_training"]=True` in the model cell with identical
data/model/objective/metrics/callbacks and optionally increase the target
epoch count. Trusted local latest state stores model, optimizer, scaler,
callback states, history, sampling RNG and DataLoader generator state.
Selected weights and retained epoch snapshots are separate. Use persistent
`MEDICAL_IMAGE_CACHE/mip09_refactored` storage (default
`/content/medical_image_cache`) across Colab sessions. Neural resume is at an
epoch boundary. Source fingerprints bind checkpoints to their producing
revision.

The `resume_atlas`, `resume_gp` and `resume_direct` switches in stages
02, 05 and 06 restore completed fits with matching data, configuration,
source and library fingerprints. Incomplete numerical fits restart from
their initial state. The stage 06 posterior and coverage cells use separate
fixed random seeds so their draws are repeatable when run independently.
No notebook, model training, experiment or test was run in this refactor;
functional and numerical validation is pending the author's execution.

## Notebook run order and dependencies

Read the notebooks in the order below. For an individual notebook, run its shared setup cells first and restore the listed upstream artefacts from the matching run. Each independent model has its own method cell. Comparison cells require all of their named candidates.

| Notebook | Required upstream inputs | Main output or downstream use |
| --- | --- | --- |
| [01. Mathematical modelling and differential equations](code/notebooks/01_mathematical_modelling_differential_equations.ipynb) | None | Compatible solver family and numerical configuration for 05 |
| [02. Statistical shapes and meshes](code/notebooks/02_statistical_shape_models_meshes.ipynb) | None | Compatible mesh and metadata for 03 |
| [03. Finite-element biomechanics](code/notebooks/03_finite_element_biomechanics.ipynb) | 02 · compatible mesh and metadata | Biomechanics simulations and reference checks |
| [04. Computational fluid dynamics](code/notebooks/04_computational_fluid_dynamics.ipynb) | None | Independent flow benchmarks |
| [05. PINNs and neural surrogates](code/notebooks/05_pinn_neural_operators_surrogates.ipynb) | 01 · solver family and configuration | Separate in-distribution Test and OOD metrics |
| [06. Radiotherapy and inverse calibration](code/notebooks/06_radiotherapy_inverse_calibration_validation.ipynb) | None | Independent synthetic dose and inverse-recovery evidence |

### Training metrics in held-out reports

Notebook 05 builds separate aligned summaries for the preassigned Test and OOD problems from each fitted surrogate’s history. The case tables and physical residual definitions remain available as their own evidence.
