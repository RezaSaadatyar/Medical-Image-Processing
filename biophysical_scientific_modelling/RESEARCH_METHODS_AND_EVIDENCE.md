# Biophysical, Biomechanical & Scientific Modelling

**MIP09 | Blueprint V9 | Status: planned; Stage B scaffold only.**

Develop scientific modelling from verified numerical solutions to image-derived geometries, physical solvers, neural surrogates and inverse calibration.

No scientific notebook, experiment or result has been produced for this study.

This document records the planned design; see the [study README](README.md) for the approved sequence and planned paths.

## 1. Research Objective and Scope

Develop scientific modelling from verified numerical solutions to image-derived geometries, physical solvers, neural surrogates and inverse calibration.

## 2. Data Sources, Cohort and Target Definitions

Analytic and manufactured solutions, synthetic geometries, VerSe segmentation as a candidate proxy, DICOM-RT candidates and independently verified physical references where available. No clinical dataset, cohort or solver has been established. Establish eligibility, reference targets and independent evaluation units before acquiring or fitting data. No cohort counts or fixed labels are claimed.

## 3. Data Preparation and Representations

Define units, coordinate frames, meshes, correspondence, material assumptions, initial and boundary conditions, independent solver reference and held-out parameter regimes. Reuse compatible MIP01/03/05/08 geometry and measurements. Fit data-dependent transformations on permitted training data and preserve identifiers, units and provenance.

## 4. Experimental Design and Evaluation

Establish analytic-versus-numerical reference and mesh/time convergence before surrogate training. Assess equilibrium, residuals, field/parameter errors, discrepancy, uncertainty and runtime under task-specific protocols. Use independent subject/source groups where available and reserve final evaluation for the agreed protocol; independent task branches retain their own splits and targets.

## 5. Methods, Models and Configurations

The following methods are planned; no configurations have been fitted or selected.

- **MIP09.01 — Mathematical Modelling, Differential Equations and Scientific Computing:** ODE/PDE, discretisation, numerical stability, units and analytic solutions.
- **MIP09.02 — Statistical Shape Models, Meshes and Image-derived Geometry:** Correspondence, Procrustes/PCA, conditional shapes, tetrahedral meshing and topology.
- **MIP09.03 — Finite Element Analysis and Computational Biomechanics:** Constitutive laws, stiffness, loads, stress/strain, CT density calibration and convergence.
- **MIP09.04 — Computational Fluid Dynamics and Image-based Physiology:** Conservation, flow, viscosity, boundary conditions and mesh/time-step verification.
- **MIP09.05 — Physics-informed Neural Networks, Neural Operators and Scientific Surrogates:** PINNs, residuals, FNO/DeepONet, GNN/GP surrogates and solver comparison.
- **MIP09.06 — Computational Radiotherapy, Inverse Calibration and Model Validation:** DICOM-RT, DVH/dosiomics, reaction-diffusion, inverse calibration and discrepancy.

Use appropriate numerical/scientific libraries for non-neural methods and PyTorch-compatible implementations for new neural methods.

## 6. Results and Comparative Analysis

Not executed. No numerical, clinical or comparative results are available.

## 7. Robustness, Uncertainty and Additional Analyses

Test material parameters, boundary conditions, mesh/time discretisation, out-of-regime generalisation, sensitivity and inverse identifiability. Keep solver and measurement uncertainty distinct. No robustness or uncertainty results have yet been produced.

## 8. Current Outputs and Reproducibility

No scientific outputs exist. Future stages write flat, stage-prefixed current files in `output/`, replace only their owned outputs on rerun, and consume compatible named upstream artefacts. Keep large/restricted data in permitted runtime caches. Record source release, split, physical units, configuration and code revision for final runs. Any MIP-to-MMAI exchange must use agreed versioned schemas, permitted identifiers, acquisition/availability time, geometry, units, QC, uncertainty and observed/estimated/simulated status. No exporter or consumer is implemented here.

## 9. Discussion, Limitations and Future Work

Mechanical strength, physiological inference and treatment benefit require suitable independent references. DICOM-RT modelling does not establish causal treatment effects or clinical recommendations. Verify source access, reference adequacy, dependencies and compute before implementing each approved stage; a teaching-scale synthetic example does not validate a clinical task.
