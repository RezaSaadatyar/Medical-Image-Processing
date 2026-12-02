# Quantitative Medical Imaging & Physiological Analysis

**MIP08 | Blueprint V9 | Status: planned; Stage B scaffold only.**

Estimate calibrated quantitative imaging biomarkers and physiological parameters, separating measured references, fitted estimates and synthetic known-parameter exercises.

No scientific notebook, experiment or result has been produced for this study.

This document records the planned design; see the [study README](README.md) for the approved sequence and planned paths.

## 1. Research Objective and Scope

Estimate calibrated quantitative imaging biomarkers and physiological parameters, separating measured references, fitted estimates and synthetic known-parameter exercises.

## 2. Data Sources, Cohort and Target Definitions

Synthetic calibrated maps and curves; candidate quantitative MRI, diffusion MRI, dynamic PET/MRI, retinal OCT/OCTA and labelled anatomy. Exact sources, reference parameters, permissions and measurement units remain to be established. Establish eligibility, reference targets and independent evaluation units before acquiring or fitting data. No cohort counts or fixed labels are claimed.

## 3. Data Preparation and Representations

Preserve physical units, acquisition timing, gradient directions, voxel/world geometry, masks, reference measurements and acquisition-specific calibration. Reuse compatible MIP01/03/05 inputs and MIP07 reconstructions where relevant. Fit data-dependent transformations on permitted training data and preserve identifiers, units and provenance.

## 4. Experimental Design and Evaluation

Compare known-parameter fitting and suitable learned estimators; evaluate recovery error, bias, RMSE, agreement, repeatability, ICC, identifiability and interval coverage. Fit any learned preprocessing and normative models on appropriate development data only. Use independent subject/source groups where available and reserve final evaluation for the agreed protocol; independent task branches retain their own splits and targets.

## 5. Methods, Models and Configurations

The following methods are planned; no configurations have been fitted or selected.

- **MIP08.01 — Quantitative Image Features, Radiomics and Measurement Principles:** Volume, texture, calibration, partial volume, radiomics and repeatability.
- **MIP08.02 — Quantitative MRI, MR Fingerprinting and Tissue Parameters:** Bloch simulation, T1/T2 recovery, dictionary matching and learned inverse estimation.
- **MIP08.03 — Diffusion MRI, Microstructure, Tractography and Connectomics:** Gradient-aware tensor fitting, scalar maps, CSD, tractography and graphs.
- **MIP08.04 — PET Kinetics, Multi-tracer Imaging and Molecular Quantification:** SUV/SUVR, dynamic input functions, compartment models and identifiability.
- **MIP08.05 — Perfusion MRI, Haemodynamics and Vascular Reactivity:** ASL/DCE/DSC, BOLD/CVR, response and delay.
- **MIP08.06 — Quantitative Retinal, Microvascular and Spectral Imaging:** OCT/OCTA layer and vessel measures, spectral calibration and density.
- **MIP08.07 — Normative Anatomy, Quantitative Biomarkers and Measurement Reliability:** Allometry, GAM/GAMLSS, GP/hierarchical norms, conditional intervals and versioned biomarkers.

Use appropriate numerical/scientific libraries for non-neural methods and PyTorch-compatible implementations for new neural methods.

## 6. Results and Comparative Analysis

Not executed. No numerical, clinical or comparative results are available.

## 7. Robustness, Uncertainty and Additional Analyses

Perturb acquisition protocol, sampling, noise and input functions; quantify measurement reliability, reference uncertainty and age/size dependence where available. No robustness or uncertainty results have yet been produced.

## 8. Current Outputs and Reproducibility

No scientific outputs exist. Future stages write flat, stage-prefixed current files in `output/`, replace only their owned outputs on rerun, and consume compatible named upstream artefacts. Keep large/restricted data in permitted runtime caches. Record source release, split, physical units, configuration and code revision for final runs. Any MIP-to-MMAI exchange must use agreed versioned schemas, permitted identifiers, acquisition/availability time, geometry, units, QC, uncertainty and observed/estimated/simulated status. No exporter or consumer is implemented here.

## 9. Discussion, Limitations and Future Work

A model-derived parameter is not a direct measurement or diagnosis. BOLD alone does not establish absolute perfusion; acquisition-dependent tractography and normative deviation need qualified interpretation. Verify source access, reference adequacy, dependencies and compute before implementing each approved stage; a teaching-scale synthetic example does not validate a clinical task.
