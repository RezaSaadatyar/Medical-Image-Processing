# Computational Imaging, Reconstruction & Generative AI

**MIP07 | Blueprint V9 | Status: planned; Stage B scaffold only.**

Study acquisition-specific image formation and inverse problems, progressing from verified classical operators to learning-based and generative reconstruction and bounded adaptive acquisition.

No scientific notebook, experiment or result has been produced for this study.

This document records the planned design; see the [study README](README.md) for the approved sequence and planned paths.

## 1. Research Objective and Scope

Study acquisition-specific image formation and inverse problems, progressing from verified classical operators to learning-based and generative reconstruction and bounded adaptive acquisition.

## 2. Data Sources, Cohort and Target Definitions

Known synthetic phantoms and acquisition-specific measured or simulated data with matched reference images; candidate fastMRI, CT, spectral CT and PET sources are subject to release, access, licence and measurement verification. Different modalities require separate operators and protocols. Establish eligibility, reference targets and independent evaluation units before acquiring or fitting data. No cohort counts or fixed labels are claimed.

## 3. Data Preparation and Representations

Define measurement geometry, sampling masks, noise, units, forward and adjoint operators, reference images and physical coordinates. Verify operator and gradient consistency before optimisation. Fit data-dependent transformations on permitted training data and preserve identifiers, units and provenance.

## 4. Experimental Design and Evaluation

Compare classical and iterative reconstructions with learned priors under compatible measurements, references and splits. Evaluate physical measurement residuals, image fidelity, structural and lesion preservation, convergence, uncertainty and risk-cost trade-offs; assess synthesis and adaptive acquisition separately. Use independent subject/source groups where available and reserve final evaluation for the agreed protocol; independent task branches retain their own splits and targets.

## 5. Methods, Models and Configurations

The following methods are planned; no configurations have been fitted or selected.

- **MIP07.01 — Imaging Operators, Forward Models and Inverse Problems:** Forward/adjoint operators, ill-posedness, noise, regularisation and known-phantom tests.
- **MIP07.02 — Classical and Iterative MRI Reconstruction:** k-space, coil sensitivity, zero-filled FFT, parallel imaging, compressed sensing and iterative reconstruction.
- **MIP07.03 — CT, Spectral CT and PET Reconstruction:** Radon and PET operators, FBP, iterative CT, spectral decomposition, photon-counting and phase contrast.
- **MIP07.04 — Denoising, Restoration and Super-resolution:** Controlled degradation, classical filters, inverse blur and PyTorch restoration.
- **MIP07.05 — Learning-based Reconstruction, Unrolled Networks and Deep Equilibrium Models:** Learned priors, unrolled optimisation, plug-and-play, DEQ and data consistency.
- **MIP07.06 — Generative Imaging, VAE, GAN, Diffusion and Flow Matching:** Latent, adversarial, diffusion and flow models; separate paired/unpaired protocols.
- **MIP07.07 — Three-dimensional and Four-dimensional Generative Reconstruction:** Sparse-view volumes, meshes, implicit fields and temporal deformation.
- **MIP07.08 — Adaptive Acquisition, Data Consistency and Reconstruction Reliability:** Adaptive sampling, fixed-policy comparison, uncertainty, cost and measurement consistency.

Use appropriate numerical/scientific libraries for non-neural methods and PyTorch-compatible implementations for new neural methods.

## 6. Results and Comparative Analysis

Not executed. No numerical, clinical or comparative results are available.

## 7. Robustness, Uncertainty and Additional Analyses

Vary sampling, noise, operator mismatch, geometry and acquisition cost; distinguish simulated acquisition from real data and inspect failure modes. No robustness or uncertainty results have yet been produced.

## 8. Current Outputs and Reproducibility

No scientific outputs exist. Future stages write flat, stage-prefixed current files in `output/`, replace only their owned outputs on rerun, and consume compatible named upstream artefacts. Keep large/restricted data in permitted runtime caches. Record source release, split, physical units, configuration and code revision for final runs. Any MIP-to-MMAI exchange must use agreed versioned schemas, permitted identifiers, acquisition/availability time, geometry, units, QC, uncertainty and observed/estimated/simulated status. No exporter or consumer is implemented here.

## 9. Discussion, Limitations and Future Work

Appearance alone cannot demonstrate physical fidelity or clinical validity. Sparse-view geometry and temporal reconstruction require matched reference geometry and motion; simulated acquisition is not clinical deployment. Verify source access, reference adequacy, dependencies and compute before implementing each approved stage; a teaching-scale synthetic example does not validate a clinical task.
