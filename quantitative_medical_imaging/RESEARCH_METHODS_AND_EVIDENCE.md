# MIP08 — Research Methods and Evidence

**Quantitative Medical Imaging & Physiological Analysis | Blueprint V9**

This document records the implemented protocols and the findings from the synthetic CPU run. The [study README](README.md) provides the notebook sequence.

## 1. Research Objective and Scope

Develop quantitative imaging methods that distinguish physical measurement, inverse modelling, acquisition-dependent estimates and physiological inference. Establish a traceable measurement contract across seven independent domains. Teach calibration, uncertainty, identifiability, conditional reference modelling and reproducible error analysis. Diagnostic thresholds, clinical deployment, biological validation and cross-modality patient linkage are outside the current synthetic programme.

## 2. Data Sources, Cohort and Target Definitions

| Stage | Runtime reference and target | Potential real-data route (not acquired) |
|---|---|---|
| 01 | Known-geometry synthetic CT-like ROI and intensity/material calibration; physical volume, area and texture | Authorised calibrated CT and reference segmentation; [IBSI](https://theibsi.github.io/documentation/) definitions and benchmarks |
| 02 | Independent simulated signed inversion recovery, echo decay and idealised fingerprints; T1/T2 | [NIST quantitative MRI](https://www.nist.gov/programs-projects/quantitative-mri), [qMRLab VENUS](https://qmrlab.org/VENUS/) phantom resources; verify protocol and terms |
| 03 | Known tensor and compartment simulations, crossing directions and synthetic label geometry; tensor scalars, orientation and graph proxies | [HCP data access](https://www.humanconnectome.org/study/hcp-young-adult/data-releases); verify agreement, b-values, b-vectors, coordinate convention and reference validity |
| 04 | Synthetic dynamic input curves, tissue activity, count observations, tracer overlaps; kinetic rate estimates | [TCIA collections](https://www.cancerimagingarchive.net/collections/); a matching dynamic acquisition with input function and tracer-specific metadata is required; static PET/CT is not sufficient |
| 05 | Synthetic modality-specific ASL, DSC, DCE and BOLD/stimulus curves; CBF, relative perfusion, Tofts and response delay | Authorised protocol-matched acquisitions with calibration and independent reference; no compatible real cohort selected |
| 06 | Layer and vessel masks, paired time series, spectral coefficients and area-density masks | [DRIVE](https://drive.grand-challenge.org/), OCTA-500 (verify access, scale and annotation), [VinDr-Mammo](https://physionet.org/content/vindr-mammo/1.0.0/) (credentialed access and categorical density are not continuous mask-derived density) |
| 07 | Simulated independent reference subjects and repeated observations; conditional deviation, interval coverage and measurement agreement | Authorised population reference and repeats with subject identifiers, age, size, protocol and relevant covariates; no representative cohort selected |

These links identify candidates or methodological resources, not approved datasets. Confirm access conditions, versions, licences, de-identification and target compatibility before any acquisition. No real input is required by the default experiments. For an optional local NPZ, supply a JSON sidecar containing `source`, `source_version`, `licence_or_access_terms`, `modality`, `units`, `protocol`, `calibration_reference`, `reference_definition`, `independent_unit`, and `acquisition_frame`; required array keys, exact units and protocol strings are listed in each notebook. Metadata checks cannot establish lawful access or actual calibration. No optional clinical values enter the public synthetic registry. The stage 07 local path checks population contracts, not a validated clinical model.

## 3. Data Preparation and Representations

Define ROI and affine geometry before volume or surface inference. CT-like values use explicit rescale coefficients; density conversion uses synthetic calibration rather than a universal HU-to-density relation. Texture depends on discretisation and offsets. Time-series inputs preserve units, sample or frame times and reference curves. Diffusion directions and tensors transform together, with rank and eigenvalue QC. Dynamic PET uses frame-averaged predictions instead of samples at an arbitrary frame centre. Separate modality-specific equations for ASL, DSC, DCE and BOLD prevent unit mixing. Retinal depth/lateral spacing, field of view and mask semantics are explicit. For normative modelling, preserve subject separation, repeated visit times and covariate support.

## 4. Experimental Design and Evaluation

Independent experiments have their own deterministic seed, reference and perturbation factors. Compare direct known-reference measurement, classical physics-based fitting and learned estimation only within compatible tasks. Train/test separation is generated before learning. The MRI inverse uses 720 training, 120 validation and 80 test simulations; diffusion compartment regression uses 500 training and 60 test simulations; normative modelling uses 240 training, 140 development and 180 test subjects. These are configured synthetic sizes, not measured cohort counts. Fit data-dependent preprocessing, site adjustment and mean models using training data; estimate conditional scale using development residuals. Keep the held-out test set separate. Report bias, MAE, RMSE, failure counts and parameter-specific units; where appropriate compare residuals, local sensitivity/rank, interval coverage and agreement. A good fit is not sufficient evidence of identifiability. Report perturbation-dependent measurement changes and limitations alongside errors.

## 5. Methods, Models and Configurations

| Stage | Implemented scientific methods | Boundaries |
|---|---|---|
| 01 | Affine determinant volume, face-based geometry, first-order statistics, selected GLCM/GLRLM features, rescale and synthetic density calibration; controlled mask/noise/resampling perturbations | Selected educational radiomics features; no IBSI benchmark compliance or clinical body composition claim |
| 02 | Analytic relaxation, idealised RF rotation/spoiled fingerprint simulation, normalised dictionary matching, bounded nonlinear least squares and a compact PyTorch MLP inverse (48–64–32–2) | Idealised acquisition, not a full vendor sequence; 40 epochs, batch 64 and Adam learning rate 0.002 |
| 03 | Log-linear DTI, FA/MD/AD/RD, joint gradient rotation, compartment fitting, random forest comparator, discrete orientation estimation; optional DIPY single-shell CSD (SH order 6), deterministic/probabilistic tracking and graph summaries | Discrete orientation exercise is not CSD; CSD and both tracking paths were exercised with DIPY 1.12.1; streamlines are not axons |
| 04 | SUVbw/SUVR, one- and two-tissue exchange, piecewise input and frame integration, bounded activity fitting, separate Poisson-count likelihood, dual-tracer sensitivity and objective slice | Input assumptions and synthetic count model are not a complete scanner model; equal-rate overlap can be non-identifiable |
| 05 | Completed-delivery single-PLD pCASL CBF, DSC relative concentration and trapezoidal deconvolution, calibrated SPGR concentration inversion and Tofts/extended Tofts, causal lagged CVR regression | Assumed calibration, input functions and relaxation constants; DSC is relative; BOLD CVR is not absolute CBF |
| 06 | OCT thickness, OCTA area/length/calibre proxies, branch/path-chord geometry, calibre time response, two-frame point assignment, non-negative spectral mixture estimation and mammographic area density | Digital skeleton proxies, synthetic optical coefficients and simple tracking are educational; no absolute flow, oxygen saturation or clinical density grading |
| 07 | Log-linear allometry, ridge and additive spline mean, separate location/scale estimation, GP intervals, conjugate conditional site effects, ICC(A,1), Bland–Altman, MDC, bootstrap and irregular-visit slopes | Location/scale exercise is not full GAMLSS; fixed-hyperparameter site posterior is not full hierarchical Bayesian inference; synthetic reference intervals are not clinical norms |

Derivations, parameter bounds, units, sampling, configurations and code implementations are located in each [notebook](code/notebooks/) and its corresponding [module](code/src/). Core functions are reused rather than duplicated. Non-neural estimators use scientific Python; the learned neural inverse uses PyTorch only.

## 6. Results and Comparative Analysis

The reported values come from the default synthetic run. Published tables include the measurement conditions and applicable QC flags.

- **Radiomics.** The baseline mask gave 5,120 mm³. Block averaging and coarsening the binary mask gave 6,348.8 mm³, a 24% increase. Mean calibrated intensity decreased from 45.77 to 19.40 HU. [Resolution sensitivity](output/recorded_synthetic/01_resolution_sensitivity.csv).
- **qMRI.** Bounded fitting yielded T1/T2 RMSE of 0.0108/0.0103 s on 80 matched Test cases. Dictionary matching yielded 0.0288/0.0123 s and the fixed MLP 0.0637/0.0313 s. With B1 mismatch, the bounded fit flagged 70 cases and T1 RMSE rose to 0.3465 s even when nominal timing was available. [Test accuracy](output/recorded_synthetic/02_recovery_metrics.csv) · [Acquisition sensitivity](output/recorded_synthetic/02_protocol_sensitivity.csv).
- **Diffusion.** FA RMSE was 0.0138 on 147 simulated voxels. In the separate compartment experiment, fraction RMSE was 0.143 for bounded fitting and 0.114 for the forest on 60 cases. Both DIPY tracking modes assigned three of four produced paths and retained one graph edge at the tested thresholds. [Diffusion estimates](output/recorded_synthetic/03_inverse_comparison.csv) · [Tracking QC](output/recorded_synthetic/03_dipy_tracking.csv).
- **PET.** The one-tissue activity and count-domain fits recovered K1 as 0.2503 and 0.2532 against 0.2500. The two-tissue activity model fit had low residual but placed k4 at the lower bound. Overlapping tracer inputs were less well conditioned than separated inputs. The constructed equal-rate slice shows multiple amplitude decompositions yielding the same total activity. [Kinetic parameters](output/recorded_synthetic/04_kinetic_parameters.csv) · [Input overlap](output/recorded_synthetic/04_multitracer_sensitivity.csv).
- **Perfusion and reactivity.** The matched DSC relative-flow estimate was 0.7046 against 0.7000. Scaling the arterial input down by 20% raised it to 0.8946. In the 12 synthetic CVR repeats, both regressions recovered the known 8 s delay. The motion term reduced the slope bias. [DSC sensitivity](output/recorded_synthetic/05_dsc_sensitivity.csv) · [CVR lag and slope](output/recorded_synthetic/05_cvr_lag.csv).
- **Retinal and spectral measurements.** The three synthetic point detections were correctly matched with zero velocity error. Underestimated spectral path length produced concentration estimates of 0.4375 and 0.2750 against 0.35 and 0.22, with a negligible fit residual. [Spectral sensitivity](output/recorded_synthetic/06_spectral_recovery.csv).
- **Normative and repeatability analysis.** Across 180 Test observations, empirical coverage of nominal 95% intervals was 93.9% for constant-scale ridge, 95.0% for the spline location-scale fit, 96.7% for GP and 97.8% for the conditional site model. The interval widths differed. In the paired repeatability study, ICC(A,1) was 0.961 and MDC95 was 8.55 in the simulated measurement units. [Conditional coverage](output/recorded_synthetic/07_conditional_coverage.csv) · [Repeatability](output/recorded_synthetic/07_repeatability.csv).

## 7. Robustness, Uncertainty and Additional Analyses

The runtime perturbations cover calibration and geometry, mask boundaries, noise, acquisition timing/protocol, gradient rotations, tracer overlap/input variation, perfusion assumptions, spectral mixtures and reference population/site effects. Scale the inverse Jacobian by parameter ranges to assess numerical rank and conditioning. Conditional local standard errors are approximations, not full posterior distributions; do not report them as validated uncertainty when fits are at bounds or rank-deficient. Examine agreement and repeatability rather than treating correlation as agreement. Report predictive interval coverage by support/covariate group and flag out-of-support cases. Distinguish a synthetic reference from the observed quantity, estimated quantity and unknown real truth.

## 8. Current Outputs and Reproducibility

The default notebooks generate their own reference data. Each writes its stage-owned, flat `NN_` outputs and a metadata record; no existing results are assumed. `NN_biomarkers.csv` has schema `mip08.biomarker.v1` with sample/subject/study/visit, modality, region, definition, value, unit, reference, uncertainty, QC, status, source/version, protocol, estimator/version, geometry, acquisition/availability time and split. Synthetic identifiers must not be linked across independent modalities. Optional stage 07 aggregation validates each upstream CSV and producer sidecar. Fresh-session restoration of the six upstream archives and catalogue generation were verified. Preserve current output archives before resetting the runtime. The inverse model and reference estimators are local cache artefacts. The qMRI model resumed from epoch 40 to 41 and the normative allometry estimator was reloaded from a trusted completed fit in separate sessions. Do not commit raw clinical files or identifiable outputs. Any future export to MIP09, MIP12 or MMAI requires independently verified unit/geometry/identity/provenance compatibility and a separately authorised protocol. See [README](README.md#4-running-and-reviewing-the-study) for installation and execution.

## 9. Discussion, Limitations and Future Work

This implementation is a synthetic, controlled educational baseline. Acquisition-aware real-data adapters are deliberately narrow and do not constitute validated clinical pipelines. The evidence covers synthetic defaults and schema-matched fixtures. Hosted Colab, CUDA, clinical quantitative mapping, full IBSI conformance and external reference validation require independent evaluation. Future work may extend the location/scale example to fully specified GAMLSS, and the conditional site model to full hierarchical inference, only with appropriate reference data and diagnostics. Do not infer biological specificity, functional connectivity or clinical utility from simulated parameters alone.

Methodological references and resources:

- Image Biomarker Standardisation Initiative: [reference definitions and documentation](https://theibsi.github.io/documentation/).
- NIST: [quantitative MRI](https://www.nist.gov/programs-projects/quantitative-mri).
- DIPY: [CSD example](https://docs.dipy.org/stable/examples_built/reconstruction/reconst_csd.html), [documentation](https://docs.dipy.org/stable/).
- Alsop et al., recommended implementation of ASL perfusion MRI (2015): [doi:10.1002/mrm.25197](https://doi.org/10.1002/mrm.25197).
- Tofts et al., standardised quantities and symbols for dynamic contrast-enhanced T1-weighted MRI (1999): [doi:10.1002/(SICI)1522-2586(199909)10:3%3C223::AID-JMRI2%3E3.0.CO;2-S](https://doi.org/10.1002/(SICI)1522-2586(199909)10:3%3C223::AID-JMRI2%3E3.0.CO;2-S).

These sources motivate the methods; reported literature findings are not reproduced results of this study.
