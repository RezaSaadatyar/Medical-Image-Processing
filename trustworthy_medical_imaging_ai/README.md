# Trustworthy & Explainable Medical Imaging AI

MIP12 is an educational research programme on evaluating image models, probabilities, uncertainty, distribution shift, explanations and measurement fidelity. It builds on the earlier imaging studies without requiring their experimental outputs. **Status: initial implementation; full notebook execution and empirical evaluation pending.**

![Conceptual study workflow](images/study_overview.svg)

## 1. Dataset and Experimental Protocol

The default lightweight reference is a binary synthetic 28 × 28 greyscale image with known central anatomy and a correlated corner nuisance. One generated image represents one independent synthetic subject. Class order is `[0, 1]`. Six disjoint roles are generated before fitting: train, selection, probability calibration, policy, conformal calibration and test. Training-only pooling/scaling and selection NLL determine one frozen logistic model. Independent synthetic regression, environment, lesion, fidelity, repeatability and inverse-model tasks have separate references and units. No real patient, hospital or scanner cohort is assumed.

The earlier E10 OrganAMNIST 11-class crop-level reference and PneumoniaMNIST OOD proxy are not V9 results. An optional runtime acquisition helper is retained for a separately designed and authorised proxy study; it is not used by default. Source-specific licence and identity checks are required first. Cross-modality OOD is not external clinical validation.

## 2. Experimental Programme

| ID | Notebook and workflow | Scientific scope | Required inputs |
| --- | --- | --- | --- |
| MIP12.01 | [Scientific Evaluation, Statistical Inference and Medical Imaging Metrics](code/notebooks/01_scientific_evaluation_and_medical_imaging_metrics.ipynb) · [Diagram](images/01_scientific_evaluation_and_medical_imaging_metrics.svg) | Known-reference tasks, group separation, logistic baseline and paired inference. | None; generates synthetic reference. |
| MIP12.02 | [Model Calibration and Selective Prediction](code/notebooks/02_model_calibration_and_selective_prediction.ipynb) · [Diagram](images/02_model_calibration_and_selective_prediction.svg) | Temperature, binary Platt/isotonic, reliability, risk–coverage, referral and subgroup audit. | 01_reference.npz |
| MIP12.03 | [Bayesian Uncertainty, Deep Ensembles and Conformal Prediction](code/notebooks/03_bayesian_uncertainty_ensembles_and_conformal_prediction.ipynb) · [Diagram](images/03_bayesian_uncertainty_ensembles_and_conformal_prediction.svg) | PyTorch ensembles, MC dropout, LAC/APS/RAPS, residual intervals and CQR. | 01_reference.npz; independent continuous task. |
| MIP12.04 | [Domain Generalisation, Distribution Shift and Silent Failure Detection](code/notebooks/04_domain_generalisation_shift_and_silent_failure_detection.ipynb) · [Diagram](images/04_domain_generalisation_shift_and_silent_failure_detection.svg) | OOD scores, ERM/DRO/IRM, worst groups and independently referenced missed lesions. | 01_reference.npz; independent environment and lesion branches. |
| MIP12.05 | [Explainability, Counterfactual Analysis and Causal Image Understanding](code/notebooks/05_explainability_counterfactuals_and_causal_image_understanding.ipynb) · [Diagram](images/05_explainability_counterfactuals_and_causal_image_understanding.svg) | Gradient, Grad-CAM, IG, grouped Shapley, occlusion, sanity checks, probes and controlled nuisance interventions. | 01_reference.npz; separately fitted CNN. |
| MIP12.06 | [Imaging Fidelity, Robustness and Integrated Trustworthiness Evaluation](code/notebooks/06_imaging_fidelity_robustness_and_integrated_evaluation.ipynb) · [Diagram](images/06_imaging_fidelity_robustness_and_integrated_evaluation.svg) | Bounded stress, paired phantom fidelity, measurement agreement, inverse discrepancy and evidence synthesis. | 01_reference.npz; optional current 01–05 evidence tables. |

The numerical methods and detailed assumptions are in [Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md). Independent branches do not share labels or performance rankings.

## 3. Main Results

**Pending execution.** No dataset download, model training, full notebook execution, held-out performance, observed calibration or clinical validation is claimed at initial development. Independent synthetic unit tests and source/figure checks are software verification, not empirical results.

## 4. Running and Reviewing the Study

Open [Notebook 01 in Colab](https://colab.research.google.com/github/RezaSaadatyar/Medical-Image-Processing/blob/main/trustworthy_medical_imaging_ai/code/notebooks/01_scientific_evaluation_and_medical_imaging_metrics.ipynb), then execute 01–06 in learning order. CPU is sufficient for the small default examples; a compatible PyTorch GPU can accelerate Stages 03–06. Use the existing Colab PyTorch/CUDA environment and install missing compatible packages from [study requirements](requirements.txt) only. In VS Code connected to Colab, use the same checkout and kernel. Check the repository revision before running; pin the code and settings for one complete run. The shared `setup_colab` is used in check mode to avoid automatic mid-study updates; refresh the checkout deliberately before beginning.

A fresh clone may require `python -m pip install scikit-image` if it is absent. For independent software checks from the repository root: `python -m unittest discover -s trustworthy_medical_imaging_ai/code/tests`. This does not execute the notebooks or train their models.

01 produces `01_reference.npz`; 02–06 restore it explicitly rather than refit a missing classifier. On a new Colab runtime, upload `trustworthy_medical_imaging_ai_Notebook_01_Outputs.zip` to `/content`, then run the restore cell. Save each stage ZIP from Colab Contents for later recovery. The integration stage reads optional named evidence tables only when present. To restore optional Stage 02–05 evidence in a fresh runtime, upload the corresponding stage ZIP and call `ensure_stage_inputs(output_dir, stage_number, ("NN_evidence.csv",))` with the appropriate two-digit prefix. Partial sets must be resolved rather than mixed. Preserve current scientific outputs outside ephemeral storage. Do not commit raw/restricted data or large model weights.

## 5. Files and Saved Outputs

- [Notebooks](code/notebooks/) and [study utilities](code/src/): the active scientific implementations.
- [Independent tests](code/tests/test_protocol.py): known numerical cases, forward/backward and schema checks.
- [Images](images/): seven editable conceptual SVGs, not measured results.
- [Output directory](output/): flat stage-prefixed CSV, NPZ, JSON and PNG artefacts generated at execution. Each stage replaces its named current files. `01_reference.npz` stores ordered synthetic data, fitted coefficients and logits; `02_calibrator.json` stores calibrator parameters and locked policy thresholds; `03_prediction_sets.csv` and `03_interval_predictions.csv` store uncertainty outputs; `04_failure_records.csv` stores reference failure labels separately from QC scores; `05_interventions.csv` stores matched intervention effects; `06_integrated_reliability.csv` retains task-specific evidence and pending status. `NN_provenance.json` records code revision and package versions.

## 6. Interpretation and Scope

Calibration, coverage, selective risk, OOD separation, lesion detection, attribution, physical fidelity and repeatability are different questions. Marginal conformal coverage requires exchangeability; subgroup plots do not establish conditional coverage. Contrast and generated marker groups are not demographic fairness groups. The synthetic structural intervention does not identify a patient causal effect. No clinical diagnosis, referral workflow, deployment safety or universal trust score is claimed. Real-site, clinical scan-rescan and generative clinical validation remain separate research questions. The [Multimodal Medical AI programme](https://github.com/RezaSaadatyar/Multimodal-Medical-AI) owns cross-modal evidence fusion.
