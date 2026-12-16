# Trustworthy & Explainable Medical Imaging AI

MIP12 is an educational research programme on evaluating image models, probabilities, uncertainty, distribution shift, explanations and measurement fidelity. It builds on the earlier imaging studies without requiring their experimental outputs. All six notebooks were executed sequentially on CPU. The default experiments use known synthetic references. Stage 01 also supports an optional audit of previously produced predictions.

![Conceptual study workflow](images/study_overview.svg)

## 1. Dataset and Experimental Protocol

The default lightweight reference is a binary synthetic 28 × 28 greyscale image with known central anatomy and a correlated corner nuisance. One generated image represents one independent synthetic subject. Class order is `[0, 1]`. Six disjoint roles are generated before fitting: train, selection, probability calibration, policy, conformal calibration and test. Training-only pooling/scaling and selection NLL determine one frozen logistic model. Independent synthetic regression, environment, lesion, fidelity, repeatability and inverse-model tasks have separate references and units. No real patient, hospital or scanner cohort is assumed.

Stage 01 accepts a compatible prediction ledger in an optional branch. The recorded example audits MIP11 OrganAMNIST predictions at the crop level. Patient linkage is unavailable. The historical E10 OrganAMNIST and PneumoniaMNIST proxy experiments are separate from this run.

## 2. Experimental Programme

| ID | Notebook and workflow | Scientific scope | Required inputs |
| --- | --- | --- | --- |
| MIP12.01 | [Scientific Evaluation, Statistical Inference and Medical Imaging Metrics](code/notebooks/01_scientific_evaluation_and_medical_imaging_metrics.ipynb) · [Diagram](images/01_scientific_evaluation_and_medical_imaging_metrics.svg) | Known-reference tasks, group separation, logistic baseline and paired inference. | None; generates synthetic reference. |
| MIP12.02 | [Model Calibration and Selective Prediction](code/notebooks/02_model_calibration_and_selective_prediction.ipynb) · [Diagram](images/02_model_calibration_and_selective_prediction.svg) | Temperature, binary Platt/isotonic, reliability, risk–coverage, referral and subgroup audit. | 01_reference.npz |
| MIP12.03 | [Bayesian Uncertainty, Deep Ensembles and Conformal Prediction](code/notebooks/03_bayesian_uncertainty_ensembles_and_conformal_prediction.ipynb) · [Diagram](images/03_bayesian_uncertainty_ensembles_and_conformal_prediction.svg) | PyTorch ensembles, MC dropout, LAC/APS/RAPS, residual intervals and CQR. | 01_reference.npz; independent continuous task. · [Architecture](images/03_shared_tinycnn_architecture.svg) |
| MIP12.04 | [Domain Generalisation, Distribution Shift and Silent Failure Detection](code/notebooks/04_domain_generalisation_shift_and_silent_failure_detection.ipynb) · [Diagram](images/04_domain_generalisation_shift_and_silent_failure_detection.svg) | OOD scores, ERM/DRO/IRM, worst groups and independently referenced missed lesions. | 01_reference.npz; independent environment and lesion branches. |
| MIP12.05 | [Explainability, Counterfactual Analysis and Causal Image Understanding](code/notebooks/05_explainability_counterfactuals_and_causal_image_understanding.ipynb) · [Diagram](images/05_explainability_counterfactuals_and_causal_image_understanding.svg) | Gradient, Grad-CAM, IG, grouped Shapley, occlusion, sanity checks, probes and controlled nuisance interventions. | 01_reference.npz; separately fitted CNN. |
| MIP12.06 | [Imaging Fidelity, Robustness and Integrated Trustworthiness Evaluation](code/notebooks/06_imaging_fidelity_robustness_and_integrated_evaluation.ipynb) · [Diagram](images/06_imaging_fidelity_robustness_and_integrated_evaluation.svg) | Bounded stress, paired phantom fidelity, measurement agreement, inverse discrepancy and evidence synthesis. | 01_reference.npz; optional current 01–05 evidence tables. |

The numerical methods and detailed assumptions are in [Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md). Independent branches do not share labels or performance rankings.

## 3. Main Results

| Stage | Held-out observation |
| --- | --- |
| 01 | The frozen synthetic logistic model scored 1.000 balanced accuracy on 240 Test subjects. The separate OrganAMNIST crop audit scored 0.664 macro F1 and 0.942 macro AUROC on 17,778 existing Test predictions. |
| 02 | With the raw policy threshold locked, accepted coverage fell from 77.5% on clean images to 21.25% on matched blurred images. The classifier remained correct on these synthetic pairs. |
| 03 | At nominal 90% coverage, ensemble APS covered 93.75% of ID cases and 77.5% under reversal of the generated shortcut correlation. |
| 04 | With the component-count QC threshold locked, missed-structure detection fell from 100% to 0% in a paired topology challenge. |
| 05 | Intervening on the marker increased the mean class-1 probability by 0.103 (paired 95% CI 0.092–0.114) with anatomy and noise fixed. |
| 06 | Omitting a small component gave Dice 0.990 and lesion sensitivity 0.50. A row displacement preserved the column projection to numerical precision while reducing Dice to 0.706. |

[Recorded synthetic results](output/recorded_synthetic/) · [OrganAMNIST crop audit](output/recorded_medmnist/) · [Methods and interpretation](RESEARCH_METHODS_AND_EVIDENCE.md#6-results-and-comparative-analysis)

## 4. Running and Reviewing the Study

Local kernels save ordinary files in `output/` without creating a ZIP. Colab uses temporary storage and exports one ZIP per notebook to `/content`. See [output locations and recovery](../NOTEBOOK_GUIDE.md#where-outputs-go).

Open [Notebook 01 in Colab](https://colab.research.google.com/github/RezaSaadatyar/Medical-Image-Processing/blob/main/trustworthy_medical_imaging_ai/code/notebooks/01_scientific_evaluation_and_medical_imaging_metrics.ipynb), then execute 01–06 in learning order. CPU is sufficient for the small default examples; a compatible PyTorch GPU can accelerate Stages 03–06. Use the existing Colab PyTorch/CUDA environment and install missing compatible packages from [study requirements](requirements.txt) only. In VS Code connected to Colab, use the same checkout and kernel. Check the repository revision before running; pin the code and settings for one complete run. The shared `setup_environment` is used in check mode to avoid automatic mid-study updates; refresh the checkout deliberately before beginning.

For software checks, run `python -m pytest -q trustworthy_medical_imaging_ai/code/tests` from the repository root. The release was checked with 33 focused tests, six sequential CPU notebook executions, a fresh-output archive restore and Group DRO continuation from epoch 5 to epoch 6. CPU execution used the local checkout in place of hosted Colab checkout and sync. Hosted Colab and GPU execution were outside this verification.

Notebook 01 produces `01_reference.npz`, which 02–06 restore rather than refit. For a new Colab runtime, upload the relevant stage ZIPs to `/content`. Run each notebook's setup and restore cells first. In Notebook 06, set `CONFIG["restore_evidence"] = (2, 3, 4, 5)` to restore the earlier evidence tables from their ZIPs. Unavailable evidence remains pending when the optional restore is disabled. Save each stage ZIP from Colab Contents for later recovery.

### Configuring and resuming PyTorch experiments

Run setup and shared inputs first, then the cell for the model or method
you want to inspect. Comparison and export cells use the outputs of the
named methods. Edit matched architecture and split settings in their shared
cells, and per-model metrics, callbacks and resume settings in the model
cell. Neural training in 03–05 uses [trust_training.py](code/src/trust_training.py)
with the shared `core.epoch_session` callback and checkpoint mechanism.

Example for Notebook 04 (Group DRO):

```python
architecture.update(widths=[16, 32, 48], normalization="batch", dropout=0.25)
# Edit the settings in the Group DRO cell before its call to train_model.
settings.update(
    epochs=20, batch_size=64, lr=0.001, dro_eta=0.1,
    metrics=["accuracy", "balanced_accuracy", "macro_f1", "auroc", "nll"],
    restore_best=True, monitor="val_loss", monitor_mode="min",
    early_stopping={"patience": 5},
    reduce_lr={"patience": 2, "factor": 0.5},
    checkpoint_every=1, checkpoint_keep=2,
)
```

- Set widths/depth, odd kernel size, activation, normalization, pooling, and
  dropout externally. The defaults retain the original TinyCNN design.
  MC dropout activates only dropout layers; normalisation stays frozen.
- ERM uses pooled observations; Group DRO and IRMv1 retain balanced environment
  minibatches. DRO step and IRM penalty weight are independent settings.
  IRM requires full precision and unsmoothed CE for its higher-order gradient
  penalty. Other methods support mixed precision, clipping, Adam/AdamW/SGD,
  label smoothing, and a custom loss with explicit versioned identity.
- Training logs include the original mean minibatch objective and unpenalised
  train/validation CE, all selected metrics, epoch, learning rate and time.
  Classification metrics use complete split predictions rather than averages
  of batch F1/AUC. AUROC/AP refer to the positive class (class 1); macro
  precision/recall/F1 use both ordered classes, absent support uses zero
  division policy; AUROC/AP are undefined on a one-class subgroup. Brier is
  summed over both classes, and ECE uses ten equal-width confidence bins.
  History plots show every logged epoch with a shared Epoch label. Fixed
  Selection examples are previewed only at the first and last completed
  epochs, including an early stopping epoch. Set `preview_count=0` to omit
  previews or use `preview_figsize` and `history_figsize` to set figure sizes.
- Default `restore_best=False` preserves the original fixed-budget neural
  comparisons. Best validation state is separately saved, and
  `restore_best=True` selects it for final scoring. Early stopping and scheduling
  are opt-in. For scientifically matched comparisons, use the same settings
  across methods and ensemble members; state any differences.
- Notebook 03/05 use only the existing selection role for neural validation.
  Notebook 04 adds an independent selection phantom pool (seed 506) and keeps
  the original policy pool (seed 503) and test pools untouched. In the
  shuffled-label control both train and selection labels are independently
  permuted; genuine validation labels must not select the negative control.
  Calibration and conformal roles never select neural checkpoints.
- For compatible continuation enable `resume_training=True` in the target
  model cell. Checkpoints include epoch, model, optimiser, AMP
  scaler, history, callback states, RNG and Group DRO weights. The latest
  state is separate from the best weights. A missing or incompatible neural
  state is rejected, including checkpoints with a different producing source
  fingerprint. Epoch count is the desired total, and an early-stopped
  checkpoint stays stopped. Use trusted persistent local storage:
  `MEDICAL_IMAGE_CACHE/mip12_refactored` (default base
  `~/.cache/medical_image_cache` locally or `/content/medical_image_cache` in Colab). Mid-batch recovery and cross-device bitwise
  replay are not promised.
- Batch solvers in 01/02/03/05 support completed-estimator reuse via a
  local switch in the corresponding cell. This applies to logistic candidates,
  temperature, Platt and isotonic calibrators, quantile regressors and concept
  probes. An interrupted solver restarts from its initial state. Platt and
  isotonic calibration now have separate cache files.
  No fake learning epochs are added to calibration, statistical, inference,
  attribution, or deterministic fidelity procedures.
- Test metric selection preserves any columns required by scientific evidence.
  Conformal coverage/size, reliability, OOD, attribution, repeatability and
  physical fidelity retain their task-specific definitions. Conformal scoring
  checks the class and interval inputs and preserves legitimately unbounded
  prediction intervals. Configuration
  is saved alongside each stage's provenance. The integrated evidence
  checks actual shared-reference identity as well as code revision; old or
  mismatched shared-reference evidence requires review. It rejects summaries
  that claim an observation for a missing or non-finite value. Independent tasks
  are not combined into a universal trust score.

## 5. Files and Saved Outputs

- [Notebooks](code/notebooks/) and [study utilities](code/src/): the active scientific implementations.
- [Independent tests](code/tests/test_protocol.py): known numerical cases, forward/backward and schema checks.
- [Images](images/): editable SVGs for the study overview, six opening figures and the shared TinyCNN architecture.
- [Output directory](output/) contains selected recorded aggregates and figures in subdirectories. Local notebooks write flat stage-prefixed CSV, NPZ, JSON and PNG artefacts under the output root. Each stage replaces its named current files. `01_reference.npz` stores ordered synthetic data, fitted coefficients and logits; `02_calibrator.json` stores calibrator parameters and locked policy thresholds; `03_prediction_sets.csv` and `03_interval_predictions.csv` store uncertainty outputs; `04_failure_records.csv` stores reference failure labels separately from QC scores; `05_interventions.csv` stores matched intervention effects; `06_integrated_reliability.csv` retains task-specific evidence and pending status. `NN_provenance.json` records code revision and package versions.

## 6. Interpretation and Scope

Calibration, coverage, selective risk, OOD separation, lesion detection, attribution, physical fidelity and repeatability are different questions. Marginal conformal coverage requires exchangeability; subgroup plots do not establish conditional coverage. Contrast and generated marker groups are not demographic fairness groups. The synthetic structural intervention does not identify a patient causal effect. No clinical diagnosis, referral workflow, deployment safety or universal trust score is claimed. Real-site, clinical scan-rescan and generative clinical validation remain separate research questions. The [Multimodal Medical AI programme](https://github.com/RezaSaadatyar/Multimodal-Medical-AI) owns cross-modal evidence fusion.
