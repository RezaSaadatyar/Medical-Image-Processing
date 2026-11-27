# Temporal and Longitudinal Medical Imaging: Research Methods and Evidence

This document describes the implemented study. The [module README](README.md) provides the running order. No original-data or synthetic experimental results are available yet.

## 1. Research Objective and Scope

Compare image-only regression of reference EF using frame-based and sequence-aware models on CAMUS four-chamber cines. Examine whether ordered sequence processing changes prediction accuracy and sensitivity to temporal information. A distinct synthetic multi-visit exercise demonstrates the temporal boundaries of future measurement prediction. Neither experiment establishes clinical deployment, diagnostic performance or real patient progression.

## 2. Data Sources, Cohort and Target Definitions

CAMUS contains source-reported examinations from 500 patients with two-chamber and four-chamber ultrasound sequences. Use the public NIfTI re-release at the CREATIS collection identified in the configuration, rather than the original challenge archive or a third-party repackaging. The source subgroup lists define Training, Validation and Test; expected counts 400/50/50 are descriptive published release properties, not hard-coded gates. One 4CH half-sequence per patient is used, with the EF percentage recorded in Info_4CH.cfg (EF or LVef field). A source reference may incorporate both views. The loader requires disjoint patient IDs and stops on duplicate exact decoded cine content across partitions. Patient-level source IDs are pseudonyms; further near-duplicate or cohort provenance audit is not independently established.

The longitudinal demonstration uses 300 generated subjects, each with four visits at irregular 30–180 day intervals. Each visit has a simulated noisy disk image; a fixed intensity threshold provides an area-based index in arbitrary units. This is a separate artificial target and cannot be interpreted as a clinical outcome.

## 3. Data Preparation and Representations

The documented half-sequence is a NIfTI x,y,t array. Validate temporal length against NbFrame, intensities in [0,255], reference EF in [0,100] and source IDs. The actual source files have not yet been acquired; the parser rejects unexpected layouts. Resize each frame bilinearly to 96 × 96 and scale by 255. Interpolate in source index order to 16 positions over [0,T-1], including endpoints. This normalises duration rather than real time; original frame count and available frame rate are audit fields only. No anatomical 3D volume or absolute time-series sampling interpretation is applied to the third axis. Stored source order is used even when half-cycle phase direction differs. ED/ES annotations, masks, reference volumes, quality and demographics are excluded from inputs. No population-fitted intensity normalisation or target-guided cropping is used.

Each neural input is [B,T,1,H,W]; the 3D CNN transposes to [B,1,T,H,W]. The independent synthetic longitudinal predictor receives the first three area measurements and their elapsed days plus a known fourth-visit horizon. Generator variables and the fourth measurement are excluded from predictors.

## 4. Experimental Design and Evaluation

Use only the official Training patients to fit neural weights and the no-image mean. Validation selects the first epoch with minimum MAE (percentage points), and the minimum mean absolute error across eight candidates determines the primary model with roster order breaking exact ties. Test estimates all frozen candidates without further fitting. No Test-derived changes to temporal resampling, model architecture or stress-test settings are made. Each patient contributes one target and prediction; per-frame errors are not treated as independent observations.

Report MAE, RMSE, signed bias and R-squared. R-squared is undefined for constant references. Compare complete paired predictions; the reconciliation checks patient IDs, target values and condition. For the primary model use a descriptive reference-versus-prediction scatter, Bland–Altman-style mean/difference plot, and bias ±1.96 sample standard deviations. A 2,000-replicate percentile patient bootstrap with seed 17 estimates the primary minus mean-pooling MAE contrast using matched patient resampling. It is conditional on this evaluation sample and fitted models, not an estimate of training variability or clinical equivalence.

The synthetic subjects are split 70/15/15 using seed 17. A fixed Ridge(alpha=1) pipeline uses Train-fitted scaling and fits only Train outcomes. Compare persistence and linear trend extrapolation with Ridge on the fourth visit in Validation and Test; no synthetic Test tuning or combined CAMUS ranking is performed.

## 5. Methods, Models and Configurations

| Candidate | Representation |
| --- | --- |
| Training mean | Mean reference EF across Training patients, constant for every input |
| Single frame | Fixed midpoint frame; compact 2D CNN |
| Mean pool | Shared frame encoder and mean of frame embeddings; permutation invariant |
| CNN-GRU | Frame encoder, 64-unit GRU, final hidden state |
| CNN-LSTM | Frame encoder, 64-unit LSTM, final hidden state |
| CNN-TCN | Two 64-channel kernel-3 temporal convolutions, dilations 1 and 2, symmetric padding and mean pooling |
| CNN-Attention | Two transformer encoder layers, 64-dimensional tokens, 4 heads, feed-forward width 128, learned position embeddings, mean pooling |
| 3D CNN | Compact spatiotemporal convolutional network, channels 8/16/32, global pooling |

The shared 2D encoder uses strided convolution blocks with channels 16/32/64, GroupNorm, ReLU and adaptive pooling. All neural heads predict EF/100 using sigmoid; train with SmoothL1Loss(beta=0.1), AdamW, LR 0.001, weight decay 0.0001, gradient clipping norm 1, 12 epochs, batch size 8 and seed 17. No pretrained model, clinical calibration or causal real-time inference is claimed. The fixed midpoint uses no explicit phase annotation. The no-image mean is a squared-error-optimal Training constant, not an MAE-optimal median.

## 6. Results and Comparative Analysis

No actual results exist for this implementation. Report all observed acquisition checks, patient counts, validation histories and held-out results, including poor performance and missingness. The eight pipelines differ in architecture and capacity; comparisons are not parameter-matched causal ablations. Recorded training duration excludes Validation inference. No model is asserted to outperform another.

## 7. Robustness, Uncertainty and Additional Analyses

For all frozen candidates compare clean input with reversal, a fixed seed-17 frame permutation, and a reconstruction of the 16 prepared frames from four evenly spaced observed positions using linear interpolation. These are fixed information interventions rather than realistic scanner artefacts. The mean-pool CNN must be invariant to reversal and shuffling within numerical tolerance; this is a negative control. The midpoint baseline may change when frame order changes. No new selection follows from these results. Summarise primary errors by recorded image quality and reference EF bands (≤40, >40–50, >50), with denominators. Small strata are descriptive and do not demonstrate fairness. The independent synthetic visit exercise addresses a different forecasting task; no patient or clinical inference is supported.

## 8. Current Outputs and Reproducibility

| Stage | Evidence generated on execution |
| --- | --- |
| 01 | Synthetic contraction and sampling plots, patient counts, aggregate development summaries, software versions; private manifest in cache |
| 02 | Training mean, recurrent/frame training histories, aggregate Validation metrics and learning curves; private paired predictions in cache |
| 03 | Model parameter counts, receptive-field exercise, modern temporal training histories, aggregate Validation metrics and curves; private paired predictions in cache |
| 04 | Frozen selection, aggregate Test metrics, agreement plot, bootstrap, temporal intervention scores, strata, independent synthetic visit images and forecast evidence; private patient-level predictions in cache |

Source archive, prepared cines, private manifest, patient-linked predictions and learned checkpoints stay in the runtime cache. Later notebooks use named stage evidence and check identities and protocol. Patient-linked results and notebook displays should remain private unless permitted under source terms; aggregate and synthetic figures are preferred for public presentation. The tests are written for synthetic data, and complete runtime execution has not yet been established.

## 9. Discussion, Limitations and Future Work

CAMUS is a single-centre, selected clinical cohort; the single-view half-cycle is not a full echo exam. Temporal interpolation removes duration information, reduced spatial resolution may remove detail, and stored phase direction may vary. A model may exploit static appearance, acquisition effects or shortcuts. Order sensitivity alone is not a motion explanation. One seed and unequal architectural capacity limit inference. Further research may introduce full-cycle video models, verified frame timing, independent cohorts, motion estimation and real linked longitudinal examinations. Such studies require independently justified data and protocols, and must not use current Test findings as tuning evidence.

**Sources and further reading:** [CAMUS official project](https://www.creatis.insa-lyon.fr/Challenge/camus/), [Leclerc et al., 2019](https://doi.org/10.1109/TMI.2019.2900516), [official NIfTI collection](https://humanheart-project.creatis.insa-lyon.fr/database/#collection/6373703d73e9f0047faa1bc8), [independent release-format documentation](https://huggingface.co/datasets/MedOtter/CAMUS) (used only to cross-check the published file layout; the loader obtains the official collection), [LSTM](https://doi.org/10.1162/neco.1997.9.8.1735), [GRU](https://arxiv.org/abs/1406.1078), [temporal convolutions](https://arxiv.org/abs/1803.01271), [attention](https://arxiv.org/abs/1706.03762) and [PyTorch documentation](https://pytorch.org/docs/stable/). CAMUS is provided for non-commercial research under CC BY-NC-SA 4.0; consult the original source terms and cite the source. The repository code licence does not license third-party data.
