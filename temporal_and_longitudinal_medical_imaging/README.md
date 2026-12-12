# MIP06 — Temporal & Longitudinal Medical Imaging

![MIP06 scientific study overview](images/study_overview.svg)

## 1. Dataset and Experimental Protocol

This study distinguishes time within a dynamic acquisition, irregular observations, repeated visits and prediction at a defined information cutoff. It implements independent teaching experiments and optional authorised clinical-source routes. The initial V9 implementation is **not yet executed or scientifically validated**. Generated sequences, shapes, physiology and visit pairs are synthetic teaching references, not patient evidence.

| Source | Scope and access |
|---|---|
| Synthetic sequences, image pairs, cine masks, BOLD and visits | Generated at runtime with declared seeds; known references and independent partitions where learning is involved |
| [CAMUS](https://www.creatis.insa-lyon.fr/Challenge/camus/) | Optional 2D echocardiography EF regression; use documented source release and subgroup lists, comply with data terms |
| [ACDC](https://www.creatis.insa-lyon.fr/Challenge/acdc/) | Optional locally authorised labelled ED/ES cardiac MRI; no dense all-frame mask assumption |
| [FETAL_PLANES_DB](https://zenodo.org/records/3904280) | Optional standard-plane classification, official patient-separated Test; not a longitudinal fetal outcome cohort |
| [BIDS](https://bids-specification.readthedocs.io/) / [OpenNeuro](https://openneuro.org/) | Optional documented aligned BOLD derivatives and explicit confounds/atlas |
| Authorised paired longitudinal imaging | Explicit baseline/follow-up images, days, physical transform and independent change reference; no automatic OASIS/ADNI access |
| [Cholec80](https://camma.unistra.fr/datasets/) | Optional authorised videos with phase and tool-presence annotations; genuine calibrated auxiliary gaze only if independently available |

## 2. Experimental Programme

| ID | Notebook | Main experiment | Figure |
|---|---|---|---|
| MIP06.01 | [Dynamic Medical Images, Temporal Sampling and Motion Foundations](code/notebooks/01_dynamic_medical_images_temporal_sampling_and_motion_foundations.ipynb) | Timebase QC, resampling, disjoint synthetic procedures; optional CAMUS source preparation | [SVG](images/01_dynamic_medical_images_temporal_sampling_and_motion_foundations.svg) |
| MIP06.02 | [Optical Flow, Motion Estimation and Temporal Tracking](code/notebooks/02_optical_flow_motion_estimation_and_temporal_tracking.ipynb) | Known flow, tracking, composition, Jacobians and independent-seed learned comparison | [SVG](images/02_optical_flow_motion_estimation_and_temporal_tracking.svg) |
| MIP06.03 | [Recurrent and Transformer-based Medical Video Models](code/notebooks/03_recurrent_and_transformer_based_medical_video_models.ipynb) | Frame baseline, recurrent/ConvLSTM/TCN/attention phase models, causal and offline comparisons | [SVG](images/03_recurrent_and_transformer_based_medical_video_models.svg) |
| MIP06.04 | [Cardiac Cine MRI, Dynamic Ultrasound and Four-dimensional Analysis](code/notebooks/04_cardiac_cine_mri_dynamic_ultrasound_and_four_dimensional_analysis.ipynb) | Physical cardiac geometry, EF, optional ACDC/CAMUS and fetal planes; synthetic biometry | [SVG](images/04_cardiac_cine_mri_dynamic_ultrasound_and_four_dimensional_analysis.svg) |
| MIP06.05 | [Functional Neuroimaging and Dynamic Brain Connectivity](code/notebooks/05_functional_neuroimaging_and_dynamic_brain_connectivity.ipynb) | Regional BOLD, nuisance/censoring, static/dynamic connectivity, stationary null and CVR timing | [SVG](images/05_functional_neuroimaging_and_dynamic_brain_connectivity.svg) |
| MIP06.06 | [Longitudinal Medical Image Analysis and Change Detection](code/notebooks/06_longitudinal_medical_image_analysis_and_change_detection.ipynb) | Paired registration/change, Siamese masks, repeatability, independent forecasting demonstration | [SVG](images/06_longitudinal_medical_image_analysis_and_change_detection.svg) |
| MIP06.07 | [Gaze-guided Video Understanding and Temporal Reliability](code/notebooks/07_gaze_guided_video_understanding_and_temporal_reliability.ipynb) | Causal phase/tool models, auxiliary point controls, optional Cholec80 and temporal interface | [SVG](images/07_gaze_guided_video_understanding_and_temporal_reliability.svg) |

Stages 03 and 07 consume Stage 01's synthetic sequence NPZ. The optional CAMUS branch of Stage 04 consumes Stage 01's private CAMUS cache. Other branches use their own sources, independent units and references. The learning order is not a claim that all notebooks operate on the same cohort.

## 3. Main Results

Pending notebook execution. No empirical metrics, completed training runs, clinical validation or externally reproduced results are claimed. Conceptual SVGs explain intended methods only. The legacy CAMUS EF and synthetic forecast experiments remain separate from the new V9 comparisons; historical numbers are not V9 results.

## 4. Running and Reviewing the Study

Open notebooks in Google Colab, sequentially 01–07. The default paths generate synthetic data and run small teaching experiments when executed. Use a GPU for neural experiments where available; CPU fallback is supported but slower. The shared setup and output utilities remain unchanged. Install only missing compatible dependencies; see [requirements](requirements.txt).

[Open Notebook 01 in Colab](https://colab.research.google.com/github/RezaSaadatyar/Medical-Image-Processing/blob/main/temporal_and_longitudinal_medical_imaging/code/notebooks/01_dynamic_medical_images_temporal_sampling_and_motion_foundations.ipynb).

Keep one runtime or restore the Stage 01 output ZIP using the shared helper before running 03 or 07. Retain the authorised private cache separately; the ZIP helper does not restore raw medical datasets. Real branches are disabled unless explicitly selected with valid access and source metadata. See the [methods and evidence](RESEARCH_METHODS_AND_EVIDENCE.md) for source settings and manifest fields.

After execution, inspect QC, validate source schemas and split identities, review metrics by independent unit, retain versioned configurations, and check any failure before interpreting results. Do not upload private records, raw clinical images or identifiable predictions to GitHub.

## 5. Files and Saved Outputs

- [Notebooks](code/notebooks/), [study-specific Python modules](code/src/), [scientific SVGs](images/) and [independent tests](tests/).
- [Output directory](output/): generated flat stage-prefixed CSV/NPZ/PNG; model checkpoints remain in local runtime storage, packaged by the existing stage ZIP helper.
- Private source cache under the authorised `MEDICAL_IMAGE_CACHE` location (default Colab cache); keep real image-level predictions, labels, clips and checkpoints private.
- Run the lightweight test suite separately from repository root: `python -m pytest temporal_and_longitudinal_medical_imaging/tests -q`. Tests are supplied for future execution, not reported as passed.

## 6. Interpretation and Scope

Causal prediction excludes future frames; offline reconstruction/classification may use full clips and is explicitly distinguished. Pixel-space movement is not automatically physical displacement. BOLD correlations do not establish causal connectivity, ED/ES masks do not imply continuous annotations, and fetal plane labels do not establish growth trajectories. Synthetic auxiliary points are not recorded gaze. No clinical deployment, outcome prediction, or validated patient digital twin is claimed.

See [Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md) for equations, source governance, limitations and interpretation rules.



## Refactored training and reproducibility

Source-only revision; no notebooks, models or tests executed. The original procedure/patient/subject splits, synthetic controls, time units, optional authorised real-data branches and Validation selection criteria are preserved.

- Each neural notebook exposes TRAINING and MODEL_OVERRIDES: metric selection, epoch/batch settings, optimizer and loss options, optional early stopping, LR scheduling, callbacks, AMP, preview frequency and checkpoint retention. Architectures expose channel/depth, normalisation, dropout and applicable recurrent/attention/TCN parameters. Causal and frame-only models reject batch normalisation across frames to prevent future-frame leakage.
- Shared temporal_core adapts the common EpochSession callback/checkpoint implementation to flow, sequence classification, EF regression, longitudinal change and multi-task gaze. Epoch reports use task-specific metrics on development splits only; metrics used for the original selection are mandatory. Dynamic curves and synthetic input/reference/prediction previews are saved.
- Flow uses EPE/angular error/coverage (selection retains the epsilon-stabilised endpoint objective); phase uses procedure-mean accuracy, macro F1, segment F1 and edit score. EF uses patient-level MAE/RMSE/bias in percentage points and R². Change uses supported-voxel overlap and false-positive rate. Gaze uses phase and tool metrics plus PCK where defined; vision-only PCK is undefined. Train/Validation losses retain documented reductions.
- The training functions check group separation at entry, using generator seeds, procedure IDs, patient IDs or subject IDs as appropriate. Gaze previews show auxiliary heatmaps only when the run supervises that head and the displayed frame has an auxiliary reference.
- Set resume_training=True with a compatible trusted local latest checkpoint. The common state includes model, optimiser, scaler, callbacks/scheduler, RNG, history and data/configuration fingerprints. Total epochs is the planned total, not additional epochs. Best inference weights are separate. Keep the runtime cache across sessions. Deterministic epoch-specific loader seeds are used for sequence/auxiliary loops.
- Analytical and classical methods are not given fictitious epochs. Fetal plane logistic regression and Ridge forecasting support completed-estimator reuse with checked signatures. Functional connectivity exposes censoring, filter, window and null parameters; these analyses have no neural training state.
- Synthetic neural checkpoints live under MEDICAL_IMAGE_CACHE/mip06_refactored/checkpoints. CAMUS uses camus_temporal_refactored; authorised real-video checkpoints stay in private cache. Real-image previews are off by default and must remain private when enabled. Stage ZIPs do not publish private data or full training states.
- Additional full development-set inference increases runtime; regenerate affected evidence if settings change. Held-out scores are not used for training or checkpoint selection. No claims of new empirical performance or runtime compatibility have been made.

## Notebook run order and dependencies

Read the notebooks in the order below. For an individual notebook, run its shared setup cells first and restore the listed upstream artefacts from the matching run. Each independent model has its own method cell. Comparison cells require all of their named candidates.

| Notebook | Required upstream inputs | Main output or downstream use |
| --- | --- | --- |
| [01. Dynamic image and sampling foundations](code/notebooks/01_dynamic_medical_images_temporal_sampling_and_motion_foundations.ipynb) | None | Synthetic sequence NPZ and optional private CAMUS cache |
| [02. Optical flow and tracking](code/notebooks/02_optical_flow_motion_estimation_and_temporal_tracking.ipynb) | None | Independent motion, tracking and learned-flow Test evidence |
| [03. Recurrent and transformer medical video](code/notebooks/03_recurrent_and_transformer_based_medical_video_models.ipynb) | 01 · synthetic sequence NPZ | Frozen held-out procedure scores |
| [04. Cardiac cine and 4D analysis](code/notebooks/04_cardiac_cine_mri_dynamic_ultrasound_and_four_dimensional_analysis.ipynb) | None for synthetic examples; 01 · authorised private cache for CAMUS | Cine analysis and optional EF Test metrics |
| [05. Functional neuroimaging and connectivity](code/notebooks/05_functional_neuroimaging_and_dynamic_brain_connectivity.ipynb) | None | Independent synthetic connectivity evidence |
| [06. Longitudinal change analysis](code/notebooks/06_longitudinal_medical_image_analysis_and_change_detection.ipynb) | None | Paired-change Test results |
| [07. Gaze-guided video understanding](code/notebooks/07_gaze_guided_video_understanding_and_temporal_reliability.ipynb) | 01 · synthetic sequence NPZ; optional real video uses its own authorised manifest | Phase, tools and gaze Test summaries |

### Training metrics in held-out reports

The learned motion, procedure, optional EF, change and gaze workflows derive their aligned Test reports from their own recorded histories. Procedure and patient aggregates retain the underlying evaluation units. Optional authorised data branches continue to use their separate private caches.
