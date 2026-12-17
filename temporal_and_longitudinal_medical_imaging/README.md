# MIP06 — Temporal & Longitudinal Medical Imaging

![MIP06 scientific study overview](images/study_overview.svg)

## 1. Dataset and Experimental Protocol

This study distinguishes time within a dynamic acquisition, irregular observations, repeated visits and prediction at a defined information cutoff. It implements independent teaching experiments and optional authorised clinical-source routes. The seven default workflows were executed with generated sequences, shapes, physiology and visit pairs. The evaluation units and references differ by stage.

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
| MIP06.02 | [Optical Flow, Motion Estimation and Temporal Tracking](code/notebooks/02_optical_flow_motion_estimation_and_temporal_tracking.ipynb) | Known flow, tracking, composition, Jacobians and independent-seed learned comparison | [SVG](images/02_optical_flow_motion_estimation_and_temporal_tracking.svg) · [Dense two-frame motion CNN](images/06_02_dense_flow_architecture.svg) |
| MIP06.03 | [Recurrent and Transformer-based Medical Video Models](code/notebooks/03_recurrent_and_transformer_based_medical_video_models.ipynb) | Frame baseline, recurrent/ConvLSTM/TCN/attention phase models, causal and offline comparisons | [SVG](images/03_recurrent_and_transformer_based_medical_video_models.svg) · [Video phase networks](images/06_03_video_phase_architectures.svg) |
| MIP06.04 | [Cardiac Cine MRI, Dynamic Ultrasound and Four-dimensional Analysis](code/notebooks/04_cardiac_cine_mri_dynamic_ultrasound_and_four_dimensional_analysis.ipynb) | Physical cardiac geometry, EF, optional ACDC/CAMUS and fetal planes; synthetic biometry | [SVG](images/04_cardiac_cine_mri_dynamic_ultrasound_and_four_dimensional_analysis.svg) · [Offline cine ejection-fraction regressors](images/06_04_cine_regression_architectures.svg) |
| MIP06.05 | [Functional Neuroimaging and Dynamic Brain Connectivity](code/notebooks/05_functional_neuroimaging_and_dynamic_brain_connectivity.ipynb) | Regional BOLD, nuisance/censoring, static/dynamic connectivity, stationary null and CVR timing | [SVG](images/05_functional_neuroimaging_and_dynamic_brain_connectivity.svg) |
| MIP06.06 | [Longitudinal Medical Image Analysis and Change Detection](code/notebooks/06_longitudinal_medical_image_analysis_and_change_detection.ipynb) | Paired registration/change, Siamese masks, repeatability, independent forecasting demonstration | [SVG](images/06_longitudinal_medical_image_analysis_and_change_detection.svg) · [Shared-encoder longitudinal change prediction](images/06_06_siamese_change_architecture.svg) |
| MIP06.07 | [Gaze-guided Video Understanding and Temporal Reliability](code/notebooks/07_gaze_guided_video_understanding_and_temporal_reliability.ipynb) | Causal phase/tool models, auxiliary point controls, optional Cholec80 and temporal interface | [SVG](images/07_gaze_guided_video_understanding_and_temporal_reliability.svg) · [Causal phase model with auxiliary heads](images/06_07_auxiliary_phase_architecture.svg) |

Stages 03 and 07 consume Stage 01's synthetic sequence NPZ. The optional CAMUS branch of Stage 04 consumes Stage 01's private CAMUS cache. Other branches use their own sources, independent units and references. The notebook table identifies each task and its independent evaluation units.

## 3. Main Results

The recorded CPU run used the default synthetic data and training settings. Clinical-source results require authorised data and a separate evaluation.

| Notebook | Finding from the synthetic run |
|---|---|
| 01 | Generated 48 procedures with disjoint Training, Validation and Test cohorts of 33, 7 and 8 procedures. |
| 02 | Across 16 held-out pairs, mean endpoint error was 0.173 px for Farnebäck, 0.219 px for block matching, 2.169 px for the CNN and 2.680 px for identity. |
| 03 | Validation selected GRU in each context. The causal and offline GRUs achieved mean Test macro F1 of 0.930 and 0.720 across eight procedures. All seven causal configurations were invariant to the tested perturbation of future frames and timestamps. |
| 04 | The synthetic ellipsoid yielded a voxel-derived EF of 57.63% and an analytic reference of 57.81%. |
| 05 | The 60 s connectivity-window statistic gave Monte Carlo `p = 0.11` against 99 stationary surrogates. The fitted CVR lag was 6 s, equal to the generating lag. |
| 06 | Registered subtraction achieved mean Dice of 0.745–0.901 on generated change across the three families. The Siamese scores ranged from 0 to 0.128 on those cases. Stable-control false alarms are reported separately. |
| 07 | Vision-only reached mean Test macro F1 of 0.580 and the aligned auxiliary model reached 0.475. No transition matched within the 0.5 s tolerance in these four conditions, leaving delay undefined. |

![Test macro F1 by synthetic procedure, with Validation-selected models marked](output/recorded_synthetic/03_temporal_comparison.png)

[Recorded synthetic tables and figures](output/recorded_synthetic/) · [Research methods and interpretation](RESEARCH_METHODS_AND_EVIDENCE.md#6-results-and-comparative-analysis).

## 4. Running and Reviewing the Study

Local kernels save ordinary files in `output/` without creating a ZIP. Colab uses temporary storage and exports one ZIP per notebook to `/content`. See [output locations and recovery](../NOTEBOOK_GUIDE.md#where-outputs-go).

Open notebooks in Google Colab, sequentially 01–07. The default paths generate synthetic data and run small teaching experiments when executed. Use a GPU for neural experiments where available; CPU fallback is supported but slower. The notebooks use the shared Colab setup and ZIP helpers. Install compatible dependencies as needed; see [requirements](requirements.txt).

[Open Notebook 01 in Colab](https://colab.research.google.com/github/RezaSaadatyar/Medical-Image-Processing/blob/main/temporal_and_longitudinal_medical_imaging/code/notebooks/01_dynamic_medical_images_temporal_sampling_and_motion_foundations.ipynb).

Keep one runtime or restore the Stage 01 output ZIP before running 03 or 07. In Stage 03, the saved Validation ranking and the matching trusted checkpoint cache support held-out evaluation in a fresh session. Retain the authorised private cache separately; the ZIP helper does not restore raw medical datasets. Real branches are disabled unless explicitly selected with valid access and source metadata. See the [methods and evidence](RESEARCH_METHODS_AND_EVIDENCE.md) for source settings and manifest fields.

After execution, inspect QC, validate source schemas and split identities, review metrics by independent unit, retain versioned configurations, and check any failure before interpreting results. Do not upload private records, raw clinical images or identifiable predictions to GitHub.

The neural cells expose model parameters, optimiser, objective settings, callback selection and preview controls together. `resume_training=True` resumes a compatible local epoch checkpoint. Set the total target epochs, including any already completed. Keep the runtime cache to retain model weights and optimiser state. Analytical, classical and closed-form methods use their own evaluation cells.

Default workflow verification used Python 3.12, CPU PyTorch 2.15.0 and OpenCV 4.14. The local runs used the notebook study cells and redirected setup and storage to a local checkout. Hosted Colab and GPU execution remain unverified. The optional CAMUS and Cholec80 adapter routes were also exercised with generated schema-matched fixtures.

## 5. Files and Saved Outputs

- [Notebooks](code/notebooks/), [study adapters](code/src/), [reusable PyTorch models](../python_modules/models/temporal.py), [scientific SVGs](images/) and [regression tests](tests/).
- [Output directory](output/) for flat, stage-prefixed CSV, NPZ and PNG generated during execution. The ZIP helper packages the current stage files. Keep training checkpoints in the local `checkpoints/` directory or the Colab runtime cache.
- Private source cache under the authorised `MEDICAL_IMAGE_CACHE` location (default Colab cache); keep real image-level predictions, labels, clips and checkpoints private.
- Run the lightweight test suite separately from repository root: `python -m pytest temporal_and_longitudinal_medical_imaging/tests -q`. The CPU reference run passed 19 tests.

## 6. Interpretation and Scope

Causal prediction excludes future frames; offline reconstruction/classification may use full clips and is explicitly distinguished. Pixel-space movement is not automatically physical displacement. BOLD correlations do not establish causal connectivity, ED/ES masks do not imply continuous annotations, and fetal plane labels do not establish growth trajectories. Synthetic auxiliary points are not recorded gaze. No clinical deployment, outcome prediction, or validated patient digital twin is claimed.

See [Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md) for equations, source governance, limitations and interpretation rules.
