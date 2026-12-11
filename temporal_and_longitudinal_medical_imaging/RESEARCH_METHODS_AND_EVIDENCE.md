> Source-only refactor; no new empirical results or executed tests. Original scientific protocols and optional authorised data routes remain in scope.

# MIP06 — Research Methods and Evidence

## 1. Research Objective and Scope

The seven-stage programme follows Blueprint V9. It separates temporal sampling, motion, video classification, cardiac function, functional neuroimaging, longitudinal change and gaze-guided reliability. Each task has its own observation model and references. This is an initial educational/research implementation, pending execution, not a clinically validated pipeline.

## 2. Data Sources, Cohort and Target Definitions

| Stage | Independent unit / reference |
|---|---|
| 01 | Synthetic procedure with timestamps, phase/tool/point labels and contiguous valid mask; optional CAMUS patient and source EF |
| 02 | Independent generated image-pair seed; known forward displacement; distinct known transform conditions |
| 03 | Synthetic procedure, not frame or window; generated phase labels |
| 04 | Synthetic 3D+t ellipsoids with analytic volumes; ACDC labelled ED/ES MRI; CAMUS patient EF; optional FETAL_PLANES_DB patient and plane |
| 05 | Synthetic time series and independent repeat simulations; optional authorised subject/run BOLD derivatives, atlas and confounds |
| 06 | Subject-disjoint synthetic paired visits (retinal plane, brain/tumour volumes), independent generator change masks and stable controls; optional 3D NIfTI pair with independent change mask |
| 07 | Synthetic procedure and known point reference; optional Cholec80 procedure and phase/tool-presence labels; auxiliary gaze only where calibrated and genuinely matched |

**Source access:** verify provider terms, identity, labels, release and cloud-processing permission before selection. The notebook does not download controlled data by default. ACDC and fetal plane routes require locally available authorised source files. EchoNet-Dynamic, OASIS-3 and ADNI are candidate sources rather than presumed accessible or automatically interoperable. No patient counts are asserted in advance.

## 3. Data Preparation and Representations

Stage 01 defines seconds relative to a declared origin, strictly increasing observation indices/timestamps, missing indices, jitter, causal past-only hold and offline interpolation with a gap limit. Video array order is [N,T,C,H,W]; valid and label arrays are aligned [N,T]. Padding is excluded from the loss. A phase axis is dimensionless, not elapsed visit time.

Stage 02 uses [H,W,2] forward displacement with x/y components and samples the next field at the displaced point. For aligned orthogonal pixel grids, multiply each component by its spacing to obtain millimetres; divide by elapsed seconds for velocity. General affine coordinate transformations require explicit conversion. MIP05 exports 3D fixed-to-moving sampling fields in its own axis/frame convention; they cannot be passed directly to this 2D forward-flow API.

Stage 04 uses [T,Z,Y,X] synthetic masks with an xyz-to-mm affine; NIfTI arrays retain native orientation when reading real masks. Physical volume is foreground count times absolute affine determinant divided by 1,000 (mL). A single plane is an area, not a volume. Preserve ACDC reference frame IDs rather than assuming frame numbering starts at zero. CAMUS retains the source-specific frame/EF protocol.

Stage 05 uses [X,Y,Z,T] BOLD, aligned labelled atlas and chunked regional extraction. Censoring leaves missing observations on the original time grid. Regress intercept, drift and declared confounds on retained samples; only contiguous blocks support temporal filtering and windowed correlations. The real route checks derivative grid/affine and explicit TR/confounds. It does not perform raw slice timing, motion or susceptibility correction.

Stage 06 separates baseline and follow-up day, reference and estimated geometry. The synthetic pair's true change mask is generated independently of estimated registration. The real route requires an explicitly supplied baseline-to-follow-up RAS-mm sampling transform, not an inferred transform from a filename. Stage 07 maps auxiliary time by offset and scale, retains a tolerance mask, maps genuine points into the resized pixel frame and uses past-only matching.

## 4. Experimental Design and Evaluation

- All learning tasks use independent patient/procedure/subject assignments before frame/clip extraction. Stage 02 uses disjoint generated seeds. Stage 06 stratifies stable/changing simulated subjects across partitions.
- Train fits parameters/preprocessing; Validation selects checkpoints or thresholds; Test is scored with fixed settings. Stage 03 selects within causal and offline families. Report all prespecified comparisons rather than selecting a winner on Test.
- Flow: endpoint/angular error, valid coverage, forward/backward residual, trajectory error and nonpositive Jacobian fraction on shared support.
- Video: per-procedure frame accuracy, macro and per-class F1, support, segment F1 at IoU 0.5, normalised edit similarity, directed transition match/miss/false counts and delay in seconds. Batch compute duration is distinct from observation availability. Offline full-clip availability is a conservative delay bound, not minimal latency.
- Cardiac: analytic volume curve error, ED/ES, EDV/ESV, EF percentage-point error, agreement and paired patient bootstrap for CAMUS; optional ACDC measurements are reference summaries, not predicted-mask accuracy. Plane classification is separate.
- fMRI: retained frames/duration, design rank, residual degrees of freedom, static/windowed correlations, null-test statistic, repeatability and known lag recovery. These do not establish neural causation.
- Change: Dice, sensitivity (undefined for empty reference), false-positive voxel rate, valid coverage, stable-control false change, signed change and rate per actual day. Empty/empty Dice is explicitly one.
- Gaze: causal vision-only versus matched auxiliary controls; PCK at 5% image diagonal against independent synthetic points, tool-presence F1 and phase timing. No spatial tool localisation from presence labels alone.

## 5. Methods, Models and Configurations

| Stage | Implemented method |
|---|---|
| 01 | Irregular time sampling and validity, generated phase sequence, group partition and explicit source manifest |
| 02 | Brightness constancy, block SSD, Farnebäck, Lucas–Kanade tracking, composed flow, compact two-frame PyTorch CNN with supervised endpoint loss; 5 teaching epochs and Validation selection |
| 03 | Frame CNN, RNN, GRU, LSTM, ConvLSTM, dilated TCN, temporal attention with time features; causal masks/left padding or explicitly offline context; masked weighted cross-entropy, AdamW, 4 teaching epochs |
| 04 | Ellipsoid analytic versus voxel volume, biplane disc integration, axial length strain proxy; legacy eight-way CAMUS comparison including mean, frame, mean-pool and sequence models; optional resized intensity logistic-regression fetal plane baseline |
| 05 | FD from translation in mm and rotation in rad (50 mm radius), unstandardised DVARS, regression, optional contiguous bandpass, Fisher z, 60 s sliding windows, common phase-randomised nulls, independent stimulus lag |
| 06 | FFT phase-correlation translation and resampling, thresholded absolute difference, shared-encoder Siamese 2D/3D change model, BCE/Dice on valid support, stable controls; separate legacy future-visit forecast |
| 07 | CNN + causal GRU, joint phase/tool loss, optional masked Gaussian heatmap supervision; true calibrated synthetic point, within-clip random and cyclic shuffled controls, 4 teaching epochs |

Key relations: forward composition is f(x)+g(x+f(x)); the same-grid deformation Jacobian is det(I+Du). EF = 100(EDV−ESV)/EDV for EDV>0 and 0≤ESV≤EDV. Length strain proxy is (L−L0)/L0, not validated myocardial strain. Connectivity r is Pearson correlation, with clipped Fisher transformation atanh(r), excluding diagonal for edge analysis. Signed change rate is (measurement_followup−measurement_baseline)/elapsed_days. The CVR example fits an independent synthetic stimulus shifted in seconds; positive lag means response follows stimulus.

## 6. Results and Comparative Analysis

**Pending execution.** Output files and plots are created by notebook cells, not pre-populated as empirical results. All SVG illustrations are conceptual. No new CAMUS, ACDC, fetal, fMRI, longitudinal or surgical performance is asserted. Compare like targets on identical units and supports; never pool EF percentage-point errors, phase classification and connectivity scores.

## 7. Robustness, Uncertainty and Additional Analyses

Test motion direction and composition, masks and padding, future-frame perturbation, reversal/shuffle/sparse-frame CAMUS controls, stationary Fourier nulls, window length, global-signal sensitivity, stable no-change controls and causal past-frame hold in the auxiliary task. Validation-selected methods remain fixed. Softmax maximum is an uncalibrated confidence, not epistemic uncertainty. The synthetic generators are restricted distributions; repeated seeds are not independent clinical sites. Full confidence intervals, external cohort validation, calibration and clinical repeatability require compatible independent data.

## 8. Current Outputs and Reproducibility

| Stage | Generated output families (not committed results) |
|---|---|
| 01 | 01_synthetic_sequences.npz, timebase and sequence manifests, sampling plots; optional private CAMUS source cache |
| 02 | 02_motion_metrics.csv, field/trajectory NPZ, geometry, learned checkpoint/history and held-out comparison |
| 03 | Architecture checks, validation history/predictions/selection, test predictions and procedure metrics, checkpoints |
| 04 | Synthetic cine geometry/volume/biometry; optional aggregate ACDC, CAMUS and fetal-plane tables; private real predictions |
| 05 | Synthetic regional series, censoring and connectomes, null/window/repeatability/CVR evidence; optional private derivative evidence |
| 06 | Synthetic change tables and masks, threshold/learning histories, repeatability and future-visit forecast; optional private paired-image evidence |
| 07 | Synthetic alignment, phase/tool/point scores, held-out frame-hold stress, feature CSV and 07_temporal_interface.json; optional private real surgical evidence |

### Runtime settings

- Stage 01: default synthetic path; enable its CAMUS branch only after source permission. Stage 04: RUN_CAMUS_EF requires Stage 01's private manifest and cache. Set MIP06_ACDC_ROOT to the authorised labelled ACDC directory, MIP06_FETAL_PLANES_ROOT to the original extracted FETAL_PLANES_DB root (CSV and Images folder).
- Stage 05: MIP06_FMRI_MANIFEST points to the documented derivative manifest; refer to the optional route cell and functional_dynamics.load_derivative for the exact fields.
- Stage 06: MIP06_LONGITUDINAL_MANIFEST requires explicit pairs, days, aligned references and documented transform direction. Follow the schema in the optional route and longitudinal_change.evaluate_nifti_pair; do not infer source units.
- Stage 07: MIP06_CHOLEC80_MANIFEST points to an authorised list of procedures with video, phase/tool annotation paths and disjoint split. Optional genuine gaze requires clock mapping, pixel-frame provenance and calibration; see surgical_video.prepare_cholec80. MIP06_CHOLEC80_MAX_CLIPS is an optional teaching cap, not a full evaluation. Without a valid gaze stream, use vision-only. Finite clips reset recurrent state.
- Source-specific files, labels, real checkpoints and per-patient predictions remain in private authorised storage. Stage output ZIPs are flat and stage-prefixed. Review artefacts before publication. No raw medical data or real patient-linked features are committed.

The temporal interface in 07 defines synthetic procedure/frame identity, seconds, availability, spatial frame, valid mask, 48-dimensional features, source/model version and confidence interpretation. It is a teaching schema, not a release of real clinical features. For MIP07/MIP09 and MMAI, verify actual geometry, permissions, linkage, time cutoff and provenance before reusing a compatible output.

Run independent tests from repository root: python -m pytest temporal_and_longitudinal_medical_imaging/tests -q. No runtime pass is claimed at this initial release. Full notebook runs, dataset downloads and model training remain pending.

## 9. Discussion, Limitations and Future Work

This initial release covers the approved learning sequence, not every clinical deployment or research extension. Real fetal landmark/longitudinal growth prediction needs independent calibrated visit annotations; real dynamic fMRI preprocessing needs verified acquisition and correction tools; real deformable longitudinal motion needs compatible registered fields and external references; real pose/keypoint and gaze benchmarks require genuinely matched annotations. Clinical source adapters are unexecuted and may need schema adjustments after authorised acquisition. The small learned flow and temporal models are teaching baselines, not state-of-the-art comparisons. No causal physiological claim, clinically meaningful growth forecast, treatment response or validated digital twin is established.

**References and source documentation:** [OpenCV optical flow](https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html), [PyTorch](https://pytorch.org/docs/stable/), [CAMUS](https://www.creatis.insa-lyon.fr/Challenge/camus/), [ACDC](https://www.creatis.insa-lyon.fr/Challenge/acdc/), [EchoNet-Dynamic](https://echonet.github.io/dynamic/), [FETAL_PLANES_DB](https://zenodo.org/records/3904280), [BIDS](https://bids-specification.readthedocs.io/), [OpenNeuro](https://openneuro.org/), [OASIS](https://sites.wustl.edu/oasisbrains/), [ADNI](https://adni.loni.usc.edu/), [CAMMA datasets](https://camma.unistra.fr/datasets/). Dataset use requires provider-specific permission.

