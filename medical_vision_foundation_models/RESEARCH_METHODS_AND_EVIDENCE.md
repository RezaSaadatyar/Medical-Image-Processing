# Medical vision foundation models: research methods and evidence

This document defines the initial implementation and its intended evaluation, not completed experimental findings.

## 1. Research Objective and Scope

Study representation quality, masked image modelling, paired-view contrast, self-distillation, efficient adaptation, spatial prompting and label efficiency. The local architectures are educational implementations, not official pretrained models.

## 2. Data Sources, Cohort and Target Definitions

Synthetic ellipses use independent seeded objects. Optional [MedMNIST](https://medmnist.com/) OrganAMNIST and OrganCMNIST are 28-pixel CT organ crops, PathMNIST 64-pixel patches represent tissue classes. Official partitions and exact decoded-byte exclusions are used for the primary manifest; no subject or donor independence is certified. MedMNIST lists CC BY 4.0 for these datasets. Train cap is 64 per class (24 for tissue), evaluation retains eligible rows. Prompt examples use distinct simulated objects and known reference masks; target is the first object. The 2D and 3D tasks remain separate.

## 3. Data Preparation and Representations

Convert local images to RGB and resize to 28 × 28 in [0,1]. Record source, release, label map, original split and ordered local identifiers. Greyscale replication introduces no extra observation. Official checkpoint processors are used separately and recorded. Feature arrays store dimension, dtype, IDs, labels and provenance; PCA and scaling are fitted on train only. No previous MIP artefact is assumed available.

## 4. Experimental Design and Evaluation

Training-only SSL and supervised fitting; validation selects candidates. Repeated nested draws at 1/4/16/64 examples per class, capped by actual support, compare fixed IDs, standardised logistic regression and cosine prototypes. Report macro F1 and balanced accuracy, per-class precision/recall/support, log loss, one-vs-rest AUROC and average precision where defined, and prediction probabilities. Retrieval relevance is class equality with self exclusion. Across-draw variation is not a patient-level confidence interval. Record encoder training label exposure: a frozen supervised representation with a few-shot readout has previously used labels. Prompt experiments use oracle or missing/wrong/shifted prompts; Dice/IoU and synthetic physical HD95, undefined for absent surfaces. Different modalities are not pooled.

## 5. Methods, Models and Configurations

Notebook 01: compact CNN with 48-wide embeddings, random, supervised CE and denoising MSE. Notebook 02: 4 × 4 patchification, 49 tokens, two visible attention blocks, restoration and masked-only MSE; unmasked mean pooling, optional official MAE. Notebook 03: paired-view NT-Xent, 0.2 temperature, simplified teacher/student EMA 0.99 and centring; feature variance/effective rank, optional official DINOv2. Notebook 04: same tiny MAE, frozen, rank-4 alpha-8 query/value updates, final block and full encoder adaptation, matched AdamW schedule; optional official DINOv2 adaptation and authorised UNI vs DINOv2 tissue probe. Notebook 05: independent convolutional prompt and image branches, BCE plus soft Dice, 2D/3D, structured left/right token conditioning and optional spatial SAM inference. Notebook 06: label-budget comparisons, nuisance and shuffled-label controls, validation-locked probe and held-out evaluation; optional coronal proxy.

Official checkpoint references: [MAE](https://huggingface.co/facebook/vit-mae-base), [DINOv2](https://huggingface.co/facebook/dinov2-small), [RETFound](https://github.com/rmaphoh/RETFound), [UNI](https://github.com/mahmoodlab/UNI), [CONCH](https://github.com/mahmoodlab/CONCH), [Kaiko](https://github.com/kaiko-ai/towards_large_pathology_fms), [SAM](https://github.com/facebookresearch/segment-anything), [MedSAM](https://github.com/bowang-lab/MedSAM). MAE and DINOv2 model cards list Apache 2.0. UNI requires approved access and is restricted to stated non-commercial academic use; no specialist embeddings or derivative weights are redistributed here. RETFound/CONCH/Kaiko and clinical text-conditioned segmentation are documented candidates rather than active specialist paths. DINO/MAE inference resolves and records the model revision; checkpoint accessibility and actual processor behaviour remain runtime checks.

## 6. Results and Comparative Analysis

Pending execution. No comparison scores, learning curves or clinical conclusions are available.

## 7. Robustness, Uncertainty and Additional Analyses

Exact duplicate audit, nested draw sensitivity, collapse controls, image-intensity nuisance probe, shuffled-label control and prompt perturbations. Orthogonal CT views share a source; the shift is not external-hospital validation and potential subject overlap remains unresolved. Pretraining contamination of external weights is unknown. Local parameter counts and measured training runtime/peak CUDA allocation are recorded; end-to-end latency, calibration, larger-scale domain-specific adaptation and real patient-group evaluation remain extensions.

## 8. Current Outputs and Reproducibility

Run the six notebooks in approved order. Stage 01 writes source and manifest; 02–04 consume them; 04 also uses 02_tiny_mae.pt. Stage 06 restores banks and the selected checkpoint; stage 05 is independent. Use the shared output ZIP helper for independent Colab sessions. Output arrays retain ordered IDs and provenance. Export is image-side only, with unknown acquisition time, spacing, patient/study links explicitly null where absent. No restricted data or weights are committed. [Notebook programme](README.md#2-experimental-programme). The [overview figure](images/study_overview.svg) and six stage figures depict conceptual methods, not empirical results.

## 9. Discussion, Limitations and Future Work

The default is a small, synthetic educational study. Medical benchmark runs, real patient-level metadata, independently evaluated specialist models, genuine referring-expression data, real 3D medical masks, complete resource benchmarking, calibration and external validation remain pending or deferred. Decodability is not causal model reasoning, and oracle spatial prompts are not autonomous clinical segmentation. Different architectures and pretraining sources cannot isolate causal effects of SSL objectives. MIP10 spatial and tissue interfaces and MMAI linked image-side exports require independently verified geometry and permissions.


## Refactored fit and selection contract

Epoch-level development metrics and fixed-seed validation objective evaluation now use the shared checkpoint engine. Default neural selection is minimum validation objective rather than final epoch; no test data select an epoch. The prompt decoder uses independent synthetic validation seeds 80–89 and the structured-token decoder uses 90–99, preserving original training and held-out perturbation seeds. The Stage 06 selection criterion remains mean validation macro F1 on the configured label budget. All new numerical results require author execution; no experimental results have been generated by this refactoring.
