# Medical Image Registration

![Conceptual study workflow](images/study_overview.svg)

*Figure 1. Planned learning sequence from geometric transformations to learned dense registration. Schematic illustrations, not measured results.*

This module introduces three-dimensional medical image registration through paired respiratory CT. It connects image geometry, interpolation, classical optimisation and differentiable dense warping, then compares the configured methods on held-out pairs.

**Status:** Four notebooks implemented; original-data execution, numerical tests and empirical results pending.

**Detailed methods and evidence:** [RESEARCH_METHODS_AND_EVIDENCE.md](RESEARCH_METHODS_AND_EVIDENCE.md).

## 1. Dataset and Experimental Protocol

The official [Learn2Reg Lung CT training archive](https://doi.org/10.5281/zenodo.3835682) is published as 279 MB and contains 20 inspiration/expiration pairs with automatic lung masks. These are source-reported properties; the archive layout and physical metadata will be checked on acquisition. Expiration is fixed and inspiration is moving. The challenge source is already affinely pre-aligned. We investigate residual registration on a reduced 96 × 96 × 104 voxel xyz grid, preserving the physical extent and direction.

The two respiratory phases remain together in a fixed case-level 70/15/15 partition (expected 14/3/3 pairs). The official challenge Test archive is not used. No external validation is claimed. Masks do not enter image-only optimisation or the neural loss, but Validation Dice selects neural checkpoints and the primary candidate. Synthetic landmark exercises have known correspondences; real-data landmark TRE is not evaluated.

## 2. Experimental Programme

| Stage | Notebook | Main topics |
| --- | --- | --- |
| 01 | [Registration foundations and data protocol](code/notebooks/01_registration_foundations_and_data_protocol.ipynb) | Fixed/moving images, voxel and physical coordinates, pullback interpolation, NCC, MI, synthetic TRE and acquisition |
| 02 | [Rigid, affine and classical deformable registration](code/notebooks/02_rigid_affine_and_deformable_registration.ipynb) | Identity, Euler rigid, affine, B-spline, Demons, multiresolution optimisation and Jacobians |
| 03 | [Learning-based and attention registration](code/notebooks/03_learning_based_and_attention_registration.ipynb) | Differentiable 3D warping, compact VoxelMorph-inspired CNN, coarse transformer attention and image-only loss |
| 04 | [Comparative evaluation and robustness](code/notebooks/04_comparative_evaluation_and_robustness.ipynb) | Frozen Validation selection, held-out evaluation, Dice, physical surface distances, deformation geometry and perturbations |

The two learned models are original compact educational implementations, not exact reproductions of VoxelMorph or TransMorph. All seven candidates share the same input and field convention.

## 3. Main Results

No original-data experiment has been executed for this implementation. Actual counts, numerical checks, learning curves, case-level results and negative findings will be incorporated after execution.

## 4. Running and Reviewing the Study

Open Notebook 01 in VS Code connected to Colab or in web Colab. Execute stages 01–04 in order. Classical registration uses CPU; a GPU is recommended for neural training. The sparse checkout uses the shared Colab helper and does not require the large legacy segmentation files.

The official archive and source NIfTI files, prepared NPZ volumes and learned checkpoints remain under `/content/medical_image_cache/learn2reg_lung_registration/`. Set `MEDICAL_IMAGE_CACHE` before setup to use a different accessible cache, including an authorised mounted Drive. The archive is checked against the published MD5. The loader expects documented scan/mask case-phase files and matching physical geometry; any discrepancy stops preparation explicitly. No automatic fallback silently assumes correspondence from equal array shapes.

Stage 01 writes `01_case_manifest.json`. Stage 02 writes the classical Validation table and stage 03 writes the learned Validation table and trained checkpoints. Stage 04 requires those named current files and does not retrain model weights. Restore the runtime cache and stage files after a disconnect or rerun the producing stage. The optional stage ZIP contains compact tables/plots, not data or model weights. [Requirements](requirements.txt) lists the study dependencies. Use a compatible Colab PyTorch installation and restart if a loaded dependency changes.

## 5. Files and Saved Outputs

| Location | Purpose |
| --- | --- |
| [code/notebooks/](code/notebooks/) | Four educational and research notebooks |
| [code/src/](code/src/) | Geometry, acquisition, classical methods, learned registration and evaluation |
| [images/](images/) | Five editable conceptual SVGs |
| [tests/](tests/) | Focused synthetic numerical tests |
| `output/` | Current stage-prefixed CSV, JSON and PNG evidence created during execution |

Source scans and masks are displayed inline rather than exported as public image artefacts. Do not commit raw volumes, unreviewed notebook outputs or trained weights.

## 6. Interpretation and Scope

Whole-lung Dice and surface distances measure agreement of automatic lung masks, not correspondence of vessels, nodules or internal anatomy. Image similarity does not establish anatomical validity. Nonpositive Jacobians and out-of-bounds sampling indicate possible geometric failures; positive determinants alone do not guarantee invertibility. A small internal held-out set, pre-aligned source, coarse grid and unequal computational methods limit inference. These exercises do not establish clinical usefulness or leaderboard performance.

**Sources and further reading:** [Learn2Reg Lung CT training archive](https://doi.org/10.5281/zenodo.3835682), [Learn2Reg 2020 task and data description](https://learn2reg.grand-challenge.org/Learn2Reg2020/), [Learn2Reg benchmark paper](https://doi.org/10.1109/TMI.2022.3213983), [SimpleITK fundamental concepts](https://simpleitk.readthedocs.io/en/latest/fundamentalConcepts.html), [SimpleITK registration overview](https://simpleitk.readthedocs.io/en/latest/registrationOverview.html), [VoxelMorph](https://arxiv.org/abs/1809.05231), [TransMorph](https://arxiv.org/abs/2111.10480), and [PyTorch grid_sample](https://pytorch.org/docs/stable/generated/torch.nn.functional.grid_sample.html). Attribute original data and follow the source terms; the repository code licence is separate.
