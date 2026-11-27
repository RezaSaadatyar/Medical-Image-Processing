# Medical Image Registration: Research Methods and Evidence

This document records the design and methods implemented in the registration module. The [README](README.md) gives the execution sequence. All empirical results remain pending.

## 1. Research Objective and Scope

Compare conventional and learning-based residual 3D registration for respiratory CT pairs, distinguishing image similarity, mask overlap, physical surface agreement, deformation geometry and computational cost. Begin with known synthetic transformations before applying the methods to real scans. The experiment is an educational small-cohort benchmark, not a clinically validated registration system.

## 2. Data Sources, Cohort and Target Definitions

Use only the 2020 official Learn2Reg Lung CT training archive (Zenodo DOI 10.5281/zenodo.3835682; published MD5 cd4ef606641b915603a8a0f6a4664a6c). The source reports 20 paired inspiration/expiration cases with automatic lung masks. Acquisition checks the actual archive, image/mask identifiers and physical metadata. The source was affinely pre-aligned and resampled by the challenge authors. Expiration is fixed; inspiration is moving. Both phases and masks are grouped by the source case identifier; one source case is a paired subject case in the documented dataset. The official challenge Test archive is not accessed.

The targets for quantitative evaluation are whole-lung binary masks, not true deformation fields or manually annotated landmarks. Known synthetic landmarks are used only for synthetic TRE demonstrations. The archive may contain keypoints; no unverified coordinate format or landmark quality is assumed, and these are not used in this implementation.

## 3. Data Preparation and Representations

Verify scan/mask and source pair geometry (size, spacing, origin, direction) before preparation. Resample to 96 × 96 × 104 xyz, retaining origin, direction and first-to-last voxel centre extent; derived spacing is computed per case. Linear interpolation is used for images, nearest-neighbour for masks. Clip CT values to [-1000,400] HU and scale linearly to [0,1]. No mask-driven cropping or intensity fitting across cases is used.

The shared field has shape [3,D,H,W] with dz,dy,dx components in prepared voxel units. It maps fixed grid coordinates to moving sampling coordinates. SimpleITK physical xyz displacements are converted through the direction matrix and spacing; PyTorch grid_sample converts voxel indices to normalised xyz with align_corners=True. Images use linear interpolation, binary masks nearest-neighbour, and outside values zero. The synthetic translation test explicitly checks field sign and spacing. The physical direction matrix is required to be orthonormal.

## 4. Experimental Design and Evaluation

Fixed case grouping uses seed 17, 70/15/15 over the official training cases; actual counts recorded in the manifest (expected 14/3/3). Classical optimisation is performed independently per input pair with fixed settings, including on Test, and does not use masks or learn cross-case weights. Neural weights fit Training images only. The first epoch achieving greatest mean Validation Dice is retained. Primary candidate selection uses mean Validation lung Dice across all seven candidates, with fixed model order breaking exact ties. All candidates are then evaluated descriptively on the internal Test without changing settings.

Metrics: whole-lung Dice; symmetric mean of the two directed voxel-surface distances (ASD); maximum of the two directed 95th-percentile distances (HD95); global NCC and 32-bin histogram MI in nats; mean physical displacement, fraction of nonpositive finite-difference Jacobians, and fraction of sampling coordinates outside the prepared grid. Surface distances use per-case spacing and are undefined if a warped mask is empty; defined case counts accompany summaries. Mask overlap may be zero. Timing for classical methods includes pair-specific optimisation and field conversion; learned inference includes field prediction and CPU transfer but excludes checkpoint loading and training. These are not hardware-matched speed comparisons.

## 5. Methods, Models and Configurations

| Candidate | Configuration |
| --- | --- |
| Identity | Zero displacement |
| Rigid | SimpleITK Euler3D, geometry-centred, correlation, 100 iterations per level, shrink [4,2,1], smoothing [2,1,0] mm |
| Affine | Initialise from rigid, same multiresolution optimisation |
| B-spline | Affine followed by local cubic B-spline in fixed coordinates; mesh [4,4,4], two resolution levels, LBFGSB 60 iterations |
| Demons | Affine-aligned moving image; 60 iterations, displacement smoothing sigma 1.5; compose affine and local map |
| CNN dense | Compact 3D U-Net-style displacement predictor, VoxelMorph-inspired, 8/16/32 channels, two pooling levels |
| Attention dense | Same encoder/decoder plus 4 × 4 × 4 coarse tokens, positional embeddings and two 4-head transformer layers; not published TransMorph |

The two local classical methods compose maps as affine(local(x)), then warp the original moving image once for evaluation. The learned models initialise their output layer to zero, bound component displacement by ±12 prepared voxels, and train 15 epochs with batch size one, AdamW LR 0.0001, weight decay 0.0001, gradient clipping norm 1 and seed 17. Loss is 1 minus global NCC plus 0.05 times the mean squared physical displacement derivative along the three grid axes. Masks are not used in this loss. There is no diffeomorphic integration, explicit topology penalty or guarantee of invertibility. Neural parameter counts and training durations are recorded when executed.

## 6. Results and Comparative Analysis

No original-data results are recorded. The current code generates per-case Validation and Test tables, model selection, learning curves and geometry comparisons. Include all cases and candidates, including failures and negative results, once generated.

## 7. Robustness, Uncertainty and Additional Analyses

The primary candidate is evaluated on the same held-out pairs under two fixed moving-image perturbations: contrast compression 0.8x + 0.1 and Gaussian blur sigma one prepared voxel. Fixed image and masks remain unchanged. Classical optimisation is rerun on each perturbed pair with fixed settings; learned weights remain frozen. Report paired changes in Dice and geometric metrics. This is bounded perturbation sensitivity, not clinical robustness. No patient-population confidence interval or statistical superiority claim is justified by three held-out pairs. Inspect a prespecified first held-out case rather than selecting favourable images.

## 8. Current Outputs and Reproducibility

| Stage | Current evidence to be generated |
| --- | --- |
| 01 | Case manifest, source/physical geometry inventory, synthetic translation/TRE and similarity summaries, software versions |
| 02 | Synthetic rigid TRE, matched classical Validation metrics, plots, versions |
| 03 | Architecture parameter counts, neural histories and restored Validation metrics, plots, versions |
| 04 | Validation ranking, per-case and aggregate Test results, geometry/runtime plots, paired perturbations, versions |

Source and prepared volumes and learned checkpoints remain in the runtime cache described in the README. Stage-owned results have explicit names. Subsequent stages consume current files and check matching case/model IDs, split, condition and finite Dice. The added offline tests have not been executed. No independent reproduction or full Colab execution is claimed.

## 9. Discussion, Limitations and Future Work

The task is residual alignment of already pre-aligned paired CT, not arbitrary multimodal or longitudinal registration. Automatic whole-lung masks do not provide internal anatomical correspondences. The reduced grid, small cohort, one seed, whole-image similarity and unequal model families constrain conclusions. The compact attention implementation is not a replication of TransMorph. A later research programme should establish a sufficiently powered independent cohort, verified landmark conventions, fine-scale anatomical evaluation, stronger regularisation, multi-resolution learning and an explicit external protocol. Do not tune these extensions using the current internal Test.

**Sources and further reading:** [Learn2Reg Lung CT training archive](https://doi.org/10.5281/zenodo.3835682), [Learn2Reg 2020 task and data description](https://learn2reg.grand-challenge.org/Learn2Reg2020/), [Learn2Reg benchmark paper](https://doi.org/10.1109/TMI.2022.3213983), [SimpleITK fundamental concepts](https://simpleitk.readthedocs.io/en/latest/fundamentalConcepts.html), [SimpleITK registration overview](https://simpleitk.readthedocs.io/en/latest/registrationOverview.html), [VoxelMorph](https://arxiv.org/abs/1809.05231), [TransMorph](https://arxiv.org/abs/2111.10480), and [PyTorch grid_sample](https://pytorch.org/docs/stable/generated/torch.nn.functional.grid_sample.html). Attribute original data and follow the source terms; the repository code licence is separate.
