# Medical Image Registration & Volumetric Analysis (MIP05)

![MIP05 conceptual workflow](images/study_overview.svg)

*Figure 1. The six-stage V9 programme. All panels are conceptual teaching diagrams, not measured results.*

**Status: Initial implementation; empirical results pending execution.** Six notebooks replace the four former active registration notebooks. Volumetric segmentation methods are consolidated in [MIP03](../medical_image_segmentation/README.md); registration and anatomy retain their separate targets. This study develops physical-coordinate registration, anatomical geometry, and evidence-qualified spatial exports.

[Detailed research methods and evidence](RESEARCH_METHODS_AND_EVIDENCE.md).

## 1. Dataset and Experimental Protocol

The common benchmark uses the official [Learn2Reg Lung CT training archive, v1](https://doi.org/10.5281/zenodo.3835682), with paired inspiration (moving) and expiration (fixed) volumes and automatic lung reference masks. The source reports 20 training pairs; actual valid cases and partitions will be established on acquisition. Verify the archive's release, terms, checksum and permission for Colab or mounted storage before downloading. Do not use the official withheld Test archive. The prepared grid is 96 × 96 × 104 in xyz order; intensity clipping is −1000 to 400 HU and scaling is to [0,1]. Preserve physical origin, direction and centre-to-centre extent. Use a seeded case-group 70/15/15 split; phases cannot cross partitions. Source cases are already pre-aligned; this is residual alignment, not a benchmark of registration from arbitrary pose. Automatic masks are region references, not manually verified internal landmark correspondence.

Synthetic experiments have independently known transformations, geometry and correspondence. The contrast experiment is an artificial nonlinear intensity proxy, not a paired MRI/PET study. The shape atlas uses 24 synthetic ellipsoids, with 16 Training and eight held-out shapes, known centred point correspondence and an artificial covariate. These tasks must not be pooled with clinical-source metrics.

## 2. Experimental Programme

| Stage | Notebook | Purpose | Figure |
| --- | --- | --- | --- |
| 01 | [Three-dimensional Geometry, Spatial Transforms and Resampling](code/notebooks/01_three_dimensional_geometry_spatial_transforms_and_resampling.ipynb) | Physical frames, known transforms, resampling and the paired-case manifest. | [SVG](images/01_three_dimensional_geometry_spatial_transforms_and_resampling.svg) |
| 02 | [Rigid and Affine Medical Image Registration](code/notebooks/02_rigid_and_affine_medical_image_registration.ipynb) | Identity, rigid and affine registration; synthetic TRE and common Validation pairs. | [SVG](images/02_rigid_and_affine_medical_image_registration.svg) |
| 03 | [Deformable, Multimodal and Multiscale Registration](code/notebooks/03_deformable_multimodal_and_multiscale_registration.ipynb) | B-spline and Demons; multiresolution registration, velocity integration and independent contrast proxy. | [SVG](images/03_deformable_multimodal_and_multiscale_registration.svg) |
| 04 | [Learning-based Registration and Diffeomorphic Models](code/notebooks/04_learning_based_registration_and_diffeomorphic_models.ipynb) | PyTorch CNN, attention and stationary velocity; differentiable sampling, loss functions and Validation selection. | [SVG](images/04_learning_based_registration_and_diffeomorphic_models.svg) |
| 05 | [Volumetric Anatomy, Surface Reconstruction and Spatial Atlases](code/notebooks/05_volumetric_anatomy_surface_reconstruction_and_spatial_atlases.ipynb) | Physical volume, Marching Cubes, topology, corresponding synthetic shapes, conditional atlas and endpoint interface. | [SVG](images/05_volumetric_anatomy_surface_reconstruction_and_spatial_atlases.svg) |
| 06 | [Registration and Volumetric Analysis Evaluation](code/notebooks/06_registration_and_volumetric_analysis_evaluation.ipynb) | Frozen Validation selection, held-out matched comparisons, geometric failure and perturbation analyses, spatial exports. | [SVG](images/06_registration_and_volumetric_analysis_evaluation.svg) |

Registration is a fixed-to-moving pullback: an output point on the fixed grid samples the moving image. Arrays are zyx, physical coordinates LPS xyz in mm, and dense displacement components dz,dy,dx in prepared voxels. Nearest-neighbour interpolation preserves labels; linear interpolation samples continuous images; cubic interpolation is explored on synthetic data. Registration aligns existing data, segmentation predicts regions, volumetric anatomy measures structures, surface reconstruction derives geometry, and biomechanical modelling additionally requires physically valid boundary conditions, material laws and independent validation.

## 3. Main Results

**Pending Execution.** No new clinical-source acquisition, training, registration comparison, mesh analysis or atlas result is reported. Notebook plots and tables will be generated from actual execution. Historical and published findings are not new MIP05 results. Validation mean Dice determines the primary candidate, not Test rankings. Report case-level results, undefined metrics, and failures.

## Refactored training and evaluation

This source-only revision has not executed notebooks, training or tests. The source cohort, split, physical coordinate convention, default comparison and Validation selection remain unchanged.

- Notebook 02: configure classical rigid/affine/B-spline/Demons parameters in CLASSICAL_SETTINGS. Notebooks 03 and 06 restore the same settings. Optional native iteration traces are saved by case, optimizer stage and resolution level (not neural epochs).
- Notebook 04: TRAINING and MODEL_OVERRIDES provide metric selection, image similarity loss, smoothness/inverse weights, optimizer, learning rate, epochs, callbacks, early stopping, scheduling, mixed precision, preview interval and checkpoint retention. The models support configurable depth/channels, normalization (group/batch/none), dropout, attention heads/layers/token grid, displacement limit and integration steps. Default objective remains image-only; masks are monitoring/Validation selection evidence, never training loss inputs.
- Epoch logs contain sampled training objective, full-case Train/Validation metrics, Validation objective and components. Dice remains mandatory for the prespecified selection rule. Surface distances are in mm on the prepared grid. No invented landmark TRE is reported for the real cohort. The added full-case inference and surface calculations increase runtime.
- Resume uses trusted local latest epoch-boundary checkpoints with optimizer, callback, scaler, RNG, history and prepared-file fingerprints. Best inference weights remain separate. Set resume_training=True with compatible existing state; epochs is the total budget. Classical case reuse restores compatible completed fields. If tracing is enabled and no trace was recorded, the classical optimizer runs again to collect it. Notebook 05 ATLAS supports completed analytic atlas reuse; there are no artificial epochs.
- Actual fixed/moving/registered images, propagated reference masks and Jacobian panels are displayed and saved. Test only runs in the declared held-out assessment. Notebook 06 validates the stage evidence hashes, classical settings and best-weight hashes before Test. Cached forward fields are checked against the same prepared case, settings and fitted weights before inverse and spatial QC.
- Use the new cache directory for refactored runs. Preserve trusted checkpoints and permitted source arrays locally across sessions; stage ZIPs contain compact evidence, not raw arrays or training states.

## 4. Running and Reviewing the Study

Open [Notebook 01 in Colab](https://colab.research.google.com/github/RezaSaadatyar/Medical-Image-Processing/blob/main/medical_image_registration/code/notebooks/01_three_dimensional_geometry_spatial_transforms_and_resampling.ipynb). Execute 01–06 in that order, review each stage, and retain its ZIP and permitted local artefacts. Use the established shared core setup and [study requirements](requirements.txt). Classical and synthetic operations can use CPU; a GPU is recommended for 3D neural fitting. Full-grid fitting and bidirectional SVF training may exceed some Colab memory allocations. If a smaller grid is necessary, define it before rerunning the complete comparable programme; do not change the grid only for a favourable model or Test case.

Use the environment variable MEDICAL_IMAGE_CACHE for an authorised durable cache root; the default is /content/medical_image_cache. The subfolder learn2reg_lung_registration_refactored contains source, prepared, checkpoints_v9, spatial_v9 and geometry_v9 directories. Keep the permitted cache and named stage ZIPs when the session resets. ZIP restoration recovers stage-prefixed compact outputs, not missing scans or checkpoints. Check source access, file availability, metadata, grid and identities before continuing. Do not use historical outputs as V9 inputs.

## 5. Files and Saved Outputs

- [Notebooks](code/notebooks/), [study modules](code/src/), [scientific SVGs](images/), [offline tests](tests/test_registration_methods.py) and [requirements](requirements.txt).
- 01 owns the case manifest, geometry/round-trip/interpolation/similarity tables and synthetic arrays.
- 02 owns global Validation scores and known-transform TRE tables; 03 owns local Validation, inverse, velocity and contrast-proxy tables.
- 04 owns model parameter counts, history and learning Validation scores, with local selected checkpoints.
- 05 owns physical reference geometry, synthetic mesh and atlas tables/arrays and endpoint examples.
- 06 owns Validation selection, Test per-case and summary tables, paired differences, primary inverse and mesh QC, perturbation tables, and spatial/geometry interfaces.
- Stage-owned compact files are written to [output/](output/) during execution. Each notebook exports its current stage ZIP through the shared helper. Large or restricted arrays, transformed masks, fields, physical meshes and checkpoints remain in the authorised local cache, not Git. Publish only permitted, reviewed compact evidence below the repository size limit.

## 6. Interpretation and Scope

The comparison includes identity, rigid, affine, B-spline, Demons, compact CNN, attention-assisted CNN and stationary-velocity CNN. These are educational implementations, not exact VoxelMorph or TransMorph replications. Numerical scaling-and-squaring does not guarantee global diffeomorphism. Mask Dice, surface distances and image similarity do not establish internal anatomical accuracy. Volume changes can reflect respiration. Mesh edge closure is not mechanical or clinical validity. External and real multimodal evaluation, clinical landmarks, clinical population atlases and tractography are deferred until suitable paired data and independent reference standards are available. MIP05 exports geometry with source, case identity, frame, units, map direction, method version and QC for downstream research, subject to compatibility and permissions.

### Selected references

- [Learn2Reg Lung CT training data, Zenodo v1](https://doi.org/10.5281/zenodo.3835682) and [Learn2Reg challenge](https://learn2reg.grand-challenge.org/).
- [Learn2Reg benchmark paper](https://doi.org/10.1109/TMI.2022.3213983).
- [SimpleITK physical-image concepts](https://simpleitk.readthedocs.io/en/latest/fundamentalConcepts.html) and [registration overview](https://simpleitk.readthedocs.io/en/latest/registrationOverview.html).
- [VoxelMorph](https://arxiv.org/abs/1809.05231), [TransMorph](https://arxiv.org/abs/2111.10480) and [probabilistic diffeomorphic registration](https://arxiv.org/abs/1805.04605), as method references rather than reproduced published results.
- [PyTorch grid_sample](https://pytorch.org/docs/stable/generated/torch.nn.functional.grid_sample.html) and [scikit-image Marching Cubes](https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.marching_cubes).

## Notebook run order and dependencies

Read the notebooks in the order below. For an individual notebook, run its shared setup cells first and restore the listed upstream artefacts from the matching run. Each independent model has its own method cell. Comparison cells require all of their named candidates.

| Notebook | Required upstream inputs | Main output or downstream use |
| --- | --- | --- |
| [01. 3D geometry and spatial transforms](code/notebooks/01_three_dimensional_geometry_spatial_transforms_and_resampling.ipynb) | None | Case manifest and prepared registration pairs |
| [02. Rigid and affine registration](code/notebooks/02_rigid_and_affine_medical_image_registration.ipynb) | 01 · manifest and prepared pairs | Global Validation results, classical settings and known-transform evidence |
| [03. Deformable and multimodal registration](code/notebooks/03_deformable_multimodal_and_multiscale_registration.ipynb) | 01 · prepared pairs; 02 · global Validation evidence and settings | Deformable Validation evidence |
| [04. Learning-based registration](code/notebooks/04_learning_based_registration_and_diffeomorphic_models.ipynb) | 01 · prepared pairs; 02 and 03 · Validation evidence for comparison | Fitted weights, Validation evidence and metric profiles |
| [05. Volumetric anatomy and atlas analysis](code/notebooks/05_volumetric_anatomy_surface_reconstruction_and_spatial_atlases.ipynb) | 01 · manifest and prepared pairs | Mesh quality and synthetic atlas evidence |
| [06. Final registration evaluation](code/notebooks/06_registration_and_volumetric_analysis_evaluation.ipynb) | 01–04 · compatible prepared pairs, Validation evidence and learned weights; 05 · atlas and mesh checks | Held-out case metrics and spatial evidence |

### Training metrics in held-out reports

Notebook 04 records metric lists with the matching checkpoint and Validation provenance. Notebook 06 uses these lists and reconstructs the objectives for new checkpoints that record their objective settings. Old checkpoints can still be evaluated with the original field metrics.
