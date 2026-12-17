# Medical Image Registration & Volumetric Analysis (MIP05)

![MIP05 conceptual workflow](images/study_overview.svg)

*Figure 1. The six-stage V9 programme. All panels are conceptual teaching diagrams, not measured results.*

**Status.** The six notebooks passed a reduced synthetic workflow check. The official CT archive was verified and all 20 pairs were prepared; the full learned comparison and held-out CT benchmark remain pending. Registration and anatomical measurement have independent targets.

[Detailed research methods and evidence](RESEARCH_METHODS_AND_EVIDENCE.md).

## 1. Dataset and Experimental Protocol

The common benchmark uses the official [Learn2Reg Lung CT training archive v1](https://doi.org/10.5281/zenodo.3835682), released under CC BY 4.0. Expiration is fixed and inspiration is moving. The verified archive yielded 20 pairs and an internal case split of 14 Training, three Validation and three Test pairs. The official challenge Test archive is excluded. The prepared grid is 96 × 96 × 104 in xyz order. CT is clipped to −1000 to 400 HU and scaled to [0,1]. The fixed grid retains the origin, direction and centre-to-centre extent. Each automatic mask is resampled with nearest-neighbour interpolation from its own header. The inspiration masks have subvoxel origin offsets, which are recorded during preparation. These masks are regional references. The source is pre-aligned, so the registration task estimates residual alignment between respiratory phases.

Synthetic experiments have independently known transformations, geometry and correspondence. The contrast experiment is an artificial nonlinear intensity proxy, not a paired MRI/PET study. The shape atlas uses 24 synthetic ellipsoids, with 16 Training and eight held-out shapes, known centred point correspondence and an artificial covariate. These tasks must not be pooled with clinical-source metrics.

## 2. Experimental Programme

| Stage | Notebook | Purpose | Figure |
| --- | --- | --- | --- |
| 01 | [Three-dimensional Geometry, Spatial Transforms and Resampling](code/notebooks/01_three_dimensional_geometry_spatial_transforms_and_resampling.ipynb) | Physical frames, known transforms, resampling and the paired-case manifest. | [SVG](images/01_three_dimensional_geometry_spatial_transforms_and_resampling.svg) |
| 02 | [Rigid and Affine Medical Image Registration](code/notebooks/02_rigid_and_affine_medical_image_registration.ipynb) | Identity, rigid and affine registration; synthetic TRE and common Validation pairs. | [SVG](images/02_rigid_and_affine_medical_image_registration.svg) |
| 03 | [Deformable, Multimodal and Multiscale Registration](code/notebooks/03_deformable_multimodal_and_multiscale_registration.ipynb) | B-spline and Demons; multiresolution registration, velocity integration and independent contrast proxy. | [SVG](images/03_deformable_multimodal_and_multiscale_registration.svg) |
| 04 | [Learning-based Registration and Diffeomorphic Models](code/notebooks/04_learning_based_registration_and_diffeomorphic_models.ipynb) | PyTorch CNN, attention and stationary velocity; differentiable sampling, loss functions and Validation selection. | [SVG](images/04_learning_based_registration_and_diffeomorphic_models.svg) · [Dense 3D registration models](images/04_dense_registration_architecture.svg) |
| 05 | [Volumetric Anatomy, Surface Reconstruction and Spatial Atlases](code/notebooks/05_volumetric_anatomy_surface_reconstruction_and_spatial_atlases.ipynb) | Physical volume, Marching Cubes, topology, corresponding synthetic shapes, conditional atlas and endpoint interface. | [SVG](images/05_volumetric_anatomy_surface_reconstruction_and_spatial_atlases.svg) |
| 06 | [Registration and Volumetric Analysis Evaluation](code/notebooks/06_registration_and_volumetric_analysis_evaluation.ipynb) | Frozen Validation selection, held-out matched comparisons, geometric failure and perturbation analyses, spatial exports. | [SVG](images/06_registration_and_volumetric_analysis_evaluation.svg) |

Registration is a fixed-to-moving pullback: an output point on the fixed grid samples the moving image. Arrays are zyx, physical coordinates LPS xyz in mm, and dense displacement components dz,dy,dx in prepared voxels. Nearest-neighbour interpolation preserves labels; linear interpolation samples continuous images; cubic interpolation is explored on synthetic data. Registration aligns existing data, segmentation predicts regions, volumetric anatomy measures structures, surface reconstruction derives geometry, and biomechanical modelling additionally requires physically valid boundary conditions, material laws and independent validation.

## 3. Main Results

The official archive passed the publisher's checksum and all 20 scan and mask pairs were prepared on the common grid. On the three CT Validation pairs in Notebook 02, mean Dice was 0.884 for identity, 0.737 for rigid and 0.611 for affine. Notebook 05 constructed meshes for both respiratory phases of the 14 Training cases. Each learned architecture completed one optimisation update on a full-resolution Training pair. The reduced synthetic workflow exercised fitted models, stage restoration and guarded held-out evaluation.

The synthetic ellipsoid had an analytic volume of 39,810.26 mm³. The voxel and mesh estimates were 39,711.49 and 39,635.98 mm³. Across the eight held-out synthetic shapes, mean point error was 0.649 mm for the conditional atlas and 0.903 mm for the unconditional mean. [Mesh evidence](output/recorded_synthetic/05_synthetic_mesh_qc.csv) · [Atlas evidence](output/recorded_synthetic/05_synthetic_atlas_error.csv)

## 4. Running and Reviewing the Study

Local kernels save ordinary files in `output/` without creating a ZIP. Colab uses temporary storage and exports one ZIP per notebook to `/content`. See [output locations and recovery](../NOTEBOOK_GUIDE.md#where-outputs-go).

- Notebooks 02 and 03 record the canonical classical settings and save one case table per method. The rigid and affine optimisers re-estimate their physical step at every iteration, with the minimum prepared voxel spacing as the step reference and a line-search upper factor of one. Optional traces use native optimisation iterations.
- Notebook 04 uses explicit model, optimiser, objective, metrics and callback cells. Training uses image intensities. The first highest mean Validation Dice selects each learned checkpoint. First and last Validation previews are fixed, and complete epoch metrics are saved. Continue compatible latest state with the total target epoch count.
- Notebook 06 restores matching Validation evidence from Notebook 02–04 and the synthetic geometry summaries from Notebook 05. It freezes the primary selection before opening the internal Test split. The individual Test cells save case tables and report the selected development metrics. The spatial QC step reads the matching fitted fields from the cache.

Open [Notebook 01 in Colab](https://colab.research.google.com/github/RezaSaadatyar/Medical-Image-Processing/blob/main/medical_image_registration/code/notebooks/01_three_dimensional_geometry_spatial_transforms_and_resampling.ipynb). Execute 01–06 in that order, review each stage, and retain its ZIP and permitted local artefacts. Use the established shared core setup and [study requirements](requirements.txt). Classical and synthetic operations can use CPU; a GPU is recommended for 3D neural fitting. Full-grid fitting and bidirectional SVF training may exceed some Colab memory allocations. If a smaller grid is necessary, define it before rerunning the complete comparable programme; do not change the grid only for a favourable model or Test case.

Use the environment variable `MEDICAL_IMAGE_CACHE` for an authorised durable cache root; the default is `~/.cache/medical_image_cache` locally and `/content/medical_image_cache` in Colab. The subfolder `learn2reg_lung_registration_refactored` contains the prepared data, spatial evidence and mesh caches. Local models use `checkpoints/` beside `output/`. Colab uses the existing `checkpoints_v9/` cache. Slice previews from original scans stay in the runtime cache. Keep the permitted cache and named stage ZIPs when the session resets. ZIP restoration recovers stage-prefixed compact outputs, not missing scans or checkpoints. Check source access, file availability, metadata, grid and identities before continuing. Do not use historical outputs as V9 inputs.

## 5. Files and Saved Outputs

- [Notebooks](code/notebooks/), [study modules](code/src/), [portable PyTorch architecture](../python_modules/models/registration.py), [scientific SVGs](images/), [offline tests](tests/test_registration_methods.py) and [requirements](requirements.txt).
- 01 owns the case manifest, geometry/round-trip/interpolation/similarity tables and synthetic arrays.
- 02 owns global Validation scores and known-transform TRE tables; 03 owns local Validation, inverse, velocity and contrast-proxy tables.
- 04 owns model parameter counts, history and learning Validation scores, with local selected checkpoints.
- 05 owns physical reference geometry, synthetic mesh and atlas tables/arrays and endpoint examples.
- 06 owns Validation selection, Test per-case and summary tables, paired differences, primary inverse and mesh QC, perturbation tables, and spatial/geometry interfaces.
- Locally, compact files are written to [output/](output/) during execution. In Colab the shared helper exports the current stage ZIP. Large or restricted arrays, transformed masks, fields, and physical meshes remain in the authorised data cache. Keep checkpoints private and outside Git. Publish only permitted, reviewed compact evidence below the repository size limit.
- [Recorded teaching tables](output/recorded_synthetic/) hold reviewed synthetic metrics separately from the flat current files consumed by the notebooks.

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
| [04. Learning-based registration](code/notebooks/04_learning_based_registration_and_diffeomorphic_models.ipynb) | 01 · prepared pairs; 02 and 03 · Validation evidence required at comparison | Fitted weights, Validation evidence and metric profiles |
| [05. Volumetric anatomy and atlas analysis](code/notebooks/05_volumetric_anatomy_surface_reconstruction_and_spatial_atlases.ipynb) | 01 · manifest and prepared pairs | Mesh quality and synthetic atlas evidence |
| [06. Final registration evaluation](code/notebooks/06_registration_and_volumetric_analysis_evaluation.ipynb) | 01–04 · compatible prepared pairs, Validation evidence and learned weights; 05 · atlas and mesh checks | Held-out case metrics and spatial evidence |

### Training metrics in held-out reports

Notebook 04 records metric lists with the matching checkpoint and Validation provenance. Notebook 06 uses these lists and reconstructs the objectives for new checkpoints that record their objective settings. Old checkpoints can still be evaluated with the original field metrics.
