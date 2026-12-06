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

## 4. Running and Reviewing the Study

Open [Notebook 01 in Colab](https://colab.research.google.com/github/RezaSaadatyar/Medical-Image-Processing/blob/main/medical_image_registration/code/notebooks/01_three_dimensional_geometry_spatial_transforms_and_resampling.ipynb). Execute 01–06 in that order, review each stage, and retain its ZIP and permitted local artefacts. Use the established shared core setup and [study requirements](requirements.txt). Classical and synthetic operations can use CPU; a GPU is recommended for 3D neural fitting. Full-grid fitting and bidirectional SVF training may exceed some Colab memory allocations. If a smaller grid is necessary, define it before rerunning the complete comparable programme; do not change the grid only for a favourable model or Test case.

Use the environment variable MEDICAL_IMAGE_CACHE for an authorised durable cache root; the default is /content/medical_image_cache. The subfolder learn2reg_lung_registration contains source, prepared, checkpoints_v9, spatial_v9 and geometry_v9 directories. Keep the permitted cache and named stage ZIPs when the session resets. ZIP restoration recovers stage-prefixed compact outputs, not missing scans or checkpoints. Check source access, file availability, metadata, grid and identities before continuing. Do not use historical outputs as V9 inputs.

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
