# Medical Image Registration & Volumetric Analysis

**MIP05 | Research methods and evidence | V9**

![Conceptual study workflow](images/study_overview.svg)

This document records the study protocol, verified source preparation and available synthetic evidence. The full held-out CT benchmark remains pending. See the [study guide](README.md) for the six notebook links and execution sequence.

## 1. Research Objective and Scope

The objectives are to (i) verify geometric operations against known transformations, (ii) compare global, local and learning-based registration under a common case-level design, (iii) assess independent volumetric, surface and atlas geometry, and (iv) produce interpretable spatial interfaces. Registration estimates correspondence between frames; segmentation supplies labelled regions; volumetric measurement describes regional anatomy; a reconstructed surface is a discretised boundary; biomechanical modelling requires additional material, loading, boundary and validation evidence. These tasks have separate references and evidence limits.

## 2. Data Sources, Cohort and Target Definitions

| Task | Source and reference | Evaluation boundary |
| --- | --- | --- |
| Known-transform geometry | Synthetic asymmetric 3D intensity phantoms, binary labels, exact point mappings | Numerical error, not clinical accuracy |
| Paired registration | Learn2Reg Lung CT official training archive v1, DOI 10.5281/zenodo.3835682 | Fixed expiration, moving inspiration, automatic whole-lung masks; case-group internal split |
| Multimodal principles | Independently generated nonlinear contrast of a synthetic phantom | Known synthetic transform; not MRI/CT/PET clinical registration |
| Surface and atlas | Synthetic ellipsoid, Training lung reference masks; 24 synthetic corresponding centred ellipsoids | Physical mesh QC; 16 Training/eight held-out synthetic shapes |
| Connectivity interface | Discrete synthetic parcellation and supplied paired endpoint coordinates | Endpoint count only, not fibre reconstruction |

The Zenodo v1 training release is CC BY 4.0. The verified archive matched the publisher MD5 cd4ef606641b915603a8a0f6a4664a6c and contained 20 complete pairs of scans and masks. Preparation yielded 14 Training, three Validation and three internally held-out Test cases. The official challenge Test archive is excluded. The metadata support case grouping. The automatic reference masks provide regional segmentation rather than internal anatomical correspondence. Clinical cross-modal registration, landmark validation and population atlases require independent reference data.

## 3. Data Preparation and Representations

Read paired NIfTI data using SimpleITK, reconcile images and masks by source identity, and retain the physical origin, direction and spacing. Use a common fixed-grid representation with xyz size 96 × 96 × 104, preserving the fixed-image extent between voxel centres. Continuous intensities use linear sampling and labels use nearest-neighbour sampling. Fixed masks shared their scan origins. The maximum absolute inspiration-mask origin offsets along the original $x$, $y$ and $z$ axes were 0.492, 0.485 and 0.429 native voxels. All offsets preserve the nearest native index. Preparation uses each mask's physical header and records its origin offset. It retains the fixed CT physical frame. Clip CT to [−1000,400] HU and scale linearly to [0,1]. This predefined physical mapping is not fitted on Test. The shared pair representation records array shape and physical metadata. Record the manifest and restore only compatible current files.

For voxel xyz centre index i, spacing s, orthonormal direction D and origin o, the LPS point is p = o + D diag(s)i. The homogeneous affine A contains D diag(s) and o. The inverse A⁻¹ maps physical points to indices; LPS to RAS reverses the first two physical axes. NumPy arrays are zyx; PyTorch images B × 1 × D × H × W. For a physical fixed-to-moving map T and distinct voxel affines A_f and A_m, sample at A_m⁻¹ T A_f i. A dense field on the common grid has shape 3 × D × H × W, dz,dy,dx offsets in prepared voxels; phi(i) = i + u(i). PyTorch grid_sample uses normalised xyz coordinates with align_corners=True. Field and image interpolation use matching conventions, with zero intensity padding and border extension for field composition. Physical displacement lengths multiply components by spacing; orthonormal direction preserves the resulting norm.

## 4. Experimental Design and Evaluation

Case-level deterministic split seed 17, 70/15/15, all phases of a case grouped together. Classical methods optimise image similarity on each pair independently; learned weights fit Training cases. Validation determines learned epoch selection and the primary candidate by mean lung Dice, with declared model order breaking ties. All eight fixed candidates are compared on the same held-out internal Test cases after selection. No selection using Test performance. The prepared geometry is shared; direct field and stationary velocity have different computational cost, so this is not a matched-budget architecture claim. Repeat experiments at a different resolution require a separate consistently regenerated protocol.

Report case-wise Dice = 2|A∩B|/(|A|+|B|), IoU = |A∩B|/|A∪B|, NCC of centred intensities, histogram mutual information in nats, mean symmetric surface distance, HD95 and maximum Hausdorff in mm. Undefined surface distances for empty masks remain undefined; report valid case counts. Synthetic TRE is the Euclidean distance between transformed fixed points and exact moving reference points in mm. Real landmark TRE requires verified paired annotations and is not computed. Report runtime descriptively, distinguishing optimisation, inference and training. Compute paired differences from identity, rather than treating model/case combinations as independent observations.

## 5. Methods, Models and Configurations

### 5.1 Physical and global registration

Stage 01 develops homogeneous matrices, voxel/world round-trips, composition, inverse maps, translation, rotation and nearest/linear/cubic interpolation. Known phantom motion permits direct numerical checking. Stage 02 uses identity, six-parameter Euler 3D rigid and twelve-parameter affine transforms. The rigid model preserves distances; affine permits scaling and shear. SimpleITK optimises correlation with linear interpolation and physical-shift scaling; the declared iteration budgets are 100 for rigid and 100 for affine. Coarse-to-fine shrink factors [4,2,1] and physical smoothing improve capture range. On real Training and Validation inputs, the initial unbounded line search could propose transforms outside the moving image. The revised line search re-estimates the gradient step at each iteration using the minimum fixed-grid spacing as the physical step reference and an upper line-search factor of one. This numerical change is shared by rigid and affine and by the local methods' global initialisation. No Test cases informed the correction. Compare synthetic known motion by TRE and common Validation by mask propagation. Save recovered physical 4 × 4 linear maps as well as sampled fields.

### 5.2 Local, multimodal and multiscale registration

Cubic B-spline control lattice [4,4,4], initialised after affine alignment, 60 iterations; local Demons uses 60 iterations and smoothing sigma 1.5. Each estimates a spatially varying field and composes with its affine initialisation. The original moving image is sampled on the fixed grid with the composite. Compare SSD, correlation and Mattes MI on the nonlinear contrast proxy; this demonstrates a principle, not clinical cross-modality performance. The known synthetic velocity example demonstrates stationary velocity integration: start with u = v/2^K and repeatedly compose u with itself (u + u sampled at i+u). The resulting exp(v) is an approximation; exp(−v) is the corresponding approximate inverse. Numerical sampling and domain boundaries can violate invertibility.

The deformation Jacobian is J_phi = I + ∂u/∂i. For the shared physical grid its determinant is unchanged by the coordinate similarity transform. Record fractions of nonpositive/negative determinants, mean displacement in mm, out-of-domain sample fraction and physical displacement-gradient energy. Reverse registration estimates the backward map; compose backward after forward and report residual mm for in-domain samples plus coverage. No claim that a positive sampled determinant proves globally invertible topology.

### 5.3 Learning-based registration

| Candidate | Implemented configuration |
| --- | --- |
| cnn_dense | Compact 3D encoder/decoder, channels 8/16/32 and skip connections, bounded three-component direct field |
| attention_dense | Same backbone with pooled 4 × 4 × 4 spatial tokens, two transformer layers and four heads, residual contextual feature |
| cnn_svf | Same CNN backbone, bounded stationary velocity, five scaling-and-squaring steps, inverse regularisation |

These are VoxelMorph/TransMorph-inspired examples, not exact implementations of those published architectures. Train with PyTorch, one pair per step, 15 epochs, AdamW learning rate 0.0001, seed 17. Zero-initialised field head, maximum magnitude per raw component 12 prepared voxels. The image-only objective combines 1−NCC and 0.05 × physical smoothness. The stationary-velocity variant adds 0.01 × symmetric inverse-composition penalty (squared mm), including an outside-domain excursion penalty. The independent reverse prediction is not assumed equal to exp(−v). Masks are for Validation selection and evaluation; the synthetic supervised field and soft Dice demonstrations illustrate other loss definitions, not additional clinical training arms. Keep the first best Validation checkpoint. Parameter counts and learning histories will be measured at execution. No TensorFlow/Keras implementation or pretrained registration weights are used.

### 5.4 Volumetric anatomy and surface geometry

The volume of a binary region is voxel count multiplied by |det A_3×3| in mm³. Marching Cubes at level 0.5 produces vertices in padded zyx voxel indices; remove the pad offset, reorder to xyz and apply the physical affine exactly once. Use zero-based triangles, triangle area and signed tetrahedral volume. Check connected components, Euler characteristic V−E+F, boundary and nonmanifold edges, winding and degenerate faces. Artificial padding closes clipped regions; flag source boundary contact. Closure and consistent winding do not exclude self-intersections or prove anatomical validity.

Known corresponding synthetic ellipsoid points are centred by their known translations. Fit ordinary least-squares conditional mean on the artificial covariate and residual PCA using 16 Training shapes only. Compare unconditional mean and conditional mean on eight held-out shapes with mean and median point errors in mm. Independently generate a 2 mm occupancy atlas from centred Training masks. The endpoint interface assigns supplied synthetic endpoint pairs to discrete parcels using the inverse voxel affine; discard out-of-grid/background endpoints and count unordered parcel pairs. It does not perform diffusion modelling, tractography, or infer actual connectivity.

## 6. Results and Comparative Analysis

**Verified source preparation and global Validation.** All 20 Learn2Reg pairs were prepared. On the three common CT Validation pairs, mean Dice was 0.8841 for identity, 0.7372 for rigid and 0.6107 for affine. Corresponding mean HD95 values were 24.57, 38.24 and 52.89 mm. These are descriptive observations of three paired cases using the recorded bounded line-search configuration. The intensity-based global refinements reduced regional overlap on average. No primary model was selected from this partial comparison.

Notebook 05 generated reference geometry for both phases of all 14 Training cases. Each default learned architecture completed a finite image-only optimisation update on one 96 × 96 × 104 Training pair. This checks the real grid, gradient and update paths for all three models. The nominal 15-epoch fits remain to be run.

**Workflow verification.** Six notebooks were exercised using seven generated volume pairs, a 24 × 24 × 24 prepared grid, reduced classical budgets and one epoch for each learned candidate. The workflow restored the named archive stages in a fresh output directory, performed frozen Test evaluation on the synthetic pairs and produced case tables and spatial interfaces. Those fixture scores are excluded from the CT benchmark.

**Independent synthetic teaching experiments.** The rotation round-trip MSE was 1.0095 × 10⁻⁴ for nearest neighbour, 2.1055 × 10⁻⁶ for linear interpolation and 3.4295 × 10⁻¹¹ for cubic interpolation on the smooth test phantom. The ellipsoid mesh had one connected component, Euler characteristic 2 and zero boundary or nonmanifold edges. The mesh volume was 39,635.98 mm³ against an analytic volume of 39,810.26 mm³. For the eight held-out shapes the conditional mean achieved a mean point error of 0.649 mm, versus 0.903 mm for the unconditional mean. The known affine/rigid TRE and synthetic contrast experiments retain their complete numerical comparisons. [Interpolation](output/recorded_synthetic/01_interpolation.csv) · [TRE](output/recorded_synthetic/02_known_transform_tre.csv) · [Contrast proxy](output/recorded_synthetic/03_multimodal_proxy.csv) · [Mesh](output/recorded_synthetic/05_synthetic_mesh_qc.csv) · [Atlas](output/recorded_synthetic/05_synthetic_atlas_error.csv)

## 7. Robustness, Uncertainty and Additional Analyses

Apply prespecified intensity perturbations to moving images: contrast 0.8x+0.1 (clipped to [0,1]) and Gaussian blur sigma 1 voxel; evaluate the frozen primary candidate on the same Test cases, including clean references. Classical algorithms re-estimate maps using the declared configuration; neural weights remain frozen. Report changes and case-level failure indicators, including empty propagated mask, nonpositive Jacobians, out-of-bounds fraction, inverse residual and coverage, and mask volume/surface differences. Do not treat observed paired differences in a small internal cohort as population confidence or clinical uncertainty. Distinguish image-domain sensitivity from biological variation. Real external validation and more comprehensive repeatability assessment are future studies.

## 8. Current Outputs and Reproducibility

| Stage | Required upstream inputs | Stage-owned compact outputs and local artefacts |
| --- | --- | --- |
| 01 | Authorised source; generated phantoms | 01_case_manifest.json, 01_spatial_metadata.json, inventory, coordinate/interpolation/similarity and synthetic landmark tables, synthetic NPZ and figure; prepared scans/masks local |
| 02 | 01 manifest and prepared cache | 02_global_validation.csv, 02_known_transform_tre.csv, 02_synthetic_rigid_tre.csv, figure; global fields and affine matrices local |
| 03 | 01 prepared pairs, 02_global_validation.csv | 03_deformable_validation.csv, 03_inverse_validation.csv, 03_velocity_integration.csv, 03_multimodal_proxy.csv; local fields |
| 04 | 01 prepared pairs for fitting, 02 and 03 Validation outputs for comparison | 04_learning_validation.csv, parameter counts, per-model histories and learning curves; selected checkpoints and fields local |
| 05 | 01 manifest and Training prepared reference masks; independent synthetic shapes | 05_reference_geometry.csv, 05_synthetic_mesh_qc.csv, 05_synthetic_mesh.npz, 05_synthetic_atlas_error.csv, 05_synthetic_atlas.npz, 05_synthetic_probability_atlas.npz, 05_synthetic_endpoint_edges.csv; actual meshes local |
| 06 | 01 manifest/cache, 02–04 Validation, 04 selected checkpoints, 02 synthetic TRE, 05 synthetic mesh and atlas tables | 06_validation_selection.csv, 06_test_per_case.csv, 06_test_summary.csv, 06_primary_inverse.csv, 06_primary_mesh_qc.csv, 06_primary_perturbations.csv, paired Dice and physical geometry comparisons, 06_spatial_interface.json, 06_geometry_interface.json; Test fields/warped data/Jacobians and selected meshes local |

Every notebook records software versions. The shared helper exports a stage ZIP in Colab. The cache root is `MEDICAL_IMAGE_CACHE/learn2reg_lung_registration_refactored`, with base directory `/content/medical_image_cache` by default. Maintain compatible prepared cache and selected checkpoints independently of ZIPs. Restore named current outputs only. Prepared scans, fields, original-scan previews and derived patient meshes stay in the permitted runtime cache. Store model state privately in local `checkpoints/` or the Colab cache. The output ZIP carries compact tables, aggregate plots and synthetic teaching artefacts.

Spatial export schema MIP05.spatial.v1 stores source, case ID, split, method/version, fixed/moving phases, LPS frame, mm units, zyx array order, dz/dy/dx field components, prepared-voxel field units, fixed-to-moving direction, origin, direction, spacing, shape, voxel-xyz-to-LPS affine and QC. NPZ carries field_zyx, warped, warped_mask, jacobian and metadata_json; global candidates also store the physical affine. Geometry interface MIP05.mesh.v1 stores physical vertices, zero-based faces, source, case, phase/region and geometry checks. Outputs are computed research artefacts pending independent validation. MIP01 coordinates underpin the contract; MIP03 masks and MIP04 landmarks may be inputs only after matching identity and geometry; MIP06 longitudinal, MIP08 quantitative, MIP09 scientific modelling and MMAI can consume versioned compatible exports, not assume equivalence of cohorts or frames. Preserve access rights and uncertainty/provenance.

Study-specific modules live in [code/src/](code/src/). Use [requirements](requirements.txt), [offline tests](tests/test_registration_methods.py) and the [six notebooks](code/notebooks/). Offline tests exercise physical geometry, sampling, model shapes, losses, compatible candidate outputs and mesh checks. The former four notebooks supplied data pairing, registration and comparison patterns now integrated into stages 01–04 and 06; volumetric segmentation methods are consolidated in [MIP03](../medical_image_segmentation/README.md), separate from registration evaluation. Seven conceptual figures accompany the notebooks and overview.

## 9. Discussion, Limitations and Future Work

The pre-aligned respiratory CT benchmark cannot establish registration from arbitrary scanner orientations, cross-modality clinical accuracy, treatment effects, or validated internal anatomical correspondence. The small internal case-level split limits generalisation. Reference masks have unknown annotation error. Grid reduction and interpolation change fine detail; out-of-bounds samples can distort apparent alignment. Positive discrete Jacobians and low inverse error are necessary checks, not proof of diffeomorphism. Synthetic supervised losses, atlas, connectivity and known-point error demonstrate mechanisms, not clinical evidence. The conditional atlas uses artificial covariates and correspondence; independent population atlas evaluation, real multimodal pairing, reliable landmarks, external validation, subject-specific biomechanics and actual diffusion tractography require further data access and study design. GPU availability and memory must be evaluated in the eventual Colab run. The complete 15-epoch learning fits and the matched held-out CT comparison remain pending.

### References

- [Learn2Reg Lung CT training data, Zenodo v1](https://doi.org/10.5281/zenodo.3835682) and [Learn2Reg challenge](https://learn2reg.grand-challenge.org/).
- [Learn2Reg benchmark paper](https://doi.org/10.1109/TMI.2022.3213983).
- [SimpleITK physical-image concepts](https://simpleitk.readthedocs.io/en/latest/fundamentalConcepts.html) and [registration overview](https://simpleitk.readthedocs.io/en/latest/registrationOverview.html).
- [VoxelMorph](https://arxiv.org/abs/1809.05231), [TransMorph](https://arxiv.org/abs/2111.10480) and [probabilistic diffeomorphic registration](https://arxiv.org/abs/1805.04605), as method references rather than reproduced published results.
- [PyTorch grid_sample](https://pytorch.org/docs/stable/generated/torch.nn.functional.grid_sample.html) and [scikit-image Marching Cubes](https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.marching_cubes).

Additional candidate sources for future independent designs: [ACDC](https://www.creatis.insa-lyon.fr/Challenge/acdc/databases.html) and [HCP open/restricted data access](https://www.humanconnectome.org/study/hcp-young-adult/document/quick-reference-open-access-vs-restricted-data). They are not downloaded or used in the implemented benchmark.

