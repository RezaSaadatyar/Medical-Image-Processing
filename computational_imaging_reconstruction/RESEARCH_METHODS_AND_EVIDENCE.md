# Computational Imaging, Reconstruction & Generative AI: Research Methods and Evidence

**MIP07 | Blueprint V9 | Initial implementation; experimental results pending**

This document records the implemented teaching protocols and their intended evaluation. The [study README](README.md) provides notebook navigation and the [conceptual overview](images/study_overview.svg). All examples are synthetic unless explicitly described as a future candidate or paper-reported method. Focused unit tests check numerical and interface behaviour; no complete experimental run is reported.

## 1. Research Objective and Scope

Investigate how measurement-specific forward models, physical constraints, regularisation and learned priors affect the recovery of known structures from incomplete or noisy data, and how synthesis, shape completion and offline measurement selection require separate evidence. The learning progression is approved in Blueprint V9 MIP07. It extends foundations (MIP01), physical geometry (MIP05) and temporal analysis (MIP06), without requiring results from those studies or altering their code.

The abstract linear operator declares domain/range, shapes, forward and adjoint functions. MRI, attenuation projection, emission/count and image blur have separate scientific semantics. Synthetic data permit known-reference checks and controlled perturbation without attributing scanner or clinical performance to a teaching proxy. The CardiacFlow paper is a methodological reference, not a reproduced experiment or a source of author-owned data.

## 2. Data Sources, Cohort and Target Definitions

### 2.1 Runtime synthetic sources

| Task | Unit and reference | Observation / target | Units and boundary |
| --- | --- | --- | --- |
| Operators | Seeded 2D phantom; independent sparse coefficient toy | Gaussian blurred image, masked Fourier coefficients, or Poisson transmission counts | Dimensionless intensity or explicit measurement domain |
| MRI | Independent synthetic complex image, known normalised coil maps | Cartesian sampled coil k-space; reference complex image and magnitude | Centred unitary FFT, dimensionless |
| CT | Known attenuation phantom, parallel-beam teaching geometry | Count-transformed line integrals; attenuation reference | Pixel/detector spacing 1 mm, attenuation inverse mm |
| Spectral / phase / PET | Separate material, relative phase and activity proxies | Known basis counts, periodic Laplacian intensity, emission counts | Material fraction; relative phase; activity proxy, no calibrated SUV |
| Restoration | Independent 64×64 objects | Known blur, decimation and noise; paired high-resolution reference | Dimensionless; inserted positive target known |
| Learned MRI | Independent 32×32 complex objects | Same acquired masks/noise, training-only image or acquired held-out loss | Complex encoding; held-out reference coefficients evaluation only |
| Generation | Independent 32×32 phantoms | Contrast condition, unpaired draws or aligned square-root contrast target | Synthetic contrast, not clinical modality translation |
| Geometry | Independent 24³ synthetic single-chamber subjects, eight periodic phases | Sparse SAX/LAX-like masks, observation mask, dense generated reference | Axis order phase,z,y,x; 2 mm isotropic; normalised phase |
| Adaptive | Independent synthetic objects, volume and tile simulations | Acquired rows, selected planes/tiles, solver state; hidden reference for evaluation | Rows, planes, tiles/area proxy, iterations; no hardware time |

The intended small teaching configurations are created by code, not observed cohort sizes. Random seeds define distinct objects and noise; manifest files record generated IDs and splits. No patient-level sample count or clinical eligibility is claimed.

### 2.2 Candidate measured data and access

- [NYU fastMRI catalogue](https://datacatalog.med.nyu.edu/dataset/10389), [provider](https://fastmri.med.nyu.edu/), and [dataset paper](https://doi.org/10.1148/ryai.2020190007): raw k-space with provider-specific groups. Read and accept the current data-sharing agreement; internal research/education only as permitted, no redistribution without permission. Download authorised files in Colab from the provider, save to a permitted cache, then set `optional_h5` in Notebook 02 to inspect keys, shapes and dtypes. This is not an implemented real-data reconstruction protocol. Verify release, anatomy, coil axes, subject/volume identity, sensitivity estimation, crop/normalisation and magnitude/complex reference before adapting. Never use fully sampled Test values for sensitivity fitting.
- [M4Raw](https://doi.org/10.1038/s41597-023-02181-4) is actual low-field, multi-contrast, multi-channel, repeated k-space. Obtain the provider's permitted release and verify repeated acquisition identity, terms and reference construction. Keep subject repeats together. Synthetic noise is not low-field transfer evidence.
- CT/PET measured projection benchmarks require source-specific rights, calibrated geometry, detector/energy information, attenuation/scatter/randoms corrections and matched reference. No specific measured release has been selected for this teaching implementation. Reconstructions from simulated projections of a known image remain simulated.
- [ACDC](https://www.creatis.insa-lyon.fr/Challenge/acdc/databases.html), [M&Ms](https://www.ub.edu/mnms/), [CAMUS](https://www.creatis.insa-lyon.fr/Challenge/camus/databases.html) are candidate cardiac component datasets. They do not establish the paired multi-view dense 3D+t reference required by the full BH26 direction. Verify terms and annotation/phase/affine correspondence before acquiring or integrating. No UK Biobank or original BH26 data access is assumed.
- [CAMELYON16 data](https://camelyon16.grand-challenge.org/Data/) and [rules](https://camelyon16.grand-challenge.org/Rules/) provide a candidate WSI source. Use only permitted data after verifying slide/patient identifiers, levels, microns per pixel, rare-region annotations, reuse terms and acquisition proxy. No WSI reader or actual microscope validation is implemented in MIP07.

## 3. Data Preparation and Representations

The shared `mip07_common.py` generates dimensionless phantoms with explicit small inserted target masks and independent object splits (60/20/20 approximate proportions, seed 2026). For trained branches, split IDs before degradation, crops, repeated phases, views or derived conditions. Generated data are reproducible from seed/configuration but are not a clinical distribution. Model fitting never receives Test reference arrays. Synthetic counts and latent samples are generated at runtime, not downloaded.

MRI encoding uses `A=MFS`: `S` multiplies the complex image into coil channels; `F` is centred, unitary 2D FFT; `M` is a Cartesian row mask. Axis order `(coil, ky, kx)` and complex dtype are preserved; `A*` conjugates sensitivities and inverse-transforms masked data. Known coil maps satisfy sum of squared magnitudes equal to one. Real and imaginary parts are explicit neural channels. RSS is a magnitude display. Actual acceleration includes calibration rows. Acquired-only supervision splits observed rows into two disjoint sets before loss calculation; unacquired reference coefficients never enter the model.

Projection examples use a matched sparse pixel-driven interpolation matrix and transpose, not an exact clinical ray tracer. Count models distinguish transmission and emission. Spectral coefficients approximate monochromatic energy bins; phase inversion has a null DC component. Image restoration records periodic blur, scale factor, noise and fixed intensity range. 3D geometry uses a known affine mapping `(z,y,x)` index to mm; missing observations are separate from background. Signed distance is negative inside, positive outside. Mesh vertices are transformed by the affine, volume uses its determinant, phase uses a periodic normalised coordinate rather than seconds.

## 4. Experimental Design and Evaluation

For learning experiments, Training fits weights, Validation selects checkpoints using a declared loss, and Test is used only after selection. The GAN, linear scalar equilibrium teaching fit and some deterministic classical configurations use a predefined fixed training/iteration budget, not Test selection. No external validation is claimed. The default runs are lightweight educational settings, not an extensive matched-compute hyperparameter search. Classical same-reference comparisons reuse identical measurements for all methods within each condition. Independent branches must not be pooled into a single performance score.

Reconstruction metrics include RMSE, NMSE, PSNR with fixed declared data range, SSIM (library default window on compatible grids), gradient RMSE, inserted-target mean bias, and acquired/held-out measurement residuals where valid. Residual is a relative Euclidean norm, undefined for zero denominator; CT/PET also use count likelihood or recovery. This target bias is a phantom structure diagnostic, not lesion sensitivity or clinical lesion detection. MRI magnitude-only CNN does not report a fabricated complex residual. The restoration case-bootstrap interval conditions on fitted models and synthetic independent objects, not retraining uncertainty. Report per-case data and failed fits before aggregation. Geometry uses Dice, observed/unknown error, symmetric mean and HD95 nearest-vertex distance (not area-weighted continuous surface distance), volume curve errors and phase-cycle comparisons. Risk–cost comparisons equalise measurement budget per modality, average repeats within case for displayed MRI means, and retain action/rare-region failure logs.

## 5. Methods, Models and Configurations

### 5.1 Operators and inverse problems (01)

For linear observations $y=Ax+e$, use the complex inner product and check `<Ax,y> = <x,A*y>`. An adjoint is not an inverse; a null direction can change the image without changing measurements. Verify Gaussian symmetric blur, centred Fourier encoding and matched discrete projection. Finite difference checks compare derivatives with analytical gradients. A transmission Poisson model uses $\mu=I_0\exp(-Ax)$ and NLL $\sum(\mu-c\log\mu)$; its gradient is $A^*(c-\mu)$. The small random 24×48 design illustrates rank, null space, SVD and sparse recovery. Compare pseudoinverse and ISTA. The inverse objective combines half the squared residual with L2, L1 or TV regularisation; FISTA uses an approximate TV proximal step. A deliberately incorrect blur illustrates model mismatch.

### 5.2 MRI (02)

FFT/IFFT use `norm='ortho'` and centred axes. The example uses a 64×64 grid, four known coils, six calibration rows, nominal accelerations 2/4/8, and complex Gaussian noise standard deviation 0.008. Actual mask fraction is recorded. SENSE-style regularised CG solves $(A^*A+\lambda I)x=A^*y$; TV FISTA handles real/imaginary components separately. Haar ISTA uses an orthonormal one-level transform, complex coefficient shrinkage and its exact inverse. Single-coil is an explicit unit-sensitivity special case. CG status and iterative residuals are retained; no monotonicity or universal convergence claim. GRAPPA/calibration estimation are discussed but not implemented. Evaluate magnitude fidelity and independent noise-free unacquired synthetic coefficients. Clinical fastMRI/M4Raw execution is deferred.

### 5.3 CT, spectral CT, phase and PET (03)

Parallel line integrals approximate the Radon transform; the Fourier slice relationship motivates the ramp filter in FBP. FBP uses scikit-image's analytic discretisation, while SIRT uses the matched sparse transpose and normalisers. Compare full, sparse, limited-angle and low-count conditions separately on 40×40, 1 mm grids. Counts follow Beer–Lambert; log clipping is counted. Spectral basis decomposition solves three energy-bin mixtures for two known material line integrals with a pseudoinverse; condition number and material errors are recorded. The phase toy solves the periodic discrete Laplacian for relative phase using Fourier diagonalisation, excluding DC. It does not model a calibrated phase-contrast scanner. Emission MLEM uses a positive Poisson count expectation `Ax + background`, sensitivity normalisation and nonnegative updates. Constant known background is simulated; no clinical attenuation, scatter, randoms or quantitative PET calibration. No CT log is applied to PET.

### 5.4 Restoration and SR (04)

For paired degradation $D(Hx)+e$, use periodic Gaussian blur, decimation by two and Gaussian noise (default sigma 1.2 pixels, noise 0.025). Separate same-grid Gaussian, Poisson and Rician examples. Classical comparisons include bicubic, Gaussian, median, bilateral, NLM, TV, orthonormal Haar shrinkage and regularised periodic Wiener inversion (a proxy after upsampling). The residual encoder–decoder uses 16/32 channels, pooled and upsampled branch with skip concatenation, and MSE with Adam (learning rate 0.001, five epochs, batch eight). Validation MSE selects state. Held-out matched and mismatch degradation conditions compare reference and structural errors; no post-Test tuning. The learned model refines the interpolated grid, not a dedicated native-grid subpixel architecture.

### 5.5 Learned inverse solvers and equilibrium (05)

Use 32×32, three-coil synthetic MRI, known normalised maps, nominal acceleration three, four central rows, complex noise standard deviation 0.01. Finite unrolled model has four explicit data gradient steps with independent two-channel CNN corrections (width 12) and learned bounded step sizes. Separate supervised complex MSE and SSDU-inspired acquired-only residual losses. Compare image-domain residual CNN, classical CG and PnP Gaussian denoiser. Explicit data steps are not exact hard measurement projection. PnP is not asserted to minimise an RED objective.

Linear equilibrium prior uses `z = a G z + (1-a)b` with periodic five-point averaging, `a < 0.9`, and an exact differentiable Fourier solution; the iteration solver checks convergence. The nonlinear contractive equilibrium uses `f(z)=(1-rho)b+rho*tanh_complex(z-0.8 A*(Az-y))`, `rho=0.8 sigmoid(theta)`, `b=A*y`. Under the stated norm assumptions it is a contraction. Forward iteration solves to tolerance; implicit backward solves the VJP fixed point `v=g+J_f* v`. Failure is explicit. The scalar prior is a teaching nonlinear DEQ, not a high-capacity Anderson-accelerated model. Fit validation-selected models with four epochs and record traces. The independent exact small Gaussian posterior uses the analytic precision and draws samples to evaluate coverage and interval width conditional on the assumed prior/noise; no neural posterior calibration is implied. Compare coil phase mismatch at inference. Runtime and parameter counts are descriptive; no matched compute claim. High-capacity DEQ/Anderson, RED optimisation and learned posterior sampling remain extensions.

### 5.6 Generative imaging (06)

All new models are PyTorch. Conditional VAE has latent dimension 12, width 128 MLPs, reparameterisation, weighted KL and summed reconstruction error. GAN uses generator/discriminator logits and non-saturating adversarial objective with fixed epochs. DDPM uses 32 steps and explicit forward noise/reverse mean and posterior variance. The short schedule is a teaching approximation. Rectified flow matches velocity along a straight noise-to-data path and integrates by Euler over 32 steps. Time and condition are spatial channels to the compact convolutional network. Compare repeated samples to train-only class mean and held-out condition-level intensity summary; pixel diversity and nearest-training RMSE are limited diagnostics, not privacy proof or FID/KID. Train a separate unconditional VAE with zero condition; run a synthetic-only train-side augmentation diagnostic with logistic regression and identical synthetic held-out objects. Paired translation predicts a known aligned square-root contrast transformation, evaluated against identity. Unpaired translation, cycle consistency and clinical augmentation require distinct data and evaluation; they are described, not claimed implemented. No pretrained weights or official paper reproduction.

### 5.7 Three-dimensional and four-dimensional reconstruction (07)

Use a synthetic one-chamber ellipsoid evolving with periodic scale, not human heart physiology. Generate sparse parallel SAX-like planes and a central orthogonal LAX-like plane. Baseline interpolates signed distance between observed planes, enforcing all known voxels. Supervised Conv3D consumes sparse occupancy, observation mask and sinusoidal phase, predicts logits and fits unknown-region BCE. Conditional shape VAE encodes target only during fitting, conditions decoder on observed masks/phase and four-dimensional latent, with KL penalty. At inference use six latent draws shared across phases per case, preserving observations; compute unknown-region probability spread and Brier score (not calibrated uncertainty). Extract marching-cubes world-coordinate meshes and compare surface and volume error, periodic sampled volume-derived EF and known analytic isotropic displacement/Jacobian. Inverse resampling uses explicit direction. No estimated motion or validated strain. [Ma et al., CardiacFlow, MICCAI 2025](https://papers.miccai.org/miccai-2025/0128-Paper1449.html) uses segmentation-based shape augmentation/completion and phase-conditioned generation; its reported data and results are not reproduced. Full four-chamber flow reconstruction and dense clinical motion remain deferred.

### 5.8 Adaptive acquisition (08)

The offline MRI line simulator holds full data but exposes only acquired coefficients, feasibility mask and remaining budget. Start with four central rows, compare uniform coverage, random and observed-energy heuristic under 8/16/24 total rows; random repeats remain nested within case. Independent clean/noisy conditions. Virtual microscopy uses synthetic low-resolution tile scores, a tissue eligibility mask, hidden rare-region targets and equal tile budgets (8/16/32; area proxy 32×32 fine pixels at 0.5 µm per pixel). Active sparse 3D view selection starts with two boundary planes, compares uniform/random/observed area-distance heuristic at equal plane counts and SDF interpolation. A bounded solver chooses from fixed gradient step candidates, stops on tolerance or returns an explicit fallback/budget-limit status. Log actions and cost, not hardware commands. Evaluate reference error and rare-region recall separately; full reference is not passed to policy. No learned bandit/RL, agentic clinical controller or hardware validation.

## 6. Results and Comparative Analysis

Pending execution. The code contains metrics and comparison procedures, not measured scores. No reconstruction performance, lesion recovery, scanner calibration, training convergence, clinical generalisation or statistical significance is claimed. Once executed, report compatible case-level metrics, residuals, convergence statuses, generation examples and failures alongside the saved tables.

## 7. Robustness, Uncertainty and Additional Analyses

Controlled noise, acceleration, angular coverage, blur/coil mismatch and acquisition budgets are separate conditions. Assess residual and fidelity together; a null-space error can coexist with small acquired residual. Repeated latent draws illustrate conditional diversity; coverage in the exact Gaussian experiment is tied to its assumed posterior. The synthetic geometry probability spread is not calibrated uncertainty. Report missing/invalid metrics and failed convergence rather than hiding them. Real site/domain shift, independent lesion sensitivity, human observer studies, clinical calibration and model memorisation/privacy assurance require different evidence and are deferred.

## 8. Current Outputs and Reproducibility

No experimental outputs are distributed yet. All stages write named, flat current files under `output/`. The ZIP helper packages a stage prefix for manual download and does not publish. Preserve any permitted local weights or arrays in durable storage; ephemeral Colab is not a backup. Check file size and provenance before publication. Future notebook execution must record code revision, installed software, device, seeds and config. The current output contracts are generated by the actual producers; no historical fallback and no forced dependency on unexecuted MIP05/06 files.

| Stage | Principal current files (generated on execution) | Contract and potential consumer |
| --- | --- | --- |
| 01 | `01_phantom_measurements.npz`, `01_operator_checks.csv`, `01_inverse_metrics.csv`, `01_operator_metadata.json` | Known synthetic reference, mask and operator conventions; modules reused by 02/03/05 |
| 02 | `02_example.npz`, `02_mri_metrics.csv`, `02_convergence.csv`, `02_acquisition.json` | Complex reference, acquisition mask, coil maps, reconstructed examples and operator metadata; no clinical export |
| 03 | `03_reference_reconstruction.npz`, `03_ct_metrics.csv`, `03_material_metrics.csv`, `03_pet_metrics.csv`, `03_projection_contract.json` | Distinct attenuation/material/activity proxies, units and measurement assumptions; MIP08 must verify calibration before quantitative export |
| 04 | `04_test_metrics.csv`, `04_case_intervals.csv`, `04_restoration_config.json`, `04_restoration_weights.pt` | Paired synthetic reference evaluation and train-selected model |
| 05 | `05_test_metrics.csv`, `05_solver_trace.csv`, `05_nonlinear_deq_solver.csv`, `05_gaussian_coverage.csv`, `05_learned_config.json` | Learned/classical methods, physics residuals, solver and uncertainty diagnostics |
| 06 | `06_samples_*.npz`, `06_generation_metrics.csv`, `06_translation_metrics.csv`, `06_synthetic_downstream.csv`, `06_generation_config.json` | Generated synthetic samples and explicitly separate task metrics |
| 07 | `07_geometry_example.npz`, `07_test_example.npz`, `07_motion_example.npz`, `07_geometry_metrics.csv`, `07_temporal_metrics.csv`, `07_geometry_interface.json` | Phase,z,y,x, affine axis order, spacing, mm/mL, observed mask and synthetic provenance; compatible MIP08/09 consumer only |
| 08 | `08_mri_action_log.csv`, `08_tile_actions.csv`, `08_view_actions.csv`, `08_solver_action_trace.csv`, `08_acquisition_interface.json` | Bounded actions, costs and offline QC; future MIP10/12 or MMAI consumer must validate semantics and permissions |

Additional stage-prefixed metrics, logs, figures, split manifests and weights are saved where generated. MIP05 `06_spatial_interface.json` / `06_geometry_interface.json` and MIP06 timebase outputs are reported contracts, not required runtime inputs. The present study uses independent synthetic references; no prior-stage result is assumed available. MIP08/09/10/12 and MMAI may use future compatible exports only after validating source/reference IDs, geometry/timebase, units, observed vs estimated status, configuration, uncertainty, access and QC. No clinical exporter or downstream interface validation has been completed. The shared core files remain unchanged.

## 9. Discussion, Limitations and Future Work

The implementation prioritises rigorous teaching-scale algorithms, explicit assumptions and useful evaluation over claims based on visual plausibility. Simulated projectors do not establish scanner accuracy, conditional generation does not establish patient truth, and sparse-mask completion is not raw MRI reconstruction or a physiological twin. The neural architectures are lightweight implementations of method principles, not reproductions of published large models. Real dataset experiments, full parallel calibration, more realistic detector physics, large-scale DEQ, unpaired translation, full four-chamber dynamic generation, prospective or hardware studies and real downstream evaluation require separate design and authorisation. The numerical outputs will be reviewed after the user's sequential Colab execution.

### Selected method references

- Pruessmann et al., SENSE, *Magnetic Resonance in Medicine* (1999), [DOI](https://doi.org/10.1002/(SICI)1522-2594(199911)42:5%3C952::AID-MRM16%3E3.0.CO;2-S).
- Beck and Teboulle, FISTA (2009), [DOI](https://doi.org/10.1137/080716542).
- Shepp and Vardi, Maximum likelihood reconstruction for emission tomography (1982), [DOI](https://doi.org/10.1109/TMI.1982.4307558).
- Yaman et al., self-supervised physics-guided MRI reconstruction (2020), [DOI](https://doi.org/10.1002/mrm.28378).
- Bai, Kolter and Koltun, Deep Equilibrium Models (2019), [paper](https://arxiv.org/abs/1909.01377).
- Kingma and Welling, Auto-Encoding Variational Bayes (2014), [paper](https://arxiv.org/abs/1312.6114); Goodfellow et al., Generative Adversarial Nets (2014), [paper](https://arxiv.org/abs/1406.2661).
- Ho et al., Denoising Diffusion Probabilistic Models (2020), [paper](https://arxiv.org/abs/2006.11239); Lipman et al., Flow Matching for Generative Modeling (2023), [paper](https://arxiv.org/abs/2210.02747); Liu et al., Flow Straight and Fast (2023), [paper](https://arxiv.org/abs/2209.03003).
- Ma et al., CardiacFlow: 3D+t Four-Chamber Cardiac Shape Completion and Generation via Flow Matching (MICCAI 2025), [paper and author response](https://papers.miccai.org/miccai-2025/0128-Paper1449.html).
