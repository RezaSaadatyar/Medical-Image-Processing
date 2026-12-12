# Computational Imaging, Reconstruction & Generative AI

**MIP07 | Blueprint V9 | Initial implementation | Experimental execution pending**

This educational research study follows medical imaging from discrete measurement operators and inverse problems to classical MRI/CT/PET reconstruction, restoration, learned and generative methods, sparse-view 3D+t geometry and bounded offline adaptive acquisition. The default programme uses controlled synthetic references. Independent modality and task branches have distinct operators, targets, evaluation protocols and scientific limitations.

![Conceptual MIP07 study workflow](images/study_overview.svg)

## 1. Dataset and Experimental Protocol

Known ellipse phantoms, inserted structures, synthetic Cartesian coil data, attenuation and emission projection models, paired degraded images, periodic 3D chamber masks and simulated acquisition states are generated at runtime. These are **synthetic teaching experiments**, not measured patients or clinical scanner data. Data-dependent models split independent synthetic objects before creating masks, degradation or views; Validation selects checkpoints where used, and Test is reserved for reference comparison. Classical known-reference demonstrations are separate from trained-model studies.

The [NYU fastMRI](https://fastmri.med.nyu.edu/) data-sharing agreement governs access and redistribution. [M4Raw](https://doi.org/10.1038/s41597-023-02181-4) is a candidate for actual low-field MRI. [ACDC](https://www.creatis.insa-lyon.fr/Challenge/acdc/databases.html), [M&Ms](https://www.ub.edu/mnms/) and [CAMUS](https://www.creatis.insa-lyon.fr/Challenge/camus/databases.html) are candidate component geometry datasets, not a verified matched sparse/dense 4D cohort. [CAMELYON16](https://camelyon16.grand-challenge.org/Data/) is a candidate for future virtual multiscale microscopy. No real dataset is required or automatically downloaded by the default experiments. See [methods](RESEARCH_METHODS_AND_EVIDENCE.md) for source-specific boundaries and acquisition guidance.

## 2. Experimental Programme

Run in the approved learning order below. Stages use separate synthetic protocols and shared scientific modules; none needs an ungenerated output from another study. Numerical results and checkpoints are produced only by future execution.

| Stage | Notebook | Implemented teaching methods | Main conceptual SVG |
| --- | --- | --- | --- |
| 01 | [Imaging Operators, Forward Models and Inverse Problems](code/notebooks/01_forward_models_inverse_problems.ipynb) | Real/complex adjoints, nonlinear Poisson gradient, SVD/null space, ISTA, L2 and TV, mismatch | [Workflow](images/01_forward_models_inverse_problems.svg) |
| 02 | [Classical and Iterative MRI Reconstruction](code/notebooks/02_classical_iterative_mri_reconstruction.ipynb) | Centred FFT, single/multi-coil encoding, RSS display, SENSE CG, TV FISTA, Haar ISTA | [Workflow](images/02_classical_iterative_mri_reconstruction.svg) |
| 03 | [CT, Spectral CT and PET Reconstruction](code/notebooks/03_ct_spectral_ct_pet_reconstruction.ipynb) | Matched discrete projection, FBP, SIRT, transmission count noise, spectral basis, relative phase, emission MLEM | [Workflow](images/03_ct_spectral_ct_pet_reconstruction.svg) |
| 04 | [Denoising, Restoration and Super-resolution](code/notebooks/04_image_restoration_super_resolution.ipynb) | Gaussian/Poisson/Rician degradation, filters, TV/Haar, Wiener, bicubic and residual encoder–decoder | [Workflow](images/04_image_restoration_super_resolution.svg) |
| 05 | [Learning-based Reconstruction, Unrolled Networks and Deep Equilibrium Models](code/notebooks/05_learned_unrolled_deq_reconstruction.ipynb) | Classical CG, image CNN, finite unrolling, acquired-only SSDU-inspired loss, PnP, linear/nonlinear equilibrium, exact Gaussian posterior | [Workflow](images/05_learned_unrolled_deq_reconstruction.svg) |
| 06 | [Generative Imaging, VAE, GAN, Diffusion and Flow Matching](code/notebooks/06_vae_gan_diffusion_flow_matching.ipynb) | Lightweight conditional VAE/GAN/DDPM/flow, unconditional VAE, paired contrast translation, synthetic downstream diagnostic | [Workflow](images/06_vae_gan_diffusion_flow_matching.svg) |
| 07 | [Three-dimensional and Four-dimensional Generative Reconstruction](code/notebooks/07_3d_4d_generative_reconstruction.ipynb) | Sparse-view SDF interpolation, Conv3D, conditional shape VAE, world mesh, phase/volume/known-motion comparison | [Workflow](images/07_3d_4d_generative_reconstruction.svg) |
| 08 | [Adaptive Acquisition, Data Consistency and Reconstruction Reliability](code/notebooks/08_adaptive_acquisition_reconstruction_reliability.ipynb) | Fixed/uniform/random and observed-state heuristic MRI lines, virtual tiles, 3D plane selection, bounded gradient controller | [Workflow](images/08_adaptive_acquisition_reconstruction_reliability.svg) |

## 3. Main Results

**Pending execution.** No complete notebook, dataset-scale training, clinical experiment or held-out evaluation has been performed for this implementation. The conceptual diagrams do not present numerical results. Focused synthetic software tests are distinct from research evidence and do not establish scanner fidelity or patient generalisation.

## 4. Running and Reviewing the Study

Use Google Colab or VS Code connected to Colab. Open Notebook 01 and continue in the table order. Run repository setup first; if required install the study dependencies once using `%pip install -r computational_imaging_reconstruction/requirements.txt` from the repository root, and restart the kernel when necessary. The established [`setup_colab`](../python_modules/core/colab_setup.py) handles repository path registration and synchronisation. The shared device helper selects PyTorch CPU or CUDA; a GPU is preferable for the neural notebooks (04–07). The compact default experiments are not exhaustive, matched-compute benchmarks. For final runs, pin the reviewed commit and record the environment, seed, configuration and revision; the helper supports deliberate `sync_mode="off"` for a pinned session.

Optional focused tests, independent of notebook execution, from the repository root:

```bash
python -m pytest -q computational_imaging_reconstruction/tests/test_mip07_science.py
```

Only acquire real data through the provider under current applicable terms. Keep any authorised HDF5 data in a permitted runtime location outside tracked outputs; the optional Notebook 02 path performs schema inspection only. Do not place restricted data in the public outputs or ZIPs. For full real-data experiments, separately verify the release, consent/licence, subject identities, measurement metadata, reference definition and split before extending the default protocol.

## 5. Files and Saved Outputs

- [Research methods and evidence](RESEARCH_METHODS_AND_EVIDENCE.md): scientific contracts, methods, limitations and reproducibility.
- [Study source modules](code/src/), [study dependencies](requirements.txt), [focused tests](tests/test_mip07_science.py), [conceptual diagrams](images/).
- [Current output directory](output/): initially empty apart from its Git placeholder. Runtime files have flat stage prefixes `01_` to `08_`; each stage replaces its own files. The notebooks save CSV tables, small synthetic NPZ examples, metadata, plots and lightweight PyTorch weights. They package stage-specific ZIPs with the unchanged shared output helper. Download the printed ZIP path from Colab Contents to durable storage before ending an ephemeral session. Do not upload ZIPs, raw/restricted data or large weights to GitHub. Check the 50,000,000-byte per-file policy and licence before any later output publication.

Learning dependencies are not file dependencies. The current modules implement independent sources for all eight notebooks. Future consumers may use the versioned stage metadata and matching synthetic arrays only if their keys, units, shapes, coordinate frames and observed/estimated status agree. See the [data guide](../data/README.md).

## 6. Interpretation and Scope

An adjoint is not an inverse, a small observed residual does not constrain the null space, and a realistic-looking generated image does not establish patient-specific truth. CT transmission, PET emission, phase, spectral decomposition, image-domain restoration and geometry require distinct physical assumptions. The synthetic single-chamber model is not a four-chamber digital twin; the offline acquisition programme does not control hardware. Clinical reconstruction, calibration, independent lesion validation, actual low-field transfer, high-capacity nonlinear solvers and external generalisation remain outside the current evidence. The repository [MIT code licence](../LICENSE) does not override dataset or model licences.


## Reusable training configuration and resume (refactored)

Stages 04–07 use the shared repository `core.epoch_session` lifecycle via
[`mip07_training.py`](code/src/mip07_training.py). Run the shared data and
split cell, then run the cell for the method you want to review. Each model
cell contains its architecture, training options, figures and any
method-specific evaluation. The comparison cells collect results from the
named methods. The synthetic augmentation classifier uses the conditional
VAE trained earlier in stage 06.

The options in a model cell can be edited directly. For example, stage 04
supports this configuration:

```python
model = RestorationNet(width=24, depth=3, normalization="group", dropout=0.1)
options = training_settings(
    epochs=10, batch=8, lr=0.001, loss="mae",
    metrics=("rmse", "ssim", "psnr"),
    early_stopping={"patience": 4},
    reduce_lr={"factor": 0.5, "patience": 2},
    preview_count=1, preview_figsize=(9, 3),
)
```

Each model has its own configuration: restoration uses image fidelity metrics;
supervised unrolled MRI also measures data residual; SSDU-inspired monitoring
uses only held-out acquired measurements and data residual, never reference
images for development selection. Its masks must split measurements into two
nonempty, disjoint sets. Values outside the indicated sets are excluded from
the model input and held-out loss. Generative models report diagnostics of
diversity, nearest-training distance, intensity and range (not clinical quality
or privacy guarantees), with GAN discriminator and generator objectives
separate. Geometry uses Dice, unobserved voxel error and Brier score. A primary
task metric is always logged in addition to loss. Validation is independent;
the existing held-out test protocol remains in the final evaluation cells.
Every trainable method logs Training and Validation metrics at each epoch
and saves a CSV and a history plot with a shared Epoch label. Prediction
previews show the same Validation examples at the first and last completed
epochs, including the epoch that triggers early stopping. Set
`preview_count=0` to disable those images or change `preview_figsize` and
`history_figsize` to resize the figures. Held-out metrics are reported
separately.

Set `resume_training=True` for a matching method only, keeping the data,
architecture, objective and callback configuration identical. Set a larger
`epochs` total if desired. The resume signature includes the effective batch
size and model settings such as MRI prior scale, equilibrium coefficient,
diffusion steps and VAE KL weight. For earlier latest states whose signatures
have changed, use the producing revision or start a fresh run. Latest
checkpoints preserve model, optimizer(s),
scaler, callback/history and RNG states; retained epoch checkpoints are local
under `MEDICAL_IMAGE_CACHE/mip07_refactored/checkpoints` (default
`/content/medical_image_cache`). This is trusted local, epoch-boundary resume,
not mid-epoch resume; use persistent storage before Colab disconnects. The
selected evaluation weights are separate from the latest state. GAN stores both
optimizers and, like linear exact equilibrium, retains the final fixed-budget
model; early stopping is not appropriate to that original protocol. AMP is
opt-in for supported real-valued loops, not complex MRI/equilibrium or GAN.
Batch normalization in a generative MLP requires batches with more than one
sample; use layer normalization for arbitrary batch sizes.

Stages 01–03 and 08 are numerical/decision algorithms, not neural training:
their editable solver/acquisition parameters and iteration/action traces are
retained. They do not manufacture training epochs or validation selection;
an interrupted classical solver must be restarted. No models, tests or
notebooks were executed during this source refactor; research results remain
pending future execution.

## Notebook run order and dependencies

Read the notebooks in the order below. For an individual notebook, run its shared setup cells first and restore the listed upstream artefacts from the matching run. Each independent model has its own method cell. Comparison cells require all of their named candidates.

| Notebook | Required upstream inputs | Main output or downstream use |
| --- | --- | --- |
| [01. Forward models and inverse problems](code/notebooks/01_forward_models_inverse_problems.ipynb) | None | Operator checks and numerical references |
| [02. Classical iterative MRI reconstruction](code/notebooks/02_classical_iterative_mri_reconstruction.ipynb) | None | MRI reconstructions and solver traces |
| [03. CT, spectral CT and PET reconstruction](code/notebooks/03_ct_spectral_ct_pet_reconstruction.ipynb) | None | Modality-specific reconstructions and reference scores |
| [04. Image restoration and super-resolution](code/notebooks/04_image_restoration_super_resolution.ipynb) | None | Paired held-out restoration and prediction examples |
| [05. Learned, unrolled and equilibrium reconstruction](code/notebooks/05_learned_unrolled_deq_reconstruction.ipynb) | None | Held-out reconstruction metrics and solver traces |
| [06. VAE, GAN, diffusion and flow matching](code/notebooks/06_vae_gan_diffusion_flow_matching.ipynb) | None | Generated samples, downstream evaluation and paired translation Test |
| [07. 3D and 4D generative reconstruction](code/notebooks/07_3d_4d_generative_reconstruction.ipynb) | None | Held-out geometry, temporal and uncertainty evidence |
| [08. Adaptive acquisition and reliability](code/notebooks/08_adaptive_acquisition_reconstruction_reliability.ipynb) | None | Offline acquisition-policy and reliability comparisons |

### Training metrics in held-out reports

Notebooks 04–07 read the model histories for their comparable held-out measurements. The sample-generation reports use fresh draws with a separately labelled condition. The unrolled and equilibrium methods also score the held-out cases with the same acquisition protocol as Validation, including a reserved acquired subset for SSDU. The completion report uses the same case reduction and sampling rule as Validation. Fresh generation draws have no paired reconstruction target.
