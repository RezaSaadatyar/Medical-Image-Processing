# Computational Imaging, Reconstruction & Generative AI

**MIP07 | Blueprint V9 | Verified synthetic CPU workflow**

This educational research study follows medical imaging from discrete measurement operators and inverse problems to classical MRI/CT/PET reconstruction, restoration, learned and generative methods, sparse-view 3D+t geometry and bounded offline adaptive acquisition. The default programme uses controlled synthetic references. Independent modality and task branches have distinct operators, targets, evaluation protocols and scientific limitations.

![Conceptual MIP07 study workflow](images/study_overview.svg)

## 1. Dataset and Experimental Protocol

Known ellipse phantoms, inserted structures, synthetic Cartesian coil data, attenuation and emission projection models, paired degraded images, periodic 3D chamber masks and simulated acquisition states are generated at runtime. These are **synthetic teaching experiments**, not measured patients or clinical scanner data. Data-dependent models split independent synthetic objects before creating masks, degradation or views; Validation selects checkpoints where used, and Test is reserved for reference comparison. Classical known-reference demonstrations are separate from trained-model studies.

The [NYU fastMRI](https://fastmri.med.nyu.edu/) data-sharing agreement governs access and redistribution. [M4Raw](https://doi.org/10.1038/s41597-023-02181-4) is a candidate for actual low-field MRI. [ACDC](https://www.creatis.insa-lyon.fr/Challenge/acdc/databases.html), [M&Ms](https://www.ub.edu/mnms/) and [CAMUS](https://www.creatis.insa-lyon.fr/Challenge/camus/databases.html) are candidate component geometry datasets, not a verified matched sparse/dense 4D cohort. [CAMELYON16](https://camelyon16.grand-challenge.org/Data/) is a candidate for future virtual multiscale microscopy. No real dataset is required or automatically downloaded by the default experiments. See [methods](RESEARCH_METHODS_AND_EVIDENCE.md) for source-specific boundaries and acquisition guidance.

## 2. Experimental Programme

Run in the approved learning order below. Stages use separate synthetic protocols and shared scientific modules; none needs an ungenerated output from another study. Each stage produces its own numerical results and any applicable checkpoints.

| Stage | Notebook | Implemented teaching methods | Main conceptual SVG |
| --- | --- | --- | --- |
| 01 | [Imaging Operators, Forward Models and Inverse Problems](code/notebooks/01_forward_models_inverse_problems.ipynb) | Real/complex adjoints, nonlinear Poisson gradient, SVD/null space, ISTA, L2 and TV, mismatch | [Workflow](images/01_forward_models_inverse_problems.svg) |
| 02 | [Classical and Iterative MRI Reconstruction](code/notebooks/02_classical_iterative_mri_reconstruction.ipynb) | Centred FFT, single/multi-coil encoding, RSS display, SENSE CG, TV FISTA, Haar ISTA | [Workflow](images/02_classical_iterative_mri_reconstruction.svg) |
| 03 | [CT, Spectral CT and PET Reconstruction](code/notebooks/03_ct_spectral_ct_pet_reconstruction.ipynb) | Matched discrete projection, FBP, SIRT, transmission count noise, spectral basis, relative phase, emission MLEM | [Workflow](images/03_ct_spectral_ct_pet_reconstruction.svg) |
| 04 | [Denoising, Restoration and Super-resolution](code/notebooks/04_image_restoration_super_resolution.ipynb) | Gaussian/Poisson/Rician degradation, filters, TV/Haar, Wiener, bicubic and residual encoder–decoder | [Workflow](images/04_image_restoration_super_resolution.svg) · [Residual restoration encoder–decoder](images/04_residual_restoration_architecture.svg) |
| 05 | [Learning-based Reconstruction, Unrolled Networks and Deep Equilibrium Models](code/notebooks/05_learned_unrolled_deq_reconstruction.ipynb) | Classical CG, image CNN, finite unrolling, acquired-only SSDU-inspired loss, PnP, linear/nonlinear equilibrium, exact Gaussian posterior | [Workflow](images/05_learned_unrolled_deq_reconstruction.svg) · [Learned MRI reconstruction](images/05_unrolled_equilibrium_architectures.svg) |
| 06 | [Generative Imaging, VAE, GAN, Diffusion and Flow Matching](code/notebooks/06_vae_gan_diffusion_flow_matching.ipynb) | Lightweight conditional VAE/GAN/DDPM/flow, unconditional VAE, paired contrast translation, synthetic downstream diagnostic | [Workflow](images/06_vae_gan_diffusion_flow_matching.svg) · [Conditional image generators](images/06_generative_model_architectures.svg) · [Conditional diffusion and rectified flow](images/06_diffusion_flow_architectures.svg) |
| 07 | [Three-dimensional and Four-dimensional Generative Reconstruction](code/notebooks/07_3d_4d_generative_reconstruction.ipynb) | Sparse-view SDF interpolation, Conv3D, conditional shape VAE, world mesh, phase/volume/known-motion comparison | [Workflow](images/07_3d_4d_generative_reconstruction.svg) · [Observed-voxel-preserving shape completion](images/07_shape_completion_architectures.svg) |
| 08 | [Adaptive Acquisition, Data Consistency and Reconstruction Reliability](code/notebooks/08_adaptive_acquisition_reconstruction_reliability.ipynb) | Uniform/random and observed-energy MRI line selection, zero-fill and TV reconstruction, virtual tiles, 3D planes and a bounded solver | [Workflow](images/08_adaptive_acquisition_reconstruction_reliability.svg) |

## 3. Main Results

All eight default notebooks ran on CPU with synthetic observations. The published tables preserve evaluation conditions and independent case identifiers.

| Stage | Result from the recorded run |
|---|---|
| 01 | The largest relative adjoint error across blur, MRI and CT was $3.38 \times 10^{-15}$. TV gave image RMSE 0.0284 on the blur example. |
| 02 | At nominal acceleration 4, TV gave mean magnitude RMSE 0.0100 and a withheld-coefficient residual of 0.159 across four Test objects. |
| 03 | On the full-angle CT phantom, FBP and SIRT gave attenuation RMSE of 0.000861 and 0.000695 mm⁻¹. Their limited-angle errors were higher. |
| 04 | On the matched degradation, residual CNN, bicubic and NLM gave mean RMSE of 0.0609, 0.0618 and 0.0588 across ten Test objects. |
| 05 | With matched coils, SENSE CG and supervised unrolling gave mean SSIM of 0.846 and 0.846. Their withheld-coefficient residuals were 0.658 and 0.629. |
| 06 | Synthetic augmentation left balanced accuracy at 1.00 on this contrast task. For paired translation, learned and identity predictions gave mean RMSE of 0.0530 and 0.1353. |
| 07 | Sparse-view interpolation reached mean Dice 0.916 versus 0.522 for both neural methods. All methods preserved the observed voxels. |
| 08 | At 16 clean MRI rows, the adaptive policy gave mean RMSE of 0.0426 with zero-fill and 0.0178 with TV. The random policy gave a lower withheld-coefficient residual with TV at the same budget. |

![Mean synthetic reconstruction error at three equal acquisition budgets for zero-filled and TV reconstruction](output/recorded_synthetic/08_mri_risk_cost.png)

[Recorded synthetic tables and figures](output/recorded_synthetic/) · [Methods and interpretation](RESEARCH_METHODS_AND_EVIDENCE.md#6-results-and-comparative-analysis).

## 4. Running and Reviewing the Study

Local kernels save ordinary files in `output/` without creating a ZIP. Colab uses temporary storage and exports one ZIP per notebook to `/content`. See [output locations and recovery](../NOTEBOOK_GUIDE.md#where-outputs-go).

Use Google Colab or VS Code connected to Colab. Open Notebook 01 and continue in the table order. Run repository setup first; if required install the study dependencies once using `%pip install -r computational_imaging_reconstruction/requirements.txt` from the repository root, and restart the kernel when necessary. The established [`setup_environment`](../python_modules/core/environment_setup.py) handles repository path registration and synchronisation. The shared device helper selects PyTorch CPU or CUDA; a GPU is preferable for the neural notebooks (04–07). The compact default experiments are not exhaustive, matched-compute benchmarks. For final runs, pin the reviewed commit and record the environment, seed, configuration and revision; the helper supports deliberate `sync_mode="off"` for a pinned session.

The focused suite passed 19 tests. Run it from the repository root.

```bash
python -m pytest -q computational_imaging_reconstruction/tests/test_mip07_science.py
```

The default run used Python 3.12, CPU PyTorch 2.15.0 and a local checkout with the shared Colab setup pointed at local storage. Hosted Colab and CUDA remain unverified. A generated HDF5 fixture exercised the optional fastMRI schema inspection. Real-source performance remains unevaluated.

The neural cells in stages 04–07 expose the model, Adam optimiser, objective, metric and callback settings. The GAN and linear equilibrium report the final budgeted epoch. Other neural comparisons use the Validation-selected state. For a trusted compatible epoch checkpoint, set `resume_training=True` and specify the total target epoch count. Fresh-session resume was checked for the restoration network and both GAN optimisers.

To repeat the Stage 06 augmentation comparison in a fresh runtime, upload the Stage 06 ZIP to `/content`. Enable `restore_augmentation` in the setup cell before any current Stage 06 outputs are generated. Run the shared inputs and the two downstream evaluation cells, then compare their scores. The restored artefact contains Training-only generated draws.

Acquire real data through the provider under current applicable terms. Keep any authorised HDF5 data in a permitted runtime location outside tracked outputs; the optional Notebook 02 path performs schema inspection only. Do not place restricted data in the public outputs or ZIPs. For full real-data experiments, separately verify the release, consent/licence, subject identities, measurement metadata, reference definition and split before extending the default protocol.

## 5. Files and Saved Outputs

- [Research methods and evidence](RESEARCH_METHODS_AND_EVIDENCE.md) covers scientific contracts, methods and reproducibility.
- [Study adapters](code/src/), [reconstruction models](../python_modules/models/reconstruction.py), [generative models](../python_modules/models/generative_imaging.py), [dependencies](requirements.txt), [tests](tests/test_mip07_science.py) and [conceptual diagrams](images/).
- [Current output directory](output/) uses flat prefixes `01_` to `08_`. Each stage replaces its own runtime files. The nested recorded evidence is excluded from stage ZIPs. The notebooks save CSV tables, small synthetic NPZ examples, metadata, plots and lightweight PyTorch weights. In Colab the shared helper packages each stage separately. Download the printed ZIP path from Colab Contents to durable storage before ending an ephemeral session. Do not upload ZIPs, raw/restricted data or large weights to GitHub. Check the 50,000,000-byte per-file policy and licence before any later output publication.

Learning dependencies are not file dependencies. The current modules implement independent sources for all eight notebooks. Future consumers may use the versioned stage metadata and matching synthetic arrays only if their keys, units, shapes, coordinate frames and observed/estimated status agree. See the [data guide](../data/README.md).

## 6. Interpretation and Scope

An adjoint is not an inverse, a small observed residual does not constrain the null space, and a realistic-looking generated image does not establish patient-specific truth. CT transmission, PET emission, phase, spectral decomposition, image-domain restoration and geometry require distinct physical assumptions. The synthetic single-chamber model is not a four-chamber digital twin; the offline acquisition programme does not control hardware. Clinical reconstruction, calibration, independent lesion validation, actual low-field transfer, high-capacity nonlinear solvers and external generalisation remain outside the current evidence. The repository [MIT code licence](../LICENSE) does not override dataset or model licences.
