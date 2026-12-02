# Computational Imaging, Reconstruction & Generative AI

**MIP07 | Blueprint V9 | Status: planned; Stage B scaffold only.**

Study acquisition-specific image formation and inverse problems, progressing from verified classical operators to learning-based and generative reconstruction and bounded adaptive acquisition.

No scientific notebook, experiment or result has been produced for this study.

## 1. Dataset and Experimental Protocol

Known synthetic phantoms and acquisition-specific measured or simulated data with matched reference images; candidate fastMRI, CT, spectral CT and PET sources are subject to release, access, licence and measurement verification. Different modalities require separate operators and protocols.

Compare classical and iterative reconstructions with learned priors under compatible measurements, references and splits. Evaluate physical measurement residuals, image fidelity, structural and lesion preservation, convergence, uncertainty and risk-cost trade-offs; assess synthesis and adaptive acquisition separately.

## 2. Experimental Programme

The approved notebook sequence is listed below. Paths are planned, not executable links.

| Stage | Scientific title | Planned notebook path |
| --- | --- | --- |
| MIP07.01 | Imaging Operators, Forward Models and Inverse Problems | `code/notebooks/01_forward_models_inverse_problems.ipynb` |
| MIP07.02 | Classical and Iterative MRI Reconstruction | `code/notebooks/02_classical_iterative_mri_reconstruction.ipynb` |
| MIP07.03 | CT, Spectral CT and PET Reconstruction | `code/notebooks/03_ct_spectral_ct_pet_reconstruction.ipynb` |
| MIP07.04 | Denoising, Restoration and Super-resolution | `code/notebooks/04_image_restoration_super_resolution.ipynb` |
| MIP07.05 | Learning-based Reconstruction, Unrolled Networks and Deep Equilibrium Models | `code/notebooks/05_learned_unrolled_deq_reconstruction.ipynb` |
| MIP07.06 | Generative Imaging, VAE, GAN, Diffusion and Flow Matching | `code/notebooks/06_vae_gan_diffusion_flow_matching.ipynb` |
| MIP07.07 | Three-dimensional and Four-dimensional Generative Reconstruction | `code/notebooks/07_3d_4d_generative_reconstruction.ipynb` |
| MIP07.08 | Adaptive Acquisition, Data Consistency and Reconstruction Reliability | `code/notebooks/08_adaptive_acquisition_reconstruction_reliability.ipynb` |

## 3. Main Results

No results are available; the experiments have not been implemented or executed.

## 4. Running and Reviewing the Study

Begin with [Medical Imaging Foundations](../medical_imaging_foundations/README.md). Future notebooks target Colab or VS Code attached to Colab, using the shared [core utilities](../python_modules/core/). Use only task-specific dependencies when implementation is authorised; PyTorch is the exclusive new deep learning framework. No execution command is provided before implementation.

## 5. Files and Saved Outputs

- [Research methods and evidence](RESEARCH_METHODS_AND_EVIDENCE.md): planned scientific design and limitations.
- `code/notebooks/` and `code/src/`: planned notebooks and study code.
- `images/` and `output/`: curated figures and stage-owned outputs when available; none generated yet.
- `tests/`: future study-specific checks.

Use flat, stage-prefixed restorable output files; keep restricted or large artefacts in permitted caches. See the [data guide](../data/README.md) for historical inventory, acquisition and publication policy and the [repository overview](../README.md) for current policy.

## 6. Interpretation and Scope

Appearance alone cannot demonstrate physical fidelity or clinical validity. Sparse-view geometry and temporal reconstruction require matched reference geometry and motion; simulated acquisition is not clinical deployment. No clinical validation or generalisation claim is made. Dataset licences and model licences are separate from the repository's [code licence](../LICENSE).
