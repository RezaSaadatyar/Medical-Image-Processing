# Medical Image Segmentation

**MIP03 · Spatial prediction, anatomical masks and reliability**

This study provides seven interconnected teaching and research notebooks following Blueprint V9. It progresses from image-derived masks to convolutional and transformer segmentation, then separates object-instance and annotation-budget questions from semantic organ segmentation. The final notebook evaluates frozen candidates on a common held-out case protocol.

![MIP03 conceptual overview](images/study_overview.svg)

## 1. Dataset and Experimental Protocol

The primary semantic experiment downloads the labelled training cases of [Medical Segmentation Decathlon Task09 Spleen](https://medicaldecathlon.com/) using MONAI after checking access and reuse terms ([AWS dataset registry](https://registry.opendata.aws/msd/)). It uses a common 64 × 128 × 128 working grid and a fixed CT window. Physical metrics require verified millimetre units and orthogonal affine geometry. Challenge Test labels are not used; source-volume case separation is not independently verified patient separation.

MIP03.01 defines deterministic, disjoint Train/Validation/Test assignments before slice or patch extraction (approximately 60/20/20 groups). Exact decoded canonical MSD image content is grouped before partitioning; patient linkage remains unverified. Training uses Train only, and checkpoint, threshold and candidate choices use Validation. MIP03.07 uses the reserved Test cases. MIP03.06 uses an independent real microscopy-field protocol with [BBBC038v1](https://bbbc.broadinstitute.org/BBBC038) (CC0), with field-level rather than patient-level independence. These tasks must not be pooled.

## 2. Experimental Programme

| Stage | Notebook | Scientific scope | Open |
| --- | --- | --- | --- |
| MIP03.01 | [Segmentation Foundations, Annotation and Classical Methods](code/notebooks/01_segmentation_foundations_and_classical_methods.ipynb) | Geometry, annotations, classical masks and fixed case protocol | [Colab](https://colab.research.google.com/github/RezaSaadatyar/Medical-Image-Processing/blob/main/medical_image_segmentation/code/notebooks/01_segmentation_foundations_and_classical_methods.ipynb) |
| MIP03.02 | [Encoder–Decoder and U-Net Foundations](code/notebooks/02_encoder_decoder_and_unet_foundations.ipynb) | FCN, U-Net, skip ablation and region objectives | [Colab](https://colab.research.google.com/github/RezaSaadatyar/Medical-Image-Processing/blob/main/medical_image_segmentation/code/notebooks/02_encoder_decoder_and_unet_foundations.ipynb) |
| MIP03.03 | [Advanced CNN, Residual and Attention Segmentation](code/notebooks/03_advanced_cnn_residual_and_attention_segmentation.ipynb) | Nested skips, residuals, attention, SE and multiscale context | [Colab](https://colab.research.google.com/github/RezaSaadatyar/Medical-Image-Processing/blob/main/medical_image_segmentation/code/notebooks/03_advanced_cnn_residual_and_attention_segmentation.ipynb) |
| MIP03.04 | [Two-dimensional, 2.5D and 3D Segmentation](code/notebooks/04_two_dimensional_25d_and_3d_segmentation.ipynb) | Adjacent slices, volumes, patches and optional nnU-Net v2 | [Colab](https://colab.research.google.com/github/RezaSaadatyar/Medical-Image-Processing/blob/main/medical_image_segmentation/code/notebooks/04_two_dimensional_25d_and_3d_segmentation.ipynb) |
| MIP03.05 | [Transformer and Hybrid Segmentation](code/notebooks/05_transformer_and_hybrid_segmentation.ipynb) | UNETR, Swin UNETR, compact CNN–Transformer and CNN reference | [Colab](https://colab.research.google.com/github/RezaSaadatyar/Medical-Image-Processing/blob/main/medical_image_segmentation/code/notebooks/05_transformer_and_hybrid_segmentation.ipynb) |
| MIP03.06 | [Instance, Weakly Supervised and Label-efficient Segmentation](code/notebooks/06_instance_weakly_supervised_and_label_efficient_segmentation.ipynb) | Independent microscopy fields, instance matching, weak labels and acquisition budgets | [Colab](https://colab.research.google.com/github/RezaSaadatyar/Medical-Image-Processing/blob/main/medical_image_segmentation/code/notebooks/06_instance_weakly_supervised_and_label_efficient_segmentation.ipynb) |
| MIP03.07 | [Advanced Losses, Reliability and Comparative Evaluation](code/notebooks/07_advanced_losses_reliability_and_comparative_evaluation.ipynb) | Advanced objectives, frozen held-out evaluation, calibration, failure analysis and QC | [Colab](https://colab.research.google.com/github/RezaSaadatyar/Medical-Image-Processing/blob/main/medical_image_segmentation/code/notebooks/07_advanced_losses_reliability_and_comparative_evaluation.ipynb) |

See [Research methods and evidence](RESEARCH_METHODS_AND_EVIDENCE.md) for definitions, configuration, comparison safeguards and limitations. The eight SVGs in [images](images/) are conceptual teaching diagrams, not experimental findings.

## 3. Main Results

**Status: initial implementation; experimental execution pending.** No training curves, Dice scores, clinical performance, statistical conclusions or new dataset outputs are reported. Results must be generated by running the notebooks and reviewed against the fixed case/field protocol. The original Keras [documentation](ORIGINAL_README.md), [notebooks and functions](../Code/), [illustrations](../Image/) and [training logs](../Results/) are preserved as historical evidence; they are not V9 results. The former standalone volumetric methods are consolidated into MIP03.01, 04, 05 and 07; the existing V9 models and protocol are retained.

## 4. Running and Reviewing the Study

Start with [MIP03.01 in Colab](https://colab.research.google.com/github/RezaSaadatyar/Medical-Image-Processing/blob/main/medical_image_segmentation/code/notebooks/01_segmentation_foundations_and_classical_methods.ipynb). Use a CPU for classical and native-geometry operations that require it; select a compatible CUDA runtime for neural training and inference. The existing shared device helper is reused. Run 01–07 in the displayed order for learning. Stage 06 is scientifically independent and can be run separately. Notebook setup reuses the shared core modules and installs missing study-specific dependencies. See [requirements](requirements.txt) and the [repository data guide](../data/README.md).

Choose the semantic PROFILE in notebook 01 before any downstream training. Keep the same profile and split for 02–05 and 07. MSD is the default experiment and requires verified source metadata, access, adequate memory and compute. The synthetic profile is reserved for explicit numerical checks or smoke tests, not the main comparison. Do not combine profiles, or mix stale stage files and weights. Preserve permitted previous artefacts outside the current output directory before starting a different profile, and regenerate affected stages. In notebook 06, INSTANCE_PROFILE defaults to BBBC038v1 and is independent of the organ profile. All labelled stage-1 fields are used by default; exact decoded grayscale image groups remain in one partition. The 128 × 128 working grid may lose small instances or distort their shape; the resulting scores are not native-resolution evidence. Optional official Cellpose 3 and nnU-Net v2 routes are disabled by default and require compatible dependencies; StarDist's official TensorFlow implementation is not installed. The radial PyTorch teaching method is not official StarDist.

For a fresh Colab session, restore the required stage ZIP files or regenerate their producer notebooks. Stage 07 also requires the actual checkpoint files from stages 02–05, not merely their configuration JSON. Retain these in authorised local or persistent storage and restore them to the same cache path. Synthetic source volumes can be regenerated deterministically. Real datasets and derived masks must be handled according to the source's permissions. Do not publish raw data, masks containing restricted information, or model weights automatically.

Run focused automated checks from the repository root with `python -m pytest medical_image_segmentation/tests -q` after installing compatible dependencies. Optional-library tests skip when the dependency is absent. A successful test suite is not evidence of clinical validity or completion of the notebook experiments.

## 5. Files and Saved Outputs

| Location | Purpose |
| --- | --- |
| [code/notebooks](code/notebooks/) | Seven executable teaching notebooks |
| [code/src](code/src/) | Shared study-specific data, classical, models, losses, training, instance, optional nnU-Net and reliability utilities |
| [images](images/) | Study overview and seven stage diagrams |
| [tests](tests/) | Focused synthetic regression checks |
| [output](output/) | Current stage-prefixed tables, protocol/configuration JSON and figures after execution |

The stage ZIP contains flat, stage-prefixed output files for hand-off. Key inputs are 01_case_manifest.csv, 01_protocol.json, 01_classical_validation_metrics.csv and 02–05_model_config.json. Checkpoints, cached volumes, validation masks and QC mask arrays reside under the ignored local data/processed/mip03/<profile>/ hierarchy, outside stage ZIPs. The output directory is intentionally empty of generated results before execution.

## 6. Interpretation and Scope

The intended comparisons use aligned working-grid targets and case-level statistics. Undefined empty-mask metrics remain undefined; report denominators and counts. Working-grid distances remain the primary comparison. The MSD route also reports secondary native-grid overlap, surface and volume errors and a Validation reference-mask round-trip diagnostic; these do not restore information lost through resampling. Exact-image groups are kept disjoint and used for paired bootstrap intervals. Held-out inference duration and CUDA peak allocated memory are measured separately from native reprojection and scoring. Architectural variants are compact pedagogical implementations, not exact reproductions of all published configurations. Compute matching is an approximation. Simulated annotation perturbations, weak labels, entropy-based acquisition and contrast/noise stress do not establish inter-reader variability, annotation time savings or external-site generalisation. Organ masks are not lesion-instance truth. Promptable foundation-model experiments are linked to MIP11 rather than assumed executed here. No clinical deployment, prospective validation or model superiority is claimed.

The repository code licence does not supersede dataset or pretrained-weight terms. Verify each source before use, publication or cloud transfer.
