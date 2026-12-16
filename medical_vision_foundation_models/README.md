# Medical Vision Foundation Models

![Medical vision representation, adaptation and prompting workflow](images/study_overview.svg)

**MIP11 | Medical Image Processing, Blueprint V9**

All six default workflows ran on CPU. The local representation pipeline also ran on the released OrganAMNIST and OrganCMNIST crops. The [research methods and evidence](RESEARCH_METHODS_AND_EVIDENCE.md) document records the experimental design and results.

## 1. Dataset and Experimental Protocol

The default image source contains three synthetic ellipse classes. Independent 2D and 3D phantoms provide masks for the prompt experiments. The OrganAMNIST experiment uses the public dataset's prescribed image partitions and caps Training at 64 crops per class. OrganCMNIST supplies a coronal comparison from the same dataset family. Split-local IDs and exact decoded-image checks support the audit. The inputs are 8-bit crops, and patient-level linkage is unavailable. PathMNIST at 64 pixels is reserved for the separate optional tissue protocol. [MedMNIST dataset and terms](https://medmnist.com/).

## 2. Experimental Programme

| Stage | Notebook | Main comparison and output |
| --- | --- | --- |
| MIP11.01 | [Visual Representation Learning and Self-supervised Foundations](code/notebooks/01_visual_representation_learning_self_supervised_foundations.ipynb) | Random, supervised and denoising CNN features, linear probe and retrieval · [Architecture](images/01_shared_cnn_encoder.svg) |
| MIP11.02 | [Vision Transformers and Masked Image Modelling](code/notebooks/02_vision_transformers_masked_image_modelling.ipynb) | Tiny MAE reconstruction versus the mean visible patch baseline, with a reusable checkpoint · [Architecture](images/02_tiny_mae_architecture.svg) |
| MIP11.03 | [Contrastive and Distillation-based Visual Representation Learning](code/notebooks/03_contrastive_distillation_visual_representation_learning.ipynb) | NT-Xent, EMA teacher, collapse diagnostics and optional frozen DINOv2 · [Architecture](images/03_contrastive_teacher_architectures.svg) |
| MIP11.04 | [Medical Foundation Models and Parameter-efficient Adaptation](code/notebooks/04_medical_foundation_models_parameter_efficient_adaptation.ipynb) | Frozen, LoRA, last-block and full-encoder modes, parameter counts and adapter export · [Architecture](images/04_lora_projection_architecture.svg) |
| MIP11.05 | [Promptable Segmentation and Two-dimensional/Three-dimensional Foundation Models](code/notebooks/05_promptable_segmentation_2d_3d_foundation_models.ipynb) | Spatial phantoms, a matched point-sign control, structured tokens and optional official SAM · [Architecture](images/05_prompt_decoder_architectures.svg) |
| MIP11.06 | [Few-shot Learning, Transferability and Foundation Model Benchmarking](code/notebooks/06_few_shot_transferability_foundation_model_benchmarking.ipynb) | Nested label budgets, frozen Test readout, view comparison and image-feature export |

## 3. Main Results

| Experiment | Recorded result |
| --- | --- |
| Masked reconstruction | Validation masked MSE was 0.0413 for the tiny MAE and 0.0522 for the visible-patch mean on 72 ellipses. It was 0.0674 and 0.0730 respectively on 6,491 OrganAMNIST Validation crops. |
| Efficient adaptation | On ellipses, LoRA used 1,683 trainable parameters including its head, versus 42,867 for full encoder adaptation. Their short trained heads had macro F1 near 0.17. Refitted linear probes scored 1.000 and 0.986 respectively. |
| Prompt sensitivity | Exchanging positive and negative point labels at the same locations reduced mean target Dice by 0.903 in 2D and 0.857 in 3D, using ten paired Test phantoms per dimension. |
| Public crop transfer | The Validation-selected random CNN readout reached macro F1 of 0.664 on 17,778 axial crops and 0.540 on 8,216 coronal crops. Both evaluations used the frozen encoder and the same Training readout. |
| Public DINOv2 adaptation | Validation macro F1 was 0.597 for the frozen head, 0.791 for LoRA and 0.972 for the last-block update on the ellipse fixture. |
| Synthetic shift | The selected contrastive readout reached clean Test macro F1 1.000, falling to 0.167 under the declared contrast-and-noise perturbation. The intensity-only control reached Validation macro F1 1.000. |

![Validation F1 and trainable parameter counts for tiny-MAE adaptation](output/recorded_synthetic/04_accuracy_cost.png)

[Recorded synthetic results](output/recorded_synthetic/) · [Public crop benchmark aggregates](output/recorded_medmnist/) · [Public checkpoint checks](output/recorded_pretrained/).

## 4. Running and Reviewing the Study

Local kernels save ordinary files in `output/` without creating a ZIP. Colab uses temporary storage and exports one ZIP per notebook to `/content`. See [output locations and recovery](../NOTEBOOK_GUIDE.md#where-outputs-go).

Open [Notebook 01 in Colab](https://colab.research.google.com/github/RezaSaadatyar/Medical-Image-Processing/blob/main/medical_vision_foundation_models/code/notebooks/01_visual_representation_learning_self_supervised_foundations.ipynb) and use the compatible [study requirements](requirements.txt). Keep the complete stage ZIPs for each source and restore compatible inputs in a new session. The reference run used Python 3.12 and CPU PyTorch 2.15.0.

| Consumer | Required input |
| --- | --- |
| 02 and 03 | Stage 01 manifest and source metadata |
| 04 | Stage 01 files and the Stage 02 tiny MAE checkpoint, architecture and Training feature bank |
| 05 | Independent synthetic datasets. Optional SAM takes the supplied phantom or one permitted image/mask pair. |
| 06 | Stage 01–04 banks and source compatibility records, plus the Validation-selected checkpoint |

For OrganAMNIST, set `CONFIG["source"]` to `"organamnist"` in Notebook 01 and run 01–04 and 06. Set `MIP11_DATA_CACHE` to a persistent compatible cache directory if needed. Stage 06 also runs the held-out coronal comparison. Stage 05 uses its own prompt protocol.

Optional MAE, DINOv2 and SAM expose explicit checkpoint revisions. The published CPU checks used weights with verified SHA-256 digests and Transformers 4.48.3. The UNI branch requires a permitted local checkpoint and recorded revision. See [training and checkpoint recovery](RESEARCH_METHODS_AND_EVIDENCE.md#training-and-recovery).

## 5. Files and Saved Outputs

- [Scientific methods and evidence](RESEARCH_METHODS_AND_EVIDENCE.md), [source modules](code/src/), [test suite](code/tests/) and [stage figures](images/).
- [Recorded evidence](output/) sits in nested directories outside the flat, stage-prefixed runtime output contract.
- Runtime artifacts include selected checkpoints, ordered feature banks, prediction ledgers, a LoRA adapter with its exact base lineage and a versioned image-feature schema.
- Run the focused checks with `python -m pytest -q medical_vision_foundation_models/code/tests`.

## 6. Interpretation and Scope

The public crop benchmark addresses image-level category recognition. The coronal comparison shares source lineage with the axial protocol and may share subjects. Synthetic masks and oracle inputs measure only the declared conditional spatial task. The feature schema carries unknown patient and study links, acquisition time and calibration as missing. Tissue-specific processing belongs to MIP10 and genuine multimodal fusion belongs to MMAI.
