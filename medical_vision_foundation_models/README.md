# Medical Vision Foundation Models

![Study overview](images/study_overview.svg)

An educational and research programme for reusable image representations, self-supervised objectives, label-efficient adaptation and independent spatial prompting. Initial code prepared; full Colab execution and empirical evaluation pending.

## 1. Dataset and Experimental Protocol

The default is an explicitly synthetic phantom. Optional OrganAMNIST and OrganCMNIST use official MedMNIST partitions, split-local IDs, decoded-image duplicate checks and CT crop labels; 8-bit intensities are not HU. PathMNIST at 64 pixels is a distinct tissue experiment. Patient and donor independence are not certified from these thumbnails. [MedMNIST](https://github.com/MedMNIST/MedMNIST) provides data under CC BY 4.0 for these subsets. No data or checkpoints are distributed here. Specialist model access and derivative terms must be respected.

## 2. Experimental Programme

| Stage | Notebook |
|---|---|
| MIP11.01 | [Visual Representation Learning and Self-supervised Foundations](code/notebooks/01_visual_representation_learning_self_supervised_foundations.ipynb) |
| MIP11.02 | [Vision Transformers and Masked Image Modelling](code/notebooks/02_vision_transformers_masked_image_modelling.ipynb) |
| MIP11.03 | [Contrastive and Distillation-based Visual Representation Learning](code/notebooks/03_contrastive_distillation_visual_representation_learning.ipynb) |
| MIP11.04 | [Medical Foundation Models and Parameter-efficient Adaptation](code/notebooks/04_medical_foundation_models_parameter_efficient_adaptation.ipynb) |
| MIP11.05 | [Promptable Segmentation and Two-dimensional/Three-dimensional Foundation Models](code/notebooks/05_promptable_segmentation_2d_3d_foundation_models.ipynb) |
| MIP11.06 | [Few-shot Learning, Transferability and Foundation Model Benchmarking](code/notebooks/06_few_shot_transferability_foundation_model_benchmarking.ipynb) |

## 3. Main Results

Pending execution. No empirical metrics or clinical results are asserted.

## 4. Running and Reviewing the Study

Open Notebook 01 in Colab; install only missing compatible study requirements. Run 01–06 in order. Stages 02–04 reuse the fixed manifest, 04 uses the tiny MAE checkpoint and 06 consumes the feature banks and selected checkpoint. Stage 05 is independent. The default small teaching models do not require gated weights. Optional checkpoint experiments require lawful access and the indicated switches. To use the medical organ benchmark, set SOURCE to organamnist in Notebook 01 and regenerate the dependent stages. Keep each stage ZIP from the shared output helper; upload the corresponding ZIP to /content on a new runtime when required. Do not mix partial current files with restored archives. Optional pretrained adaptation weights are held in a separate local cache; keep them only as the applicable terms permit.

## 5. Files and Saved Outputs

[Scientific methods and evidence](RESEARCH_METHODS_AND_EVIDENCE.md), [source](code/src/), [offline tests](code/tests/), [requirements](requirements.txt), [figures](images/). Runtime outputs in output/ are stage-prefixed and replaced on rerun. They include manifest, embeddings with ordered IDs, local checkpoints, validation comparisons, spatial masks, label draws, selected configuration and feature export schema. Restricted artefacts remain local.

## 6. Interpretation and Scope

Synthetic examples are not clinical evidence. Model and processor revisions, different pretraining corpora, unknown contamination, image-level grouping, proxy transfer, prompt source and task-specific targets constrain conclusions. The MIP11 image-side export is not a diagnosis or multimodal alignment; MIP10 owns tissue-specific processing and MMAI owns genuine non-image fusion.
