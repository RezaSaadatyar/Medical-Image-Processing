# Medical Image Classification: Research Methods and Evidence

This document describes the initial implementation and intended evaluation. The [README](README.md) gives the execution sequence. No experimental results are available yet.

## 1. Research Objective and Scope

Compare a no-image class-prior reference, compact CNN, transfer-learned ResNet-18 and two frozen visual encoders for nine-class colorectal tissue patch classification. Assess whether the practical configured pipelines differ on the publisher cross-centre Test. This is a benchmark study, not clinical diagnosis.

## 2. Data Sources, Cohort and Target Definitions

PathMNIST is based on NCT-CRC-HE-100K and CRC-VAL-HE-7K. Use the official MedMNIST+ 64-pixel RGB archive, downloaded using MedMNIST 3.0.2. Publisher partition counts: 89,996 Train, 10,004 Validation, 7,180 Test. Actual counts will be recorded after acquisition. Each observation is a source patch; labels are read from the official class mapping. Standard arrays do not expose patient identifiers; no patient-level split claim is made. The separate Test source is from another clinical centre.

## 3. Data Preparation and Representations

Keep source split-local indices, RGB images and integer labels. Fixed ImageNet channel normalisation is applied to all models. CNNs use native 64-pixel images and a Train-only horizontal flip. Pretrained transformer encoders use deterministic resizing to 224 pixels; no additional source detail is introduced. No cross-split fitting, oversampling or Test augmentation is used in the primary comparison.

## 4. Experimental Design and Evaluation

Development uses the publisher Train and Validation partitions. Select each trainable model's checkpoint by greatest Validation macro F1 (first epoch if tied). Select the primary candidate using Validation macro F1 with the fixed model order in [config.py](code/src/config.py) as tie break. Retain the selected checkpoint without refitting on Validation. Fit scalar temperatures on Validation logits only. Evaluate all frozen candidates on the publisher Test in Notebook 04; other candidates are descriptive comparisons, not Test-based selection.

Metrics: patch-level accuracy, balanced accuracy, macro F1 over nine classes, macro one-vs-rest AUROC where all classes are present, macro average precision over present classes, negative log likelihood, multiclass Brier score and ten-bin top-label ECE. Per-class metrics use explicit class support. Undefined metrics are not claimed as zero. Test predictions are reconciled against all source patch IDs and labels.

## 5. Methods, Models and Configurations

| Candidate | Configuration |
| --- | --- |
| Class prior | Smoothed Train class frequencies |
| Small CNN | Three conv blocks, AdamW, cross-entropy, 8 epochs, LR 0.001, batch 128 |
| ResNet-18 | ImageNet V1 weights, full fine-tuning, 6 epochs, LR 0.0001, batch 64 |
| ViT-B/16 | ImageNet V1 frozen encoder, linear head, 12 epochs, LR 0.001, head batch 256 |
| DINOv2-S/14 | facebook/dinov2-small frozen encoder, linear head, 12 epochs, LR 0.001, head batch 256 |

Trainable candidates use weight decay 0.0001 and seed 17. Checkpoints preserve the selected weights and recipe. Feature extraction uses batch 32 and the encoder's CLS or pre-head representation. The comparison does not match compute or isolate architecture, initialisation and augmentation. The actual runtime and software versions will be recorded after execution. See [models](code/src/image_models.py) and [training](code/src/training.py).

## 6. Results and Comparative Analysis

No development or Test result has yet been produced. The numerical tables will be populated by the notebooks and interpreted only after verification.

## 7. Robustness, Uncertainty and Additional Analyses

The implemented plan compares raw and Validation-temperature-scaled Test probabilities and reports reliability plots. Two deterministic artificial perturbations (brightness multiplier 0.65 and source Gaussian blur radius 1.5) are applied to the selected model. These measure bounded sensitivity, not clinical robustness. Patient-cluster uncertainty cannot be estimated from standard patch indices alone; a naive patch bootstrap would not provide patient-level confidence intervals. No formal superiority claim is planned from one training seed.

## 8. Current Outputs and Reproducibility

Notebook 01 records development class support and protocol; 02 and 03 save Validation predictions, metrics and histories; 04 saves model selection, Test predictions, metrics, per-class metrics, calibration plots, errors and perturbation metrics. Each rerun replaces that stage's named current outputs. Raw images and model weights remain outside Git in the Colab cache. The reader can reacquire the source or restore trained checkpoints. No independent reproduction or full Colab execution has yet been performed.

## 9. Discussion, Limitations and Future Work

Interpret comparisons after execution. The main limits are patch-level rather than patient-level evidence, differing pretrained resources and optimisation budgets, a single seed, and the absence of prospective evaluation. A frozen DINOv2 representation is not proof of medical reasoning; any future fine-tuning or additional dataset should answer a separate, justified question.

Sources: [MedMNIST+ official dataset](https://doi.org/10.5281/zenodo.10519652), [MedMNIST v2 paper](https://doi.org/10.1038/s41597-022-01721-8), [original colorectal histology dataset study](https://doi.org/10.1371/journal.pmed.1002730), [DINOv2](https://github.com/facebookresearch/dinov2), [Torchvision models](https://pytorch.org/vision/stable/models.html). PathMNIST is distributed under CC BY 4.0; repository code licensing does not replace dataset or pretrained-weight terms.
