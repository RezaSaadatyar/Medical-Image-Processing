# Medical vision foundation models: research methods and evidence

The [study README](README.md) lists the programme, execution order and recorded evidence. The default synthetic studies and public crop experiments use separate reference tasks and were executed on CPU.

## 1. Research Objective and Scope

Measure what small image encoders retain about image categories and how the selected readouts respond to changed input conditions. Compare masked, contrastive and distillation objectives and the parameter cost of adaptation. In a separate experiment, evaluate conditional masks and perturb the supplied spatial clues.

## 2. Data Sources, Cohort and Target Definitions

The synthetic generator supplied 192 Training, 72 Validation and 72 Test ellipses. The three classes differ in shape and area, with split-specific seeds. The spatial experiments generate two objects per example. The 2D, 3D and fixed left/right token decoders use independent predictors and documented seeds.

MedMNIST 3.0.2 supplied the 28-pixel OrganAMNIST and OrganCMNIST archives. Both files matched the official package MD5 records. OrganAMNIST contributed 704 selected Training crops across 11 classes, 6,491 Validation and 17,778 Test crops. The separate OrganCMNIST test view contributed 8,216 coronal crops. PathMNIST at 64 pixels is the optional tissue comparison with a Training cap of 24 crops per class. [MedMNIST](https://medmnist.com/) · [Official archives](https://zenodo.org/records/10519652).

## 3. Data Preparation and Representations

The local models take RGB tensors at 28 × 28 in [0,1], with greyscale channels replicated. Exact decoded-byte exclusion follows split order. Record each source row, label, ordered ID and eligibility. The coronal evaluation excludes exact copies of eligible axial development crops. These checks operate at image level. External encoders use separately pinned model and processor revisions.

The masked model uses position embeddings before masking, then all patch tokens during representation extraction. CNNs emit one vector per image. The portable bank records features, ordered identifiers and labels, shape, dtype, source and checkpoint provenance. Fit all PCA transformations, scalers and readouts on Training data.

## 4. Experimental Design and Evaluation

Keep manifests fixed across candidates and select neural checkpoints on the declared Validation metric. Downstream comparisons use identical nested draws at 1, 4, 16 and 64 examples per class, capped by support. The encoder with the highest mean Validation macro F1 at the configured budget is fixed before Test. The final Training readout uses the first predeclared draw at that budget. Save the exact label support and track encoder training exposure separately.

Report macro F1, balanced accuracy, class metrics, log loss and one-versus-rest AUROC and AP where defined. Retrieval excludes the query ID and uses class equality as relevance. Variation across draws describes sensitivity to Training labels. For spatial masks, report case-average Dice, IoU and a spacing-aware HD95 where both surfaces exist, alongside training-aligned pooled foreground counts.

## 5. Methods, Models and Configurations

| Stage | Method and controlled comparison |
| --- | --- |
| 01 | One small CNN as a seeded random reference, supervised cross-entropy classifier and denoising encoder. All probes use the same source, with PCA fitted on Training. |
| 02 | Tiny MAE uses 49 four-pixel-square RGB patches, of which 12 remain visible at the default mask rate. Reconstruct in raster order. The mean visible patch baseline uses the identical hidden positions. |
| 03 | NT-Xent uses paired views, temperature 0.2 and in-batch negatives. Centred teacher probabilities train the opposite student view, with EMA 0.99. Measure feature variance and effective rank. |
| 04 | Start from the selected tiny MAE and compare frozen, rank-4 alpha-8 query/value LoRA, last-block and full encoder adaptation. Distinguish the fitted task head from the independent linear probe. Save the adapter and head with the exact base checkpoint digest. |
| 05 | Convolutional 2D and 3D decoders read positive, negative and box channels. Select using BCE plus soft Dice. A separate network uses two left/right symbols and horizontal position. SAM uses its native point processor on the 2D reference raster. |
| 06 | Compare standardised logistic and cosine prototype readouts at nested budgets. Use nuisance and shuffle controls, lock the final Test readout and export a governed embedding bank. |

Public references include [MAE](https://huggingface.co/facebook/vit-mae-base), [DINOv2](https://huggingface.co/facebook/dinov2-small), [SAM](https://huggingface.co/facebook/sam-vit-base) and [UNI](https://github.com/mahmoodlab/UNI). [RETFound](https://github.com/rmaphoh/RETFound), [CONCH](https://github.com/mahmoodlab/CONCH), [Kaiko](https://github.com/kaiko-ai/towards_large_pathology_fms) and [MedSAM](https://github.com/bowang-lab/MedSAM) are specialist references for later matching tasks.

## 6. Results and Comparative Analysis

- **CNN features.** Synthetic Validation retrieval mAP was 0.540 supervised, 0.483 random and 0.427 denoising. In OrganAMNIST the ranking changed, with 0.406 random, 0.364 supervised and 0.329 denoising. [Synthetic retrieval](output/recorded_synthetic/01_retrieval.csv) · [Public crop retrieval](output/recorded_medmnist/01_retrieval.csv).
- **Masked and self-supervised learning.** The paired hidden-pixel MSE was 0.0413 versus 0.0522 on ellipses and 0.0674 versus 0.0730 on OrganAMNIST, for the tiny MAE and visible-mean baseline respectively. Both local SSL probes reached synthetic Validation macro F1 1.000. Distillation features retained low variance and the intensity-only control also attained 1.000. [Paired reconstruction](output/recorded_synthetic/02_reconstruction_comparison.csv) · [Collapse diagnostics](output/recorded_synthetic/03_collapse.csv) · [Controls](output/recorded_synthetic/06_controls.csv).
- **Adaptation.** LoRA updated 1,683 parameters on ellipses, compared with 42,867 in full adaptation. Their short trained heads scored macro F1 0.168 and 0.167. Refitted probes scored 1.000 and 0.986. On axial crops, full adaptation led the direct heads at 0.275 while the frozen encoder led the refitted probes at 0.603. [Synthetic adaptation](output/recorded_synthetic/04_adaptation_validation.csv) · [Axial crop adaptation](output/recorded_medmnist/04_adaptation_validation.csv).
- **Prompt-conditioned masks.** On ten matched cases per dimension, swapping point signs dropped target Dice by 0.903 in 2D and 0.857 in 3D, with distractor Dice gains of 0.824 and 0.777. The structured-token decoder reached Dice 0.768 with the correct code and 0.384 with the reversed code. [Point control](output/recorded_synthetic/05_matched_prompt_swap.csv) · [Token-conditioned masks](output/recorded_synthetic/05_structured_text_metrics.csv).
- **Label budget and Test transfer.** The selected contrastive readout reached clean synthetic macro F1 1.000 and 0.167 under contrast/noise perturbation. Shifted AUROC remained 0.833. The independent four-shot recovery used 12 exact Training IDs and scored clean macro F1 0.889. On the axial benchmark, Validation selected the random CNN. Its Test macro F1 and AUROC were 0.664 and 0.942, with 0.540 and 0.891 on the coronal proxy. [Synthetic Test](output/recorded_synthetic/06_final_metrics.csv) · [Four-shot recovery](output/recorded_synthetic/06_four_shot_recovery.csv) · [Public crop Test](output/recorded_medmnist/06_final_metrics.csv).

- **Public checkpoints.** The frozen official MAE and DINOv2 probes scored Validation macro F1 1.000 and 0.986 on the ellipse benchmark. The original SAM base checkpoint yielded Dice 0.805 and IoU 0.673 for one independent synthetic phantom with a single oracle positive point. This is a checked inference example with one reference. With two matched training epochs on ellipses, the DINOv2 task heads scored Validation macro F1 0.597 frozen, 0.791 with LoRA and 0.972 for the last-block update. LoRA updated 74,883 parameters including the task head. The official MAE and DINOv2 banks were both restored in a fresh optional Stage 06 run before its Validation selection. [Frozen MAE](output/recorded_pretrained/02_mae_validation.csv) · [Frozen DINOv2](output/recorded_pretrained/03_dino_validation.csv) · [DINOv2 adaptation](output/recorded_pretrained/04_dino_adaptation.csv) · [SAM example](output/recorded_pretrained/05_sam_case.csv) · [Checkpoint revisions and digests](output/recorded_pretrained/checkpoint_provenance.csv).

## 7. Robustness, Uncertainty and Additional Analyses

The intensity-only control reveals the influence of intensity and object area on the synthetic labels. The fixed challenge applies contrast scale 0.65, offset 30 and Gaussian noise with standard deviation 8 on the original 8-bit grid. The paired prompt swap holds point coordinates, count and image fixed, and selects pairs with one point exclusive to each object. Spatial controls use reference-derived prompts and calibrated synthetic spacing. Pretraining overlap of the public checkpoints remains unknown. Exact image checks do not resolve subject overlap between axial and coronal crops.

Training time covers the declared fit and evaluation loops. Report trainable parameters with their exact model scope, and CUDA memory only when running on CUDA.

## 8. Current Outputs and Reproducibility

| Stage | Runtime evidence and handoff |
| --- | --- |
| 01 | Source metadata, manifest, encoder states and banks, Validation and retrieval tables |
| 02 | Tiny MAE architecture, checkpoint, feature banks and paired reconstruction evidence |
| 03 | Local SSL checkpoint and banks, collapse and augmentation diagnostics |
| 04 | Adaptation histories, direct and refitted readouts, compute evidence and base-linked LoRA adapter |
| 05 | Case-average and training-aligned mask metrics, matched controls and synthetic predictions |
| 06 | Label draws and final support, selected configuration, Test and transfer evidence, ordered feature bank and schema |

### Training and recovery

Model cells expose architecture, native PyTorch optimisers, task losses, metric settings and callback selection. The shared epoch engine restores model, optimiser, callbacks and random state. Best weights and latest state are saved separately. Set `resume_training=True` and the desired total epoch count, using compatible state in local `checkpoints/` or Colab’s `MEDICAL_IMAGE_CACHE/mip11_refactored`. Fixed previews show the first and last completed Validation epochs. Set `preview_count=0` to suppress them. The Stage 06 estimators support compatible completed-fit reuse with `resume_estimators=True`.

All six default workflows completed on Python 3.12 and CPU PyTorch 2.15.0. Fourteen focused tests passed. A fresh Stage 06 runtime recovered the Stage 01–04 archives. Stage 03 resumed distillation from epoch 3 to 4 with teacher and centre state restored. Recorded aggregate evidence remains separate from the flat runtime ZIP contents.

The `mip11-image-feature-v1` schema records ordered model-derived features, source and encoder provenance. Unknown acquisition time, spacing, affine and patient/study links stay null. Share stored weights, images or features only as their data and model terms permit.

## 9. Discussion, Limitations and Future Work

Synthetic evidence reflects the supplied shape, intensity and geometry assumptions. The OrganMNIST scores describe low-resolution crop recognition and view shift from the same dataset family. Patient-linked, external clinical and prospective validation remain unevaluated. The 3D and structured-token outputs are synthetic references. Clinical volumetric masks, free-text conditioning, controlled-access specialist weights, hosted Colab and GPU tests require separate evidence.
