# Methods and evidence

## Data and unit of analysis

Use the official OrganAMNIST and OrganCMNIST splits at 28 × 28. These 2D organ crops are derived from abdominal CT volumes. Sampling is stratified within each supplied partition, capped at 64 images per training class and 24 per validation/test class. Row indices identify examples within a release and split. No patient-level linkage is inferred. RGB replication satisfies encoder input requirements; checkpoint-specific processors resize and normalise inputs.

## Representation and adaptation

DINOv2-small provides a class-token representation learnt through self-distillation and masked patch objectives. ViT-MAE-base provides a class-token representation learnt through masked reconstruction. Disable masking and supply ordered noise at extraction to retain every patch in raster order. Checkpoint size, preprocessing and pretraining corpus differ; rankings describe these configurations and cannot isolate the effect of the learning objective.

Few-shot probes use standardised frozen vectors and logistic regression. Each replicate has nested label budgets; the 64-shot condition reuses all available sampled examples. Macro F1 weights class-level F1 equally. Balanced accuracy averages class-specific sensitivity. Across-draw standard deviations describe sampling variability conditional on one validation set.

DINOv2 adaptation compares rank-4 LoRA on query and value projections against training its final block. Both fit a linear head with AdamW for two epochs at 1e-4. Record actual trainable parameters from the run. This small ablation is reported on validation only. The final cross-view experiment selects between **frozen** encoders using validation macro F1. The coronal test set never determines the model, feature scaling or regularisation.

## Interpreting the evidence

PCA is a training-fitted projection for visual inspection. A useful representation can retain distinctions outside its leading two dimensions. OrganMNIST views share a source and anatomy; their comparison probes orientation-related distribution shift. Small balanced subsets and low resolution constrain clinical interpretation. Save the selected sample IDs, package versions, checkpoint revisions and runtime alongside metrics when reporting a completed run.

## Further reading and domain-specific encoders

- [MedMNIST](https://medmnist.com/) describes the release, organ views and dataset-specific licences.
- [MAE](https://arxiv.org/abs/2111.06377) and [DINOv2](https://arxiv.org/abs/2304.07193) motivate the two runnable checkpoints.
- [DINOv3](https://github.com/facebookresearch/dinov3) extends self-supervised visual representation learning. A controlled extension would repeat the frozen probe protocol with a specified checkpoint.
- [RETFound](https://github.com/rmaphoh/RETFound_MAE) specialises in retinal imaging. [UNI](https://github.com/mahmoodlab/UNI) specialises in computational pathology. To study domain alignment, use the appropriate modality, check access and licence conditions, and compare against a general encoder on identical splits. These models are contextual examples here.
- [LoRA](https://arxiv.org/abs/2106.09685) describes factorised updates to pretrained weights.

## Domain-specific transfer experiment

Notebook 06 uses PathMNIST at 64 pixels. Compare Kaiko ViT-S/16 with DINOv2-small on identical tissue patches. Use up to 24 training and 16 validation images per class and nested 1/4/16/24-shot probes. Kaiko receives bilinearly resized RGB inputs and its supplied normalisation; DINOv2 uses its checkpoint processor. Report macro F1, balanced accuracy and individual disagreements. Pathology data, patch size, objectives and model configurations constrain interpretation of any advantage. See the [official Kaiko checkpoint release](https://github.com/kaiko-ai/towards_large_pathology_fms).
