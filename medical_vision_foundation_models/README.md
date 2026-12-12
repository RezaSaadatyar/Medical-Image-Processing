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


## 7. Configurable and resumable training

Run shared setup and inputs first. Each learned model and readout has a
separate execution cell. Comparison and export cells collect the named
results. Edit the architecture and training settings in the target model
cell. Learned stages use
[`foundation_training.py`](code/src/foundation_training.py), which delegates
checkpointing and callbacks to the shared repository `core.epoch_session`.
Models are implemented once in the source modules. For example, before
constructing the model in Notebook 02:

```python
MAE_OPTIONS.update(dim=64, depth=3, heads=4, dropout=0.1)
settings.update(
    epochs=20, batch_size=16, lr=0.0005,
    metrics=["masked_mse", "masked_mae"],
    early_stopping={"patience": 5},
    reduce_lr={"patience": 2, "factor": 0.5},
    checkpoint_every=1, checkpoint_keep=2,
)
```

- Configure CNN widths, feature dimensions, normalization, dropout; MAE patch
  size, attention heads, encoder/decoder depths; SSL projection width, temperature,
  teacher momentum; LoRA rank and scale; 2D/3D prompt and structured-token decoders.
  Transformer LayerNorm is intrinsic. Pretrained architecture/processor contracts
  are not silently changed.
- Each objective uses appropriate metrics: classification aggregates all
  eligible predictions; reconstruction uses pixel/hidden-patch errors; contrastive
  and distillation report paired-view cosine and objective; mask training uses
  global foreground counts. Contrastive validation uses a fixed batch partition
  and folds a singleton tail into the preceding batch (at least two pairs).
  The fixed stochastic evaluation seed makes masking and corruption reproducible.
- Loss, optimizer, LR, metric subsets, callbacks, clipping, AMP, batch size, epochs,
  checkpoint interval/retention and preview size are configurable per model.
  Denoising and MAE allow MSE or MAE, classification uses cross-entropy with optional
  label smoothing, contrastive uses NT-Xent and distillation the teacher objective,
  and mask loss has configurable BCE/Dice weights. The default monitor is
  validation loss; changing it requires a recorded metric and correct min/max mode.
  Early stopping and LR reduction are disabled unless configured.
- History figures show all logged Training and Validation epochs with one
  shared Epoch label. Fixed Validation examples are previewed on the first and
  last completed epochs, including an early stopping epoch. Use
  `preview_count=0` to omit previews, or set `preview_figsize` and
  `history_figsize` in the model cell. Optional official DINO adaptation
  exports aggregate history and stores weights in the local runtime.
  Distillation evaluation uses the saved teacher and centre state.
- Before this refactor the teaching neural experiments used final-epoch weights
  and prompt model training had no validation. Now the selected validation
  checkpoint is restored. Prompt validation uses independent synthetic seeds
  80–89; structured-token validation uses 90–99. Original final prompt perturbation
  and token test seed ranges are retained. Stage 06 remains the only held-out
  organ representation evaluation; candidate selection uses validation macro F1.
  Stage 05's case-average spatial metrics are distinct from global pixel metrics
  used during training. Report physical HD95 only with known spacing.
- Enable `resume_training=True` in an individual model cell and retain its
  compatible trusted local latest checkpoint. Epoch count
  means the desired total. Model (including teacher and centre), optimizer,
  scaler, callback counters, training history and RNG state are restored. Best
  weights are separate from the latest optimizer state. Changing architecture,
  data, loss, batch size or callback identity rejects resume. An early-stopped
  checkpoint remains stopped. The source fingerprint binds a checkpoint to
  its producing revision. Exact replay may depend on hardware/software versions.
- The local cache is `MEDICAL_IMAGE_CACHE/mip11_refactored` (default
  `/content/medical_image_cache`). Choose persistent authorised storage for
  cross-session resume. No mid-batch recovery is promised. Stage 06's classical
  probes support completed-estimator reuse via `resume_estimators=True`; an
  interrupted solver restarts that candidate. Load only trusted local checkpoints.
- Feature banks for stages 01–04 now carry encoder architecture and LoRA
  configuration. Stage 02 also exports `02_architecture.json`, needed in Stage 04.
  Stage 06 needs these architecture records and matching feature banks.
  Keep optional restricted weights in authorised local storage.
- New local feature banks include the exact checkpoint's SHA-256. Stages 04
  and 06 verify this before reuse. Older compatible banks without a digest
  warn and still undergo feature-reproduction checks. After a successful
  continuation, the stage preview files retain the first and last completed epochs.

The refactoring has only undergone static source and notebook-structure review.
No notebook, model, test, external checkpoint acquisition or experiment was run.
The newly authored tests are for the author's subsequent execution.

## Notebook run order and dependencies

Read the notebooks in the order below. For an individual notebook, run its shared setup cells first and restore the listed upstream artefacts from the matching run. Each independent model has its own method cell. Comparison cells require all of their named candidates.

| Notebook | Required upstream inputs | Main output or downstream use |
| --- | --- | --- |
| [01. Visual representation learning](code/notebooks/01_visual_representation_learning_self_supervised_foundations.ipynb) | None | Fixed manifest, source metadata, feature banks and candidate checkpoints |
| [02. Vision transformers and masked image modelling](code/notebooks/02_vision_transformers_masked_image_modelling.ipynb) | 01 · `01_manifest.csv` and `01_source.json` | Tiny MAE checkpoint, Train feature bank and architecture for 04 |
| [03. Contrastive learning and distillation](code/notebooks/03_contrastive_distillation_visual_representation_learning.ipynb) | 01 · matching manifest and source | Contrastive and distillation feature banks and checkpoints |
| [04. Efficient foundation-model adaptation](code/notebooks/04_medical_foundation_models_parameter_efficient_adaptation.ipynb) | 01 · matching source and manifest; 02 · tiny MAE checkpoint, Train features and architecture | Adaptation feature banks and candidate checkpoints |
| [05. Promptable 2D and 3D segmentation](code/notebooks/05_promptable_segmentation_2d_3d_foundation_models.ipynb) | None for the synthetic prompt and text controls | Prompt-specific held-out mask predictions and metrics |
| [06. Few-shot transfer and final benchmarking](code/notebooks/06_few_shot_transferability_foundation_model_benchmarking.ipynb) | 01–04 · matching manifest, declared feature banks and selected encoder checkpoint | Held-out readout Test evidence on the fixed protocol |

### Training metrics in held-out reports

Notebook 05 transfers the selected mask metrics and loss to each prompt and structured-text Test condition. Notebook 06 evaluates downstream readouts on a frozen representation. The self-supervised encoder objectives from 01–04 and the downstream readout scores measure different tasks.
