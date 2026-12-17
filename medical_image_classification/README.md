# Medical Image Classification

> **Source refactor status:** NB02 retains its owner-executed cells and accepted layout. NB01 and NB03–05 have been aligned to the same development standard; the new source has not been executed on the complete medical datasets. Numerical values and saved figures below remain recorded evidence from earlier runs, not new results of this revision.

How well does a model trained to recognise colorectal tissue classify patches from another centre? The recorded study compares 17 candidates, from a class-frequency baseline to transfer CNNs and frozen vision encoders. DenseNet-121 led on Validation and achieved **0.9245 macro F1 on 7,180 held-out patches**. Three smaller experiments examine binary, multilabel and ordinal targets separately.

![PathMNIST study overview showing the patch-level task, model selection and held-out performance of DenseNet-121](images/study_overview.svg)

[Research methods and evidence](RESEARCH_METHODS_AND_EVIDENCE.md) · [Saved results](output/)

## 1. Dataset and Experimental Protocol

| Design choice | Recorded study |
| --- | --- |
| Source and target | PathMNIST (MedMNIST+), based on NCT-CRC-HE-100K and CRC-VAL-HE-7K. Each 64 × 64 RGB patch is cut from a colorectal tissue section and assigned one of nine tissue classes. |
| Training | 89,996 patches for fitting models and estimating training-dependent quantities. |
| Validation | 10,004 patches for choosing checkpoints, comparing models by macro F1 and fitting temperatures. |
| Test | 7,180 patches from another centre, scored in Notebook 05 after selection. Exact-pixel grouping required no PathMNIST reassignments. |
| Unit of evaluation | Ten patches from one patient would contribute ten predictions. The archive supplies no patient identifier, so the scores describe individual patches. |
| Separate tasks | PneumoniaMNIST supplies a binary target, ChestMNIST supplies 14 non-exclusive findings and RetinaMNIST supplies five ordered grades. Each uses its own split and metrics. BreastMNIST appears only in the dataset catalogue. |

## 2. Experimental Programme

| Notebook | Scientific role and observed evidence | Inspect |
| --- | --- | --- |
| [01. Classification Foundations and Classical ML](code/notebooks/01_classification_foundations_and_classical_ml.ipynb) | Compare a class prior with five fitted classifiers using HOG, colour and texture features. XGBoost led on Validation. | [Validation metrics](output/01_validation_metrics.csv) · [Figure](images/01_classification_foundations_and_classical_ml.svg) |
| [02. Convolutional Neural Networks](code/notebooks/02_convolutional_neural_networks.ipynb) | Train the same compact CNN with ordinary and class-weighted cross-entropy. The unweighted model led on Validation. | [Validation metrics](output/02_validation_metrics.csv) · [Figure](images/02_convolutional_neural_networks.svg) |
| [03. Advanced CNN and Transfer Learning](code/notebooks/03_advanced_cnn_and_transfer_learning.ipynb) | Compare frozen and fine-tuned ResNet-18 with DenseNet-121 and EfficientNet-B0. DenseNet-121 led the four transfer models. | [Validation metrics](output/03_validation_metrics.csv) · [Figure](images/03_advanced_cnn_and_transfer_learning.svg) |
| [04. Vision Transformers and Hybrid Classification](code/notebooks/04_vision_transformers_and_hybrid_classification.ipynb) | Compare frozen ViT and DINOv2 encoders, two hybrid heads and a reduced-label ViT head. The full hybrid led this stage. | [Validation metrics](output/04_validation_metrics.csv) · [Figure](images/04_vision_transformers_and_hybrid_classification.svg) |
| [05. Advanced Classification and Comparative Evaluation](code/notebooks/05_advanced_classification_and_comparative_evaluation.ipynb) | Select and calibrate on Validation, score all 17 candidates on Test and inspect errors, perturbations and three independent medical tasks. | [Test metrics](output/05_test_metrics.csv) · [Figure](images/05_advanced_classification_and_comparative_evaluation.svg) |

## 3. Main Results

### Model comparison on the same patches

| Leading candidate from each stage | Validation macro F1 (10,004 patches) | Test macro F1 (7,180 patches) |
| --- | ---: | ---: |
| XGBoost | 0.9044 | 0.8032 |
| Compact CNN, unweighted | 0.9611 | 0.8686 |
| DenseNet-121, selected primary model | **0.9921** | **0.9245** |
| ViT + CNN + Hu/GLCM | 0.9815 | 0.8966 |

EfficientNet-B0 had the highest observed Test macro F1 (0.9386). DenseNet-121 remains the primary comparison because selection used Validation. Fine-tuning ResNet-18 increased Validation macro F1 from 0.8862 to 0.9862. Adding Hu/GLCM descriptors to the ViT–CNN hybrid changed Validation macro F1 from 0.98110 to 0.98150, corresponding to four additional correct patches. [Validation selection](output/05_validation_selection.csv) · [Test metrics](output/05_test_metrics.csv)

### Errors, calibration and sensitivity

DenseNet-121 correctly classified 6,785 of 7,180 Test patches. Cancer-associated stroma was its hardest class (F1 0.8173). Temperature scaling reduced Test negative log likelihood from 0.2092 to 0.2001. Under controlled brightness reduction and Gaussian blur, macro F1 fell to 0.4601 and 0.4827, respectively. [Per-class results](output/05_per_class_metrics.csv) · [Perturbation results](output/05_perturbation_metrics.csv)

### What changes with a different target?

| Task | Test evidence |
| --- | --- |
| [Binary pneumonia detection](output/05_pneumoniamnist_metrics.csv) | F1 was 0.8632 on 624 images. Sensitivity was 0.9872 and specificity was 0.5000. |
| [Multilabel chest findings](output/05_chestmnist_metrics.csv) | Across 14 findings, F1 ranged from 0 for emphysema to 0.3234 for effusion. |
| [Ordinal retinal grading](output/05_retinamnist_metrics.csv) | On 400 images, ordinal modelling reduced mean absolute grade error from 0.8375 to 0.7625, while exact-grade accuracy fell from 0.5025 to 0.4825. |

## 4. Running and Reviewing the Study

### Reviewing saved evidence

Open the [Validation ranking](output/05_validation_selection.csv) to see how DenseNet-121 was chosen. Follow its row into the [Test comparison](output/05_test_metrics.csv), then inspect the [confusion matrix](output/05_primary_confusion.png) for the tissue classes it confused. These files and the notebook sources can be read directly on GitHub.

### Re-running the analysis

For local use in VS Code, select the notebook kernel and install the [study dependencies](requirements.txt) in its Python environment from the repository root with `python -m pip install -r medical_image_classification/requirements.txt`. Start the kernel inside the checkout. The first cell finds the repository root. Git updates are manual by default.

In Google Colab, the first cell clones the repository if needed. The shared environment setup enables automatic updates. In either environment, run Repository Setup and Imports and Research Environment first.

Run 01 through 05 in order and review the outputs of each stage. Notebook 01 fits each classical model in its own cell. HOG, Hu/GLCM and scikit-learn use bounded CPU parallelism; XGBoost uses CUDA when supported and otherwise CPU. GPU is strongly recommended for 02–05, especially frozen encoder extraction and CNN fine-tuning. The full benchmark is computationally substantial. Specialist dependencies are listed in [requirements.txt](requirements.txt).

If reusing an earlier sparse checkout that does not contain this study, add `medical_image_classification` and `python_modules` to its sparse paths before running the notebook. Preserve local edits and restart the kernel when necessary.

The MedMNIST cache defaults to `~/.cache/medical_image_cache/` locally and `/content/medical_image_cache/` in Colab. The main benchmark uses `pathmnist/`. Clean classical descriptors are cached under `pathmnist/classical_features/` by ordered input pixels and descriptor implementation, so reruns can reuse them without re-extraction. Set `MEDICAL_IMAGE_CACHE` before setup to use an accessible persistent location, such as mounted Drive. Never publish raw data, downloaded pretrained weights or locally fitted checkpoints by default. Load joblib files only from trusted local storage.

Local runs store checkpoints in `medical_image_classification/checkpoints/` beside `output/`. Git ignores this directory. To reuse a previous local run, copy the complete contents of the old `classification_v9_checkpoints/` cache into an empty project `checkpoints/` directory and retain the matching outputs. Colab stores checkpoints under `classification_v9_checkpoints/` in the configured cache.

Notebooks 02–04 consume the 01 task manifest; 04 also consumes the unweighted compact CNN checkpoint from 02. Notebook 05 reads the four Validation prediction tables, manifest and Train prior and restores all fitted models. Each fitted model and its prediction table share a fit identifier; both hybrid heads additionally record the compact CNN fit used for feature extraction. A changed fit requires regeneration of its dependent predictions or hybrid heads before final evaluation. The assigned development rows are used consistently across all stages. Models and predictions from an earlier cohort must be regenerated. Local CSV/PNG outputs are written to `output/`. Keep the output tables and matching checkpoints across runtime resets. Do not reselect models after inspecting Test.

Local runs keep uncompressed files in `output/`. In Colab, the final cell exports `/content/medical_image_classification_Notebook_XX_Outputs.zip` from temporary storage. Upload matching upstream ZIPs to `/content` for a fresh Colab session. Notebooks 02–05 reuse existing input files and restore an archive only when the stage has no files in `output/`. Inspect partial results before restoring. Weights stay in the checkpoint directory and must be preserved separately for notebooks 04 and 05.

The model cells use the shared Trainer with native PyTorch loss and optimiser objects. A custom resumable loss requires a stable `loss_identity` in the Trainer and its appropriate loss normaliser. The selected canonical recipes retain the existing downstream checkpoint format; incompatible older exploratory or latest-state files must not be reused.

## 5. Files and Saved Outputs

| Location | Contents |
| --- | --- |
| [Notebooks](code/notebooks/) and [source modules](code/src/) | Five experiment notebooks, model definitions, feature extraction and evaluation code |
| [Study diagrams](images/) | Overview and one explanatory figure per notebook |
| [Saved outputs](output/) | Stage 01 records patch assignments and the class prior. Stages 01–04 record Validation predictions and metrics. Stage 05 records Test comparisons, calibration, errors and independent task results. |
| [Offline tests](tests/) | Checks for study code |
| Local runtime cache | Downloaded data and reusable descriptors |
| `checkpoints/` | Fitted checkpoints for local reruns |

## 6. Interpretation and Scope

A histology patch label is not a patient diagnosis. The original publisher Test represents a particular source shift, not prospective or patient-level validation. The recorded PathMNIST Test contains exactly the 7,180 publisher Test patches. If exact-image grouping expands a Test partition in another run, report the publisher subset separately. Exact matching cannot detect all correlated or near-duplicate patches. Pretraining, architecture, input size and computational budgets differ; comparisons refer to the configured pipelines. The reduced-label experiment concerns the classification head only, not encoder pretraining or image acquisition. The hybrid reuses a Train-fitted CNN, so it is not an independent foundation-model experiment. Risk–coverage and exact-image-group bootstrap analyses are exploratory; no clinical referral rule, patient-level confidence interval or subgroup fairness claim follows.

Sources: [MedMNIST](https://medmnist.com/), [MedMNIST+](https://doi.org/10.5281/zenodo.10519652), [MedMNIST v2 paper](https://doi.org/10.1038/s41597-022-01721-8), [original colorectal histology study](https://doi.org/10.1371/journal.pmed.1002730), [DINOv2](https://github.com/facebookresearch/dinov2), [Torchvision](https://pytorch.org/vision/stable/models.html). Verify each dataset and pretrained-weight licence; the repository code licence does not supersede them.



## 7. Shared training and Resume Training

The canonical image CNN, transfer backbones and frozen heads are in
`python_modules/models/`; reusable training, callbacks, checkpointing, dynamic
history and real prediction displays are in `python_modules/core/`.
NB02–04 call the shared Trainer directly with explicit architecture, data loaders,
optimiser, loss, metrics and independent callbacks. The study-specific
`ClassificationRun` adapter in `code/src/cnn_experiment.py` retains the
accepted NB02 `CNNRun` entry point and manages checkpoint identity, local
current results and automatic routing of non-default scientific settings.
The previous `TrainingOptions` interface is retained for existing consumers,
not used in the revised model cells. No manual benchmark flag is required.
NB01 uses native classical-estimator options and completed-fit reuse; changed
settings are routed to exploratory outputs. Complete compatible default runs
update the canonical tables used by NB05.

### Starting or resuming

- The model-cell default `resume_training=False` starts a new run and saves local latest state. Set
  `resume_training=True` after an interruption. Existing compatible
  `<candidate>.latest.pt` checkpoints resume at the next epoch. A missing
  latest file raises an error. Use `resume_training=False` for a fresh run.
- `checkpoint_every=1` saves after each completed epoch. `checkpoint_keep`
  is an optional shared Trainer control for retaining latest plus same-run archival snapshots.
  `epochs` is the total target, not an additional epoch count. A restored
  early-stopped run stays stopped.
- Latest checkpoints include model, optimizer, AMP scaler, callbacks/scheduler,
  best state, history, epoch/global step and RNG states (including loader
  generators); the best `<candidate>.pt` remains the downstream evaluation
  artifact. The resume fingerprint checks recipe, model, data manifest and CNN
  dependency where applicable. Exact repeatability is not guaranteed across
  devices, software versions or unsupported worker/sampling configurations.
  Arbitrary mid-batch resume is not supported.
- Store the cache on persistent trusted local storage. Do not load untrusted
  PyTorch/joblib checkpoint files, and do not upload them automatically.
- NB01 and NB05's independent batch estimators support completed-estimator
  reuse, not epoch recovery inside a batch fit. Interrupted unfinished
  candidates must be fitted again. NB04 frozen feature extraction is recomputed
  when reopening the notebook; only trained heads have epoch resume.
- NB05 alone performs held-out Test scoring for PathMNIST. Each candidate displays its development-aligned metric table and eight fixed actual Test examples by default, with observed/predicted classes and confidence. It retains the independent final diagnostics, including calibration and ROC/PR curves. Candidate records are local; the complete comparison checks their fit and cohort identity. NB01–04 use only development data for
  selection/visualization.

The offline test source includes component checks and resume continuity tests;
they are provided for the author to run. The new full study execution and integrated offline tests have not been verified in this environment.

## Notebook run order and dependencies

Read the notebooks in the order below. For an individual notebook, run its shared setup cells first and restore the listed upstream artefacts from the matching run. Each independent model has its own method cell. Comparison cells require all of their named candidates.

| Notebook | Required upstream inputs | Main output or downstream use |
| --- | --- | --- |
| [01. Classification foundations and classical ML](code/notebooks/01_classification_foundations_and_classical_ml.ipynb) | None | Task manifest, Train prior, Validation predictions and classical fits with their metric profiles |
| [02. Convolutional neural networks](code/notebooks/02_convolutional_neural_networks.ipynb) | 01 · task manifest and matching data | CNN checkpoints, metric profiles and Validation predictions |
| [03. Advanced CNN and transfer learning](code/notebooks/03_advanced_cnn_and_transfer_learning.ipynb) | 01 · task manifest and matching data | Transfer-learning checkpoints, metric profiles and Validation predictions |
| [04. Vision transformers and hybrid classification](code/notebooks/04_vision_transformers_and_hybrid_classification.ipynb) | 01 · task manifest; 02 · compatible unweighted CNN for hybrid features | Encoder-head checkpoints, metric profiles and Validation predictions |
| [05. Final classification evaluation](code/notebooks/05_advanced_classification_and_comparative_evaluation.ipynb) | 01–04 · manifest, Train prior, Validation predictions, matching fitted models and metric profiles where available | Frozen Test predictions, metrics and examples |

### Training metrics in held-out reports

Notebook 05 reads each fitted classifier’s metric profile and scores the frozen model on the assigned Test cohort. Keep its `*.metrics.json` file with the fitted checkpoint. Legacy checkpoints use documented defaults and emit a warning. `05_training_aligned_test_metrics.csv` records the selected scores.
