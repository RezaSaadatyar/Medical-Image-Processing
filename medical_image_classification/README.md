# Medical Image Classification

![PathMNIST study overview showing the patch-level task, model selection and held-out performance of DenseNet-121](images/study_overview.svg)

MIP02 develops medical image classification from task definitions and classical features to convolutional networks, transfer learning, frozen vision encoders, hybrid representations and task-specific evaluation. In PathMNIST, each example is a small image cut from a colorectal tissue section. The model predicts which of nine tissue classes that patch contains. Three additional medical proxy datasets illustrate different target definitions without pooling incompatible tasks.

**Detailed scientific methods:** [Research methods and evidence](RESEARCH_METHODS_AND_EVIDENCE.md).

## 1. Dataset and Experimental Protocol

PathMNIST (MedMNIST+ 64-pixel RGB) is based on NCT-CRC-HE-100K and CRC-VAL-HE-7K. Published partition sizes are 89,996 Train, 10,004 Validation and 7,180 cross-centre Test patches; the implementation records observed counts at runtime. Notebook 01 keeps publisher assignments unless exact pixel groups span partitions. It assigns every row in such a group to one split, prioritising Test over Validation over Training, without deleting any source row. The manifest records original and modelling partition identities. Test pixels are used only for grouping at this stage; Test targets and scores are reserved for final evaluation. Modelling counts may differ from published counts; the full publisher Test remains included. Where Test is expanded, results for the assigned and original publisher Test are distinguished. Each test patch contributes one prediction. For example, ten patches from one patient would contribute ten predictions. The archive supplies no patient identifier, so the reported scores describe how well the models classify tissue in individual patches.

Separate 28-pixel proxy tasks use PneumoniaMNIST (binary), ChestMNIST (multilabel) and RetinaMNIST (ordinal). BreastMNIST is inspected in the dataset catalogue only; it is an ultrasound dataset, not mammography. Each additional task uses its own publisher partitions, the same independent exact-pixel grouping procedure, targets and metrics.

## 2. Experimental Programme

| Notebook | Purpose |
| --- | --- |
| [01. Classification Foundations and Classical ML](code/notebooks/01_classification_foundations_and_classical_ml.ipynb) | Task definitions; dataset inspection and leakage checks; class prior; HOG, colour, moments and GLCM; logistic, SVM, Random Forest and XGBoost |
| [02. Convolutional Neural Networks](code/notebooks/02_convolutional_neural_networks.ipynb) | Convolution and receptive fields; pooling, cross-entropy, backpropagation; compact PyTorch CNN with unweighted and Train-weighted losses |
| [03. Advanced CNN and Transfer Learning](code/notebooks/03_advanced_cnn_and_transfer_learning.ipynb) | Residual, dense and efficient architectures; frozen versus fine-tuned ResNet-18, DenseNet-121 and EfficientNet-B0 |
| [04. Vision Transformers and Hybrid Classification](code/notebooks/04_vision_transformers_and_hybrid_classification.ipynb) | Patch tokens and attention; frozen ViT-B/16 and DINOv2; ViT/CNN/moment hybrid and no-moment ablation; 25% head-label experiment |
| [05. Advanced Classification and Comparative Evaluation](code/notebooks/05_advanced_classification_and_comparative_evaluation.ipynb) | Validation-selected model, calibration, frozen cross-centre Test, perturbations, error analysis, uncertainty and separate binary/multilabel/ordinal tasks and nominal-grade comparison |

## 3. Main Results

### Classical classification (Notebook 01)

The recorded PathMNIST run retained the official 89,996 Training, 10,004 Validation and 7,180 Test patches, with no exact cross-partition image matches requiring reassignment. Among the six classical candidates, XGBoost led Validation macro F1 (0.9044), accuracy (0.9063), macro AUROC (0.9931) and macro average precision (0.9566). The extended logistic descriptor improved macro F1 from 0.7663 to 0.8230; both logistic fits reached their iteration limit. The calibrated SGD-based linear SVM achieved 0.7903 macro F1, compared with 0.8680 for the earlier LinearSVC configuration.

See the [Notebook 01 figure](images/01_classification_foundations_and_classical_ml.svg), [Validation metrics](output/01_validation_metrics.csv) and [detailed interpretation](RESEARCH_METHODS_AND_EVIDENCE.md#6-results-and-comparative-analysis).

### Compact convolutional networks (Notebook 02)

Both 94,857-parameter CNNs trained for eight epochs on the same development cohort using an NVIDIA Tesla T4. The unweighted CNN led the weighted variant in Validation macro F1 (0.9611 versus 0.9389), exceeding the best classical candidate by 0.0567. Weighting improved debris F1 but reduced several other class scores. Both best checkpoints were at epoch eight. See the [recorded figure](images/02_convolutional_neural_networks.svg), [Validation metrics](output/02_validation_metrics.csv), [per-class results](output/02_validation_per_class.csv) and [training history](output/02_training_history.csv).

### Advanced CNNs and transfer learning (Notebook 03)

DenseNet-121 led the four transfer candidates on the same Validation cohort (macro F1 0.9921), followed by EfficientNet-B0 (0.9894), fine-tuned ResNet-18 (0.9862) and frozen ResNet-18 (0.8862). Fine-tuning ResNet-18 improved macro F1 by 0.1000 relative to its frozen counterpart. EfficientNet-B0 used approximately 42.3% fewer trainable parameters than DenseNet-121, with a macro F1 difference of 0.271 percentage points. This single-seed descriptive comparison does not establish statistical superiority. See the [recorded figure](images/03_advanced_cnn_and_transfer_learning.svg), [Validation metrics](output/03_validation_metrics.csv), [per-class metrics](output/03_validation_per_class.csv) and [training history](output/03_training_history.csv).

### Frozen encoders and hybrid heads (Notebook 04)

All five encoder and hybrid candidates were fitted and evaluated on the same 10,004 Validation patches. ViT + CNN + Hu/GLCM achieved the highest stage-04 macro F1 (0.98150), closely followed by ViT + CNN (0.98110). Frozen ViT achieved 0.97175 with all Training labels and 0.96095 with 25%. The current hybrids were regenerated after the Notebook 02 update using the implemented checkpoint identity check. See the [stage figure](images/04_vision_transformers_and_hybrid_classification.svg), [Validation metrics](output/04_validation_metrics.csv), [per-class metrics](output/04_validation_per_class.csv) and [training history](output/04_training_history.csv).

### Final comparative evaluation (Notebook 05)

All 17 candidates were evaluated on 7,180 held-out PathMNIST patches. DenseNet-121 was selected on Validation (macro F1 0.9921) before Test; its Test accuracy is 0.9450 and macro F1 0.9245. EfficientNet-B0 has the highest descriptive Test macro F1 (0.9386), not a replacement primary model. Temperature scaling reduces the primary NLL from 0.2092 to 0.2001. Controlled brightness reduction and blur reduce its macro F1 to 0.4601 and 0.4827. The paired comparison against HOG/colour logistic regression gives a macro F1 difference of 0.2256 (exploratory 95% interval 0.2143–0.2378).

| Independent task | Assigned Test images | Main observation |
| --- | ---: | --- |
| PneumoniaMNIST | 624 | F1 0.8632; sensitivity 0.9872; specificity 0.5000 |
| ChestMNIST | 22,434 | 14 finding-specific classifiers; F1 varies from 0 to 0.3234 |
| RetinaMNIST | 400 | Ordinal MAE 0.7625 versus nominal 0.8375 |

See the [final evaluation notebook](code/notebooks/05_advanced_classification_and_comparative_evaluation.ipynb), [Validation selection](output/05_validation_selection.csv), [Test metrics](output/05_test_metrics.csv), [model comparison](output/05_model_comparison.png) and [detailed scientific interpretation](RESEARCH_METHODS_AND_EVIDENCE.md#6-results-and-comparative-analysis). All five notebooks have recorded completed execution; independent reproduction is not established.

## 4. Running and Reviewing the Study

Open in Google Colab or VS Code attached to a Colab kernel. Run 01 through 05 in order and review the outputs of each stage. Notebook 01 fits each classical model in its own cell. HOG, Hu/GLCM and scikit-learn use bounded CPU parallelism; XGBoost uses CUDA when supported and otherwise CPU. GPU is strongly recommended for 02–05, especially frozen encoder extraction and CNN fine-tuning. The full benchmark is computationally substantial. Specialist dependencies are listed in [requirements.txt](requirements.txt).

The checkout cell clones the repository only when it is absent and opens the repository root, following the Foundations notebooks. The shared environment setup handles safe synchronisation and module refresh. If reusing an earlier sparse checkout that does not contain this study, add `medical_image_classification` and `python_modules` to its sparse paths before running the notebook. Preserve local edits and restart the kernel when necessary.

Data are acquired through the official MedMNIST downloader under `/content/medical_image_cache/`. The main benchmark uses `pathmnist/`; trained weights are held in `classification_v9_checkpoints/`. Clean classical descriptors are cached under `pathmnist/classical_features/` by ordered input pixels and descriptor implementation, so reruns can reuse them without re-extraction. Set `MEDICAL_IMAGE_CACHE` before setup to use an accessible persistent location, such as mounted Drive. Never publish raw data, downloaded pretrained weights or locally fitted checkpoints by default. Load joblib files only from trusted local storage.

Notebooks 02–04 consume the 01 task manifest; 04 also consumes the unweighted compact CNN checkpoint from 02. Notebook 05 reads the four Validation prediction tables, manifest and Train prior and restores all fitted models. Each fitted model and its prediction table share a fit identifier; both hybrid heads additionally record the compact CNN fit used for feature extraction. A changed fit requires regeneration of its dependent predictions or hybrid heads before final evaluation. The assigned development rows are used consistently across all stages. Models and predictions from an earlier cohort must be regenerated. Stage-specific CSV/PNG outputs are written to `output/`. The stage ZIP includes current evidence files, not weights; retain both the output tables and local checkpoints across runtime resets. Reacquire data or rerun the producing stage when a required file is missing. Do not reselect models after inspecting Test.

## 5. Files and Saved Outputs

- [Notebooks](code/notebooks/), [study-specific Python modules](code/src/), [scientific diagrams](images/) and [offline tests](tests/).
- Stage 01: task manifest, dataset catalogue, class support, channel statistics, assigned cohort counts, Train prior, Validation evidence and installed software versions.
- Stages 02–04: aligned Validation predictions, performance and per-class tables, training histories and plots; stage 04 additionally compares label efficiency.
- Stage 05: Validation ranking and temperatures, Test predictions and metrics, calibration, perturbations, risk–coverage, errors, exploratory paired interval and independent proxy-task predictions/metrics.
- Local runtime cache: data and model checkpoints; not part of the repository evidence ZIP.

## 6. Interpretation and Scope

A histology patch label is not a patient diagnosis. The original publisher Test represents a particular source shift, not prospective or patient-level validation. An expanded modelling Test includes reassigned exact-match records and is not the original external-centre benchmark. Exact matching cannot detect all correlated or near-duplicate patches. Pretraining, architecture, input size and computational budgets differ; comparisons refer to the configured pipelines. The reduced-label experiment concerns the classification head only, not encoder pretraining or image acquisition. The hybrid reuses a Train-fitted CNN, so it is not an independent foundation-model experiment. Risk–coverage and exact-image-group bootstrap analyses are exploratory; no clinical referral rule, patient-level confidence interval or subgroup fairness claim follows.

Sources: [MedMNIST](https://medmnist.com/), [MedMNIST+](https://doi.org/10.5281/zenodo.10519652), [MedMNIST v2 paper](https://doi.org/10.1038/s41597-022-01721-8), [original colorectal histology study](https://doi.org/10.1371/journal.pmed.1002730), [DINOv2](https://github.com/facebookresearch/dinov2), [Torchvision](https://pytorch.org/vision/stable/models.html). Verify each dataset and pretrained-weight licence; the repository code licence does not supersede them.
