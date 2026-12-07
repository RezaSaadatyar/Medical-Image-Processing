# Medical Image Classification: Research Methods and Evidence

This document defines the Blueprint V9 MIP02 implementation and evaluation. The [README](README.md) provides the five-stage execution sequence.

## 1. Research Objective and Scope

Compare practical configured pipelines for nine-class colorectal histology patch classification, progressing from a no-image reference and classical descriptors through convolutional networks, transfer learning, frozen vision encoders and hybrid features. Separate experiments introduce binary, multilabel and ordinal medical classification. The aim is reproducible educational research, not patient diagnosis or clinical deployment.

## 2. Data Sources, Cohort and Target Definitions

The common benchmark is PathMNIST, based on NCT-CRC-HE-100K and CRC-VAL-HE-7K, using MedMNIST+ 64-pixel RGB images. The published Train/Validation/Test counts are 89,996/10,004/7,180; actual counts and class support are recorded on acquisition. The Test set originates from another clinical centre. The standard archive lacks patient identifiers. A modelling row index and its original publisher split and row index identify a patch; neither establishes patient independence.

Each additional task uses the corresponding official 28-pixel MedMNIST archive, with the same independent exact-pixel grouping procedure. PneumoniaMNIST has a binary pneumonia label; ChestMNIST has multiple non-exclusive chest X-ray labels; RetinaMNIST has five ordered diabetic-retinopathy severity grades. BreastMNIST is included only in the catalogue and refers to ultrasound. No assumption is made that these datasets share patients, acquisition settings or label semantics.

## 3. Data Preparation and Representations

Retain original publisher partition and row indices, RGB images and integer labels. Before fitting, group exact raw pixel arrays and allocate all observations in each group to the highest-priority publisher partition represented in that group: Test, then Validation, then Training. This preserves all source rows, maintains the entire publisher Test and changes only assignments required to prevent cross-partition exact overlap. The grouping uses raw pixels without consulting Test targets or scores. Record source and assigned counts in the existing protocol table and use the mapping for subsequent stages. Compute Training channel mean/std on assigned patches. Repeated rows within a partition remain and may affect sample-weighted estimates; exact grouping does not establish patient independence or remove near-duplicates.

CNNs use native 64-pixel RGB images, fixed ImageNet channel normalisation and Train-only horizontal flips. Transformer encoders use deterministic resizing to 224 pixels; interpolation introduces no additional source detail. No cross-split scaling or augmentation of the clean evaluation set is used.

The original 372-dimensional descriptor comprises 324 HOG values (9 orientations, 16 × 16 cells, 2 × 2 blocks, L2-Hys) and 48 RGB histogram values (16 bins/channel). The extended 385-dimensional vector adds seven transformed Hu moments and six GLCM properties, averaged over 0 and 90 degrees at distance one with 16 quantisation levels. Moment features are intensity-derived, not segmented anatomical shape. The hybrid concatenates L2-normalised ViT-B/16 embeddings, compact CNN embeddings (128 dimensions) and Hu/GLCM features (13 dimensions). Additional tasks use flattened intensities and Training-fitted scaling rather than claiming disease-specific feature optimisation.

## 4. Experimental Design and Evaluation

Use the assigned image-disjoint PathMNIST Train and Validation cohorts for development. Neural checkpoints are selected at greatest Validation macro F1, retaining the first tied epoch. The primary candidate is selected by greatest Validation macro F1, using the fixed order in [config.py](code/src/config.py) for ties. Fit each scalar temperature using Validation logits only. Do not refit on Validation; restore the selected checkpoints for Test in Notebook 05. Evaluate all candidates on the same assigned Test patches as descriptive comparisons, not Test-based selection. If exact grouping expands Test, also report performance on the original publisher Test separately; only that subset retains the original centre definition.

Metrics are accuracy, balanced accuracy, macro F1 over the nine classes, macro one-vs-rest AUROC where all classes are present, macro average precision over present classes, negative log likelihood (computed using log-sum-exp), multiclass Brier score, ten-bin top-label ECE and per-class precision, recall, specificity, F1, one-vs-rest AUROC and average precision with support. Undefined per-class denominators are NaN; nine-class macro F1 uses zero_division=0. Classical probabilities are clipped and logged to provide softmax-compatible scores. Reconcile prediction tables against source IDs and labels before comparison. Each fitted checkpoint and its Validation predictions carry the same fit identifier; both hybrid heads record the specific compact CNN fit used to construct its input features. Notebook 05 checks these identities before selection and verifies the deterministic class prior against Training labels. A mismatch requires regeneration of the affected stage, not selection using stale predictions. Calibration is an assessment, not proof of calibrated clinical risk.

For binary and multilabel proxies, each target has a separate Train-fitted logistic classifier. Choose its probability threshold from 0.05 to 0.95 (step 0.05) on Validation F1, preferring proximity to 0.5 on a tie; an absent Validation class uses 0.5. Test reports per-label sensitivity, specificity, F1, AUROC and average precision when defined. Rare or absent labels are documented via counts, not silently dropped. The ordinal proxy fits four cumulative binary models for P(Y > k), k=0,1,2,3, enforces monotonic cumulative probabilities and reconstructs five grade probabilities. Choose argmax or median decision by Validation MAE; compare the ordinal model with a nominal multiclass logistic baseline on the same cohort. Report Test MAE, accuracy, macro F1, quadratic weighted kappa and within-one-grade accuracy. A threshold derived from the lower decile of Training Laplacian variance identifies a relative sharpness subgroup; report coverage and subgroup MAE, not clinical gradability. Keep all three proxy evaluations separate from PathMNIST.

## 5. Methods, Models and Configurations

| Candidate | Configuration |
| --- | --- |
| Class prior | Add-one-smoothed Training class frequencies |
| HOG/colour logistic | 372 fixed features; Train-fitted StandardScaler; SGD log loss, alpha 0.0001, max_iter 40, tol 0.0001 |
| Extended logistic | 385 features; same scaled SGD logistic settings |
| Linear SVM | Extended features; StandardScaler and LinearSVC, dual=False, max_iter 2000; three-fold Train-only calibration, up to three parallel folds |
| Random Forest | Extended features; 80 trees, depth 12, bounded CPU workers |
| XGBoost | Extended features; 80 trees, depth 4, learning rate 0.1, histogram trees, multiclass soft probabilities, CUDA if supported otherwise CPU, bounded CPU workers |
| Small CNN | Three convolution blocks; cross-entropy |
| Weighted small CNN | Same architecture and budget; inverse-frequency Training loss weights |
| ResNet-18 fine-tuned | ImageNet V1 initialisation; all layers trainable |
| ResNet-18 frozen | Same initialisation; only classifier trainable; frozen BatchNorm in evaluation mode |
| DenseNet-121 | ImageNet weights, full fine-tuning |
| EfficientNet-B0 | ImageNet weights, full fine-tuning |
| ViT-B/16 | ImageNet V1 frozen encoder and linear head |
| DINOv2-S/14 | Frozen facebook/dinov2-small encoder and linear head |
| ViT/CNN/moments hybrid | Frozen ViT, restored compact CNN and fixed descriptors; linear head |
| ViT/CNN ablation | Same frozen ViT and fitted compact CNN; omit the Hu/GLCM block during training and inference |
| ViT low-label head | Frozen ViT features; stratified 25% of Training labels to fit head; same Validation cohort |

All neural candidates use AdamW with weight decay 0.0001; seed 17. Compact CNNs: 8 epochs, LR 0.001, batch 128. Transfer CNNs: 6 epochs, LR 0.0001, batch 64. Encoder/hybrid heads: 12 epochs, LR 0.001, batch 256; encoder extraction batch 32. DINOv2 uses revision ed25f3a31f01632728cabb09d1542f84ab7b0056 and safetensors. Frozen features are extracted before head training; a deterministic stratified subset restricts only the head-labelled sample count in the low-label variant. The hybrid uses the full-data compact CNN trained in stage 02. The reported shared extraction times are not summed as independent costs. Encoder extraction includes throughput and CUDA peak allocated memory; this is not a clinical real-time latency benchmark. See [configuration](code/src/config.py), [training](code/src/training.py) and [model definitions](code/src/image_models.py). Model configuration, software versions and selected checkpoints are retained. Proxy logistic models use max_iter 100 and seed 17.

## 6. Results and Comparative Analysis

No empirical results have been produced. Report development performance and the Validation-selected candidate before reporting Test metrics. Compare all candidate families and feature variants using matched benchmark observations, distinguishing the selected model from exploratory Test comparisons. Record runtime evidence, class-specific failures and mixed results.

## 7. Robustness, Uncertainty and Additional Analyses

Apply fixed brightness multiplier 0.65 and source Gaussian blur radius 1.5 to the primary model's Test input. These artificial perturbations are bounded sensitivity analyses, not realistic guarantees of clinical robustness. Compare raw and temperature-scaled probabilities with reliability plots and risk–coverage curves retaining confidence ties. No clinical abstention threshold is selected on Test.

The paired bootstrap uses 500 resamples of exact-pixel groups of Test patches to compare selected-model macro F1 with the original HOG/colour logistic reference. All identical patches in a group receive the same resampling multiplicity. Its percentile interval is exploratory and conditional on fixed fitted models and independence between exact-image groups. It is not a patient-cluster interval. High-confidence errors are displayed locally, not exported as source-image copies by default. No demographic subgroup analysis is claimed because suitable identifiers and metadata are absent.

## 8. Current Outputs and Reproducibility

Notebook 01 produces dataset/protocol tables, the source-to-modelling row mapping, Train prior, classical Validation evidence and software versions. Descriptor extraction uses ordered parallel CPU blocks and a local content-keyed cache; changed pixels, descriptor implementation or dependency versions invalidate reuse. Each classical candidate has its own fitting cell and records fitted device, fit-and-serialisation time and Validation prediction time. CPU parallelism is bounded to four available workers; XGBoost selects CUDA when supported. Hardware and runtime overhead affect timing; CPU and GPU results need not be bitwise identical. Notebook 02 trains the two compact CNNs. Notebook 03 trains or fits four transfer CNN variants. Notebook 04 extracts frozen embeddings and fits five heads, including the hybrid, no-moment ablation and low-label head. The four stages own separate Validation prediction files. Notebook 05 restores all fitted models, selects and calibrates using Validation, evaluates Test and records task-specific analyses. Each stage writes named CSV/PNG outputs, replacing its owned current outputs on rerun. Data and weights stay in the configurable local Colab cache; they are not included in stage ZIPs. See the [execution guide](README.md#4-running-and-reviewing-the-study). Full data/model execution and independent reproduction remain outstanding.

## 9. Discussion, Limitations and Future Work

The main limitations are patch-level evidence, source shift that represents a specific centre rather than general clinical populations, a single seed, differing pretrained resources and computational budgets, absent patient IDs and no prospective evaluation. Full transformer fine-tuning, patient-level mammography or CXR cohorts and demographic subgroup validation require separately justified data and protocols. Candidate datasets include [CBIS-DDSM](https://www.cancerimagingarchive.net/collection/cbis-ddsm/), [VinDr-Mammo](https://physionet.org/content/vindr-mammo/1.0.0/) and INbreast for separately defined mammographic endpoints, and EyePACS, APTOS, IDRiD or Messidor for retinal grading. These are not acquired here; verify access, licence, patient/exam grouping and target semantics before using them. BI-RADS is not pathology-confirmed cancer. Cytology adequacy requires specimen-level labelled cytology (not PathMNIST); N057 finding localisation and report discrepancy are owned by the detection/reliability and multimodal studies. Pretrained representations do not establish medical reasoning. Later MIP11 encoders may be reused when available and scientifically compatible.

Sources: [MedMNIST official documentation](https://medmnist.com/), [MedMNIST+](https://doi.org/10.5281/zenodo.10519652), [MedMNIST v2 paper](https://doi.org/10.1038/s41597-022-01721-8), [original colorectal histology dataset study](https://doi.org/10.1371/journal.pmed.1002730), [DINOv2](https://github.com/facebookresearch/dinov2), [Torchvision models](https://pytorch.org/vision/stable/models.html). PathMNIST is distributed under CC BY 4.0; verify other dataset and pretrained-weight terms independently of repository code licensing.
