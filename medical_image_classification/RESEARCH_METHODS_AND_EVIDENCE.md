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
| Linear SVM | Extended features; StandardScaler and SGDClassifier, squared-hinge loss, L2, alpha 0.0001, max_iter 1000, tol 0.001; three-fold Train-only sigmoid calibration, up to three parallel folds |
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

### Notebook 01: classical candidates

The recorded source cohort (MedMNIST 3.0.2, 64-pixel RGB) comprised 107,180 patches, of which 89,996/10,004/7,180 were assigned to Training/Validation/Test. Exact pixel grouping required zero reassignments; all nine classes were present in Training and Validation. The Test targets and scores were not used here. Feature preparation took 228.7 seconds using two CPU workers and produced 385-dimensional descriptors for all development patches.

| Model | Accuracy | Balanced accuracy | Macro F1 | Macro AUROC | Macro AP | Fit + predict (s) | Device |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Class prior | 0.1431 | 0.1111 | 0.0278 | 0.5000 | 0.1111 | — | — |
| HOG/colour logistic | 0.7710 | 0.7655 | 0.7663 | 0.9544 | 0.7817 | 38.24 | cpu |
| Extended logistic | 0.8242 | 0.8184 | 0.8230 | 0.9651 | 0.8250 | 37.96 | cpu |
| Linear SVM | 0.7965 | 0.7939 | 0.7903 | 0.9714 | 0.8433 | 479.03 | cpu |
| Random Forest | 0.8682 | 0.8643 | 0.8650 | 0.9878 | 0.9282 | 143.99 | cpu |
| XGBoost | 0.9063 | 0.9047 | 0.9044 | 0.9931 | 0.9566 | 11.60 | cuda:0 |

The extended logistic descriptor improved macro F1 by 0.0567 over HOG/colour logistic, under the same 40-iteration budget. Both SGD logistic fits reached the maximum iteration count before convergence; their reported scores represent fixed-budget fits rather than optimised solutions. The calibrated SGD-based SVM achieved 0.7903 macro F1, below the earlier LinearSVC configuration (0.8680); Random Forest achieved 0.8650. The new SVM's cancer-associated stroma recall was 0.3981, illustrating the need for per-class analysis. XGBoost led this stage on all reported aggregate discrimination metrics and achieved NLL 0.3229 and Brier score 0.1518. Its per-class F1 ranged from 0.8103 (normal colon mucosa) to 0.9924 (background); cancer-associated stroma achieved 0.8225. The class prior's very low top-label ECE (0.000027) is compatible with constant confidence close to the majority frequency, despite chance-level AUROC and very low macro F1. ECE must not be interpreted independently of discrimination.

Timing covers model fitting, checkpoint serialisation and Validation prediction, excluding the shared descriptor preparation. XGBoost used CUDA; the other fitted models used CPU. XGBoost took 11.60 seconds and the calibrated SGD SVM 479.03 seconds. The earlier LinearSVC configuration took 1,776.14 seconds. The lower SVM runtime accompanies a reduction in macro F1; these comparisons are specific to the recorded configurations and environments, not controlled hardware speedups or general latency guarantees. XGBoost reported a device mismatch and DMatrix prediction fallback for CPU inputs; the recorded prediction finished. The GPU model is not established by the available CUDA label. The [installed versions](output/01_software.csv) identify the software environment, including scikit-learn 1.6.1 and XGBoost 3.4.1.

Evidence: [protocol](output/01_protocol.csv), [class support](output/01_class_support.csv), [Validation metrics](output/01_validation_metrics.csv), [per-class metrics](output/01_validation_per_class.csv), [runtime](output/01_classical_runtime.csv) and the [executed notebook](code/notebooks/01_classification_foundations_and_classical_ml.ipynb). These are descriptive Validation results from the recorded run, not an independent reproduction or clinical validation. Overall selection across the 17 candidates and Test evaluation remain separate stages.

### Notebook 02: compact convolutional networks

Both compact CNNs used the same 89,996 Training and 10,004 Validation patches and 94,857 trainable parameters. Native 64-pixel images were normalised with fixed ImageNet statistics; random horizontal flips were restricted to Training. The two eight-epoch fits used a Tesla T4 with the same architecture, optimiser, seed and batch budget. Weighted cross-entropy is normalised by the sum of target-class weights; the two Training objectives are not identical losses.

| Model | Accuracy | Balanced accuracy | Macro F1 | Macro AUROC | Macro AP | NLL | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact CNN | 0.9559 | 0.9597 | 0.9572 | 0.9991 | 0.9936 | 0.1365 | 0.0701 | 0.0065 |
| Weighted compact CNN | 0.9449 | 0.9520 | 0.9457 | 0.9987 | 0.9914 | 0.1637 | 0.0818 | 0.0038 |

Both greatest Validation macro F1 values occurred at epoch eight. Summed epoch times (including Validation evaluation) were 307.79 and 304.68 seconds, excluding final checkpoint restoration and prediction. The unweighted CNN improved macro F1 by 0.0528 over XGBoost and by 0.0114 over the weighted CNN. Validation fluctuations persisted despite decreasing Training objectives, so optimality is not established.

Class weighting improved debris F1 from 0.9361 to 0.9624, but reduced normal colon mucosa, mucus and colorectal adenocarcinoma epithelium F1. Cancer-associated stroma remained the lowest-F1 class for both CNNs (0.8748 and 0.8762). The unweighted CNN's stroma recall was 0.9895, with precision 0.7839; 108 debris and 128 smooth-muscle patches were classified as stroma. The weighted variant had lower ECE, but the unweighted model had lower NLL and Brier score. No broad conclusion about class weighting or clinical calibration follows from a single-seed patch-level comparison.

Evidence: [training history](output/02_training_history.csv), [Validation predictions](output/02_validation_predictions.csv), [metrics](output/02_validation_metrics.csv), [per-class metrics](output/02_validation_per_class.csv), [software versions](output/02_software.csv) and [executed notebook](code/notebooks/02_convolutional_neural_networks.ipynb). Both candidates are retained for the overall comparison; the unweighted compact CNN remains the intended feature source for Notebook 04, not a Test-selected model.

### Notebook 03: advanced CNNs and transfer learning

All four candidates used 89,996 Training and 10,004 Validation patches, native 64-pixel inputs, ImageNet initialisation, AdamW and six epochs on a Tesla T4. Frozen ResNet-18 has 11,181,129 total parameters; only the 4,617 classifier parameters are trainable. Its BatchNorm running statistics remain fixed.

| Model | Accuracy | Balanced accuracy | Macro F1 | Macro AUROC | Macro AP | NLL | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 fine-tuned | 0.9867 | 0.9867 | 0.9867 | 0.9997 | 0.9980 | 0.0467 | 0.0221 | 0.0049 |
| ResNet-18 frozen | 0.8849 | 0.8870 | 0.8862 | 0.9906 | 0.9422 | 0.3284 | 0.1680 | 0.0270 |
| DenseNet-121 | 0.9904 | 0.9907 | 0.9905 | 0.9998 | 0.9993 | 0.0282 | 0.0143 | 0.0024 |
| EfficientNet-B0 | 0.9893 | 0.9892 | 0.9893 | 0.9997 | 0.9986 | 0.0371 | 0.0173 | 0.0013 |

| Model | Trainable parameters | Best epoch | Summed epoch time (s) |
| --- | ---: | ---: | ---: |
| ResNet-18 fine-tuned | 11,181,129 | 5 | 316.54 |
| ResNet-18 frozen | 4,617 | 6 | 250.04 |
| DenseNet-121 | 6,963,081 | 6 | 908.68 |
| EfficientNet-B0 | 4,019,077 | 4 | 549.37 |

Times sum all six epoch measurements including Validation evaluation, excluding model acquisition and final checkpoint restoration/prediction.

Fine-tuning ResNet-18 improved macro F1 by 0.1005 relative to the frozen-backbone configuration under the same six-epoch budget. The frozen configuration performed below XGBoost (0.9044), while all three fully fine-tuned models exceeded the compact CNN (0.9572). DenseNet-121 led this recorded stage in macro F1, accuracy, balanced accuracy, macro AUROC, macro AP, NLL and Brier score; EfficientNet-B0 had the lowest top-label ECE. DenseNet-121 classified 9,908 of 10,004 Validation patches correctly, compared with 9,897 for EfficientNet-B0. Their macro F1 difference was only 0.00113 (0.113 percentage points); a single-seed descriptive difference does not establish statistical superiority.

Cancer-associated stroma remained the lowest-F1 class for all four transfer models. DenseNet-121 improved its F1 to 0.9808, compared with 0.8748 for the unweighted compact CNN and 0.8225 for XGBoost. DenseNet-121 correctly classified all 1,057 background patches and had no background false positives in this Validation run; this is not evidence of perfect generalisation. It misclassified 96 patches overall. EfficientNet-B0 used approximately 42.3% fewer trainable parameters than DenseNet-121 and less measured epoch time. Resource comparisons are pipeline-specific, not matched FLOPs or clinical latency benchmarks.

Training cross-entropy decreased across all six epochs for each candidate, but Validation performance did not improve monotonically for the fully fine-tuned models. The selected ResNet-18 and EfficientNet-B0 checkpoints were at epochs five and four, respectively, rather than the final epoch. Both frozen and DenseNet-121 checkpoints were selected at epoch six. Retain all four candidates for the overall comparison.

Evidence: [training history](output/03_training_history.csv), [Validation predictions](output/03_validation_predictions.csv), [metrics](output/03_validation_metrics.csv), [per-class metrics](output/03_validation_per_class.csv), [software versions](output/03_software.csv) and [executed notebook](code/notebooks/03_advanced_cnn_and_transfer_learning.ipynb). All four prediction tables use the same Validation observations. Test and independent reproduction remain separate from these recorded results.

### Frozen encoders and hybrid heads (Notebook 04)

| Head | Correct / 10,004 | Macro F1 | Macro AUROC | Macro AP |
|---|---:|---:|---:|---:|
| ViT + CNN + Hu/GLCM | 9,818 | 0.98118 | 0.99950 | 0.99703 |
| ViT + CNN | 9,816 | 0.98097 | 0.99950 | 0.99703 |
| ViT-B/16 | 9,721 | 0.97175 | 0.99896 | 0.99358 |
| DINOv2-S/14 | 9,701 | 0.96955 | 0.99879 | 0.99268 |
| ViT-B/16 (25% labels) | 9,613 | 0.96095 | 0.99820 | 0.98887 |

Adding the compact CNN block to ViT increased macro F1 by 0.922 percentage points. Adding 13 Hu/GLCM features to that hybrid yielded two more correct patches overall and a further 0.021 percentage points in macro F1. Cancer-associated stroma had the lowest F1 for all five heads, and its F1 changed from 0.9602 to 0.9597 with the handcrafted block. The single run gives little evidence of a consistent benefit from those descriptors.

Reducing the labels used to fit the ViT head from 89,996 to 22,499 lowered macro F1 by 1.079 percentage points. Both heads used embeddings from the same extraction. DINOv2 processed 234 patches/s versus 94 for ViT (427.1 versus 1,068.3 seconds over Training and Validation). The two hybrids also shared 143.3 seconds of additional feature preparation. Summing the shared timings across heads would overstate the total cost.

All five heads were fitted for 12 epochs. DINOv2 reached its highest Validation macro F1 at epoch 10 and the other four heads at epoch 12. The recorded logits reproduce the aggregate and per-class metrics on the manifest-aligned Validation rows. See the [predictions](output/04_validation_predictions.csv), [per-class evidence](output/04_validation_per_class.csv), [training history](output/04_training_history.csv) and [resource measurements](output/04_resource_comparison.csv).

## 7. Robustness, Uncertainty and Additional Analyses

Apply fixed brightness multiplier 0.65 and source Gaussian blur radius 1.5 to the primary model's Test input. These artificial perturbations are bounded sensitivity analyses, not realistic guarantees of clinical robustness. Compare raw and temperature-scaled probabilities with reliability plots and risk–coverage curves retaining confidence ties. No clinical abstention threshold is selected on Test.

The paired bootstrap uses 500 resamples of exact-pixel groups of Test patches to compare selected-model macro F1 with the original HOG/colour logistic reference. All identical patches in a group receive the same resampling multiplicity. Its percentile interval is exploratory and conditional on fixed fitted models and independence between exact-image groups. It is not a patient-cluster interval. High-confidence errors are displayed locally, not exported as source-image copies by default. No demographic subgroup analysis is claimed because suitable identifiers and metadata are absent.

## 8. Current Outputs and Reproducibility

Notebook 01 produces dataset/protocol tables, the source-to-modelling row mapping, Train prior, classical Validation evidence and software versions. Descriptor extraction uses ordered parallel CPU blocks and a local content-keyed cache; changed pixels, descriptor implementation or dependency versions invalidate reuse. Each classical candidate has its own fitting cell and records fitted device, fit-and-serialisation time and Validation prediction time. CPU parallelism is bounded to four available workers; XGBoost selects CUDA when supported. Hardware and runtime overhead affect timing; CPU and GPU results need not be bitwise identical. Notebook 02 trains the two compact CNNs. Notebook 03 trains or fits four transfer CNN variants. Notebook 04 extracts frozen embeddings and fits five heads, including the hybrid, no-moment ablation and low-label head. The four stages own separate Validation prediction files. Notebook 05 restores all fitted models, selects and calibrates using Validation, evaluates Test and records task-specific analyses. Each stage writes named CSV/PNG outputs, replacing its owned current outputs on rerun. Data and weights stay in the configurable local Colab cache; they are not included in stage ZIPs. See the [execution guide](README.md#4-running-and-reviewing-the-study). Notebooks 01–04 have recorded execution and outputs. Held-out Test scoring, separate proxy-task results and independent reproduction remain outstanding.

## 9. Discussion, Limitations and Future Work

The main limitations are patch-level evidence, source shift that represents a specific centre rather than general clinical populations, a single seed, differing pretrained resources and computational budgets, absent patient IDs and no prospective evaluation. Full transformer fine-tuning, patient-level mammography or CXR cohorts and demographic subgroup validation require separately justified data and protocols. Candidate datasets include [CBIS-DDSM](https://www.cancerimagingarchive.net/collection/cbis-ddsm/), [VinDr-Mammo](https://physionet.org/content/vindr-mammo/1.0.0/) and INbreast for separately defined mammographic endpoints, and EyePACS, APTOS, IDRiD or Messidor for retinal grading. These are not acquired here; verify access, licence, patient/exam grouping and target semantics before using them. BI-RADS is not pathology-confirmed cancer. Cytology adequacy requires specimen-level labelled cytology (not PathMNIST); N057 finding localisation and report discrepancy are owned by the detection/reliability and multimodal studies. Pretrained representations do not establish medical reasoning. Later MIP11 encoders may be reused when available and scientifically compatible.

Sources: [MedMNIST official documentation](https://medmnist.com/), [MedMNIST+](https://doi.org/10.5281/zenodo.10519652), [MedMNIST v2 paper](https://doi.org/10.1038/s41597-022-01721-8), [original colorectal histology dataset study](https://doi.org/10.1371/journal.pmed.1002730), [DINOv2](https://github.com/facebookresearch/dinov2), [Torchvision models](https://pytorch.org/vision/stable/models.html). PathMNIST is distributed under CC BY 4.0; verify other dataset and pretrained-weight terms independently of repository code licensing.
