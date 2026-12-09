# Medical Image Classification: Research Methods and Evidence

This report follows one prediction from a colorectal tissue patch to the cross-centre Test comparison. It documents the fitted models, the decisions made on Validation and the limits of patch-level inference. The [study overview](README.md) introduces the five notebooks and their saved outputs.

## 1. Research Objective and Scope

Compare practical configured pipelines for nine-class colorectal histology patch classification, progressing from a no-image reference and classical descriptors through convolutional networks, transfer learning, frozen vision encoders and hybrid features. Separate experiments introduce binary, multilabel and ordinal medical classification. The aim is reproducible educational research, not patient diagnosis or clinical deployment.

## 2. Data Sources, Cohort and Target Definitions

### 2.1 Histology source and prediction unit

The common benchmark is PathMNIST, based on NCT-CRC-HE-100K and CRC-VAL-HE-7K, using MedMNIST+ 64-pixel RGB images. The published Train/Validation/Test counts are 89,996/10,004/7,180; actual counts and class support are recorded on acquisition. The Test set originates from another clinical centre. Each 64 × 64 RGB patch is a crop from a colorectal tissue section with one reference tissue class. Each model contributes one prediction per patch to the Test metrics. The modelling row index and original publisher split and row index trace a prediction back to its source patch. The archive supplies no patient identifier with which to group patches, check patient overlap across partitions or estimate patient-level performance. A patient contributing several patches can therefore contribute several observations to the reported metrics.

### 2.2 Independent medical targets

Each additional task uses the corresponding official 28-pixel MedMNIST archive, with the same independent exact-pixel grouping procedure. PneumoniaMNIST has a binary pneumonia label; ChestMNIST has multiple non-exclusive chest X-ray labels; RetinaMNIST has five ordered diabetic-retinopathy severity grades. BreastMNIST is included only in the catalogue and refers to ultrasound. No assumption is made that these datasets share patients, acquisition settings or label semantics.

## 3. Data Preparation and Representations

### 3.1 Patch identity and exact-image grouping

Retain original publisher partition and row indices, RGB images and integer labels. Before fitting, group exact raw pixel arrays and allocate all observations in each group to the highest-priority publisher partition represented in that group: Test, then Validation, then Training. This preserves all source rows, maintains the entire publisher Test and changes only assignments required to prevent cross-partition exact overlap. The grouping uses raw pixels without consulting Test targets or scores. Record source and assigned counts in the existing protocol table and use the mapping for subsequent stages. Compute Training channel mean/std on assigned patches. Repeated rows within a partition remain and may affect sample-weighted estimates; exact grouping does not establish patient independence or remove near-duplicates.

### 3.2 Neural inputs and fixed descriptors

CNNs use native 64-pixel RGB images, fixed ImageNet channel normalisation and Train-only horizontal flips. Transformer encoders use deterministic resizing to 224 pixels; interpolation introduces no additional source detail. No cross-split scaling or augmentation of the clean evaluation set is used.

The original 372-dimensional descriptor comprises 324 HOG values (9 orientations, 16 × 16 cells, 2 × 2 blocks, L2-Hys) and 48 RGB histogram values (16 bins/channel). The extended 385-dimensional vector adds seven transformed Hu moments and six GLCM properties, averaged over 0 and 90 degrees at distance one with 16 quantisation levels. Moment features are intensity-derived, not segmented anatomical shape. The hybrid concatenates L2-normalised ViT-B/16 embeddings, compact CNN embeddings (128 dimensions) and Hu/GLCM features (13 dimensions). Additional tasks use flattened intensities and Training-fitted scaling rather than claiming disease-specific feature optimisation.

## 4. Experimental Design and Evaluation

### 4.1 Fitting, selection and the held-out centre

Use the assigned image-disjoint PathMNIST Train and Validation cohorts for development. Neural checkpoints are selected at greatest Validation macro F1, retaining the first tied epoch. The primary candidate is selected by greatest Validation macro F1, using the fixed order in [config.py](code/src/config.py) for ties. Fit each scalar temperature using Validation logits only. Do not refit on Validation; restore the selected checkpoints for Test in Notebook 05. Evaluate all candidates on the same assigned Test patches as descriptive comparisons, not Test-based selection. If exact grouping expands Test, also report performance on the original publisher Test separately; only that subset retains the original centre definition.

### 4.2 Metrics and prediction alignment

Metrics are accuracy, balanced accuracy, macro F1 over the nine classes, macro one-vs-rest AUROC where all classes are present, macro average precision over present classes, negative log likelihood (computed using log-sum-exp), multiclass Brier score, ten-bin top-label ECE and per-class precision, recall, specificity, F1, one-vs-rest AUROC and average precision with support. Undefined per-class denominators are NaN; nine-class macro F1 uses zero_division=0. Classical probabilities are clipped and logged to provide softmax-compatible scores. Reconcile prediction tables against source IDs and labels before comparison. Each fitted checkpoint and its Validation predictions carry the same fit identifier; both hybrid heads record the specific compact CNN fit used to construct its input features. Notebook 05 checks these identities before Test scoring and verifies the deterministic class prior against Training labels. A mismatch requires regeneration of the affected stage, not selection using stale predictions. Calibration is an assessment, not proof of calibrated clinical risk.

### 4.3 Task-specific thresholds and ordinal decisions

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

### Training budgets

All neural candidates use AdamW with weight decay 0.0001 and seed 17.

| Family | Epochs | Learning rate | Training batch size |
| --- | ---: | ---: | ---: |
| Compact CNNs | 8 | 0.001 | 128 |
| Transfer CNNs | 6 | 0.0001 | 64 |
| Frozen-encoder and hybrid heads | 12 | 0.001 | 256 |

Encoder feature extraction uses batches of 32. DINOv2 uses revision ed25f3a31f01632728cabb09d1542f84ab7b0056 and safetensors. Frozen features are extracted before head training; a deterministic stratified subset restricts only the head-labelled sample count in the low-label variant. The hybrid uses the full-data compact CNN trained in stage 02. See [configuration](code/src/config.py), [training](code/src/training.py) and [model definitions](code/src/image_models.py). Model configuration, software versions and selected checkpoints are retained. Proxy logistic models use max_iter 100 and seed 17. Nominal RetinaMNIST probabilities are computed using normalised one-vs-rest sigmoid scores in log space for numerical stability. Cumulative grade probabilities are validated for shape, finiteness, bounds and unit row sum.

## 6. Results and Comparative Analysis

### 6.1 Classical candidates on Validation

The recorded source cohort (MedMNIST 3.0.2, 64-pixel RGB) comprised 107,180 patches, of which 89,996/10,004/7,180 were assigned to Training/Validation/Test. Exact pixel grouping required zero reassignments; all nine classes were present in Training and Validation. The Test targets and scores were not used here. Feature preparation produced 385-dimensional descriptors for all development patches.

| Model | Accuracy | Balanced accuracy | Macro F1 | Macro AUROC | Macro AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Class prior | 0.1431 | 0.1111 | 0.0278 | 0.5000 | 0.1111 |
| HOG/colour logistic | 0.7710 | 0.7655 | 0.7663 | 0.9544 | 0.7817 |
| Extended logistic | 0.8242 | 0.8184 | 0.8230 | 0.9651 | 0.8250 |
| Linear SVM | 0.7965 | 0.7939 | 0.7903 | 0.9714 | 0.8433 |
| Random Forest | 0.8682 | 0.8643 | 0.8650 | 0.9878 | 0.9282 |
| XGBoost | 0.9063 | 0.9047 | 0.9044 | 0.9931 | 0.9566 |

The extended logistic descriptor improved macro F1 by 0.0567 over HOG/colour logistic, under the same 40-iteration budget. Both SGD logistic fits reached the maximum iteration count before convergence; their reported scores represent fixed-budget fits rather than optimised solutions. The calibrated SGD-based SVM achieved 0.7903 macro F1, below the earlier LinearSVC configuration (0.8680); Random Forest achieved 0.8650. The new SVM's cancer-associated stroma recall was 0.3981, illustrating the need for per-class analysis. XGBoost led this stage on all reported aggregate discrimination metrics and achieved NLL 0.3229 and Brier score 0.1518. Its per-class F1 ranged from 0.8103 (normal colon mucosa) to 0.9924 (background); cancer-associated stroma achieved 0.8225. The class prior's very low top-label ECE (0.000027) is compatible with constant confidence close to the majority frequency, despite chance-level AUROC and very low macro F1. ECE must not be interpreted independently of discrimination.

XGBoost used CUDA; the other classical fits used CPU. XGBoost reported a device mismatch and DMatrix fallback for CPU inputs; prediction completed. The [installed versions](output/01_software.csv) identify the software environment.

Evidence: [protocol](output/01_protocol.csv), [class support](output/01_class_support.csv), [Validation metrics](output/01_validation_metrics.csv), [per-class metrics](output/01_validation_per_class.csv) and the [executed notebook](code/notebooks/01_classification_foundations_and_classical_ml.ipynb). These are descriptive Validation results from the recorded run, not an independent reproduction or clinical validation. Overall selection across the 17 candidates and Test evaluation remain separate stages.

### 6.2 Compact convolutional networks on Validation

Both compact CNNs used the same 89,996 Training and 10,004 Validation patches and 94,857 trainable parameters. Native 64-pixel images were normalised with fixed ImageNet statistics; random horizontal flips were restricted to Training. The two eight-epoch fits used a Tesla T4 with the same architecture, optimiser, seed and batch budget. Weighted cross-entropy is normalised by the sum of target-class weights; the two Training objectives are not identical losses.

| Model | Accuracy | Balanced accuracy | Macro F1 | Macro AUROC | Macro AP | NLL | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact CNN | 0.9608 | 0.9636 | 0.9611 | 0.9992 | 0.9941 | 0.1209 | 0.0610 | 0.0070 |
| Weighted compact CNN | 0.9379 | 0.9459 | 0.9389 | 0.9985 | 0.9898 | 0.1863 | 0.0935 | 0.0037 |

Both highest Validation macro F1 values occurred at epoch eight. The unweighted CNN improved macro F1 by 0.0567 over XGBoost and by 0.0222 over the weighted CNN. Validation fluctuations persisted despite decreasing Training objectives, so optimality is not established.

Class weighting improved debris F1 from 0.9395 to 0.9549, but reduced mucus, smooth muscle, normal colon mucosa, cancer-associated stroma and colorectal adenocarcinoma epithelium F1. Stroma remained the lowest-F1 class for both CNNs (0.9018 and 0.8628). The unweighted CNN's stroma recall was 0.9837 with precision 0.8324. The weighted variant had lower ECE, but the unweighted model had lower NLL and Brier score. No broad conclusion about class weighting or clinical calibration follows from a single-seed patch-level comparison.

Evidence: [training history](output/02_training_history.csv), [Validation predictions](output/02_validation_predictions.csv), [metrics](output/02_validation_metrics.csv), [per-class metrics](output/02_validation_per_class.csv), [software versions](output/02_software.csv) and [executed notebook](code/notebooks/02_convolutional_neural_networks.ipynb). Both candidates are retained for the overall comparison; the unweighted compact CNN remains the intended feature source for Notebook 04, not a Test-selected model. The recorded Notebook 04 hybrids were regenerated with the current compact CNN fit; Notebook 05 checked their dependency identities before Test scoring.

### 6.3 Transfer learning on Validation

All four candidates used 89,996 Training and 10,004 Validation patches, native 64-pixel inputs, ImageNet initialisation, AdamW and six epochs on a Tesla T4. Frozen ResNet-18 has 11,181,129 total parameters; only the 4,617 classifier parameters are trainable. Its BatchNorm running statistics remain fixed.

| Model | Accuracy | Balanced accuracy | Macro F1 | Macro AUROC | Macro AP | NLL | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 fine-tuned | 0.9862 | 0.9865 | 0.9862 | 0.9997 | 0.9981 | 0.0458 | 0.0216 | 0.0026 |
| ResNet-18 frozen | 0.8849 | 0.8870 | 0.8862 | 0.9906 | 0.9422 | 0.3284 | 0.1680 | 0.0270 |
| DenseNet-121 | 0.9923 | 0.9920 | 0.9921 | 0.9999 | 0.9993 | 0.0258 | 0.0127 | 0.0015 |
| EfficientNet-B0 | 0.9893 | 0.9891 | 0.9894 | 0.9997 | 0.9986 | 0.0375 | 0.0171 | 0.0019 |

| Model | Trainable parameters | Best epoch |
| --- | ---: | ---: |
| ResNet-18 fine-tuned | 11,181,129 | 6 |
| ResNet-18 frozen | 4,617 | 6 |
| DenseNet-121 | 6,963,081 | 6 |
| EfficientNet-B0 | 4,019,077 | 4 |

Fine-tuning ResNet-18 improved macro F1 by 0.1000 relative to the frozen-feature-extractor configuration under the same six-epoch budget. The frozen configuration performed below XGBoost (0.9044), while all three fully fine-tuned models exceeded the latest compact CNN (0.9611). DenseNet-121 led this recorded stage in macro F1, accuracy, balanced accuracy, macro AUROC and macro AP, and achieved the lowest NLL, Brier score and top-label ECE. DenseNet-121 correctly classified 9,927 of 10,004 Validation patches, compared with 9,897 for EfficientNet-B0. Their macro F1 difference was 0.00271 (0.271 percentage points); a single-seed descriptive comparison does not establish statistical superiority.

Cancer-associated stroma remained the lowest-F1 class for all four transfer models. DenseNet-121 improved its F1 to 0.9822, compared with 0.9018 for the latest unweighted compact CNN and 0.8225 for XGBoost. DenseNet-121 correctly classified all 1,057 background patches and had no background false positives in this Validation run; this is not evidence of perfect generalisation. It misclassified 77 patches overall. EfficientNet-B0 used approximately 42.3% fewer trainable parameters than DenseNet-121.

Training cross-entropy decreased across all six epochs for each candidate. Validation macro F1 increased monotonically for both ResNet-18 variants and DenseNet-121, with their best checkpoints at epoch six. EfficientNet-B0 peaked at epoch four. Retain all four candidates for the overall comparison.

Evidence: [training history](output/03_training_history.csv), [Validation predictions](output/03_validation_predictions.csv), [metrics](output/03_validation_metrics.csv), [per-class metrics](output/03_validation_per_class.csv), [software versions](output/03_software.csv) and [executed notebook](code/notebooks/03_advanced_cnn_and_transfer_learning.ipynb). All four prediction tables use the same Validation observations. Test and independent reproduction remain separate from these recorded results.

### 6.4 Frozen encoders, hybrid features and label efficiency

The completed run fitted all five classifiers on the defined development cohort. The hybrid training cell checked the fitted compact CNN identity against the Notebook 02 predictions before feature extraction.

| Head | Correct / 10,004 | Macro F1 | Macro AUROC | Macro AP |
|---|---:|---:|---:|---:|
| ViT + CNN + Hu/GLCM | 9,821 | 0.98150 | 0.99952 | 0.99708 |
| ViT + CNN | 9,817 | 0.98110 | 0.99952 | 0.99708 |
| ViT-B/16 | 9,721 | 0.97175 | 0.99896 | 0.99358 |
| DINOv2-S/14 | 9,701 | 0.96955 | 0.99879 | 0.99268 |
| ViT-B/16 (25% labels) | 9,613 | 0.96095 | 0.99820 | 0.98887 |

Adding the compact CNN block to ViT increased macro F1 by 0.935 percentage points. Adding 13 Hu/GLCM features yielded 4 more correct patches and a further 0.040 percentage points in macro F1. Cancer-associated stroma had the lowest F1 for all five classifiers. Its F1 improved from 0.9339 for ViT to 0.9598 for ViT + CNN; adding Hu/GLCM changed it only marginally (0.9597). The single run gives little evidence of a consistent benefit from those descriptors.

Reducing the labels used to fit the ViT classifier from 89,996 to 22,499 lowered macro F1 by 1.079 percentage points. Both classifiers used embeddings from the same extraction. The full hybrid achieved the lowest NLL (0.0694), while DINOv2 achieved the lowest top-label ECE (0.0075). These results distinguish discrimination from calibration.

All five classifiers were fitted for 12 epochs. DINOv2 reached its highest Validation macro F1 at epoch 10 and the other four at epoch 12. The saved predictions contain the same 10,004 ordered sample identifiers and labels per candidate, and their argmax correct counts agree with the reported accuracy. See the [predictions](output/04_validation_predictions.csv), [Validation metrics](output/04_validation_metrics.csv), [per-class evidence](output/04_validation_per_class.csv) and [training history](output/04_training_history.csv).

### 6.5 Held-out comparison on the cross-centre Test set

All 17 candidates were restored using their matching fitted identities (the class prior is deterministic). The 7,180 assigned Test patches coincide with the publisher Test; no reassignment was needed for PathMNIST. DenseNet-121 was selected on Validation with macro F1 0.9921 and temperature 1.0820. The table reports raw Test scores in Validation ranking order, not Test selection.

| Candidate | Validation macro F1 | Test accuracy | Test balanced accuracy | Test macro F1 | Test macro AUROC | Test macro AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DenseNet-121 (primary) | 0.9921 | 0.9450 | 0.9266 | 0.9245 | 0.9946 | 0.9669 |
| EfficientNet-B0 | 0.9894 | 0.9538 | 0.9404 | 0.9386 | 0.9965 | 0.9743 |
| ResNet-18 fine-tuned | 0.9862 | 0.9238 | 0.8971 | 0.8933 | 0.9925 | 0.9386 |
| ViT + CNN + Hu/GLCM | 0.9815 | 0.9384 | 0.8894 | 0.8966 | 0.9959 | 0.9563 |
| ViT + CNN | 0.9811 | 0.9382 | 0.8889 | 0.8963 | 0.9959 | 0.9562 |
| ViT-B/16 | 0.9717 | 0.9383 | 0.9013 | 0.9042 | 0.9951 | 0.9476 |
| DINOv2-S/14 | 0.9695 | 0.9269 | 0.8910 | 0.8930 | 0.9933 | 0.9195 |
| Compact CNN | 0.9611 | 0.8919 | 0.8720 | 0.8686 | 0.9846 | 0.9271 |
| ViT-B/16 (25% labels) | 0.9610 | 0.9269 | 0.8897 | 0.8883 | 0.9940 | 0.9369 |
| Weighted CNN | 0.9389 | 0.9031 | 0.8854 | 0.8805 | 0.9803 | 0.9201 |
| XGBoost | 0.9044 | 0.8400 | 0.8053 | 0.8032 | 0.9765 | 0.8536 |
| ResNet-18 frozen | 0.8862 | 0.8809 | 0.8547 | 0.8454 | 0.9878 | 0.8880 |
| Random Forest | 0.8650 | 0.8361 | 0.7913 | 0.7922 | 0.9723 | 0.8445 |
| Extended logistic | 0.8230 | 0.7408 | 0.7225 | 0.7158 | 0.9109 | 0.6561 |
| Linear SVM | 0.7903 | 0.7838 | 0.7578 | 0.7485 | 0.9477 | 0.7453 |
| HOG/colour logistic | 0.7663 | 0.7189 | 0.7082 | 0.6990 | 0.8998 | 0.6463 |
| Class prior | 0.0278 | 0.1717 | 0.1111 | 0.0326 | 0.5000 | 0.1111 |

EfficientNet-B0 leads the descriptive Test macro F1 comparison (0.9386), whereas the Validation-selected DenseNet-121 achieves 0.9245. Keep DenseNet-121 as the primary model. Its Validation-to-Test macro F1 decrease is 0.0676; stroma is its lowest-F1 Test class (0.8173, recall 0.7387, precision 0.9147). It correctly classifies 6,785 patches and misclassifies 395. The weighted compact CNN exceeds its unweighted counterpart on Test despite the opposite Validation ordering. The hybrid advantage over ViT alone observed on Validation does not persist for Test macro F1. These differences describe the configured pipelines under a particular source shift, not general clinical superiority.

| Primary probability metric | Raw Test | Validation-calibrated Test |
| --- | ---: | ---: |
| NLL | 0.2092 | 0.2001 |
| Brier score | 0.0880 | 0.0873 |
| ECE | 0.0255 | 0.0224 |

A positive scalar temperature preserves the argmax, but can alter one-vs-rest probability rankings. Calibration improves the primary probability metrics here; it does not uniformly improve every candidate. See [selection and temperatures](output/05_validation_selection.csv), [Test metrics](output/05_test_metrics.csv), [per-class metrics](output/05_per_class_metrics.csv) and [confusion matrix](output/05_primary_confusion.png).

## 7. Robustness, Uncertainty and Additional Analyses

### 7.1 Controlled image shifts and paired uncertainty

Apply fixed brightness multiplier 0.65 and source Gaussian blur radius 1.5 to the primary model's Test input. These artificial perturbations are bounded sensitivity analyses, not realistic guarantees of clinical robustness. Compare raw and temperature-scaled probabilities with reliability plots and risk–coverage curves retaining confidence ties. No clinical abstention threshold is selected on Test.

The paired bootstrap uses 500 resamples of exact-pixel groups of Test patches to compare selected-model macro F1 with the original HOG/colour logistic reference. All identical patches in a group receive the same resampling multiplicity. Its percentile interval is exploratory and conditional on fixed fitted models and independence between exact-image groups. It is not a patient-cluster interval. High-confidence errors are displayed locally, not exported as source-image copies by default. No demographic subgroup analysis is claimed because suitable identifiers and metadata are absent.

**Recorded robustness and uncertainty.** Primary macro F1 is 0.9245 on clean patches, 0.4601 under brightness factor 0.65 and 0.4827 under Gaussian blur radius 1.5 pixels. The calibrated risk–coverage curve gives 5.50% error at full coverage and approximately 1.25% at 80% coverage; this is descriptive, not a selected threshold. The paired macro F1 difference versus HOG/colour logistic regression is 0.2256 (95% percentile interval 0.2143–0.2378; 7,180 exact-pixel groups). High-confidence errors include stroma predicted as smooth muscle. See [perturbation metrics](output/05_perturbation_metrics.csv), [risk–coverage](output/05_primary_risk_coverage.csv), [paired interval](output/05_paired_patch_interval.csv) and [error table](output/05_primary_errors.csv).

### 7.2 Binary, multilabel and ordinal experiments

 PneumoniaMNIST retains 624 Test images (390 positives); ten source rows were reassigned across development partitions. Its F1 is 0.8632, sensitivity 0.9872, specificity 0.5000, AUROC 0.7672 and AP 0.7821. ChestMNIST retains 22,434 assigned Test images (three rows reassigned across partitions, one additional Test image). Its 14 finding-specific F1 scores range from 0 (emphysema) to 0.3234 (effusion); pneumonia sensitivity is 0.0041 despite specificity 0.9984. Rare findings and weak flattened-intensity representations limit the baseline.

| RetinaMNIST metric (400 Test images) | Nominal | Cumulative ordinal |
| --- | ---: | ---: |
| Accuracy | 0.5025 | 0.4825 |
| MAE | 0.8375 | 0.7625 |
| Macro F1 | 0.3067 | 0.3582 |
| Quadratic weighted kappa | 0.4703 | 0.5235 |
| Within one grade | 0.7450 | 0.8025 |
| Above Training sharpness threshold: MAE | 0.8305 | 0.7712 |
| At or below threshold: MAE | 0.8913 | 0.6957 |

The ordinal decision selected on Validation is argmax; both methods retain the same 400 Test images and 88.5% are above the Training-derived sharpness threshold. The ordinal model reduces grade error despite lower exact-grade accuracy. This does not establish clinical gradability. All 800 grade probability rows were checked for valid finite unit-sum probabilities in the saved evidence. SGD convergence warnings indicate fixed-budget fits; do not interpret them as converged optimised solutions. See [PneumoniaMNIST](output/05_pneumoniamnist_metrics.csv), [ChestMNIST](output/05_chestmnist_metrics.csv) and [RetinaMNIST](output/05_retinamnist_metrics.csv).

## 8. Current Outputs and Reproducibility

### 8.1 From saved predictions to reported results

| Producer | Evidence to inspect | Downstream use |
| --- | --- | --- |
| 01 · Source and classical models | [Protocol](output/01_protocol.csv), [class support](output/01_class_support.csv), [classical metrics](output/01_validation_metrics.csv) | The manifest identifies each modelling row. The Training prior supplies the no-image reference. |
| 02 · Compact CNNs | [Aligned predictions](output/02_validation_predictions.csv), [epoch histories](output/02_training_history.csv) | The unweighted CNN checkpoint supplies the embedding block in both stage-04 hybrids. |
| 03 · Transfer CNNs | [Aligned predictions](output/03_validation_predictions.csv), [class-specific metrics](output/03_validation_per_class.csv) | Four candidates enter the common Validation comparison. |
| 04 · Frozen and hybrid heads | [Aligned predictions](output/04_validation_predictions.csv), [metrics](output/04_validation_metrics.csv) | Five candidates enter selection with the same Validation IDs and labels. |
| 05 · Final evaluation | [Validation selection and temperatures](output/05_validation_selection.csv), [Test metrics](output/05_test_metrics.csv), [paired interval](output/05_paired_patch_interval.csv) | Reconcile the fixed primary model, its held-out performance and the exploratory comparison with the classical reference. |

### 8.2 Recorded execution and regeneration

All five notebooks have saved execution outputs. The [run guide](README.md#4-running-and-reviewing-the-study) lists the stage order and checkpoint dependencies. Each stage replaces its own CSV and PNG files on rerun. The stage ZIPs contain derived evidence. Data and fitted weights reside in the configurable Colab cache and must be available to regenerate dependent stages.

Classical descriptors use ordered CPU blocks and a cache keyed to image content, descriptor implementation and dependency versions. Each classical fitting cell records its device. CPU parallelism is limited to four available workers and XGBoost selects CUDA when supported. CPU and GPU fits may differ numerically.

The [study requirements](requirements.txt) specify Transformers 5.24.1, matching the [Notebook 04](output/04_software.csv) and [Notebook 05](output/05_software.csv) environment records. The notebook setup installs missing packages. Independent reproduction in a fresh environment and independent inspection of the local checkpoints remain unverified.

## 9. Discussion, Limitations and Future Work

The main limitations are patch-level evidence, source shift that represents a specific centre rather than general clinical populations, a single seed, differing pretrained resources and computational budgets, absent patient IDs and no prospective evaluation. Full transformer fine-tuning, patient-level mammography or CXR cohorts and demographic subgroup validation require separately justified data and protocols. Candidate datasets include [CBIS-DDSM](https://www.cancerimagingarchive.net/collection/cbis-ddsm/), [VinDr-Mammo](https://physionet.org/content/vindr-mammo/1.0.0/) and INbreast for separately defined mammographic endpoints, and EyePACS, APTOS, IDRiD or Messidor for retinal grading. These are not acquired here; verify access, licence, patient/exam grouping and target semantics before using them. BI-RADS is not pathology-confirmed cancer. Cytology adequacy requires specimen-level labelled cytology (not PathMNIST); N057 finding localisation and report discrepancy are owned by the detection/reliability and multimodal studies. Pretrained representations do not establish medical reasoning. Later MIP11 encoders may be reused when available and scientifically compatible.

Sources: [MedMNIST official documentation](https://medmnist.com/), [MedMNIST+](https://doi.org/10.5281/zenodo.10519652), [MedMNIST v2 paper](https://doi.org/10.1038/s41597-022-01721-8), [original colorectal histology dataset study](https://doi.org/10.1371/journal.pmed.1002730), [DINOv2](https://github.com/facebookresearch/dinov2), [Torchvision models](https://pytorch.org/vision/stable/models.html). PathMNIST is distributed under CC BY 4.0; verify other dataset and pretrained-weight terms independently of repository code licensing.
