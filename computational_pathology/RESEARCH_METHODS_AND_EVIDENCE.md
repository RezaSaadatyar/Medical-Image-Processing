# Computational Pathology: Research Methods and Evidence

This document defines the implemented methods for two distinct pathology experiments. The [README](README.md) provides the execution sequence. Original-data execution and empirical validation remain pending.

## 1. Research Objective and Scope

Investigate central-region tumour classification from H&E patches and bag-level classification from deliberately constructed sets of real patches sharing a source slide. Examine colour normalisation and the effect of pooling and attention on a sparse-instance classification task. Teach multi-resolution image access and tissue selection independently. Neither task establishes clinical WSI diagnosis or patient staging.

## 2. Data Sources, Cohort and Target Definitions

Use CAMELYON17-WILDS labelled version 1.0 from the benchmark-author Hugging Face archive, pinned to revision 5d5e3db90a8482071fe61e01a0cf12df3e1c7b4a. The WILDS source describes 96 × 96 RGB lymph-node histology patches from 50 slides at five hospitals and central 32 × 32 tumour annotations. The archive is approximately 10.7 GB; actual size, source identities and selected counts are checked at execution rather than treated as measured findings. The central-negative label does not exclude tumour in the surrounding patch.

Metadata are validated for patient, node, slide, centre, coordinates and binary tumour label. Source patient/slide identities and hospital assignments must be consistent. Only selected PNGs are extracted through explicit path mapping. Exact decoded RGB content is checked across partitions. Near-duplicate or specimen-level dependencies beyond documented identity are not independently established.

The independent OpenSlide sample is CMU-1-Small-Region.svs, a cropped test region rather than an entire WSI. The synthetic tissue image and pyramid teach algorithms without representing clinical material. Neither sample supplies labels or training instances to either experiment.

## 3. Data Preparation and Representations

Teach optical density using -log((I+1)/256), threshold mean density and inter-channel variation, close the mask morphologically, and select fixed size/stride tiles with a tissue-fraction threshold on the synthetic image. The actual WILDS patches are pre-extracted and are not re-tiled. The sample SVS demonstrates level dimensions, micrometres per pixel if available, thumbnails and bounded region reading. Pyramid levels are not fabricated for a single-level file.

For stain normalisation, sample up to 256 Training patches and up to 256 estimated tissue pixels from each with seed 17; fit three CIELAB channel means and standard deviations. A Reinhard-style transfer standardises each input's masked pixels and scales to these fixed Training statistics. Preserve background, return the original RGB if fewer than ten tissue pixels are available and guard against zero variance. This is not Macenko/Vahadane decomposition or a validated stain-invariant transformation.

OD features comprise per-channel means, standard deviations, 0.1/0.5/0.9 quantiles and tissue fraction. Frozen ImageNet ResNet-18 produces 512-dimensional global-pooled vectors at the native 96 × 96 patch size; use its fixed ImageNet mean and standard deviation. Raw and normalised features use the same encoder. Features and individual manifests remain in the runtime cache.

## 4. Experimental Design and Evaluation

The custom partition uses Training hospitals 0, 3, 4; Validation hospital 1; Test hospital 2, in the official WILDS zero-indexed centre numbering. Original ID-validation patches from the Training hospitals are included in the Training candidate source. No patient crosses a hospital partition. This protocol differs from the official WILDS leaderboard split and uses a smaller annotation-informed cohort.

Within each eligible slide, sample without replacement up to twelve pairs of eight-instance bags. Each negative bag contains eight central-negative tiles. Its paired positive bag contains one, two or three central-positive tiles (cyclic fixed recipe) and the remaining central-negative tiles. Stop when there are insufficient instances to construct another complete pair. Randomly permute bag instance order; use seed 17. Every source patch occurs in at most one bag. The bag target is the logical OR of central labels. This creates a controlled balanced-bag task with known instance support; it is not natural WSI sampling. Eligible slides must contain both labels, so negative bags may derive from tumour-containing slides.

Patch classifiers are fitted on the constituent Training tiles and evaluated on all matched Validation/Test tiles. Bag models train exclusively on the constructed Training bag targets and fixed raw pretrained embeddings. There is no reuse of a patch-supervised CNN or fitted patch classifier for the bag models. IDs, coordinates, hospital and instance labels are never model features.

Neural checkpoint selection uses first maximum Validation average precision (AP). Fit each logistic pipeline only on Training data. Independently select primary patch and bag candidates by highest Validation AP with fixed roster order resolving ties. For each candidate choose the highest threshold among ties maximising Validation F1 on [0,1] in increments of 0.01. Freeze both selections before Test feature extraction. Reconcile all reference identities, labels, patient linkage and scores. Report AP (noninterpolated average precision), AUROC, balanced accuracy, F1, sensitivity, specificity, precision and Brier score. The latter is descriptive because class weighting and artificial class prevalence affect calibration. Undefined precision with no predicted positives is recorded as zero by convention. Report the number of positives, cases and patient groups.

## 5. Methods, Models and Configurations

| Patch candidate | Configuration |
| --- | --- |
| OD logistic | Six channel moments, nine channel quantiles and tissue fraction; Train-fitted StandardScaler + weighted logistic regression |
| ResNet-18 raw | Frozen ImageNet1K_V1 global-pooled features; Train-fitted scaler and weighted logistic regression |
| ResNet-18 stain | Identical frozen encoder and classifier recipe, Train-fitted CIELAB transfer |
| CNN patch | Three stride-2 2D convolutional blocks (16/32/64), GroupNorm, ReLU, global pooling and binary head |

| Bag candidate | Configuration |
| --- | --- |
| Mean MIL | 512-to-64 projection, LayerNorm/ReLU, element-wise mean and binary head |
| Max MIL | Same projection, element-wise maximum and binary head |
| Gated MIL | 32-dimensional tanh/sigmoid gating, softmax instance weighting, weighted sum |
| Attention MIL | Two transformer encoder layers, 64 hidden dimensions, four heads, feed-forward 128, no position embeddings, mean pooling |

All neural candidates train for twelve epochs with AdamW LR 0.001, weight decay 0.0001, batch size 32 and gradient clipping at one. Binary cross-entropy with logits uses the Training negative/positive ratio as the positive weight. Logistic models use class_weight balanced and max_iter 500. The bag models use identical raw 512-dimensional frozen embeddings. The transformer treats instances as a set; it is not TransMIL, a spatial whole-slide transformer or a specialist pathology foundation model. Architecture capacity and optimisation are not parameter-matched causal ablations.

## 6. Results and Comparative Analysis

No original-data results or completed model-training runs are recorded. Report source and subset support, validation-selected models and thresholds, learning histories, paired Test scores and precision–recall curves. Patch and bag outcomes have different units and prevalence, so report separate tables. Training times are recorded for the neural loops; they exclude Validation scoring. No model superiority is asserted.

## 7. Robustness, Uncertainty and Additional Analyses

Apply a fixed optical-density channel multiplier (1.25, 0.85, 1.15) to held-out input patches only. Compute all frozen features and predictions again; normalised features use the original Training reference. Retain bag membership and thresholds. Compare AP changes separately for the patch and bag tasks. The intervention is not a physically validated staining simulator.

For the primary MIL candidate, compare AP with mean MIL using 1,000 paired patient-cluster bootstrap replicates with seed 17, resampling all bags from each sampled patient together. Report valid replicate count and percentile interval; this is conditional on the selected hospital and fitted models, not training-seed or between-hospital uncertainty. An identical primary/baseline contrast is zero by construction. Report performance by positive-instance count for the primary bag model; the labels are for post-prediction analysis only. Gated attention weights are descriptive model coefficients, not instance probabilities, pixel localisation or faithful explanations.

## 8. Current Outputs and Reproducibility

| Stage | Current evidence to be generated |
| --- | --- |
| 01 | Synthetic pyramid and tissue tiling, partition counts and development class support; private patch manifest |
| 02 | Training stain reference and development embeddings in cache, patch learning history, aggregate Validation metrics and plots, fitted models and private predictions |
| 03 | Parameter counts, learning histories, aggregate Validation scores and curves, local MIL checkpoints and private bag predictions |
| 04 | Separate Validation selections, held-out aggregate metrics and PR plots, paired patient bootstrap, colour intervention and positive-instance support; private Test/perturbation predictions |

The archive, selected PNGs, embeddings, model states, patient-linked metadata and prediction records remain in the runtime cache. Consumers use named current artefacts and check the protocol and row identities. Preserve cache after Colab resets or rerun the producing stage. The focused tests use controlled synthetic inputs; they do not substitute for running on the official data. No independent reproduction has been established.

## 9. Discussion, Limitations and Future Work

The teaching module demonstrates slide access and controlled instance aggregation, but does not train on complete WSIs with natural slide-level clinical labels. The labelled bag design conditions on instance annotations and eligibility, artificial class balance and central-region labels. Real lesion distribution, physical scale and complete tissue coverage are not evaluated. The Test represents one hospital; the patient count and seed constrain inference. A follow-on study should establish genuine WSI diagnosis labels, patient/slide linkage, tile sampling at verified magnification, appropriate independent cohorts, spatial MIL and specialist pathology foundation encoders with verified terms. Do not use current Test findings to tune this experiment or claim clinical readiness.

**Sources and further reading:** [CAMELYON17 data](https://camelyon17.grand-challenge.org/Data/), [Bándi et al., CAMELYON17](https://doi.org/10.1109/TMI.2018.2867350), [WILDS benchmark](https://proceedings.mlr.press/v139/koh21a.html), [WILDS dataset implementation](https://github.com/p-lambda/wilds/blob/main/wilds/datasets/camelyon17_dataset.py), [WILDS download guidance](https://wilds.stanford.edu/get_started/), [author archive mirror](https://huggingface.co/datasets/pangwei/wilds-camelyon17), [OpenSlide Python API](https://openslide.org/api/python/), [Aperio test files](https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/), [Reinhard et al., Colour Transfer](https://doi.org/10.1109/38.946629), [Macenko et al.](https://doi.org/10.1109/ISBI.2009.5193250), [ResNet](https://arxiv.org/abs/1512.03385), [Attention-based Deep Multiple Instance Learning](https://proceedings.mlr.press/v80/ilse18a.html), and [Deep Sets](https://arxiv.org/abs/1703.06114). CAMELYON17-WILDS is released under CC0. Cite the original data and benchmark; the repository code licence is distinct from third-party data, software and model terms.
