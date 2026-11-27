# Computational Pathology

![Conceptual pathology workflow](images/study_overview.svg)

*Figure 1. From digital-slide geometry and tissue representation to patch classification, controlled multiple instance learning and held-out hospital evaluation. Conceptual illustrations, not measured results.*

This module introduces H&E histopathology and develops two separate experiments: central-region tumour classification of histology patches and bag-level classification using controlled collections of patches from the same original slide. A separate synthetic pyramid and an actual small Aperio region provide practical teaching exercises for slide geometry and OpenSlide.

**Status:** Implemented — Colab execution and empirical validation pending.

**Detailed methods and evidence:** [RESEARCH_METHODS_AND_EVIDENCE.md](RESEARCH_METHODS_AND_EVIDENCE.md).

## 1. Dataset and Experimental Protocol

CAMELYON17-WILDS is derived from H&E lymph-node whole-slide images. The source includes 96 × 96 RGB patches, a binary tumour annotation for the central 32 × 32 region, patient and slide/node identifiers, coordinates and hospital identifiers. The public labelled archive is approximately 10.7 GB. Use the versioned author mirror and extract only the fixed selected subset. The actual source file structure and counts will be audited during the first run.

The custom hospital partition assigns centres 0, 3 and 4 to Training, centre 1 to Validation and centre 2 to Test (zero-indexed WILDS numbering). This pools the original in-domain Validation patches from Training hospitals into the Training candidate source; it is not the official WILDS leaderboard experiment. Each patient and slide remains in one partition. Exact decoded copies across partitions cause an explicit error.

Construct up to twelve matched positive/negative bag pairs per eligible source slide, eight unique patches per bag. Positive bags contain one to three central-positive patches and negative bags contain no central-positive patches. All patches are disjoint across bags. The OR of the constituent labels defines the constructed bag target. These are controlled real-patch bags, not naturally sampled WSIs or clinical slide labels. The eligible subset and designed prevalence do not represent clinical populations.

## 2. Experimental Programme

| Stage | Notebook | Main topics |
| --- | --- | --- |
| 01 | [Histopathology foundations and protocol](code/notebooks/01_histopathology_foundations_and_data_protocol.ipynb) | H&E, optical density, slide pyramid, OpenSlide, tissue mask, tiling, source grouping |
| 02 | [Patch classification and stain normalisation](code/notebooks/02_patch_classification_and_stain_normalisation.ipynb) | Train-only Reinhard-style normalisation, handcrafted OD, frozen ResNet-18, scratch CNN |
| 03 | [Multiple instance learning and attention](code/notebooks/03_multiple_instance_learning_and_attention.ipynb) | Mean and max pooling, gated attention MIL, transformer set aggregation |
| 04 | [Comparative evaluation and domain shift](code/notebooks/04_comparative_evaluation_and_domain_shift.ipynb) | Separate Validation selection, held-out hospital, AP, AUROC, fixed thresholds, patient bootstrap and colour perturbation |

The patch-supervised classifiers use tile labels. The four bag models share frozen raw ImageNet ResNet-18 features and use only constructed bag labels for their fitted aggregators. No trained patch-classifier head or patch-supervised CNN is used as a MIL feature extractor. A compact transformer set encoder is not a reproduction of TransMIL or a pathology foundation model.

## 3. Main Results

No source-data experiment or original-data outcome has been recorded. Report observed support, learning curves, complete matched evaluations, negative results and limitations after execution. Do not combine patch and bag metrics as one model ranking.

## 4. Running and Reviewing the Study

Open Notebook 01 in VS Code connected to Google Colab, or web Colab. Execute 01–04 in order. Use the existing shared environment helpers and sparse checkout; no large legacy datasets need to be checked out. A GPU is recommended for feature extraction and patch CNN training.

The source archive, extracted patches, feature arrays, patient-linked manifests/predictions and weights stay under `/content/medical_image_cache/camelyon17_pathology/`. Set `MEDICAL_IMAGE_CACHE` before setup to choose another authorised runtime location. Allow sufficient disk space for the approximately 10.7 GB archive and selected files, feature caches and temporary downloads. The extraction makes sequential archive passes; it avoids extracting the full benchmark, but still requires acquiring the entire labelled archive. No personal-computer data download is required. The source archive revision is pinned; actual download and layout have not yet been verified in this implementation.

Notebook 01 prepares the private manifest. Notebook 02 saves the Training stain reference, Train/Validation embeddings, four patch classifiers and private Validation predictions. Notebook 03 consumes the same frozen raw embeddings and saves four bag aggregators and private Validation predictions. Notebook 04 requires these named artefacts, saves both Validation rankings, then produces Test features and scores without refitting. Restore the cache after a runtime reset or rerun the producing stage. See [requirements](requirements.txt); retain a compatible torch/torchvision pair. The output download helper packages stage-prefixed aggregate tables and plots rather than source images, embeddings or checkpoints. Keep patient-linked results private unless permitted and reviewed.

## 5. Files and Saved Outputs

| Location | Purpose |
| --- | --- |
| [code/notebooks/](code/notebooks/) | Four educational and research notebooks |
| [code/src/](code/src/) | Source audit, slide teaching exercises, colour normalisation, features, models, training and metrics |
| [images/](images/) | Five editable conceptual SVGs |
| [tests/](tests/) | Synthetic offline numerical tests |
| `output/` | Stage-prefixed aggregate CSV and PNG evidence created on execution |

The Aperio test region and synthetic pyramid are independent teaching examples. Real source images are displayed inline only. Review notebook outputs and third-party terms before public commits.

## 6. Interpretation and Scope

Patch annotations refer to the central region only. The controlled OR bag label is not a real slide diagnosis, nor does it support clinical staging or detection of patient-level metastases. Bag construction uses known instance annotations and balances classes, which limits clinical extrapolation. The Test domain is one held-out hospital and selected slides, not a general external clinical validation. Colour interventions and attention weights do not establish real-world robustness or clinical explanation. Specialist pathology foundation-model experiments and complete WSI evaluation are future studies requiring appropriate data and access conditions.

**Sources and further reading:** [CAMELYON17 data](https://camelyon17.grand-challenge.org/Data/), [Bándi et al., CAMELYON17](https://doi.org/10.1109/TMI.2018.2867350), [WILDS benchmark](https://proceedings.mlr.press/v139/koh21a.html), [WILDS dataset implementation](https://github.com/p-lambda/wilds/blob/main/wilds/datasets/camelyon17_dataset.py), [WILDS download guidance](https://wilds.stanford.edu/get_started/), [author archive mirror](https://huggingface.co/datasets/pangwei/wilds-camelyon17), [OpenSlide Python API](https://openslide.org/api/python/), [Aperio test files](https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/), [Reinhard et al., Colour Transfer](https://doi.org/10.1109/38.946629), [Macenko et al.](https://doi.org/10.1109/ISBI.2009.5193250), [ResNet](https://arxiv.org/abs/1512.03385), [Attention-based Deep Multiple Instance Learning](https://proceedings.mlr.press/v80/ilse18a.html), and [Deep Sets](https://arxiv.org/abs/1703.06114). CAMELYON17-WILDS is released under CC0. Cite the original data and benchmark; the repository code licence is distinct from third-party data, software and model terms.
