# Medical Image Classification with CNNs and Vision Foundation Models

![Conceptual study workflow](images/study_overview.svg)

This module introduces classical image descriptors, convolutional models and frozen pretrained vision encoders on colorectal tissue patch classification using PathMNIST. It uses a common publisher partition and preserves the distinction between development and independent-centre Test evaluation.

**Status:** Extended educational and research implementation; full Colab execution and empirical results pending.

**Detailed methods:** [Research methods and evidence](RESEARCH_METHODS_AND_EVIDENCE.md).

## 1. Dataset and Experimental Protocol

PathMNIST (MedMNIST+ 64-pixel RGB) has nine tissue classes. The publisher reports 89,996 Train, 10,004 Validation and 7,180 Test patches; the latter is drawn from a different clinical centre. These are published counts, not counts independently observed in this implementation. Patch indices are retained, not patient identifiers. Validation macro F1 determines model selection; Test is not used for tuning. Notebook 01 records channel statistics and exact image matches within and between development partitions without altering the publisher split. An exact-match audit does not establish patient-level independence.

## 2. Experimental Programme

| Notebook | Purpose |
| --- | --- |
| [01](code/notebooks/01_data_inspection_and_protocol.ipynb) | Download, inspect development data and record protocol |
| [02](code/notebooks/02_cnn_and_transfer_learning.ipynb) | Class prior, HOG/colour logistic baseline, compact CNN and ResNet-18 fine-tuning |
| [03](code/notebooks/03_vision_transformers_and_foundation_models.ipynb) | Frozen ViT-B/16 and DINOv2-S with linear classifiers |
| [04](code/notebooks/04_comparative_evaluation_and_robustness.ipynb) | Validation selection, cross-centre Test, calibration, perturbations and selective prediction |

## 3. Main Results

No experiments have been executed for this version. Results will be populated from the saved numerical evidence, including mixed and negative findings.

## 4. Running and Reviewing the Study

Open the notebooks in VS Code connected to a Google Colab kernel, or web Colab. Start at Notebook 01 and execute in order. A GPU is recommended for 02–04, particularly for full-dataset transformer feature extraction. The six-candidate study is a practical benchmark rather than an exhaustive model search. Specialist libraries are listed in [requirements.txt](requirements.txt). The setup cell uses a sparse checkout so legacy image data and model weights are not required. Existing checkouts are preserved; an existing sparse checkout is extended to include Classification. The setup helper fast-forwards a clean main branch; if tracked files are edited locally, it defers sync. Restart the kernel when changed module definitions require it; do not delete the runtime cache.

The official dataset is downloaded automatically to `/content/medical_image_cache/pathmnist` and reused during the same runtime. Checkpoints are saved in `/content/medical_image_cache/classification_checkpoints`. No dataset download to your computer is necessary. Set the environment variable `MEDICAL_IMAGE_CACHE` before setup to use another accessible durable location (e.g. mounted Drive). Data and weights are not published. If the runtime disconnects, restore the checkpoint directory from durable storage or rerun training; datasets can be re-downloaded. The output ZIP contains current tables and plots, not checkpoints. Keep the stage-owned CSVs and locally trained .pt and .joblib checkpoints together if the runtime may disconnect. The classical joblib file must be loaded only from trusted local storage.

Notebook 02 and 03 read `01_protocol.csv`; Notebook 04 needs their Validation prediction files and saved checkpoints. Run the producing stage if an input is absent. Stage outputs replace current files. Avoid reselecting models after seeing Test outcomes.

## 5. Files and Saved Outputs

- [Notebooks](code/notebooks/) and [study modules](code/src/).
- [Conceptual figures](images/).
- `output/`: created at execution; current CSV and PNG evidence.
- Local-only data and weights: runtime cache described above.

## 6. Interpretation and Scope

The task classifies histology patches, not patients or clinical diagnoses. Official cross-centre Test offers a specific source-shift evaluation; patient-level independence and uncertainty are not established using the standard arrays. The DINOv2 encoder uses a pinned [model revision](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056). The risk–coverage curve is descriptive, not a clinical abstention policy. Encoder resolution, pretraining and optimisation differ, so the comparison concerns configured pipelines rather than isolated architecture effects. Full transformer fine-tuning and clinical validation remain outside scope.

Sources: [MedMNIST+ official dataset](https://doi.org/10.5281/zenodo.10519652), [MedMNIST v2 paper](https://doi.org/10.1038/s41597-022-01721-8), [original colorectal histology dataset study](https://doi.org/10.1371/journal.pmed.1002730), [DINOv2](https://github.com/facebookresearch/dinov2), [Torchvision models](https://pytorch.org/vision/stable/models.html). PathMNIST is distributed under CC BY 4.0; repository code licensing does not replace dataset or pretrained-weight terms.
