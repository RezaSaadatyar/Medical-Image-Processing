# Medical Vision Foundation Models

![Study design](images/study_overview.svg)

How much anatomical information transfers from a pretrained encoder when labels are scarce or the CT plane changes? This module compares MAE and DINOv2 on the same 11-class OrganMNIST task, then varies the label budget, trainable weights and evaluation view.

| Stage | Experiment |
|---|---|
| 1 | [Audit the CT subsets and labels](code/notebooks/01_protocol.ipynb) |
| 2 | [Inspect masking and embedding geometry](code/notebooks/02_ssl_embeddings.ipynb) |
| 3 | [Measure few-shot linear probing](code/notebooks/03_few_shot_probes.ipynb) |
| 4 | [Compare LoRA and final-block tuning](code/notebooks/04_adaptation.ipynb) |
| 5 | [Evaluate cross-plane transfer](code/notebooks/05_view_transfer.ipynb) |
| 6 | [Pathology-specific versus general pretraining](code/notebooks/06_pathology_foundation_transfer.ipynb) |

Open each notebook in Google Colab and run cells in order. A GPU is recommended for feature extraction and adaptation. Each notebook can reconstruct its own inputs in a fresh session. Reusing the same runtime saves feature extraction time. Downloads, embeddings, split indices and CSV results are stored in `/content/medical_vision_09`; export them before disconnecting. Network access is required for first-time package, model and data downloads. If Colab requests a restart after installing dependencies, restart and rerun the setup cell.

**Execution status:** Colab runs and numerical findings pending. See [methods and evidence](RESEARCH_METHODS_AND_EVIDENCE.md) for the protocol and interpretation limits.

Notebook 06 is a separate PathMNIST development experiment. Inspect tissue-specific disagreement alongside the learning curve. For CT, the saved retrieval table, paired label-budget comparisons, trainable-parameter audit and per-crop transfer predictions support independent inspection.
