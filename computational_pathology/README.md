# Computational Pathology & Spatial Bioimaging

**MIP10 | Medical Image Processing, Blueprint V9**

![Conceptual scientific workflow for the seven-stage pathology and spatial bioimaging programme](images/study_overview.svg)

*Figure 1. Independent source and reference tasks support a learning progression from microscopy to tissue representations, spectral and volumetric imaging, and governed feature export. All panels are conceptual, not experimental measurements.*

**Status:** Configurable, resumable refactoring of all seven notebooks; full Colab execution and experimental evidence pending. See [Research methods and evidence](RESEARCH_METHODS_AND_EVIDENCE.md) for mathematical definitions, protocols, limitations and handoff contracts.

## 1. Dataset and Experimental Protocol

The default programme uses separately generated, reference-labelled synthetic slide, nuclei, patch/bag, spatial-cell, spectral, landmark and tomographic exercises. Simulated identities are not patients, and these independent exercises must not be joined as one biological cohort. Physical units are used only when specified by the simulation or calibrated source metadata.

The optional real-patch branch preserves the previous CAMELYON17-WILDS protocol. The source contains 96 × 96 RGB H&E lymph-node patches with a binary tumour label for the central 32 × 32 region and patient, slide and hospital metadata. The custom split uses centres 0, 3 and 4 for Training, 1 for Validation and 2 for Test. Patient/slide linkage and decoded-image duplicates are checked. Up to twelve matched positive/negative bag pairs of eight disjoint patches per eligible slide are constructed using the annotation-defined OR label; these are controlled real-patch bags, not natural WSI diagnoses. Actual acquisition, source layout and cohort counts remain to be verified during execution.

Optional authorised local WSI and annotated instance data have separate metadata and reference requirements. UNI/CONCH access requires the publisher's current licence and permission; a small teaching CNN is not a specialist foundation model. No data or restricted weights are committed.

## 2. Experimental Programme

| Stage | Notebook | Research and learning scope | Figure |
| --- | --- | --- | --- |
| 01 | [Microscopy, Histopathology and Whole-slide Image Foundations](code/notebooks/01_microscopy_histopathology_wsi_foundations.ipynb) | Optics, pyramid and calibrated coordinates; donor/specimen/slide hierarchy; H&E, cytology and ROSE as distinct concepts; optional bounded WSI metadata and WILDS acquisition. | [SVG](images/01_microscopy_histopathology_wsi_foundations.svg) |
| 02 | [Tissue Tiling, Stain Normalisation and Image Quality Control](code/notebooks/02_tissue_tiling_stain_normalisation_qc.ipynb) | Tissue masks, full-window tiles, optical density, known-basis unmixing, Train-fitted colour reference, QC proxies and matched offline adaptive-selection budgets. | [SVG](images/02_tissue_tiling_stain_normalisation_qc.svg) |
| 03 | [Cell and Nucleus Detection, Segmentation and Phenotyping](code/notebooks/03_cell_nucleus_detection_segmentation_phenotyping.ipynb) | Classical watershed; compact PyTorch foreground, distance and radial prediction; instance metrics, shape-stratified errors, physical morphometry and optional authorised annotated data/Cellpose. | [SVG](images/03_cell_nucleus_detection_segmentation_phenotyping.svg) |
| 04 | [Patch Classification and Multiple Instance Learning](code/notebooks/04_patch_classification_multiple_instance_learning.ipynb) | Handcrafted descriptors, CNN and ViT; variable-length masked pooling, attention and position-aware MIL; separate optional real-patch and controlled bag development. | [SVG](images/04_patch_classification_multiple_instance_learning.svg) |
| 05 | [Spatial Cell Graphs, Tissue Niches and Multiscale Tokenisation](code/notebooks/05_spatial_cell_graphs_tissue_niches_multiscale_tokenisation.ipynb) | Physical radius/k-NN graphs, composition, diversity, Moran's I, permutation null, sparse GCN/GAT and position-aware tokens; missing-cell and location sensitivity. | [SVG](images/05_spatial_cell_graphs_tissue_niches_multiscale_tokenisation.svg) |
| 06 | [Spectral, Chemical and Volumetric Bioimaging](code/notebooks/06_spectral_chemical_volumetric_bioimaging.ipynb) | Independent IR and MSI mixtures, NNLS, PCA/NMF, affine landmarks and held-out TRE; parallel-beam limited-angle volume simulation and 3D target FROC. | [SVG](images/06_spectral_chemical_volumetric_bioimaging.svg) |
| 07 | [Tissue Foundation Representations, Generalisation and Feature Export](code/notebooks/07_tissue_foundation_representations_generalisation_feature_export.ipynb) | Frozen versus adapted teaching encoders, fixed Test scoring, calibration, grouped uncertainty, stain and mask sensitivity; optional UNI/CONCH and real hospital evaluation; governed image-feature export. | [SVG](images/07_tissue_foundation_representations_generalisation_feature_export.svg) |

The learning order is not a mandatory shared-data chain. Stage 02 consumes Stage 01 synthetic geometry; Stage 07 consumes Stage 04 development evidence. Stages 03, 05 and 06 generate independent reference tasks; their available image-side features can be indexed by Stage 07 without inventing matched donors or assays.

## 3. Main Results

No full notebook run, completed training experiment, real-data evaluation or clinical validation is recorded for this V9 implementation. Numerical tables, charts and conclusions will be generated and reviewed after execution. The conceptual figures do not show measured performance. The previous V9 implementation reported focused offline checks. The current refactoring has not executed notebooks, models or tests; the prior checks do not validate the updated code.

## Configurable training and evaluation

Run setup and shared inputs first, then the cell for the method you want to inspect. Comparison and export cells collect results from their named methods. Edit acquisition and split settings in `CONFIG` and each model's architecture and training settings in its own cell. The learned stages (03, 04, 05 and 07) use the shared `python_modules/core` epoch session through `code/src/pathology_fit.py`. Classical estimators and scientific solvers use their task-specific fitting and scoring protocols.

- Configure model depth, width, dropout, normalization (where applicable), transformer heads, radial channels, MIL pooling and graph architecture independently of the training loop.
- Configure optimizer and learning rate, binary BCE/focal objective, composite instance objective weights, selected metrics, callbacks, early stopping, plateau learning-rate reduction, mixed precision and gradient clipping. The binary validation AP selection rule and instance validation loss selection remain the default scientific comparison criteria.
- History plots show every logged Training and Validation epoch with one shared Epoch label. Synthetic previews show fixed Validation batches at the first and last completed epochs, including an early stopping epoch. In a model cell, set `preview_count=0` to omit previews, or edit `preview_figsize` and `history_figsize` to resize figures. Validation determines the classification thresholds used for Test. Foreground Dice/IoU and object-level PQ/AJI+ describe different aspects of instance prediction.
- For example, in Notebook 04, edit the dictionaries in **Synthetic patch CNN** before constructing and fitting the model:

```python
architecture.update(depth=3, width=32, normalization="batch", dropout=0.15)
settings.update(
    epochs=20, lr=0.0005, batch_size=16,
    metrics=["accuracy", "f1", "sensitivity", "precision", "auroc"],
    early_stopping={"patience": 5},
    reduce_lr={"patience": 2, "factor": 0.5},
    checkpoint_every=1, checkpoint_keep=2,
)
```

- To continue a compatible interrupted run, enable `resume_training=True` in the model cell and keep its trusted local checkpoint. Epoch-boundary state includes model, optimizer, scaler, callback states, history, random streams and best-model selection. The fingerprint checks data, architecture, configuration and the producing source revision. A checkpoint that already stopped early stays stopped. Best-model weights and latest training state are stored separately.
- Local training checkpoints and completed estimator caches use `MEDICAL_IMAGE_CACHE/mip10_refactored` (default base `/content/medical_image_cache`). Optional WILDS checkpoints use its private cache. Use persistent trusted storage to resume across sessions. The resume switch in a classical estimator cell restores a compatible completed fit. Interrupted batch solvers restart from their initial state.
- Stage 07 requires `04_architectures.json` from Stage 04 to reconstruct the matching encoders and MIL heads. The optional real-data branches remain opt-in and private images, weights and patient-linked artifacts must not be publicly exported.
- New synthetic Stage 04 exports include `04_synthetic_provenance.json` to tie fitted weights, data, architecture and Validation evidence to one run. Stage 07 verifies the hashes and checks each method's Validation units, donors and labels. Legacy exports with an architecture file but without the provenance record load with a warning.

## 4. Running and Reviewing the Study

Start with [Notebook 01 in Colab](https://colab.research.google.com/github/RezaSaadatyar/Medical-Image-Processing/blob/main/computational_pathology/code/notebooks/01_microscopy_histopathology_wsi_foundations.ipynb), or open the notebooks in VS Code connected to a Colab runtime. Execute cells in order. The repository setup uses sparse checkout and the existing shared environment and output helpers. Install [study requirements](requirements.txt) using the compatible Colab torch/torchvision environment; GPU is recommended for neural stages. No full experiment needs to run on a personal computer.

- Default: run the reference-based synthetic branches. Keep the Stage 01 and Stage 04 named outputs for their downstream consumers. If a runtime resets, restore the appropriate stage ZIP using the existing stage-input helper or rerun its producer. Run Stage 07 only once Stage 04 development evidence is available.
- Optional WSI: set `MIP10_WSI_PATH` to an authorised runtime-local slide and optionally `MIP10_WSI_LEVEL` before the relevant notebooks. Metadata, thumbnails and bounded regions are read lazily; do not copy private images into the repository.
- Optional annotated instances: set `MIP10_INSTANCE_NPZ` to a permitted prepared archive containing aligned grayscale `images` in [0,1], integer `labels`, `donor_id`, `specimen_id`, `split` and per-image x/y `mpp`. Unknown calibration must remain unknown. Set `MIP10_CELLPOSE_CHECKPOINT` only for an authorised compatible local checkpoint and install its publisher-compatible backend. Do not treat the educational radial model as official StarDist.
- Optional WILDS: set `MIP10_RUN_WILDS=1` consistently before Stages 01, 02, 04 and 07. Stage 01 prepares the private source manifest; Stage 02 fits the stain reference; Stage 04 fits the development models; Stage 07 freezes the roster and thresholds before held-out scoring. The approximately 10.7 GB labelled archive requires substantial runtime disk space. The cache defaults to `/content/medical_image_cache/camelyon17_pathology/`; set `MEDICAL_IMAGE_CACHE` before setup for an authorised alternative. Source images, manifests, feature arrays, weights and patient-linked records stay in the private runtime cache.
- Optional specialist representation: only in the authorised WILDS branch, set `MIP10_FOUNDATION_ENCODER=uni` or `conch` and install the relevant publisher-compatible package. Authenticate privately, check terms for the actual intended use and keep restricted embeddings/weights out of public outputs. Do not substitute another model silently.

From the repository root, run focused offline checks with `python -m pytest computational_pathology/tests -q`. Run the full notebook sequence later; record actual runtime/library versions and resolved source access. The optional dependencies are not required for the default synthetic branches.

## 5. Files and Saved Outputs

| Location | Purpose |
| --- | --- |
| [code/notebooks/](code/notebooks/) | Seven V9 notebooks |
| [code/src/](code/src/) | Preserved WILDS-specific modules and six new geometry, instance, spatial, spectral, model and evaluation modules |
| [images/](images/) | Eight editable 1700 × 816 conceptual scientific SVGs |
| [tests/](tests/) | Existing method tests and new independent numerical/interface tests |
| `output/` | Current stage-prefixed, permitted numerical arrays, tables, models and figures generated during execution |

Named interfaces include `01_source_manifest.csv`, `01_slides.npz`, `02_tile_manifest.csv`, `03_cell_morphology.csv`, `04_synthetic_bags.npz`, `04_synthetic_models.pt`, `04_synthetic_patch_logistic.joblib`, `04_synthetic_selection.csv`, `04_synthetic_validation_predictions.csv`, `05_graph_nodes.csv`, `05_graph_edges.csv`, `05_niche_statistics.csv`, `06_object_coordinates.csv` and the Stage 07 export files. Stage 07 writes `07_feature_export_manifest.csv`, `07_patch_embeddings.npz`, `07_bag_embeddings.npz` and `07_independent_feature_index.csv`. The index is a provenance inventory, not a matched multimodal cohort. Do not publish actual patient records or restricted data; review all generated outputs first.

## 6. Interpretation and Scope

An optical or simulated reference validates only the specified calculation. Synthetic nuclei and radial approximations are not clinical phenotyping; ROSE adequacy and SCLC/NSCLC classification require independent appropriate labels. Graph adjacency is not a biological interaction. Spectral recovery and the simplified parallel-beam tilt exercise are not validation on measured MSI/IR or real cryo-ET. WILDS central-region and constructed-bag outcomes are not natural WSI or clinical staging endpoints. A held-out hospital is not multi-centre clinical validation. Attention weights, perturbation sensitivity and inferred embeddings do not establish faithful reasoning or molecular truth.

This study owns image-side geometry, representations, QC and uncertainty. MMAI06 may consume compatible permitted features using explicit identifiers, coordinate frame, scale, model/preprocessing version and observed/inferred status; molecular and clinical fusion are separate tasks.

**Sources and further reading:** [CAMELYON17 data](https://camelyon17.grand-challenge.org/Data/), [Bándi et al., CAMELYON17](https://doi.org/10.1109/TMI.2018.2867350), [WILDS benchmark](https://proceedings.mlr.press/v139/koh21a.html), [WILDS dataset implementation](https://github.com/p-lambda/wilds/blob/main/wilds/datasets/camelyon17_dataset.py), [WILDS download guidance](https://wilds.stanford.edu/get_started/), [author archive mirror](https://huggingface.co/datasets/pangwei/wilds-camelyon17), [OpenSlide Python API](https://openslide.org/api/python/), [Aperio test files](https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/), [Reinhard et al., Colour Transfer](https://doi.org/10.1109/38.946629), [Macenko et al.](https://doi.org/10.1109/ISBI.2009.5193250), [ResNet](https://arxiv.org/abs/1512.03385), [Attention-based Deep Multiple Instance Learning](https://proceedings.mlr.press/v80/ilse18a.html), and [Deep Sets](https://arxiv.org/abs/1703.06114). CAMELYON17-WILDS is released under CC0. Cite the original data and benchmark; the repository code licence is distinct from third-party data, software and model terms.

Additional source guidance: [Cellpose](https://github.com/MouseLand/cellpose), [StarDist](https://github.com/stardist/stardist), [UNI model card](https://huggingface.co/MahmoodLab/UNI), [CONCH model card](https://huggingface.co/MahmoodLab/CONCH), [EMPIAR](https://www.ebi.ac.uk/empiar/), [CryoET Data Portal](https://cryoetdataportal.czscience.com/). These are reference or candidate resources; access to a particular dataset, checkpoint or matched cohort is not asserted.

## Notebook run order and dependencies

Read the notebooks in the order below. For an individual notebook, run its shared setup cells first and restore the listed upstream artefacts from the matching run. Each independent model has its own method cell. Comparison cells require all of their named candidates.

| Notebook | Required upstream inputs | Main output or downstream use |
| --- | --- | --- |
| [01. Microscopy and WSI foundations](code/notebooks/01_microscopy_histopathology_wsi_foundations.ipynb) | None | `01_slides.npz` and source geometry for 02 |
| [02. Tiling, stain normalisation and QC](code/notebooks/02_tissue_tiling_stain_normalisation_qc.ipynb) | 01 · synthetic slide geometry | Tile manifest and QC evidence |
| [03. Cell and nucleus instances](code/notebooks/03_cell_nucleus_detection_segmentation_phenotyping.ipynb) | None | Held-out instance and raw network metrics |
| [04. Patch classification and MIL](code/notebooks/04_patch_classification_multiple_instance_learning.ipynb) | None | Stage 04 bags, validation evidence, fitted models and metric profiles for 07 |
| [05. Spatial cell graphs and tissue niches](code/notebooks/05_spatial_cell_graphs_tissue_niches_multiscale_tokenisation.ipynb) | None | Graph Test and spatial features |
| [06. Spectral and volumetric bioimaging](code/notebooks/06_spectral_chemical_volumetric_bioimaging.ipynb) | None | Independent chemical and 3D object evidence |
| [07. Tissue representation and feature export](code/notebooks/07_tissue_foundation_representations_generalisation_feature_export.ipynb) | 04 · matched development artefacts; 03, 05 and 06 · optional independent feature inventory | Held-out synthetic and optional hospital summaries, and feature exports |

### Training metrics in held-out reports

Notebooks 03 and 05 report raw instance-network and specimen-graph Test metrics using the matching development definitions. Notebook 07 reads the Stage 04 profile for synthetic patch and MIL scores and uses the history for its in-notebook adaptations. The optional WILDS hospital report reads per-model metric histories from its private cache when available. Specialist methods keep their cohort-specific reports.
