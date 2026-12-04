# Computational Pathology & Spatial Bioimaging: Research Methods and Evidence

**MIP10 | V9 initial implementation**

This document describes the implemented designs and named output contracts; the [study README](README.md) gives the execution sequence. No empirical result or full notebook execution is claimed.

## 1. Research Objective and Scope

Teach and compare pathology and spatial image-analysis methods from physical acquisition and specimen hierarchy to cell instances, tissue bags, graphs, independent spectral/volumetric representations and provenance-aware image-feature export. Each reference task answers its own question. The default synthetic branches establish reproducible numerical targets; the optional real-patch branch evaluates a clearly defined constructed protocol. Full WSI diagnosis, clinical cytology adequacy, molecular phenotype inference, biological causality and clinical deployment are not established.

## 2. Data Sources, Cohort and Target Definitions

| Task | Reference and independent unit | Target/status |
| --- | --- | --- |
| Slide geometry and tiling | Independently generated synthetic slides, explicit donor/specimen/slide identifiers and pitch; optional authorised WSI | Known geometry, synthetic region and QC; no diagnostic label on local WSI |
| Nucleus instances | Synthetic independently generated specimens with distinct integer masks; optional permitted annotated arrays | Instance mask and shape errors; no clinical phenotype inferred from morphology |
| Patch and bag learning | Simulated donor bags with known sparse positive instances; optional CAMELYON17-WILDS | Patch label and OR bag label are separate |
| Spatial niches | Independent simulated donors with physical x/y positions and phenotype categories | Generated niche pattern, not biological interaction |
| Spectral/chemical | Independent synthetic IR and MSI cubes | Known abundance and calibrated axis; inferred components distinguished from chemistry |
| Cross-scale and tomography | Independent matched landmark pairs; generated 3D object volumes and simulated tilt measurements | Held-out landmark TRE; reconstruction and object detection separately |
| Representation learning | Stage 04 reference cohort; optional permitted WILDS and frozen specialist representations | Development-selected image features and separate Test outcomes |

The optional real-patch source is CAMELYON17-WILDS labelled version 1.0 from the [benchmark-author archive](https://huggingface.co/datasets/pangwei/wilds-camelyon17), pinned to revision `5d5e3db90a8482071fe61e01a0cf12df3e1c7b4a`. Source documentation describes 96 × 96 RGB lymph-node patches, 50 slides across five hospitals and binary central 32 × 32 tumour annotations. A central-negative tile may contain tumour elsewhere. Source-reported counts and approximately 10.7 GB archive size are not measured cohort results. Actual source layout, access and selected counts are checked at acquisition. Patient, node, slide, centre, x/y and label metadata are audited; exact decoded cross-partition duplicates cause an error. Near-duplicate and specimen dependencies beyond supplied identities are not established.

A permitted local WSI is a separate source; OpenSlide is used for actual pyramid metadata, thumbnails and bounded reads. Missing MPP remains missing. Candidate future datasets include PanNuke, CoNSeP, TissueNet, complete CAMELYON slides, GDC/TCGA, HuBMAP, HEST and EMPIAR/CryoET Data Portal; their relevant modality, reference labels, licence, donor linkage and access must be established before use. No candidate dataset is represented as downloaded or evaluated. Real IR/MSI and cryo-ET require their own calibrated acquisition and reference protocols.

## 3. Data Preparation and Representations

**Optics and geometry (01).** Rayleigh resolution is approximately 0.61 wavelength / numerical aperture; it differs from sampling pitch and magnification. Level-local (x,y) origins are mapped by round(downsample × coordinate) into level-zero coordinates; physical displacements multiply by x/y MPP. Report fields of view and actual stored levels. Synthetic pitch is not measured scanner metadata. Whole-slide coordinates and private source linkage are retained separately; H&E tissue, cytology and ROSE reference requirements differ.

**Tiling, stain and QC (02).** Full windows with explicit stride avoid partial-edge ambiguity. Tissue mask derives from OD intensity and channel variation with morphological closing. OD = -ln((I+1)/256). Known-basis NNLS estimates non-negative OD concentrations; these are model-dependent, not chemical measurements. The synthetic CIELAB colour transfer uses Training tissue mean and standard deviation and guards small masks and variance; the original RGB is retained outside the tissue mask. Focus (Laplacian variance), saturated/dark fraction and blue-ink score are proxies. Compare uniform, random, heuristic and learned Training-only policies using overview features and the same full-tile count; reference region labels are for evaluation and development fitting, not Test policy inputs. Offline selection does not actuate a microscope.

The retained real-patch branch samples up to 256 Training patches and 256 tissue pixels per patch (seed 17) for a separate Reinhard-style CIELAB reference; WILDS patches are pre-extracted, not re-tiled. Its colour transformation is not a full Macenko/Vahadane implementation. OD features contain six moments, nine channel quantiles and tissue fraction. Frozen ImageNet ResNet-18 yields 512-dimensional pooled vectors at native patch size with the same encoder for raw and stain-transferred images.

**Instances and morphology (03).** Use integer instance labels, foreground, Euclidean distance and 16 radial first-exit targets. A compact PyTorch encoder-decoder predicts foreground logits, positive distance and radial channels; optimise binary cross-entropy plus masked smooth-L1 distances and weighted radial loss. Compare threshold/distance watershed and learned distance and star-polygon decoding. Official StarDist is a theoretical reference, not a claimed reproduction; Cellpose is optional and checkpoint-specific. Compute centroid, pixel area, anisotropic contour perimeter, shape complexity, eccentricity, solidity, intensity moments and Hu moments. Area in square micrometres = pixel count × MPPx × MPPy. Unknown physical scale must not produce fabricated measurements. Optional real annotated inputs require explicit donor/specimen/split linkage and distinct labels.

**Patch/MIL (04).** Simulated 32 × 32 RGB patches use known instance labels. Handcrafted features concatenate channel mean/SD and HOG. Compare logistic regression, a small CNN and a learned-patch ViT. Bag inputs have a validity mask; position-aware variants concatenate normalised x/y. Non-positional MIL uses mean/max/softmax-weighted aggregation over valid tokens. Attention coefficients are pooling weights, not lesion probabilities. The real-patch branch is separate and does not reuse the teaching patch-supervised encoder.

**Spatial cells (05).** Construct sparse radius or symmetric k-NN edges in micrometres within each donor/slide/region; no cross-donor edges. Shannon diversity = -sum(p log p). Moran's I uses binary directed weights with isolates in the global denominator and undefined cases explicit. Conditional same-type enrichment permutes labels within fixed donor/slide/region groups. Compare composition-only, spatial summaries, sparse GCN/GAT and position-aware pooling; use coordinate perturbation and missing-cell sensitivity. Node descriptors and graph edges remain distinct from measured molecular interaction.

**Spectral and volumetric (06).** IR wavenumber (cm^-1) and MSI m/z are distinct axes and independent simulations. Linear model x = W a + drift + noise; use known independent component basis for NNLS, edge-band baseline assumption, interpolation within supported axes, PCA/NMF representations and spectral versus spatial-spectral features. MSI relative intensity normalisation does not estimate absolute concentrations. Affine mapping fits matched development landmarks via homogeneous least squares; TRE uses held-out physical landmarks. The volumetric task uses per-z-slice parallel-beam Radon projections and filtered backprojection. This is a simplified limited-angle teaching operator, not a physical electron-scattering/dose model. Both full and limited angular protocols exclude the designated held-out angles. Difference-of-Gaussians peak detection uses a Validation-selected threshold and one-to-one physical-tolerance matching.

## 4. Experimental Design and Evaluation

Use group isolation before sampling wherever the reference hierarchy supports it. Model selection and thresholds are fitted only on development partitions. Separate patch, bag, instance, spatial-pattern, spectral, registration, reconstruction and detection targets. Record group counts and actual support after execution; do not impose fixed clinical counts.

The retained WILDS custom split uses Training centres 0, 3 and 4 (including original in-domain Validation candidate patches), Validation centre 1 and Test centre 2. This is not the official WILDS leaderboard split. Within each eligible source slide, construct up to twelve matched pairs of eight-instance bags without replacement: negative bags contain eight central-negative patches; positive bags contain one to three central-positive instances (fixed cyclic recipe) plus negative instances. Stop when another complete pair is impossible, randomise instance order with seed 17, and require disjoint patches. The OR label is a constructed bag label, not slide diagnosis. The selected population and balanced bag prevalence limit generalisation.

Patch classifiers use Training tile labels. Real MIL fits only constructed bag labels on the same frozen raw ImageNet features; neither the fitted patch head nor patch-supervised CNN is used for real MIL. Neural checkpoints use Validation AP; logistic models fit Training data only. Select primary candidate by maximum Validation AP separately for patch and bag tasks; derive model-specific F1 threshold on Validation using existing deterministic ties. Reconcile labels and source identities before Test. No Test-based re-selection.

Instance evaluation reports foreground Dice, strict IoU > 0.5 one-to-one matches, PQ, AJI+, detection F1, split/merge and count bias, centroid error and area/shape strata. Empty or undefined denominators remain explicit. Spatial enrichment compares observed same-type fraction against a conditional null; spatial classification uses donor partitions. Spectral evaluations compare reconstructed/component errors to known simulated references. TRE uses held-out landmarks. 3D detection reports true/false positives, missed objects, physical localisation error and FROC (false positives per volume versus sensitivity), separately from image reconstruction. Patch/bag classification reports AP, AUROC, balanced accuracy, F1, sensitivity, specificity, precision and Brier score as applicable; ECE uses equal-width bins including score one in the final bin.

## 5. Methods, Models and Configurations

| Branch | Models and comparisons |
| --- | --- |
| Synthetic instance | Classical threshold/distance watershed, compact PyTorch encoder-decoder, learned distance watershed and educational radial polygon decoding; optional authorised Cellpose |
| Synthetic patch | HOG/colour logistic, small CNN and 2-layer teaching ViT with learned positions |
| Synthetic MIL | Mean, max, learned attention and position-aware pooling using variable bag lengths and valid masks |
| Real WILDS patch | OD logistic, frozen raw ResNet-18 logistic, frozen stain-normalised ResNet-18 logistic and scratch 3-block CNN |
| Real WILDS bag | Mean, max, gated attention and transformer set aggregation on identical frozen raw 512-D ImageNet embeddings |
| Spatial graphs | Composition and neighbourhood summaries, sparse normalised GCN, incoming-edge GAT, position-aware pooling |
| Spectral and volumetric | Known-basis NNLS, PCA, NMF, logistic feature comparisons, physical affine, limited/full-angle filtered backprojection, 3D peak localisation |
| Tissue representations | Frozen versus end-to-end adapted teaching CNN on matched initial state, data and MIL architecture; optional frozen UNI/CONCH publisher representations and fitted patch/bag heads |

The retained real neural protocol uses twelve epochs, AdamW LR 0.001, weight decay 0.0001, batch size 32, gradient clipping at one and Training class weighting; logistic uses balanced class weights and max_iter 500. The real mean/max projection is 512-to-64 with LayerNorm/ReLU, gated MIL uses 32-dimensional tanh/sigmoid gating, and the transformer-set model uses two layers, 64 dimensions, four heads and feed-forward width 128 without position embeddings. These are not capacity-matched causal ablations or a TransMIL reproduction. Teaching model settings are declared in each notebook and `code/src/pathology_v9_models.py`; the small CNN is not a pathology foundation model.

Optional UNI/CONCH loading requires explicit selection, compatible publisher installation, access and current licence confirmation. Specialist weights stay frozen; any required specialist fine-tuning or redistribution is deferred until permitted. Do not report a generic teaching proxy as UNI or CONCH. The optional real annotated instance evaluation does not train a clinical phenotype classifier.

## 6. Results and Comparative Analysis

No V9 experimental measurements are available. After execution, review individual stage outputs, reference conditions, development rankings, held-out metrics, failed examples, observed support and negative results. Do not compare metrics across different target levels as though they were interchangeable. No numerical superiority, diagnosis accuracy, clinical utility or external generalisation is claimed. The offline checks described in Section 8 are implementation checks only.

## 7. Robustness, Uncertainty and Additional Analyses

The default programme tests controlled blur/colour/QC and matched tile budgets; cell morphology sensitivity and error strata; graph radius/k, missing-cell and positional perturbation; spectral noise/baseline, landmark errors and angular limitation; and fixed OD shifts and pooling-mask removal for representations. These are simulated or algorithmic interventions, not validated clinical acquisition models.

The optional real WILDS branch applies the retained OD multiplier (1.25, 0.85, 1.15) to held-out patches only, recomputing frozen features using the original Training reference. Bag membership and thresholds remain fixed. Compare AP changes per task. The primary bag contrast against mean MIL uses 1,000 paired patient-cluster bootstrap replicates with seed 17; the synthetic branch uses independent simulated donor groups. Report valid replicates and percentile intervals conditional on the selected data and fitted model, not between-hospital or training-seed uncertainty. The real branch also reports difficulty by positive-instance count as post-prediction analysis. Attention weights and removing high-weight versus random valid tokens do not establish causal explanation, lesion localisation or biological interaction. Calibration is descriptive under generated/constructed prevalence.

## 8. Current Outputs and Reproducibility

| Stage | Named interfaces and evidence to be generated |
| --- | --- |
| 01 | `01_source_manifest.csv`, `01_slides.npz`, optics and level geometry; optional private source manifest and aggregate WILDS partition counts |
| 02 | `02_tile_manifest.csv`, `02_stain_reference.npy`, colour/OD, QC and adaptive-budget comparisons; optional private WSI manifest and separate real stain reference |
| 03 | `03_instance_model.pt`, `03_predicted_masks.npz`, `03_instance_metrics.csv`, `03_cell_morphology.csv`, reference match and morphology sensitivity tables |
| 04 | `04_synthetic_bags.npz`, `04_synthetic_models.pt`, `04_synthetic_patch_logistic.joblib`, `04_synthetic_selection.csv`, `04_synthetic_validation_predictions.csv`, histories and optional private WILDS fitted states/Validation predictions |
| 05 | `05_graph_nodes.csv`, `05_graph_edges.csv`, `05_niche_statistics.csv`, model states, selection/evaluation and stability |
| 06 | Independent spectral cubes/components and recovery, affine geometry/TRE, reconstruction comparison, FROC and `06_object_coordinates.csv` |
| 07 | Fixed Test metrics and uncertainty, stain/mask sensitivity, `07_patch_embeddings.npz`, `07_bag_embeddings.npz`, `07_feature_export_manifest.csv`, `07_independent_feature_index.csv`; optional private real evaluations |

Consumers read the named current compatible stage files; Stage 02 requires Stage 01 synthetic slides/manifest and Stage 07 requires the Stage 04 synthetic development bundle. Restore stage-owned outputs after a runtime reset; real source arrays, weights, patient-linked records and model-licensed embeddings require permitted private storage. No historical-result fallback. Use versioned source and final-run configuration; reruns replace owned outputs. Do not commit raw data, identifiable records, restricted model weights or private caches.

The MMAI06 image-side manifest records feature ID and level, source/parent identity, coordinate frame and scale (unknown when not calibrated), dimension and feature file, model and code revision, preprocessing, split, QC, sensitivity and feature/measurement status. The independent feature index does not establish matched assay correspondence. Before actual cross-repository consumption verify schema, permitted keys, availability, calibration, identities and version compatibility.

Implementation verification: six new Python module files were compiled locally and their bytes matched Git blobs; fourteen focused tests passed against the corresponding exact locally available implementations of the instance, MIL, graph and spectral/evaluation modules. Eight SVGs were rendered locally and matched Git blob hashes. Notebook JSON, code-cell structure and output emptiness were checked through GitHub. Complete independent compilation of all notebook cells, the full original test suite, Colab runtime compatibility and optional third-party access remain to be confirmed. No training or full notebook execution was performed.

## 9. Discussion, Limitations and Future Work

The synthetic branches intentionally provide known reference labels, not a real population. The controlled WILDS design uses eligible slides, artificial OR labels and balanced bags. One held-out hospital does not establish broader clinical generalisation. Spatial categories are generated; adjacency and conditional null statistics cannot establish biological mechanisms. Actual cross-scale alignment must account for distortion, deformation and partial correspondence. IR/MSI mixture components and limited-angle parallel-beam reconstruction are teaching references, not real assays or electron-microscopy validation.

Defer full natural WSI and ROSE/SCLC/NSCLC experiments, genuine cell-type phenotype learning, full HoVer-Net/StarDist reproductions, measured spatial transcriptomic/chemical and real cryo-ET tasks, independent-centre validation, specialist fine-tuning and actual cross-repository fusion until suitable labels, calibration, licences, data and compute are available. Test results may not be used to tune the final protocol without a separately reserved evaluation. The current work is not a clinical tool.

**Sources and further reading:** [CAMELYON17 data](https://camelyon17.grand-challenge.org/Data/), [Bándi et al., CAMELYON17](https://doi.org/10.1109/TMI.2018.2867350), [WILDS benchmark](https://proceedings.mlr.press/v139/koh21a.html), [WILDS dataset implementation](https://github.com/p-lambda/wilds/blob/main/wilds/datasets/camelyon17_dataset.py), [WILDS download guidance](https://wilds.stanford.edu/get_started/), [author archive mirror](https://huggingface.co/datasets/pangwei/wilds-camelyon17), [OpenSlide Python API](https://openslide.org/api/python/), [Aperio test files](https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/), [Reinhard et al., Colour Transfer](https://doi.org/10.1109/38.946629), [Macenko et al.](https://doi.org/10.1109/ISBI.2009.5193250), [ResNet](https://arxiv.org/abs/1512.03385), [Attention-based Deep Multiple Instance Learning](https://proceedings.mlr.press/v80/ilse18a.html), and [Deep Sets](https://arxiv.org/abs/1703.06114). CAMELYON17-WILDS is released under CC0. Cite the original data and benchmark; the repository code licence is distinct from third-party data, software and model terms.

Additional references: [Cellpose](https://github.com/MouseLand/cellpose); [StarDist](https://github.com/stardist/stardist); [UNI model card](https://huggingface.co/MahmoodLab/UNI); [CONCH model card](https://huggingface.co/MahmoodLab/CONCH); [EMPIAR](https://www.ebi.ac.uk/empiar/); [CryoET Data Portal](https://cryoetdataportal.czscience.com/).
