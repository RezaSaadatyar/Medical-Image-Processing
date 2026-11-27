# Temporal and Longitudinal Medical Imaging

![Conceptual temporal imaging workflow](images/study_overview.svg)

*Figure 1. From within-examination cine sampling to temporal models and a distinct synthetic multi-visit forecasting exercise. Schematic illustrations only.*

This module extends the spatial imaging programme to sequences. It investigates whether temporal processing improves reference left ventricular ejection fraction (EF) estimation from one four-chamber echocardiographic half-cycle per patient. A separate synthetic imaging exercise introduces longitudinal forecasting over irregular visits; it is not a real follow-up cohort.

**Status:** Four notebooks implemented; source acquisition, numerical tests, training and empirical results pending.

**Detailed methods and evidence:** [RESEARCH_METHODS_AND_EVIDENCE.md](RESEARCH_METHODS_AND_EVIDENCE.md).

## 1. Dataset and Experimental Protocol

Use the official CAMUS public NIfTI re-release from the CREATIS Human Heart Project collection. The source describes 500 patients, with two- and four-chamber echocardiography. This study uses only four-chamber half-sequences, one per patient. The documented re-release includes patient subgroup files (expected 400 Training, 50 Validation, 50 Test); actual files and counts are checked during acquisition. Do not substitute the original 2019 archive with its different split and file representation.

The input is a complete acquired cine in stored source order, resized to 96 × 96 grayscale and interpolated to 16 equally spaced frame-index positions. The target is the reference EF in the source configuration, in percent. No EF, age, sex, image quality, frame rate, ED/ES indices or masks enter the predictor. EF may be derived from measurements beyond this single view. Stored half-cycle direction may vary. This is retrospective EF estimation, not disease diagnosis, heart-rate estimation or a future prognosis. 

The separate synthetic longitudinal experiment generates noisy artificial shape images for four irregular visits per simulated subject. Thresholded area supplies a fictional measurement. The fourth visit measurement is forecast using the first three and a specified horizon. These data and metrics remain separate from the CAMUS results.

## 2. Experimental Programme

| Stage | Notebook | Main topics |
| --- | --- | --- |
| 01 | [Temporal foundations and protocol](code/notebooks/01_temporal_imaging_foundations_and_protocol.ipynb) | Cardiac EF, frame rate, temporal axes, interpolation, official patient splits and cine audit |
| 02 | [Frame-based and recurrent models](code/notebooks/02_frame_based_and_recurrent_models.ipynb) | Training mean, single-frame CNN, mean pooling, GRU and LSTM |
| 03 | [Temporal convolution and attention](code/notebooks/03_temporal_convolution_and_attention_models.ipynb) | Dilated temporal convolution, positional embeddings, self-attention and compact 3D CNN |
| 04 | [Evaluation and longitudinal modelling](code/notebooks/04_evaluation_robustness_and_longitudinal_modelling.ipynb) | Frozen Test comparison, agreement, paired bootstrap, temporal interventions, quality strata and independent synthetic follow-up forecasting |

All neural models train from random initialisation. Validation MAE chooses the first best checkpoint and the primary candidate. Test is not used to tune the model or the temporal interventions.

## 3. Main Results

No original-data results or synthetic forecast results are recorded for this version. Actual source counts, learning curves, errors, paired estimates and negative findings will be reported after execution.

## 4. Running and Reviewing the Study

Open Notebook 01 using VS Code connected to Colab or web Colab and run 01–04 in order. A GPU is recommended for neural training. The sparse checkout avoids large legacy segmentation assets. The notebook installs the missing specialist dependency and uses the shared environment helpers. See [requirements](requirements.txt).

Source data stay in `/content/medical_image_cache/camus_temporal/` (or the authorised location specified by `MEDICAL_IMAGE_CACHE`). The documented public archive is approximately 3.8 GB. The loader reads the official collection ZIP directly, decodes one cine at a time and stores prepared clips and the private patient-linked manifest in the runtime cache. It does not extract the other view or segmentation files. No manual personal-computer download is required. Public availability of the collection is documented, but the archive download and actual schema have not been tested in this implementation. Stop and investigate if the archive layout or data differ; do not guess a replacement split.

Notebook 01 creates `01_cine_manifest.json` in the cache. Notebook 02 and 03 keep patient-linked Validation prediction tables and selected weights in the cache, and save aggregate metrics and histories to the output folder. Notebook 04 consumes these named files. Retain the cache and outputs across stages or restore authorised storage after a runtime reset. The output ZIP excludes raw images, patient-linked prediction tables and weights. Individual CAMUS predictions and reference EF remain in the private cache, including Test and perturbation tables. Keep these private unless sharing is permitted by the source terms and appropriate review. Do not automatically commit notebook outputs.

## 5. Files and Saved Outputs

| Location | Contents |
| --- | --- |
| [code/notebooks/](code/notebooks/) | Four sequential educational notebooks |
| [code/src/](code/src/) | Source preparation, temporal models, fitting, evaluation and synthetic longitudinal exercise |
| [images/](images/) | Five editable conceptual SVG figures |
| [tests/](tests/) | Offline synthetic tests |
| `output/` | Stage-prefixed evidence tables and plots created during execution |

Original cines are shown inline only. Synthetic images and aggregate plots may be exported as figures. Review all patient-linked results before publication or public Git commits.

## 6. Interpretation and Scope

Temporal order sensitivity is not evidence of physiological motion understanding. The study uses one view from one centre, selected half-cycles, normalised timing and reduced spatial resolution. Differences between model families include capacity and computation. The source EF is a reference measurement, not an independently validated outcome. Real longitudinal research requires linked examinations and an explicit index time, observation window and future outcome; the synthetic exercise does not establish clinical follow-up performance.

**Sources and further reading:** [CAMUS official project](https://www.creatis.insa-lyon.fr/Challenge/camus/), [Leclerc et al., 2019](https://doi.org/10.1109/TMI.2019.2900516), [official NIfTI collection](https://humanheart-project.creatis.insa-lyon.fr/database/#collection/6373703d73e9f0047faa1bc8), [independent release-format documentation](https://huggingface.co/datasets/MedOtter/CAMUS) (used only to cross-check the published file layout; the loader obtains the official collection), [LSTM](https://doi.org/10.1162/neco.1997.9.8.1735), [GRU](https://arxiv.org/abs/1406.1078), [temporal convolutions](https://arxiv.org/abs/1803.01271), [attention](https://arxiv.org/abs/1706.03762) and [PyTorch documentation](https://pytorch.org/docs/stable/). CAMUS is provided for non-commercial research under CC BY-NC-SA 4.0; consult the original source terms and cite the source. The repository code licence does not license third-party data.
