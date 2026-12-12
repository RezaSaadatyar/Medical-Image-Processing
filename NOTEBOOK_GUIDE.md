# Notebook run order and dependencies

Choose a study to see its numbered notebooks, required upstream files and the evidence it produces. Keep the outputs and fitted artefacts from the same cohort and configuration when resuming a later stage.

| Study | Notebook guide |
| --- | --- |
| 01. Medical Imaging Foundations | [Run order and dependencies (7 notebooks)](medical_imaging_foundations/README.md#notebook-run-order-and-dependencies) |
| 02. Medical Image Classification | [Run order and dependencies (5 notebooks)](medical_image_classification/README.md#notebook-run-order-and-dependencies) |
| 03. Medical Image Segmentation | [Run order and dependencies (7 notebooks)](medical_image_segmentation/pytorch/README.md#notebook-run-order-and-dependencies) |
| 04. Medical Object Detection and Localisation | [Run order and dependencies (5 notebooks)](medical_object_detection/README.md#notebook-run-order-and-dependencies) |
| 05. Medical Image Registration | [Run order and dependencies (6 notebooks)](medical_image_registration/README.md#notebook-run-order-and-dependencies) |
| 06. Temporal and Longitudinal Medical Imaging | [Run order and dependencies (7 notebooks)](temporal_and_longitudinal_medical_imaging/README.md#notebook-run-order-and-dependencies) |
| 07. Computational Imaging Reconstruction | [Run order and dependencies (8 notebooks)](computational_imaging_reconstruction/README.md#notebook-run-order-and-dependencies) |
| 08. Quantitative Medical Imaging | [Run order and dependencies (7 notebooks)](quantitative_medical_imaging/README.md#notebook-run-order-and-dependencies) |
| 09. Biophysical Scientific Modelling | [Run order and dependencies (6 notebooks)](biophysical_scientific_modelling/README.md#notebook-run-order-and-dependencies) |
| 10. Computational Pathology | [Run order and dependencies (7 notebooks)](computational_pathology/README.md#notebook-run-order-and-dependencies) |
| 11. Medical Vision Foundation Models | [Run order and dependencies (6 notebooks)](medical_vision_foundation_models/README.md#notebook-run-order-and-dependencies) |
| 12. Trustworthy Medical Imaging AI | [Run order and dependencies (6 notebooks)](trustworthy_medical_imaging_ai/README.md#notebook-run-order-and-dependencies) |

### Training metrics in held-out reports

Choose the metrics in the model’s Training cell. Where a matching held-out Test protocol exists, the Test report reads that choice from the current Training history or the saved fitted-model profile. It recomputes the scores on Test data using comparable definitions, and it reports the Validation objective only where the same inputs and targets are available. Study-specific Test tables, plots and operating points continue to document their own protocols.

Look for `*_training_aligned_test_metrics.csv` or the exact filename in the study guide. Reports can mark a metric as `undefined` when the cohort cannot support its calculation or `not_comparable` when the evaluation protocol has no matching measurement. Legacy fitted artefacts can use documented defaults where their original metric profiles are unavailable.
