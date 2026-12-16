# Notebook run order and dependencies

Choose a study to see its numbered notebooks, required upstream files and the evidence it produces. Keep the outputs and fitted artefacts from the same cohort and configuration when resuming a later stage.

| Study | Notebook guide |
| --- | --- |
| 01. Medical Imaging Foundations | [Run order and dependencies (7 notebooks)](medical_imaging_foundations/README.md#notebook-run-order-and-dependencies) |
| 02. Medical Image Classification | [Run order and dependencies (5 notebooks)](medical_image_classification/README.md#notebook-run-order-and-dependencies) |
| 03. Medical Image Segmentation | [Run order and dependencies (7 notebooks)](medical_image_segmentation/pytorch/README.md#notebook-run-order-and-dependencies) |
| 04. Medical Object Detection and Localisation | [Run order and dependencies (5 notebooks)](medical_object_detection/README.md#notebook-run-order-and-dependencies) |
| 05. Medical Image Registration | [Run order and dependencies (6 notebooks)](medical_image_registration/README.md#notebook-run-order-and-dependencies) |
| 06. Temporal and Longitudinal Medical Imaging | [Run order and dependencies (7 notebooks)](temporal_and_longitudinal_medical_imaging/README.md#4-running-and-reviewing-the-study) |
| 07. Computational Imaging Reconstruction | [Run order and dependencies (8 notebooks)](computational_imaging_reconstruction/README.md#4-running-and-reviewing-the-study) |
| 08. Quantitative Medical Imaging | [Run order and dependencies (7 notebooks)](quantitative_medical_imaging/README.md#4-running-and-reviewing-the-study) |
| 09. Biophysical Scientific Modelling | [Run order and dependencies (6 notebooks)](biophysical_scientific_modelling/README.md#4-running-and-reviewing-the-study) |
| 10. Computational Pathology | [Run order and dependencies (7 notebooks)](computational_pathology/README.md#4-running-and-reviewing-the-study) |
| 11. Medical Vision Foundation Models | [Run order and dependencies (6 notebooks)](medical_vision_foundation_models/README.md#4-running-and-reviewing-the-study) |
| 12. Trustworthy Medical Imaging AI | [Run order and dependencies (6 notebooks)](trustworthy_medical_imaging_ai/README.md#4-running-and-reviewing-the-study) |

### Where outputs go

Run the repository setup and imports cells first. All 12 studies use [prepare_output_dir and export_outputs](python_modules/core/output_export.py).

- **Local kernel** — Results stay as ordinary files in the study’s `output/` directory. Setup creates it if missing. The final cell reports the stage file count and directory without creating a ZIP.
- **Colab kernel** — Each run uses a separate temporary directory. The final cell writes `/content/<study>_Notebook_NN_Outputs.zip`, verifies it and then removes the archived files and temporary input copies. Download the ZIP before the runtime resets. If export fails, keep the session open and retry using the temporary files.
- **Later stages** — In Colab, place matching upstream ZIPs in `/content` with their original names. [Input restoration](python_modules/core/stage_outputs.py) prefers these archives and can copy matching flat files already present in the checkout. Local runs normally reuse the project files. To import a Colab ZIP locally, place it beside the repository when that stage has no files in `output/`.

The export includes only regular, flat files with the current stage prefix, such as `02_`. Keep any separate data caches and required checkpoints according to the study guide. Existing outputs bundled with a clone stay untouched in Colab. Start a new Colab run from the setup cells after a successful export.

### Training metrics in held-out reports

Choose the metrics in the model’s Training cell. Where a matching held-out Test protocol exists, the Test report reads that choice from the current Training history or the saved fitted-model profile. It recomputes the scores on Test data using comparable definitions, and it reports the Validation objective only where the same inputs and targets are available. Study-specific Test tables, plots and operating points continue to document their own protocols.

Look for `*_training_aligned_test_metrics.csv` or the exact filename in the study guide. Reports can mark a metric as `undefined` when the cohort cannot support its calculation or `not_comparable` when the evaluation protocol has no matching measurement. Legacy fitted artefacts can use documented defaults where their original metric profiles are unavailable.
