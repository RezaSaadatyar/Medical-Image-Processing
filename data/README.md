# Datasets

## 1. Dataset inventory

The following records describe the datasets originally stored in this repository. Counts, formats and approximate sizes refer to the repository copies, not necessarily the original download archives.

| Dataset folder | Images | Masks | Format | Size (MB) | Reference source (candidate) |
| --- | ---: | ---: | --- | ---: | --- |
| Brain tumor | 3,064 | 3,064 | PNG | 332.31 | [Jun Cheng brain tumour MRI dataset (Figshare)](https://doi.org/10.6084/m9.figshare.1512427) |
| Breast cancer | 58 | 58 | TIFF | 159.75 | [UCSB Bio-Segmentation Benchmark – Breast cancer](https://bioimage.ucsb.edu/research/bio-segmentation) |
| Gray image | 58 | 0 | PNG | 24.64 | Likely locally generated grayscale images; exact origin unconfirmed |
| Membrance | 30 | 30 | PNG | 6.49 | [ISBI 2012 EM Segmentation Challenge](https://imagej.net/events/isbi-2012-segmentation-challenge) |
| Polyp | 612 | 612 | TIFF | 271.29 | [CVC-ClinicDB (Kaggle)](https://www.kaggle.com/datasets/balraj98/cvcclinicdb) · [Original dataset](https://polyp.grand-challenge.org/CVCClinicDB/) |
| Retina blood vessel | 40 | 40 | JPG | 5.63 | [DRIVE – Digital Retinal Images for Vessel Extraction](https://drive.grand-challenge.org/DRIVE/) |
| augmented | 30 | 0 | PNG | 5.64 | Likely locally generated augmentation outputs; exact origin unconfirmed |
| **Total** | **3,892** | **3,804** | | **805.75** | |

The linked sources are plausible matches based on dataset descriptions and sample counts. The exact Kaggle versions originally downloaded and file-level equivalence have not been verified. Original distributions may require format conversion and directory reorganisation.

## 2. Original dataset paths

All paths below are relative to the repository root. Preserve the original spelling `Membrance` and the singular `image`/`mask` directories for the retinal dataset when restoring the legacy layout.

| Dataset | Images / input directory | Masks directory |
| --- | --- | --- |
| Brain tumor | `data/Brain tumor/images/` | `data/Brain tumor/masks/` |
| Breast cancer | `data/Breast cancer/images/` | `data/Breast cancer/masks/` |
| Gray image | `data/Gray image/` | — |
| Membrance | `data/Membrance/images/` | `data/Membrance/masks/` |
| Polyp | `data/Polyp/images/` | `data/Polyp/masks/` |
| Retina blood vessel | `data/Retina blood vessel/image/` | `data/Retina blood vessel/mask/` |
| augmented | `data/augmented/` | — |

## 3. Notebook dependencies and path updates

The following notebooks are located under `Code/`. The table records the previously identified dataset dependencies.

| Notebook | Dataset paths to review |
| --- | --- |
| `01_fundamental.ipynb` | `data/Membrance/`; preprocessing and derived-image paths, including `data/Gray image/` and `data/augmented/` where referenced |
| `02_unet.ipynb` | `data/Membrance/` |
| `03_projects_unet.ipynb` | `data/Brain tumor/`, `data/Polyp/`, `data/Retina blood vessel/` |
| `04_unet++.ipynb` | `data/Membrance/` |
| `05_projects_unet++.ipynb` | `data/Brain tumor/`, `data/Polyp/`, `data/Retina blood vessel/` |
| `06_resunet.ipynb` | `data/Membrance/` |
| `07_projects_resunet.ipynb` | `data/Brain tumor/`, `data/Polyp/`, `data/Retina blood vessel/` |
| `08_resunet++.ipynb` | `data/Membrance/` |
| `09_projects_resunet++.ipynb` | `data/Brain tumor/`, `data/Polyp/`, `data/Retina blood vessel/` |

**Windows data root used by the preserved notebooks (case corrected):** `D:/Medical-Image-Processing/data/`

**Commented Colab data root (notebooks 02–09; case corrected):** `/content/Medical-Image-Processing/data/`

When adapting the notebooks for VS Code or Google Colab, update the data-root definitions, image and mask loading paths, and any derived-image output paths to match the actual restored dataset locations. Review both active and commented paths. If the datasets are restored under another root, replace the legacy root while retaining the appropriate dataset subdirectories.

The nine historical notebooks have had only the dataset-root casing corrected. Their algorithms, saved outputs, execution counts and metadata are preserved; existing recorded outputs may still contain the historical path. Windows-specific roots remain historical and need an authorised runtime location for execution. No original dataset is tracked or moved by this Git rename.

## 4. Runtime data access and storage

The canonical repository documentation directory is `data/`. Acquire original datasets within Google Colab (including VS Code connected to Colab) from verified official, permitted sources. Confirm release, licence, consent, access and cloud-processing/storage permissions before acquisition. Access to a dataset does not itself permit hosted Colab processing. If the source prohibits Colab use, do not bypass the restriction; use a permitted teaching source or an explicitly authorised environment.

When a study needs repository-relative storage, use ignored `data/raw/<source>/<release>/` and `data/processed/<source>/<release>/<task_id>/`. Preserve compatible existing external runtime caches (including `/content/medical_image_cache` and `MEDICAL_IMAGE_CACHE` where supported); do not duplicate datasets or migrate existing cache locations merely for uniformity. A fresh Colab runtime is ephemeral: arrange permitted persistence or documented reacquisition.

## 5. Publication policy

Raw and processed datasets, credentials, patient-identifiable information, restricted artefacts, temporary transfer ZIPs, model checkpoints and environment caches stay outside Git. Keep notebook-owned current outputs in the relevant study `output/` directory, using flat stage-prefixed names for the unchanged ZIP packaging and restoration helpers. Eligible scientific figures, tables, metrics and derived features may be tracked only after reviewing source permissions, privacy, actual content, relevance and file size. Every new or updated committed file must be at most **50,000,000 bytes** (inclusive); larger files remain in permitted runtime or local storage. Git ignore rules do not enforce size or publication eligibility. Review actual staged files and their sizes before committing and pushing; never force-add excluded data. Inspect notebook outputs for sensitive content. No dataset has been acquired or scientific experiment executed during infrastructure harmonisation.
