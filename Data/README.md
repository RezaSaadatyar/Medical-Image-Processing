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
| Brain tumor | `Data/Brain tumor/images/` | `Data/Brain tumor/masks/` |
| Breast cancer | `Data/Breast cancer/images/` | `Data/Breast cancer/masks/` |
| Gray image | `Data/Gray image/` | — |
| Membrance | `Data/Membrance/images/` | `Data/Membrance/masks/` |
| Polyp | `Data/Polyp/images/` | `Data/Polyp/masks/` |
| Retina blood vessel | `Data/Retina blood vessel/image/` | `Data/Retina blood vessel/mask/` |
| augmented | `Data/augmented/` | — |

## 3. Notebook dependencies and path updates

The following notebooks are located under `Code/`. The table records the previously identified dataset dependencies.

| Notebook | Dataset paths to review |
| --- | --- |
| `01_fundamental.ipynb` | `Data/Membrance/`; preprocessing and derived-image paths, including `Data/Gray image/` and `Data/augmented/` where referenced |
| `02_unet.ipynb` | `Data/Membrance/` |
| `03_projects_unet.ipynb` | `Data/Brain tumor/`, `Data/Polyp/`, `Data/Retina blood vessel/` |
| `04_unet++.ipynb` | `Data/Membrance/` |
| `05_projects_unet++.ipynb` | `Data/Brain tumor/`, `Data/Polyp/`, `Data/Retina blood vessel/` |
| `06_resunet.ipynb` | `Data/Membrance/` |
| `07_projects_resunet.ipynb` | `Data/Brain tumor/`, `Data/Polyp/`, `Data/Retina blood vessel/` |
| `08_resunet++.ipynb` | `Data/Membrance/` |
| `09_projects_resunet++.ipynb` | `Data/Brain tumor/`, `Data/Polyp/`, `Data/Retina blood vessel/` |

**Legacy Windows data root:** `D:/Medical-Image-Processing/Data/`

**Previously commented Colab data root (notebooks 02–09):** `/content/Medical-Image-Processing/Data/`

When adapting the notebooks for VS Code or Google Colab, update the data-root definitions, image and mask loading paths, and any derived-image output paths to match the actual restored dataset locations. Review both active and commented paths. If the datasets are restored under another root, replace the legacy root while retaining the appropriate dataset subdirectories.

No notebook paths have been modified as part of this documentation step. The notebooks will require access to the corresponding datasets once those files are removed from the repository.
