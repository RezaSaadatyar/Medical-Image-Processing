# Medical Image Segmentation: Research Methods and Evidence

This account indexes the existing segmentation implementation without claiming new experiments. See the [study README](README.md).

## 1. Research Objective and Scope

Explore medical image segmentation using U-Net-family architectures. The historical algorithms and artefacts are retained; only the dataset-root casing in notebook sources has been corrected.

## 2. Data Sources, Cohort and Target Definitions

The historical [data inventory](../data/README.md) describes image and mask collections; no original datasets are tracked. Original sources, patient-level identities, licences and label definitions have not been fully audited.

## 3. Data Preparation and Representations

The existing image and mask processing helpers are in [Code/Functions](../Code/Functions/). Detailed pipeline and preprocessing verification remain pending.

## 4. Experimental Design and Evaluation

The original notebooks include model training and segmentation evaluation. Independent split validity and full-cohort evaluation have not been independently established.

## 5. Methods, Models and Configurations

The repository retains U-Net, U-Net++, ResUNet and ResUNet++ implementations in the original code directory. Current settings remain unchanged; no new fitting or model comparison was performed.

## 6. Results and Comparative Analysis

Existing historical training logs are retained in [Results](../Results/); model weights are not tracked. No new numerical comparisons are reported.

## 7. Robustness, Uncertainty and Additional Analyses

No additional robustness, uncertainty or external evaluation has been performed in this extension.

## 8. Current Outputs and Reproducibility

Original scientific code, figures and historical results are preserved; permitted original datasets must be acquired separately. Several notebook dependencies require further inspection before moving files or establishing a portable execution path. Historical documentation is retained separately.

## 9. Discussion, Limitations and Future Work

The existing implementation provides a basis for segmentation development. Verify source licences, data separation and actual dependencies before making new scientific claims or performing a migration.
