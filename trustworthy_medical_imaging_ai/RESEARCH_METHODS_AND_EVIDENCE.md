# Research methods and evidence

## Study design

OrganAMNIST supplies 28 × 28 CT crops from eleven organ classes. Use the publisher partitions with stratified caps per class (160 training, 80 validation/test) and fixed seed 731. The reference is a standardised 14 × 14 block-average feature grid and multinomial logistic regression (C = 0.1). The simple model allows the full audit to run on CPU and exposes score changes without confounding them with repeated model selection.

| Evidence | Fitting information | Evaluation unit and limitation |
|---|---|---|
| Confidence | Temperature fitted by minimising NLL on one stratified half of validation | Other half for development comparison; top-label ECE depends on bin count |
| Referral | 20th percentile of calibrated maximum probability on the other validation half | Test coverage, residual errors and queue size; tied scores can change coverage |
| Source shift | 95th percentile of development anomaly scores | Test CT vs PneumoniaMNIST radiographs; modality, anatomy and source vary together |
| Robustness | Fixed Gaussian sigma on greyscale crops | Paired prediction changes; stress is artificial |
| Quality subgroup | Training median crop contrast | Report counts and label composition; demographic attributes unavailable |
| Uncertainty | Fixed model and matched clean/blurred crops | Percentile bootstrap of the paired mean; patient dependence cannot be accounted for |
| Explanation | Fixed input and predicted class; mean and black occlusion baselines | Local changes in output score; baseline sensitivity limits anatomical interpretation |

Notebook 01 records the reference accuracy. Notebook 02 exports calibration scores. Notebook 03 exports corruption and OOD tables. Notebook 04 exports the development curve, locked test policy and review queue. Notebook 05 exports subgroup scores, the paired interval and both occlusion maps. Reconstruct the notebooks at the reported commit, record package versions, and preserve the row IDs with the exported results. Test data are reserved for reporting prespecified analyses. Iterating on a decision using these results would require a new evaluation set.

## Sources

[MedMNIST data and dataset-specific terms](https://medmnist.com/) · [Temperature scaling](https://proceedings.mlr.press/v70/guo17a.html) · [Maximum probability OOD baseline](https://arxiv.org/abs/1610.02136) · [Selective classification](https://arxiv.org/abs/1705.08500) · [Occlusion sensitivity](https://arxiv.org/abs/1311.2901).
