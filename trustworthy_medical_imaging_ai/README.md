# Trustworthy and Generalisable Medical Imaging AI

What evidence would justify using a confidence score to accept, review or flag an organ prediction? Follow a fixed, interpretable CT reference classifier through five experiments. Each notebook runs independently in Colab and writes tables to `/content/trust_study/results`. Copy those results before the runtime expires. CPU is sufficient.

![Study protocol](images/study_overview.svg)

| Notebook | Evidence to inspect |
|---|---|
| [Define the audit population and train the reference classifier](code/notebooks/01_protocol_and_reference.ipynb) | Allocate development roles |
| [Calibrate and examine confidence](code/notebooks/02_probability_calibration.ipynb) | Compare proper scores on separate data |
| [Distinguish corruption sensitivity from OOD detection](code/notebooks/03_shift_robustness_and_ood.ipynb) | Define an OOD score |
| [Quantify referral workload and residual risk](code/notebooks/04_selective_prediction.ipynb) | Plot the risk–coverage trade-off |
| [Audit subgroups, image sensitivity and statistical uncertainty](code/notebooks/05_subgroups_explanations_and_uncertainty.ipynb) | Estimate paired sampling uncertainty |

Use the notebooks in order on the first pass. They share the official source splits and the model definition in [trust_study.py](code/src/trust_study.py). The protocol is designed for an educational retrospective benchmark. Full Colab execution and empirical results are pending. [Research methods and evidence](RESEARCH_METHODS_AND_EVIDENCE.md).
