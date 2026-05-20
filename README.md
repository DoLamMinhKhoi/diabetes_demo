# ECG-Diabetes Baseline Reproduction (PhysioNet Version)

This project reproduces the baseline workflow of the ECG diabetes prediction paper using a public PhysioNet ECG dataset instead of the original private hospital dataset.

The goal is:

- Rebuild the preprocessing pipeline
- Convert PhysioNet ECG data into the same structure as the original paper
- Train the original baseline model with minimal modifications
- Generate similar outputs:
  - AUROC / AUPRC
  - ROC curves
  - PR curves
  - GradCAM visualization
  - Survival analysis

---

# Dataset

Dataset used:

"A large scale 12-lead electrocardiogram database for arrhythmia study"

DOI:
https://doi.org/10.13026/wgex-er52

Dataset structure:

```text
WFDBRecords/
 ├── 01/
 ├── 02/
 ├── ...