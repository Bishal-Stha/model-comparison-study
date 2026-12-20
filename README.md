# Model Comparison Study

A small, reproducible benchmark comparing three distinct tabular binary classifiers—`LogisticRegression`, `RandomForestClassifier`, and `HistGradientBoostingClassifier`—plus a `DummyClassifier` baseline on the built-in scikit-learn Breast Cancer Wisconsin dataset.

## Dataset

- **Name**: Breast Cancer Wisconsin (Diagnostic)
- **Source**: `sklearn.datasets.load_breast_cancer()` (UCI Machine Learning Repository)
- **License**: CC BY 4.0
- **Shape**: 569 samples, 30 numeric features, binary target (`0` = malignant, `1` = benign)
- **Split**: One stratified 60/20/20 train/val/test split (`seed=42`), saved to `results/split_indices.json` so every model uses the exact same rows.

Status: data splitting implemented (`src/data.py`).
