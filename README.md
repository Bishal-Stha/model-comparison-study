# Model Comparison Study

A small, reproducible benchmark comparing three distinct tabular binary classifiers—`LogisticRegression`, `RandomForestClassifier`, and `HistGradientBoostingClassifier`—plus a `DummyClassifier` baseline on the built-in scikit-learn Breast Cancer Wisconsin dataset.

## Dataset

- **Name**: Breast Cancer Wisconsin (Diagnostic)
- **Source**: `sklearn.datasets.load_breast_cancer()` (UCI Machine Learning Repository)
- **License**: CC BY 4.0
- **Shape**: 569 samples, 30 numeric features, binary target (`0` = malignant, `1` = benign)
- **Split**: One stratified 60/20/20 train/val/test split (`seed=42`), saved to `results/split_indices.json` so every model uses the exact same rows.

## Models

All four estimators share the factory interface in `src/models.py` and are trained solely on the training split with validation metrics logged in `src/train.py` (the test split is never touched during training):

- `dummy`: `DummyClassifier(strategy="most_frequent")` baseline
- `logreg`: `Pipeline([StandardScaler(), LogisticRegression(max_iter=1000)])`
- `random_forest`: `RandomForestClassifier(n_estimators=200, n_jobs=1)`
- `hist_gb`: `HistGradientBoostingClassifier(max_iter=200)`

## Reproduce

```bash
python -m src.run_all
pytest -v
```

`src.run_all` creates the split indices, trains all four models, evaluates held-out test metrics once, benchmarks single-sample latency (`batch_size=1`, 30 warmup + 500 timed runs), records serialized model size and complexity, and writes `results/benchmark.json`, `results/benchmark.txt`, and `results/auc_vs_latency.png`.

Status: pytest suite and CI workflow added (`tests/test_study.py`, `.github/workflows/ci.yml`).
