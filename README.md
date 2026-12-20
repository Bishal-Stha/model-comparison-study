# Model Comparison Study

A small, reproducible benchmark comparing three distinct tabular binary classifiers—`LogisticRegression`, `RandomForestClassifier`, and `HistGradientBoostingClassifier`—plus a `DummyClassifier` baseline on the built-in scikit-learn Breast Cancer Wisconsin dataset.

Every model shares the exact same stratified 60/20/20 split (`results/split_indices.json`), is fit on `train` with metrics checked on `val` only, and is evaluated once on the held-out `test` split (`n=114`) for quality, single-sample latency, file size, and complexity.

## Results

| Model | Val AUC | Test AUC | Test F1 | Precision | Recall | Mean Latency (ms) | p95 Latency (ms) | Size (KB) | Complexity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Dummy (`most_frequent`) | 0.5000 | 0.5000 | 0.7676 | 0.6228 | 1.0000 | 0.0806 | 0.0865 | 0.57 | 1 constant |
| `LogisticRegression` | 1.0000 | 0.9971 | 0.9930 | 0.9861 | 1.0000 | 0.1065 | 0.1138 | 2.24 | 31 weights (+60 scaler) |
| `RandomForestClassifier` | 0.9970 | 0.9912 | 0.9429 | 0.9565 | 0.9296 | 6.9939 | 7.4013 | 529.71 | 200 trees / 5,802 nodes |
| `HistGradientBoosting` | 0.9964 | 0.9954 | 0.9790 | 0.9722 | 0.9859 | 1.2873 | 1.6675 | 339.80 | 200 trees / 4,326 nodes |

![AUC vs Latency](results/auc_vs_latency.png)

All three real models clearly beat the `DummyClassifier` baseline on ROC-AUC (0.9912–0.9971 vs. 0.5000) and F1 (0.9429–0.9930 vs. 0.7676). Raw outputs live in `results/benchmark.json` and `results/benchmark.txt`.

## What I Would Ship

- **Edge / low-memory device:** `LogisticRegression` (with `StandardScaler`). At **2.24 KB** serialized and **0.11 ms** per sample, it is roughly **152× smaller and 12× faster** than `HistGradientBoosting`, and **236× smaller and 66× faster** than `RandomForestClassifier`—and it can even be reduced to 31 floats in C or SQL with no tree runtime.
- **Server:** Also `LogisticRegression` for *this* dataset. On a clean, low-dimensional problem like Breast Cancer Wisconsin, it hits the best held-out AUC (0.9971) and F1 (0.9930) while using negligible CPU (0.114 ms p95) and training in 0.22 s. If a larger, messier tabular dataset starts showing nonlinear feature interactions or missing values where boosting actually pulls ahead, `HistGradientBoosting` is the next stop (5.4× faster and 36% smaller than `RandomForestClassifier` at inference here, with higher AUC and F1).
- **Why the highest-metric model isn't always what you ship:** Here the simplest model happens to win on *both* accuracy and cost, which makes the decision easy. On real production datasets, a heavier ensemble often gains +0.002–0.005 AUC at the cost of 10–100× higher latency, larger memory footprint, slower cold starts, and trickier debugging. Measuring latency (mean and p95), serialized size, and parameter/node counts alongside AUC and F1 keeps you from paying that tax blindly.

## Dataset

- **Name:** Breast Cancer Wisconsin (Diagnostic)
- **Source:** `sklearn.datasets.load_breast_cancer()` (UCI Machine Learning Repository)
- **License:** CC BY 4.0
- **Size:** 569 samples, 30 numeric features, binary target (`0` = malignant: 212 [37.3%], `1` = benign: 357 [62.7%])
- **Split:** Stratified 60/20/20 (`341` train / `114` val / `114` test, `seed=42`). Exact indices are saved in `results/split_indices.json`.

## Reproduce

```bash
python -m src.run_all
python -m pytest -v
```

`src.run_all` regenerates `results/split_indices.json`, trains all four models into `models/*.joblib` (gitignored) with validation metrics in `results/*_metrics.json`, runs the held-out test benchmark (`batch_size=1`, `30` warmup + `500` timed `predict_proba` runs per model), and writes `results/benchmark.json`, `results/benchmark.txt`, and `results/auc_vs_latency.png`.

## Hardware & Environment

- **CPU:** 12th Gen Intel(R) Core(TM) i5-12450H (12 logical cores, CPU-only inference)
- **Python / Libraries:** Python 3.11.15, scikit-learn 1.8.0, numpy 2.4.6
- **Random seed:** `42`
- **Training times (single run):** `dummy` 0.0003 s, `logreg` 0.222 s, `random_forest` 0.594 s, `hist_gb` 6.909 s

## Honest Limitations

- **Small, clean dataset:** With only 569 rows and 114 test samples, a single misclassified row shifts accuracy by ~0.9 percentage points. Breast Cancer Wisconsin is also nearly linearly separable, which favors `LogisticRegression` over tree ensembles.
- **Single fixed split:** There is no repeated k-fold cross-validation or bootstrap confidence interval on test metrics, so small gaps (like 0.9971 vs. 0.9954 AUC) should not be over-interpreted.
- **No hyperparameter tuning:** All models use sensible defaults (`max_iter=1000` for `LogisticRegression`, `n_estimators=200` for `RandomForestClassifier`, `max_iter=200` for `HistGradientBoostingClassifier`).
- **Python/scikit-learn CPU runtime only:** `RandomForestClassifier` is run with `n_jobs=1` to avoid thread-pool overhead dominating single-sample latency. Latency would look different in batched inference, multi-core serving, or compiled runtimes (ONNX, Treelite, C).
- **Notebook/laptop timing jitter:** Laptop CPU frequency scaling and background OS load affect microsecond-scale timings; p95 and rerun variance are why the benchmark prints both mean and p95 over 500 timed calls after warmup.
