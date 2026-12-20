"""Train all candidate models on train split and log validation metrics only."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data import (
    DEFAULT_SEED,
    MODELS_DIR,
    RESULTS_DIR,
    SPLIT_FILE,
    get_split_arrays,
)
from src.models import DISPLAY_NAMES, MODEL_NAMES, build_model, get_complexity


def compute_classification_metrics(model: Any, X: Any, y: Any) -> dict[str, float]:
    """Compute binary classification metrics from probabilities and hard labels."""
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]
    return {
        "roc_auc": round(float(roc_auc_score(y, y_prob)), 6),
        "f1": round(float(f1_score(y, y_pred, zero_division=0)), 6),
        "precision": round(float(precision_score(y, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y, y_pred, zero_division=0)), 6),
        "accuracy": round(float(accuracy_score(y, y_pred)), 6),
    }


def train_model(
    name: str,
    seed: int = DEFAULT_SEED,
    split_path: Path = SPLIT_FILE,
    models_dir: Path = MODELS_DIR,
    results_dir: Path = RESULTS_DIR,
) -> dict[str, Any]:
    """Fit one model on the train split, evaluate on val split, and save artifacts."""
    # Deliberately never loads the test split during training/selection.
    X_train, y_train = get_split_arrays("train", split_path=split_path, seed=seed)
    X_val, y_val = get_split_arrays("val", split_path=split_path, seed=seed)

    model = build_model(name, seed=seed)
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time_s = time.perf_counter() - t0

    val_metrics = compute_classification_metrics(model, X_val, y_val)
    complexity = get_complexity(name, model)

    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = models_dir / f"{name}.joblib"
    joblib.dump(model, checkpoint_path)

    payload: dict[str, Any] = {
        "model": name,
        "display_name": DISPLAY_NAMES[name],
        "seed": seed,
        "train_samples": int(len(y_train)),
        "val_samples": int(len(y_val)),
        "train_time_s": round(float(train_time_s), 6),
        "checkpoint": str(checkpoint_path.name),
        "complexity": complexity,
        "val": val_metrics,
    }

    metrics_path = results_dir / f"{name}_metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def train_all(
    seed: int = DEFAULT_SEED,
    split_path: Path = SPLIT_FILE,
    models_dir: Path = MODELS_DIR,
    results_dir: Path = RESULTS_DIR,
) -> list[dict[str, Any]]:
    """Train all registered models sequentially."""
    records: list[dict[str, Any]] = []
    for name in MODEL_NAMES:
        record = train_model(
            name=name,
            seed=seed,
            split_path=split_path,
            models_dir=models_dir,
            results_dir=results_dir,
        )
        records.append(record)
        val = record["val"]
        print(
            f"[train] {name:14s} | val AUC={val['roc_auc']:.4f} "
            f"F1={val['f1']:.4f} | fit={record['train_time_s']:.3f}s"
        )
    return records


def main() -> None:
    train_all()


if __name__ == "__main__":
    main()
