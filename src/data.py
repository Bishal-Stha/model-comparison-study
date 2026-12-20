"""Dataset loading and deterministic stratified train/val/test splitting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"
SPLIT_FILE = RESULTS_DIR / "split_indices.json"

DEFAULT_SEED = 42
DATASET_NAME = "Breast Cancer Wisconsin (Diagnostic)"
DATASET_SOURCE = "scikit-learn load_breast_cancer() / UCI Machine Learning Repository"
DATASET_LICENSE = "CC BY 4.0 (UCI ML Repository)"


def load_dataset() -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Return feature matrix X, binary target y, feature names, and target names."""
    bunch = load_breast_cancer()
    X = np.asarray(bunch.data, dtype=np.float64)
    y = np.asarray(bunch.target, dtype=np.int64)
    feature_names = [str(name) for name in bunch.feature_names]
    target_names = [str(name) for name in bunch.target_names]
    return X, y, feature_names, target_names


def _class_counts(y: np.ndarray, indices: list[int]) -> dict[str, int]:
    subset = y[indices]
    values, counts = np.unique(subset, return_counts=True)
    return {str(int(v)): int(c) for v, c in zip(values, counts)}


def create_splits(
    seed: int = DEFAULT_SEED,
    output_path: Path = SPLIT_FILE,
) -> dict[str, Any]:
    """Create one stratified 60/20/20 split and save exact indices to JSON."""
    X, y, feature_names, target_names = load_dataset()
    all_idx = np.arange(len(y), dtype=np.int64)

    train_idx, temp_idx = train_test_split(
        all_idx,
        test_size=0.40,
        stratify=y,
        random_state=seed,
    )
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        stratify=y[temp_idx],
        random_state=seed,
    )

    train_list = sorted(int(i) for i in train_idx)
    val_list = sorted(int(i) for i in val_idx)
    test_list = sorted(int(i) for i in test_idx)

    payload: dict[str, Any] = {
        "dataset": DATASET_NAME,
        "source": DATASET_SOURCE,
        "license": DATASET_LICENSE,
        "seed": seed,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "target_names": target_names,
        "feature_names": feature_names,
        "ratios": {"train": 0.60, "val": 0.20, "test": 0.20},
        "sizes": {
            "train": len(train_list),
            "val": len(val_list),
            "test": len(test_list),
        },
        "class_counts": {
            "full": _class_counts(y, all_idx.tolist()),
            "train": _class_counts(y, train_list),
            "val": _class_counts(y, val_list),
            "test": _class_counts(y, test_list),
        },
        "train": train_list,
        "val": val_list,
        "test": test_list,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def load_splits(
    split_path: Path = SPLIT_FILE,
    seed: int = DEFAULT_SEED,
    create_if_missing: bool = True,
) -> dict[str, Any]:
    """Load saved split indices from JSON, optionally generating them if absent."""
    if not split_path.exists():
        if not create_if_missing:
            raise FileNotFoundError(f"Split file not found: {split_path}")
        return create_splits(seed=seed, output_path=split_path)
    return json.loads(split_path.read_text(encoding="utf-8"))


def get_split_arrays(
    split_name: str,
    split_path: Path = SPLIT_FILE,
    seed: int = DEFAULT_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (X_split, y_split) for one of 'train', 'val', or 'test'."""
    if split_name not in {"train", "val", "test"}:
        raise ValueError(f"Unknown split_name: {split_name!r}")
    X, y, _, _ = load_dataset()
    splits = load_splits(split_path=split_path, seed=seed)
    idx = np.asarray(splits[split_name], dtype=np.int64)
    return X[idx], y[idx]


def main() -> None:
    payload = create_splits()
    sizes = payload["sizes"]
    print(
        f"Saved stratified split to {SPLIT_FILE.relative_to(PROJECT_ROOT)} "
        f"(train={sizes['train']}, val={sizes['val']}, test={sizes['test']}, "
        f"seed={payload['seed']})"
    )


if __name__ == "__main__":
    main()
