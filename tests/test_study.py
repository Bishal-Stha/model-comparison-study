"""Tests for split integrity, model interface, checkpoint reload, and benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pytest

from src.benchmark import run_benchmark
from src.data import create_splits, get_split_arrays, load_dataset
from src.models import MODEL_NAMES, build_model
from src.train import train_all


@pytest.fixture(scope="module")
def study_artifacts(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Run split -> train -> benchmark in an isolated temporary directory."""
    base = tmp_path_factory.mktemp("study")
    results_dir = base / "results"
    models_dir = base / "models"
    split_path = results_dir / "split_indices.json"

    create_splits(seed=42, output_path=split_path)
    train_records = train_all(
        seed=42,
        split_path=split_path,
        models_dir=models_dir,
        results_dir=results_dir,
    )
    benchmark = run_benchmark(
        seed=42,
        split_path=split_path,
        models_dir=models_dir,
        results_dir=results_dir,
        warmup_runs=5,
        timed_runs=30,
    )
    return {
        "base": base,
        "results_dir": results_dir,
        "models_dir": models_dir,
        "split_path": split_path,
        "train_records": train_records,
        "benchmark": benchmark,
    }


def test_split_is_disjoint_complete_and_stratified(study_artifacts: dict) -> None:
    _, y, _, _ = load_dataset()
    splits = json.loads(study_artifacts["split_path"].read_text(encoding="utf-8"))

    train = set(splits["train"])
    val = set(splits["val"])
    test = set(splits["test"])

    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)
    assert train | val | test == set(range(len(y)))

    # 60/20/20 split proportions within 1 sample rounding
    n = len(y)
    assert abs(len(train) - 0.60 * n) <= 1
    assert abs(len(val) - 0.20 * n) <= 1
    assert abs(len(test) - 0.20 * n) <= 1

    # Class balance across each split matches the full dataset within 1%
    full_pos_rate = float(np.mean(y))
    for name in ("train", "val", "test"):
        split_pos_rate = float(np.mean(y[splits[name]]))
        assert abs(split_pos_rate - full_pos_rate) < 0.015


def test_all_models_produce_valid_outputs(study_artifacts: dict) -> None:
    X_train, y_train = get_split_arrays("train", split_path=study_artifacts["split_path"])
    X_val, _ = get_split_arrays("val", split_path=study_artifacts["split_path"])

    for name in MODEL_NAMES:
        model = build_model(name, seed=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        probs = model.predict_proba(X_val)

        assert preds.shape == (len(X_val),)
        assert set(np.unique(preds)).issubset({0, 1})
        assert probs.shape == (len(X_val), 2)
        assert np.all((probs >= 0.0) & (probs <= 1.0))
        assert np.allclose(probs.sum(axis=1), 1.0)


def test_unknown_model_name_raises() -> None:
    with pytest.raises(ValueError, match="Unknown model name"):
        build_model("nonexistent_model")


def test_checkpoint_reloads_and_matches_predictions(study_artifacts: dict) -> None:
    X_train, y_train = get_split_arrays("train", split_path=study_artifacts["split_path"])
    X_test, _ = get_split_arrays("test", split_path=study_artifacts["split_path"])
    models_dir = study_artifacts["models_dir"]

    for name in MODEL_NAMES:
        checkpoint = models_dir / f"{name}.joblib"
        assert checkpoint.exists()
        reloaded = joblib.load(checkpoint)

        fresh = build_model(name, seed=42)
        fresh.fit(X_train, y_train)

        assert reloaded.predict(X_test).shape == (len(X_test),)
        assert np.array_equal(reloaded.predict(X_test), fresh.predict(X_test))
        assert np.allclose(reloaded.predict_proba(X_test), fresh.predict_proba(X_test))


def test_benchmark_outputs_all_rows_with_positive_latency_and_size(
    study_artifacts: dict,
) -> None:
    results_dir = study_artifacts["results_dir"]
    assert (results_dir / "benchmark.json").exists()
    assert (results_dir / "benchmark.txt").exists()
    assert (results_dir / "auc_vs_latency.png").exists()
    assert (results_dir / "auc_vs_latency.png").stat().st_size > 1000

    payload = json.loads((results_dir / "benchmark.json").read_text(encoding="utf-8"))
    rows = payload["models"]
    assert [row["model"] for row in rows] == list(MODEL_NAMES)

    for row in rows:
        assert row["latency"]["mean_ms"] > 0.0
        assert row["latency"]["p95_ms"] >= row["latency"]["mean_ms"] * 0.5
        assert row["size_bytes"] > 0
        assert row["size_kb"] > 0.0
        assert row["complexity"]["count"] > 0


def test_all_real_models_beat_dummy_baseline(study_artifacts: dict) -> None:
    # Check validation metrics
    val_by_model = {r["model"]: r["val"] for r in study_artifacts["train_records"]}
    dummy_val = val_by_model["dummy"]
    for name in ("logreg", "random_forest", "hist_gb"):
        assert val_by_model[name]["roc_auc"] > dummy_val["roc_auc"] + 0.3
        assert val_by_model[name]["f1"] > dummy_val["f1"]

    # Check held-out test metrics
    test_by_model = {r["model"]: r["test"] for r in study_artifacts["benchmark"]["models"]}
    dummy_test = test_by_model["dummy"]
    for name in ("logreg", "random_forest", "hist_gb"):
        assert test_by_model[name]["roc_auc"] > dummy_test["roc_auc"] + 0.3
        assert test_by_model[name]["f1"] > dummy_test["f1"]
