"""Model factory and complexity inspection behind a shared interface."""

from __future__ import annotations

from typing import Any

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import DEFAULT_SEED

MODEL_NAMES: tuple[str, ...] = ("dummy", "logreg", "random_forest", "hist_gb")

DISPLAY_NAMES: dict[str, str] = {
    "dummy": "Dummy (most_frequent)",
    "logreg": "LogisticRegression",
    "random_forest": "RandomForestClassifier",
    "hist_gb": "HistGradientBoosting",
}

SHORT_NAMES: dict[str, str] = {
    "dummy": "Dummy",
    "logreg": "LogReg",
    "random_forest": "RandomForest",
    "hist_gb": "HistGB",
}


def build_model(name: str, seed: int = DEFAULT_SEED) -> Any:
    """Return an unfitted estimator for the given model key."""
    if name == "dummy":
        return DummyClassifier(strategy="most_frequent", random_state=seed)
    if name == "logreg":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
            ]
        )
    if name == "random_forest":
        # n_jobs=1 avoids thread-pool overhead distorting single-sample latency.
        return RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)
    if name == "hist_gb":
        return HistGradientBoostingClassifier(max_iter=200, random_state=seed)
    raise ValueError(f"Unknown model name: {name!r}. Choose from {MODEL_NAMES}.")


def get_complexity(name: str, model: Any) -> dict[str, Any]:
    """Return parameter/estimator complexity stats for a fitted model."""
    if name == "dummy":
        return {"count": 1, "unit": "constant", "summary": "1 constant"}

    if name == "logreg":
        clf = model.named_steps["clf"]
        scaler = model.named_steps["scaler"]
        clf_params = int(clf.coef_.size + clf.intercept_.size)
        scaler_params = int(scaler.mean_.size + scaler.scale_.size)
        return {
            "count": clf_params,
            "unit": "weights",
            "scaler_params": scaler_params,
            "summary": f"{clf_params} weights (+{scaler_params} scaler)",
        }

    if name == "random_forest":
        n_trees = len(model.estimators_)
        total_nodes = int(sum(est.tree_.node_count for est in model.estimators_))
        return {
            "count": total_nodes,
            "unit": "nodes",
            "n_estimators": n_trees,
            "summary": f"{n_trees} trees / {total_nodes:,} nodes",
        }

    if name == "hist_gb":
        predictors = getattr(model, "_predictors", [])
        n_trees = sum(len(stage) for stage in predictors)
        total_nodes = 0
        for stage in predictors:
            for predictor in stage:
                nodes = getattr(predictor, "nodes", None)
                if nodes is not None:
                    total_nodes += len(nodes)
        return {
            "count": int(total_nodes),
            "unit": "nodes",
            "n_estimators": int(n_trees),
            "summary": f"{n_trees} trees / {total_nodes:,} nodes",
        }

    raise ValueError(f"Unknown model name: {name!r}.")
