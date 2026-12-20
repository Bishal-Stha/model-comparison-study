"""Evaluate saved checkpoints on the held-out test split and benchmark latency/size."""

from __future__ import annotations

import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn

from src.data import (
    DEFAULT_SEED,
    MODELS_DIR,
    RESULTS_DIR,
    SPLIT_FILE,
    get_split_arrays,
)
from src.models import DISPLAY_NAMES, MODEL_NAMES, SHORT_NAMES, get_complexity
from src.train import compute_classification_metrics

WARMUP_RUNS = 30
TIMED_RUNS = 500


def detect_cpu_model() -> str:
    """Best-effort human-readable CPU model string."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name") and ":" in line:
                return line.split(":", 1)[1].strip()
    proc = platform.processor().strip()
    return proc if proc else platform.machine()


def measure_latency_ms(
    model: Any,
    X_test: np.ndarray,
    warmup_runs: int = WARMUP_RUNS,
    timed_runs: int = TIMED_RUNS,
) -> dict[str, Any]:
    """Measure batch_size=1 predict_proba latency in milliseconds."""
    if warmup_runs < 1 or timed_runs < 1:
        raise ValueError("warmup_runs and timed_runs must be positive.")

    # Pre-slice contiguous (1, n_features) rows to exclude slicing overhead.
    samples = [np.ascontiguousarray(X_test[i : i + 1]) for i in range(len(X_test))]
    n_samples = len(samples)

    for i in range(warmup_runs):
        model.predict_proba(samples[i % n_samples])

    durations_ms = np.empty(timed_runs, dtype=np.float64)
    for i in range(timed_runs):
        sample = samples[i % n_samples]
        t0 = time.perf_counter()
        model.predict_proba(sample)
        durations_ms[i] = (time.perf_counter() - t0) * 1000.0

    return {
        "batch_size": 1,
        "warmup_runs": warmup_runs,
        "timed_runs": timed_runs,
        "mean_ms": round(float(np.mean(durations_ms)), 4),
        "p50_ms": round(float(np.percentile(durations_ms, 50)), 4),
        "p95_ms": round(float(np.percentile(durations_ms, 95)), 4),
        "p99_ms": round(float(np.percentile(durations_ms, 99)), 4),
    }


def format_benchmark_table(rows: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    """Format a plain-text comparison table (saved as .txt, not .md)."""
    header = (
        f"{'Model':<24} {'Val AUC':>8} {'Test AUC':>9} {'F1':>7} "
        f"{'Prec':>7} {'Rec':>7} {'Mean ms':>9} {'p95 ms':>9} "
        f"{'Size KB':>9} {'Complexity':<24}"
    )
    sep = "-" * len(header)
    lines = [
        "Model Comparison Study — Held-Out Test Benchmark",
        f"CPU: {meta['cpu_model']} ({meta['cpu_count']} logical cores) | "
        f"Python {meta['python_version']} | scikit-learn {meta['sklearn_version']}",
        f"Split: 60/20/20 stratified (seed={meta['seed']}) | "
        f"Latency: batch_size=1, {meta['warmup_runs']} warmup + {meta['timed_runs']} timed runs",
        sep,
        header,
        sep,
    ]
    for row in rows:
        t = row["test"]
        lat = row["latency"]
        val_auc = f"{row['val_roc_auc']:.4f}" if row["val_roc_auc"] is not None else "n/a"
        lines.append(
            f"{row['display_name']:<24} "
            f"{val_auc:>8} "
            f"{t['roc_auc']:>9.4f} "
            f"{t['f1']:>7.4f} "
            f"{t['precision']:>7.4f} "
            f"{t['recall']:>7.4f} "
            f"{lat['mean_ms']:>9.4f} "
            f"{lat['p95_ms']:>9.4f} "
            f"{row['size_kb']:>9.2f} "
            f"{row['complexity']['summary']:<24}"
        )
    lines.append(sep)
    return "\n".join(lines) + "\n"


def _marker_size(size_kb: float) -> float:
    """Map serialized model size (KB) to scatter marker area (pt^2)."""
    return 60.0 + 30.0 * float(np.sqrt(max(size_kb, 0.1)))


def save_auc_vs_latency_chart(
    rows: list[dict[str, Any]],
    output_path: Path,
    meta: dict[str, Any],
) -> None:
    """Create a scatter plot of Test ROC-AUC vs single-sample inference latency."""
    palette = {
        "dummy": "#7f8c8d",
        "logreg": "#1f77b4",
        "random_forest": "#d95f02",
        "hist_gb": "#2ca02c",
    }

    fig, ax = plt.subplots(figsize=(8.6, 5.4), dpi=160)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#fafafa")

    # Offset labels per model (dx, dy in points) to prevent overlap across runs.
    label_offsets = {
        "dummy": (14, 14),
        "logreg": (0, -48),
        "hist_gb": (0, -56),
        "random_forest": (0, -56),
    }
    label_align = {
        "dummy": "left",
        "logreg": "center",
        "hist_gb": "center",
        "random_forest": "center",
    }

    xs = [row["latency"]["mean_ms"] for row in rows]
    p95s = [row["latency"]["p95_ms"] for row in rows]
    x_min = max(min(xs) * 0.45, 0.005)
    x_max = max(max(p95s) * 2.1, x_min * 10)

    for row in rows:
        name = row["model"]
        color = palette.get(name, "#34495e")
        x_mean = row["latency"]["mean_ms"]
        x_p95 = row["latency"]["p95_ms"]
        y_auc = row["test"]["roc_auc"]
        size_kb = row["size_kb"]
        area = _marker_size(size_kb)

        # Horizontal whisker from mean latency to p95 latency
        ax.plot(
            [x_mean, x_p95],
            [y_auc, y_auc],
            color=color,
            alpha=0.55,
            linewidth=2.0,
            zorder=2,
        )
        ax.scatter(
            [x_p95],
            [y_auc],
            s=22,
            color=color,
            marker="|",
            linewidths=1.8,
            alpha=0.85,
            zorder=3,
        )
        ax.scatter(
            [x_mean],
            [y_auc],
            s=area,
            color=color,
            alpha=0.82,
            edgecolors="#222222",
            linewidths=0.9,
            zorder=4,
        )

        short = SHORT_NAMES.get(name, name)
        label = f"{short}\nAUC={y_auc:.4f}, {x_mean:.2f} ms\n({size_kb:.1f} KB)"
        dx, dy = label_offsets.get(name, (10, 10))
        ha = label_align.get(name, "left")
        ax.annotate(
            label,
            xy=(x_mean, y_auc),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.3,
            color="#1f2933",
            ha=ha,
            va="center",
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "edgecolor": color,
                "alpha": 0.9,
                "linewidth": 0.8,
            },
            zorder=5,
        )

    ax.set_xscale("log")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0.42, 1.09)
    ax.set_xlabel("Single-sample inference latency (ms, log scale) — dot = mean, tick = p95", fontsize=10)
    ax.set_ylabel("Held-out Test ROC-AUC", fontsize=10)
    fig.suptitle(
        "Test ROC-AUC vs. Single-Sample Inference Latency",
        fontsize=12.8,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.905,
        f"Breast Cancer Wisconsin (test n={meta['test_samples']}) | "
        f"Marker area scales with joblib size (KB) | {meta['cpu_model']}",
        ha="center",
        fontsize=8.5,
        color="#4b5563",
    )

    ax.grid(True, which="major", linestyle="--", linewidth=0.6, color="#cbd5e1", alpha=0.8)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.4, color="#e2e8f0", alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Size legend using reference model sizes
    legend_sizes = [1, 100, 500]
    legend_handles = [
        ax.scatter(
            [],
            [],
            s=_marker_size(kb),
            color="#94a3b8",
            alpha=0.65,
            edgecolors="#334155",
            linewidths=0.8,
            label=f"{kb} KB",
        )
        for kb in legend_sizes
    ]
    ax.legend(
        handles=legend_handles,
        title="Model file size",
        title_fontsize=8.5,
        fontsize=8.2,
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        labelspacing=2.0,
        handletextpad=1.2,
        borderpad=1.1,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.89))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def run_benchmark(
    seed: int = DEFAULT_SEED,
    split_path: Path = SPLIT_FILE,
    models_dir: Path = MODELS_DIR,
    results_dir: Path = RESULTS_DIR,
    warmup_runs: int = WARMUP_RUNS,
    timed_runs: int = TIMED_RUNS,
) -> dict[str, Any]:
    """Load all checkpoints, evaluate test split once, benchmark latency & size."""
    X_test, y_test = get_split_arrays("test", split_path=split_path, seed=seed)
    results_dir.mkdir(parents=True, exist_ok=True)

    meta: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "test_samples": int(len(y_test)),
        "warmup_runs": warmup_runs,
        "timed_runs": timed_runs,
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "cpu_model": detect_cpu_model(),
        "cpu_count": os.cpu_count(),
    }

    rows: list[dict[str, Any]] = []
    for name in MODEL_NAMES:
        checkpoint_path = models_dir / f"{name}.joblib"
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}. Run src.train first."
            )
        model = joblib.load(checkpoint_path)

        test_metrics = compute_classification_metrics(model, X_test, y_test)
        latency = measure_latency_ms(
            model,
            X_test,
            warmup_runs=warmup_runs,
            timed_runs=timed_runs,
        )
        size_bytes = int(checkpoint_path.stat().st_size)
        size_kb = round(size_bytes / 1024.0, 2)
        size_mb = round(size_bytes / (1024.0 * 1024.0), 4)
        complexity = get_complexity(name, model)

        val_roc_auc = None
        train_time_s = None
        metrics_path = results_dir / f"{name}_metrics.json"
        if metrics_path.exists():
            train_record = json.loads(metrics_path.read_text(encoding="utf-8"))
            val_roc_auc = train_record.get("val", {}).get("roc_auc")
            train_time_s = train_record.get("train_time_s")

        rows.append(
            {
                "model": name,
                "display_name": DISPLAY_NAMES[name],
                "val_roc_auc": val_roc_auc,
                "train_time_s": train_time_s,
                "test": test_metrics,
                "latency": latency,
                "size_bytes": size_bytes,
                "size_kb": size_kb,
                "size_mb": size_mb,
                "complexity": complexity,
            }
        )

    payload: dict[str, Any] = {"meta": meta, "models": rows}

    json_path = results_dir / "benchmark.json"
    txt_path = results_dir / "benchmark.txt"
    chart_path = results_dir / "auc_vs_latency.png"

    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    table_text = format_benchmark_table(rows, meta)
    txt_path.write_text(table_text, encoding="utf-8")
    save_auc_vs_latency_chart(rows, chart_path, meta)

    print(table_text, end="")
    print(f"Saved: {json_path.name}, {txt_path.name}, {chart_path.name}")
    return payload


def main() -> None:
    run_benchmark()


if __name__ == "__main__":
    main()
