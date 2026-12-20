"""End-to-end runner: split -> train -> benchmark -> chart -> table."""

from __future__ import annotations

from src.benchmark import run_benchmark
from src.data import create_splits
from src.train import train_all


def main() -> None:
    payload = create_splits()
    sizes = payload["sizes"]
    print(
        f"[split] train={sizes['train']} val={sizes['val']} "
        f"test={sizes['test']} (seed={payload['seed']})"
    )
    train_all(seed=payload["seed"])
    run_benchmark(seed=payload["seed"])


if __name__ == "__main__":
    main()
