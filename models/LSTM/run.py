"""Train the single-asset LSTM using the shared benchmark runner."""

import sys
from pathlib import Path


def main():
    shared = Path(__file__).resolve().parents[1] / "iTransformer"
    sys.path.insert(0, str(shared))
    from run import main as run_benchmark

    run_benchmark(default_model="lstm")


if __name__ == "__main__":
    main()
