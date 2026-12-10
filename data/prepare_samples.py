"""Generate the shared sample manifests from the repository's split Parquets."""

import argparse
from pathlib import Path

from data import DATASETS, SPLITS, load_market, windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent / "samples"
    for name in args.datasets:
        quotes = load_market(name)
        print(f"{name}: {len(quotes):,} quotes, {quotes.instrument.nunique()} instruments", flush=True)
        sample, context, future = windows(quotes, name)
        if set(sample.split) != set(SPLITS) or len(context) != sample.window.nunique() or len(future) != len(context):
            raise ValueError(f"{name}: incomplete shared samples")
        path = directory / name / "samples.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        stage = path.with_suffix(".parquet.tmp")
        sample.to_parquet(stage, index=False)
        stage.replace(path)
        print(f"{name}: {len(sample):,} sample rows, {len(context):,} windows", flush=True)
        del quotes, sample, context, future


if __name__ == "__main__":
    main()
