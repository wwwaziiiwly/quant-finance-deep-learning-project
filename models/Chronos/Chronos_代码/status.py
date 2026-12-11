"""Show preparation, fine-tuning and prediction files already written on disk."""

import argparse
import json
from pathlib import Path

DATASETS = ("cn_daily", "us_daily", "crypto_daily", "cn_hourly", "us_hourly", "crypto_4h")
SPLITS = ("train", "valid", "test")


def status(root):
    for name in DATASETS:
        folder = root / name
        stages = []
        for mode in ("FT", "ZS"):
            ready = [split for split in SPLITS if (folder / f"predictions_{mode}_{split}.parquet").is_file()]
            stages.append(f"{mode} {','.join(ready) or '-'}")
        training = folder / "training.json"
        epoch = json.loads(training.read_text())["selected_epoch"] if training.is_file() else "-"
        audit = "ready" if (folder / "split_audit.csv").is_file() else "-"
        print(f"{name:13} prep={audit:5} epoch={epoch}   {'   '.join(stages)}")
    complete = root / "run_complete.json"
    print(complete.read_text() if complete.is_file() else "Final report pending. See chronos-gpu.log.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    status(parser.parse_args().results)
