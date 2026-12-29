"""Prepare all datasets, or run the full Chronos experiment with local weights."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
import fcntl
import hashlib
from importlib import metadata
import inspect
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd

from data import DATASETS, LOOKBACK, SPLITS, load_market, source_files, windows
from evaluate import backtest, scores

SEED = 42
EPOCHS = 2
TRAIN_BATCH = 64
INFERENCE_BATCH = 20
PATHS = 32
LR = 1e-4
WEIGHT_FILES = ("config.json", "generation_config.json", "model.safetensors")
BASE_SHA256 = "9c8b6fde5300f72b01c173153bf9288fa0a200614275bf0585071ad71a6a3d43"
SNAPSHOT_PATH = Path(__file__).with_name("data_snapshot.json")
PARTITION_RULE = "repository_file"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write(path, writer):
    temporary = path.with_suffix(path.suffix + ".tmp")
    writer(temporary)
    temporary.replace(path)


def write_json(path, record):
    atomic_write(path, lambda tmp: tmp.write_text(
        json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    ))


def bind_manifest(path, record):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != record:
            raise ValueError(f"{path}: inputs or run configuration changed. Use a new --output directory.")
    else:
        write_json(path, record)


@contextmanager
def output_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process is writing {folder}") from exc
        yield


def pipeline(path, device):
    from chronos import ChronosPipeline

    return ChronosPipeline.from_pretrained(str(path), device_map=device, local_files_only=True)


def predict(pipe, sample, context, batch):
    import torch

    torch.manual_seed(SEED)
    pipe.model.eval()
    groups = sample.groupby("window", sort=False).right.max()
    keys = sample.window.to_numpy()
    left, right = sample.left.to_numpy(), sample.right.to_numpy()
    predictions = np.empty(len(sample), dtype="float64")
    next_log = time.monotonic() + 60
    completed = 0
    with torch.inference_mode():
        for width, group in groups.groupby(groups):
            windows_by_position = group.index.to_numpy()
            lookup = np.full(len(context), -1, dtype=int)
            lookup[windows_by_position] = np.arange(len(windows_by_position))
            positions = lookup[keys]
            rows = np.flatnonzero(positions >= 0)
            rows = rows[np.argsort(positions[rows], kind="stable")]
            offsets = np.searchsorted(positions[rows], np.arange(len(windows_by_position) + 1))
            for index in range(0, len(windows_by_position), batch):
                chunk = windows_by_position[index:index + batch]
                selected = rows[offsets[index]:offsets[index + len(chunk)]]
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=pipe.model.device.type == "cpu"):
                    forecasts = pipe.predict(
                        torch.from_numpy(context[chunk]), int(width), num_samples=PATHS
                    ).numpy()
                spans = np.stack([left[selected], right[selected]], axis=1)
                for first, last in np.unique(spans, axis=0):
                    chosen = selected[(left[selected] == first) & (right[selected] == last)]
                    paths = forecasts[positions[chosen] - index, :, first:last]
                    predictions[chosen] = np.median(paths.sum(axis=-1), axis=1)
                completed += len(chunk)
                if time.monotonic() >= next_log:
                    print(f"    inference windows {completed:,}/{len(groups):,}", flush=True)
                    next_log = time.monotonic() + 60
    if not np.isfinite(predictions).all():
        raise ValueError("Chronos produced non-finite scores")
    return sample.assign(score=predictions)


def training_inputs(sample, context, future):
    train = sample.loc[sample.split.eq("train")]
    train_windows = train.window.unique()
    train_targets = future[train_windows, :train.right.max()]
    validation = sample.loc[sample.split.eq("valid") & sample.horizon.eq("1")].copy()
    positions, validation_windows = pd.factorize(validation.window, sort=False)
    validation["window"] = positions
    return context[train_windows], train_targets, validation, context[validation_windows]


def fit(pipe, train_context, train_targets, validation, validation_context, device):
    import torch

    model = pipe.model.model
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    train_count = len(train_context)
    tokenizer = replace(pipe.tokenizer.config, prediction_length=train_targets.shape[1]).create_tokenizer()
    candidates = []
    best = None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        next_log = time.monotonic() + 60
        for start in range(0, train_count, TRAIN_BATCH):
            batch = slice(start, start + TRAIN_BATCH)
            values = torch.from_numpy(train_context[batch])
            target = torch.from_numpy(train_targets[batch])
            tokens, mask, scale = pipe.tokenizer.context_input_transform(values)
            labels, label_mask = tokenizer.label_input_transform(target, scale)
            shorter = ~torch.isfinite(target).all(dim=1)
            label_mask[shorter, -1] = False
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=device == "cpu"):
                loss = model(
                    input_ids=tokens.to(device), attention_mask=mask.to(device),
                    labels=labels.masked_fill(~label_mask, -100).to(device),
                ).loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if time.monotonic() >= next_log:
                print(f"    epoch {epoch}: {min(start + TRAIN_BATCH, train_count):,}/{train_count:,} windows", flush=True)
                next_log = time.monotonic() + 60
        result = scores(predict(pipe, validation, validation_context, INFERENCE_BATCH))
        if not np.isfinite(result["rank_ic"]) or not np.isfinite(result["mae"]):
            raise ValueError(f"Epoch {epoch}: validation cannot produce both RankIC and MAE")
        rank = (result["rank_ic"], -result["mae"])
        candidates.append({"epoch": epoch, **result})
        if best is None or rank > best[0]:
            best = (rank, epoch, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        print(f"  epoch {epoch}: validation RankIC={result['rank_ic']:.5f}", flush=True)
    model.load_state_dict(best[2])
    return {"selected_epoch": best[1], "validation": candidates, "seed": SEED,
            "paths": PATHS, "learning_rate": LR, "epochs": EPOCHS,
            "train_batch": TRAIN_BATCH, "train_windows": train_count,
            "target_steps": train_targets.shape[1], "optimizer_split": "train",
            "selection_split": "valid", "validation_windows": len(validation_context),
            "train_steps_per_epoch": (train_count + TRAIN_BATCH - 1) // TRAIN_BATCH}


def summarize_coverage(sample):
    return (sample.assign(has_label=np.isfinite(sample.label))
            .groupby(["split", "horizon"], as_index=False)
            .agg(samples=("window", "size"), labels=("has_label", "sum"),
                 signals=("signal_time", "nunique"), instruments=("instrument", "nunique"),
                 signal_start=("signal_time", "min"), signal_end=("signal_time", "max")))


def verify_sources(name, data_root, expected):
    for split, path in source_files(data_root, name).items():
        source = expected[split]
        if path.relative_to(data_root).as_posix() != source["path"]:
            raise ValueError(f"{name}/{split}: source path differs from pinned snapshot")
        if path.stat().st_size != source["bytes"] or sha256(path) != source["sha256"]:
            raise ValueError(f"{path}: file differs from pinned snapshot. Use the pinned data/ files listed in data_snapshot.json.")


def split_audit(market, sample):
    grid = market.drop_duplicates("start").sort_values("start").reset_index(drop=True)
    by_start = grid.set_index("start").split
    by_end = grid.set_index("end").split
    signal_split = sample.signal_time.map(by_end)
    entry_split = sample.entry_time.map(by_start)
    exit_split = sample.exit_time.map(by_start)
    if (not signal_split.eq(sample.split).all() or not entry_split.eq(sample.split).all()
            or not exit_split.eq(sample.split).all()
            or not sample.signal_time.lt(sample.entry_time).all()
            or not sample.entry_time.lt(sample.exit_time).all()):
        raise ValueError("A sample has invalid ordering or spans a source partition")
    if sample.duplicated(["instrument", "signal_time", "horizon"]).any():
        raise ValueError("Duplicate sample key")
    unique = sample.drop_duplicates("window")
    bar_index = pd.Series(grid.index, index=grid.end)
    signal_indices = unique.signal_time.map(bar_index).to_numpy()
    if (signal_indices < LOOKBACK).any():
        raise ValueError("Insufficient history")
    history = grid.iloc[signal_indices - LOOKBACK]
    unique = unique.assign(earlier_split=history.split.to_numpy() != unique.split.to_numpy(),
                           first_context_open=history.start.to_numpy())
    return (unique.groupby("split").agg(windows=("window", "size"),
            earlier_split_history=("earlier_split", "sum"),
            first_context_open=("first_context_open", "min"))
            .join(sample.groupby("split").agg(
                forecast_rows=("window", "size"), first_signal=("signal_time", "min"),
                last_signal=("signal_time", "max"), last_target_open=("exit_time", "max")))
            .assign(cross_split_targets=0).reindex(SPLITS).reset_index())


def prepare(name, args, folder, snapshot):
    expected_sources = snapshot["datasets"][name]
    manifest = {
        "dataset": name, "split_protocol": PARTITION_RULE, "lookback": LOOKBACK,
        "data_revision": snapshot["revision"], "sources": expected_sources,
        "data_code_sha256": sha256(Path(__file__).with_name("data.py")),
        "numpy": np.__version__, "pandas": pd.__version__, "pyarrow": metadata.version("pyarrow"),
    }
    market = load_market(name, args.data)
    sample, context, future = windows(market, name)
    sample["dataset"] = name
    coverage = summarize_coverage(sample)
    expected = pd.MultiIndex.from_product(
        [SPLITS, ("1", "5" if name.endswith("_daily") else "4", "trade")],
        names=["split", "horizon"],
    )
    if coverage.set_index(["split", "horizon"]).labels.reindex(expected, fill_value=0).eq(0).any():
        raise ValueError(f"{name}: a required split/horizon contains no observed labels")
    raw = (market.groupby("split")
           .agg(rows=("instrument", "size"), instruments=("instrument", "nunique"),
                bars=("start", "nunique"), sessions=("session", "nunique"),
                first_session=("session", "min"), last_session=("session", "max"))
           .reindex(SPLITS))
    fields = ["rows", "instruments", "bars", "sessions", "first_session", "last_session"]
    checked_raw = raw.assign(first_session=raw.first_session.dt.strftime("%Y-%m-%d"),
                             last_session=raw.last_session.dt.strftime("%Y-%m-%d"))
    for split in SPLITS:
        if checked_raw.loc[split, fields].to_dict() != {key: expected_sources[split][key] for key in fields}:
            raise ValueError(f"{name}/{split}: normalized coverage differs from the data snapshot")
    audit = split_audit(market, sample)
    bind_manifest(folder / "data_manifest.json", manifest)
    atomic_write(folder / "samples.parquet", lambda tmp: sample.to_parquet(tmp, index=False))
    atomic_write(folder / "coverage.csv", lambda tmp: coverage.to_csv(tmp, index=False))
    atomic_write(folder / "market_coverage.csv", lambda tmp: raw.to_csv(tmp))
    atomic_write(folder / "split_audit.csv", lambda tmp: audit.to_csv(tmp, index=False))
    market_quotes = market.loc[market.split.eq("test")]
    atomic_write(folder / "test_quotes.parquet", lambda tmp: market_quotes.to_parquet(tmp, index=False))
    print(f"  {len(context):,} windows / {len(sample):,} prediction rows", flush=True)
    return market, sample, context, future


def trade_inputs(result):
    # Forward predictions remain complete. Realized comparisons require observed entry and exit opens.
    trade = result.loc[result.horizon.eq("trade") & np.isfinite(result.label)].copy()
    if trade.duplicated(["dataset", "instrument", "signal_time", "entry_time", "exit_time"]).any():
        raise ValueError("Duplicate trade keys")
    return trade


def verify_predictions(result, expected, mode):
    fields = list(expected.columns)
    pd.testing.assert_frame_equal(result[fields].reset_index(drop=True), expected.reset_index(drop=True),
                                  check_dtype=False, check_exact=True)
    if not (result.model.eq("Chronos").all() and result["mode"].eq(mode).all()
            and np.isfinite(result.score).all()):
        raise ValueError(f"Invalid Chronos {mode} metadata or score")


def runtime_config(args):
    import chronos
    import torch
    import transformers

    files = {name: sha256(args.weights / name) for name in WEIGHT_FILES}
    if files["model.safetensors"] != BASE_SHA256:
        raise ValueError("Weights differ from the archived amazon/chronos-t5-small checkpoint")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Validate the installed PyTorch build and NVIDIA driver.")
    props = {"device": args.device, "gpu": torch.cuda.get_device_name(args.device)
             if args.device.startswith("cuda") else None}
    torch.set_num_threads(args.threads)
    chronos_module = Path(inspect.getfile(chronos.ChronosPipeline))
    return {
        **props, "weights_sha256": files, "seed": SEED, "paths": PATHS, "epochs": EPOCHS,
        "train_batch": TRAIN_BATCH, "lr": LR, "inference_batch": INFERENCE_BATCH, "threads": args.threads,
        "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
        "chronos_code_sha256": sha256(chronos_module), "runner_sha256": sha256(Path(__file__)),
        "evaluation_sha256": sha256(Path(__file__).with_name("evaluate.py")),
    }


def run_model(name, args, folder, runtime, market, sample, context, future):
    import torch

    bind_manifest(folder / "model_manifest.json", runtime)
    torch.manual_seed(SEED)
    checkpoint, training = folder / "checkpoint", folder / "training.json"
    started = time.monotonic()
    if training.exists():
        pipe = pipeline(checkpoint, args.device)
        print("  reused matching FT checkpoint", flush=True)
    else:
        pipe = pipeline(args.weights, args.device)
        fit_record = fit(pipe, *training_inputs(sample, context, future), args.device)
        building = folder / "checkpoint.tmp"
        if building.exists():
            shutil.rmtree(building)
        pipe.model.model.save_pretrained(building)
        if checkpoint.exists():
            shutil.rmtree(checkpoint)
        building.replace(checkpoint)
        fit_record["training_seconds"] = time.monotonic() - started
        write_json(training, fit_record)

    for mode in ("FT", "ZS"):
        if mode == "ZS":
            del pipe
            pipe = pipeline(args.weights, args.device)
        for split in ("test", "valid", "train"):
            selected = sample.loc[sample.split.eq(split)]
            destination = folder / f"predictions_{mode}_{split}.parquet"
            if destination.exists():
                result = pd.read_parquet(destination)
                verify_predictions(result, selected, mode)
                print(f"  {mode} {split}: reused {len(result):,} predictions", flush=True)
            else:
                print(f"  {mode} {split}: predicting {selected.window.nunique():,} windows", flush=True)
                result = predict(pipe, selected, context, INFERENCE_BATCH).assign(model="Chronos", mode=mode)
                atomic_write(destination, lambda tmp: result.to_parquet(tmp, index=False))
                print(f"  {mode} {split}: {len(result):,} predictions", flush=True)
            if split == "test":
                trade_path = folder / f"trade_inputs_{mode}_test.parquet"
                trades = trade_inputs(result)
                atomic_write(trade_path, lambda tmp: trades.to_parquet(tmp, index=False))
                nav_path = folder / f"nav_{mode}.csv"
                legacy_trades = result.loc[result.horizon.eq("trade")]
                atomic_write(nav_path, lambda tmp: backtest(market, legacy_trades, name).to_csv(tmp, index=False))
        print(f"  {mode} complete, {time.monotonic() - started:.0f}s since dataset start", flush=True)
    write_json(folder / "completed.json", {"prediction_files": 6, "trade_files": 2,
                                         "split_protocol": PARTITION_RULE})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Repository data/ directory")
    parser.add_argument("--weights", type=Path, help="Local original Chronos-T5-Small directory")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not args.prepare_only and args.weights is None:
        parser.error("--weights is required for model runs")
    if args.threads < 1:
        parser.error("--threads must be positive")
    snapshot = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    datasets = list(dict.fromkeys(args.datasets))
    with output_lock(args.output):
        for name in datasets:
            verify_sources(name, args.data, snapshot["datasets"][name])
        bind_manifest(args.output / "protocol.json", {
            "split_protocol": PARTITION_RULE, "data_revision": snapshot["revision"],
            "snapshot_sha256": sha256(SNAPSHOT_PATH),
        })
        runtime = None if args.prepare_only else runtime_config(args)
        if runtime is not None:
            print(f"Device: {runtime['device']} | GPU: {runtime['gpu'] or 'CPU'} | PyTorch: {runtime['torch']}",
                  flush=True)
        for name in datasets:
            print(f"{name} [{PARTITION_RULE}]", flush=True)
            folder = args.output / name
            folder.mkdir(exist_ok=True)
            prepared = prepare(name, args, folder, snapshot)
            if runtime is not None:
                run_model(name, args, folder, runtime, *prepared)
            del prepared


if __name__ == "__main__":
    main()
