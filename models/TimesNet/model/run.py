

"""Train final TimesNet configurations and export formal predictions."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

def find_default_data_root() -> Path:
    """Find the directory that contains the prepared market folders."""
    candidates = [parent / "data" for parent in Path(__file__).resolve().parents]
    candidates.append(Path.home() / "data")
    for candidate in candidates:
        if (candidate / "日频" / "A股" / "train.parquet").is_file():
            return candidate
    return Path(__file__).resolve().parents[1] / "data"


# The loader is bundled beside this script. Keep code discovery separate from
# parquet discovery so a stale data/data.py cannot silently override this copy.
DATA_LOGIC_FILE = Path(__file__).resolve().with_name("data.py")
from data import DATASETS, LOOKBACK, load_market, windows
from evaluate import evaluate_predictions, scores
from model import TimesNetForecaster


SEED = 42

# Per-dataset configurations selected with validation data; never tune on the test split.
# Recheck these configurations on the current validation split if the dataset changed.
FINAL_PARAMETERS = {
    "cn_daily": {"d_model": 32, "d_ff": 64, "layers": 2,
                 "learning_rate": 1e-4, "weight_decay": 5e-4, "dropout": 0.20},
    # Validation-only US search: compact_l1_regularized ranked first on h1 RankIC.
    "us_daily": {"d_model": 16, "d_ff": 32, "layers": 1,
                 "learning_rate": 1e-4, "weight_decay": 1e-3, "dropout": 0.30},
    "crypto_daily": {"d_model": 32, "d_ff": 64, "layers": 2,
                 "learning_rate": 1e-4, "weight_decay": 5e-4, "dropout": 0.20},
    "cn_hourly": {"d_model": 16, "d_ff": 32, "layers": 2,
                  "learning_rate": 2e-4, "weight_decay": 5e-4, "dropout": 0.20},
    # Validation-only US search: compact_l1_low_lr had the strongest stable h1 RankIC.
    "us_hourly": {"d_model": 8, "d_ff": 16, "layers": 1,
                  "learning_rate": 5e-5, "weight_decay": 2e-3, "dropout": 0.35},
    "crypto_4h": {"d_model": 16, "d_ff": 32, "layers": 2,
                  "learning_rate": 2e-4, "weight_decay": 5e-4, "dropout": 0.20},
}


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def apply_parameter_overrides(path: Path | None) -> dict:
    """Apply a validation-selected JSON mapping to the official configurations."""
    parameters = copy.deepcopy(FINAL_PARAMETERS)
    if path is None:
        return parameters
    overrides = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(overrides, dict):
        raise ValueError("Parameter override file must contain a JSON object")
    allowed = set(FINAL_PARAMETERS)
    unknown = sorted(set(overrides) - allowed)
    if unknown:
        raise ValueError(f"Unknown dataset(s) in parameter overrides: {unknown}")
    for name, config in overrides.items():
        if not isinstance(config, dict) or set(config) != set(FINAL_PARAMETERS[name]):
            raise ValueError(
                f"{name}: override must specify exactly these keys: "
                f"{sorted(FINAL_PARAMETERS[name])}"
            )
        parameters[name] = config
    return parameters


def prepare(name: str, output: Path, data_root: Path):
    market = load_market(name, data_root=data_root)
    sample, context, future = windows(market, name)
    # Keep the sample manifest schema aligned with Chronos' prepare() output.
    sample["dataset"] = name
    destination = output / name
    destination.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(destination / "samples.parquet", index=False)
    coverage = sample.groupby(["split", "horizon"]).size().rename("samples").reset_index()
    coverage.to_csv(destination / "coverage.csv", index=False)
    return sample, context, future, destination


def audit_reference(name: str, sample: pd.DataFrame, destination: Path,
                    reference: Path | None) -> dict:
    """Optionally verify that this dataset has the same samples as a peer model."""
    audit = {"dataset": name, "aligned": None, "sample_rows": int(len(sample))}
    if reference is None:
        audit["note"] = "No reference supplied; all models must still use the shared data.py."
        return audit
    expected_path = reference / name / "samples.parquet"
    if not expected_path.is_file():
        raise FileNotFoundError(f"Missing reference sample manifest: {expected_path}")
    expected = pd.read_parquet(expected_path)
    actual = pd.read_parquet(destination / "samples.parquet")
    for column in ("signal_time", "entry_time", "exit_time"):
        expected[column] = pd.to_datetime(expected[column], utc=True).astype("datetime64[ns, UTC]")
        actual[column] = pd.to_datetime(actual[column], utc=True).astype("datetime64[ns, UTC]")
    try:
        pd.testing.assert_frame_equal(
            actual, expected, check_exact=False, check_dtype=True, rtol=0, atol=1e-12
        )
    except AssertionError as exc:
        raise AssertionError(
            f"{name}: current samples differ from the reference at {expected_path}; "
            "do not compare these model outputs until the shared data protocol is aligned."
        ) from exc
    audit.update(
        aligned=True,
        reference=str(expected_path),
        comparison="exact keys/order/categories; label tolerance 1e-12",
        sample_sha256=sha256(destination / "samples.parquet"),
        reference_sha256=sha256(expected_path),
    )
    return audit


def unique_windows(sample: pd.DataFrame, split: str) -> np.ndarray:
    return sample.loc[sample.split.eq(split), "window"].drop_duplicates().to_numpy(dtype=int)


def training_loader(context: np.ndarray, future: np.ndarray, keys: np.ndarray, batch_size: int) -> DataLoader:
    x = torch.from_numpy(context[keys, :, None].astype("float32"))
    raw_target = future[keys, :, None].astype("float32")
    mask = np.isfinite(raw_target)
    y = torch.from_numpy(np.where(mask, raw_target, 0.0))
    valid = torch.from_numpy(mask)
    generator = torch.Generator().manual_seed(SEED)
    return DataLoader(TensorDataset(x, y, valid), batch_size=batch_size, shuffle=True,
                      num_workers=0, generator=generator)


@torch.inference_mode()
def forecast_windows(model: nn.Module, context: np.ndarray, keys: np.ndarray,
                     prediction_length: int, batch_size: int, device: torch.device) -> np.ndarray:
    output = np.full((len(context), prediction_length), np.nan, dtype="float32")
    model.eval()
    for start in range(0, len(keys), batch_size):
        ids = keys[start:start + batch_size]
        values = torch.from_numpy(context[ids, :, None].astype("float32")).to(device)
        forecast = model(values).squeeze(-1).cpu().numpy()
        if not np.isfinite(forecast).all():
            raise ValueError("TimesNet produced a non-finite forecast")
        output[ids] = forecast
    return output


def attach_scores(sample: pd.DataFrame, forecasts: np.ndarray) -> pd.DataFrame:
    scores_out = []
    for row in sample.itertuples():
        segment = forecasts[row.window, row.left:row.right]
        scores_out.append(float(segment.sum()) if np.isfinite(segment).all() else np.nan)
    return sample.assign(score=np.asarray(scores_out, dtype=float))


def validation_result(model: nn.Module, sample: pd.DataFrame, context: np.ndarray,
                      prediction_length: int, batch_size: int, device: torch.device):
    validation = sample[sample.split.eq("valid") & sample.horizon.eq("1")]
    keys = validation.window.drop_duplicates().to_numpy(dtype=int)
    forecasts = forecast_windows(model, context, keys, prediction_length, batch_size, device)
    return scores(attach_scores(validation, forecasts))


def fit(sample: pd.DataFrame, context: np.ndarray, future: np.ndarray,
        config: dict, args: argparse.Namespace, device: torch.device):
    train_keys = unique_windows(sample, "train")
    if args.max_train_windows:
        train_keys = train_keys[:args.max_train_windows]
    loader = training_loader(context, future, train_keys, args.batch_size)
    model = TimesNetForecaster(
        sequence_length=LOOKBACK, prediction_length=future.shape[1],
        d_model=config["d_model"], d_ff=config["d_ff"], layers=config["layers"],
        top_k=args.top_k, kernels=args.kernels, dropout=config["dropout"],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    best_state, best_key, best_epoch, history = None, (-np.inf, -np.inf), 0, []
    started = time.monotonic()

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, observations = 0.0, 0
        epoch_started = time.monotonic()
        for x, y, mask in loader:
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            prediction = model(x)
            loss = nn.functional.mse_loss(prediction[mask], y[mask])
            if not torch.isfinite(loss):
                raise ValueError("Training loss became non-finite")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            count = int(mask.sum())
            loss_sum += float(loss.detach()) * count
            observations += count

        validation = validation_result(model, sample, context, future.shape[1],
                                       args.inference_batch_size, device)
        rank_ic, mae = validation["rank_ic"], validation["mae"]
        key = (float(rank_ic) if np.isfinite(rank_ic) else -np.inf,
               -float(mae) if np.isfinite(mae) else -np.inf)
        record = {"epoch": epoch, "train_mse": loss_sum / max(1, observations),
                  "seconds": time.monotonic() - epoch_started,
                  **{f"valid_{metric}": value for metric, value in validation.items()}}
        history.append(record)
        print(f"    epoch {epoch:02d}: train MSE={record['train_mse']:.8f}, "
              f"valid RankIC={rank_ic:+.5f}, MAE={mae:.6f}", flush=True)
        if key > best_key:
            best_key, best_epoch, best_state = key, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= args.patience:
            break

    if best_state is None:
        raise RuntimeError("No validation checkpoint was selected")
    model.load_state_dict(best_state)
    metadata = {
        "selected_epoch": best_epoch,
        "selection_rule": "highest validation short-horizon RankIC; MAE breaks ties",
        "seed": SEED,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "device": str(device),
        "training_seconds": time.monotonic() - started,
        "model": model.configuration(),
        "optimizer": {"name": "AdamW", "learning_rate": config["learning_rate"],
                      "weight_decay": config["weight_decay"], "batch_size": args.batch_size,
                      "max_epochs": args.epochs, "patience": args.patience},
        "history": history,
    }
    return model, metadata


def export_csvs(predictions: pd.DataFrame, destination: Path) -> None:
    interface = destination / "interface"
    interface.mkdir(exist_ok=True)
    for (split, horizon), group in predictions.groupby(["split", "horizon"], sort=False):
        if split not in {"valid", "test"}:
            continue
        table = group[["signal_time", "instrument", "score"]].rename(columns={"signal_time": "datetime"})
        suffix = f"h{horizon}" if horizon != "trade" else "trade"
        table.sort_values(["datetime", "instrument"]).to_csv(
            interface / f"{split}_{suffix}.csv", index=False, encoding="utf-8")


def run_dataset(name: str, args: argparse.Namespace, device: torch.device,
                final_parameters: dict):
    config = final_parameters[name]
    print(f"\n{name}: training", flush=True)
    sample, context, future, destination = prepare(name, args.output, args.data_root)
    audit = audit_reference(name, sample, destination, args.reference_results)
    set_seed()
    model, metadata = fit(sample, context, future, config, args, device)
    torch.save({"state_dict": model.state_dict(), "configuration": model.configuration(), "seed": SEED},
               destination / "best_weights.pt")

    outputs = []
    for split in ("train", "valid", "test"):
        subset = sample[sample.split.eq(split)]
        keys = subset.window.drop_duplicates().to_numpy(dtype=int)
        forecast = forecast_windows(model, context, keys, future.shape[1],
                                    args.inference_batch_size, device)
        prediction = attach_scores(subset, forecast)
        prediction.to_parquet(destination / f"predictions_{split}.parquet", index=False)
        outputs.append(prediction)
    predictions = pd.concat(outputs, ignore_index=True)
    metrics = evaluate_predictions(predictions[predictions.horizon.ne("trade")])
    metrics.to_csv(destination / "metrics.csv", index=False)
    export_csvs(predictions, destination)

    metadata.update(
        dataset=name,
        final_parameters=config,
        parameter_overrides=str(args.parameter_overrides) if args.parameter_overrides else None,
        data_logic_sha256=sha256(DATA_LOGIC_FILE),
        sample_rows=int(len(sample)),
        prediction_rows=int(len(predictions)),
        splits={split: int(sample.split.eq(split).sum()) for split in ("train", "valid", "test")},
        test_used_for_configuration_selection=False,
        test_evaluated_once=True,
    )
    (destination / "training.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"  complete: best validation epoch={metadata['selected_epoch']}; test metrics exported", flush=True)
    return metrics.assign(dataset=name), audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=find_default_data_root(),
                        help="directory containing 日频/ and 高频/; defaults to the project data/ folder")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--reference-results", type=Path,
                        help="optional peer-model result directory containing matching samples.parquet files")
    parser.add_argument("--parameter-overrides", type=Path,
                        help="JSON mapping of validation-selected dataset configurations")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--inference-batch-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--kernels", type=int, default=3)
    parser.add_argument("--max-train-windows", type=int)
    args = parser.parse_args()

    missing = [
        args.data_root / frequency / market / f"{split}.parquet"
        for name in args.datasets
        for frequency, market, _kind in [DATASETS[name]]
        for split in ("train", "valid", "test")
        if not (args.data_root / frequency / market / f"{split}.parquet").is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Required dataset files are missing; no model was trained:\n"
            + "\n".join(str(path) for path in missing)
        )

    final_parameters = apply_parameter_overrides(args.parameter_overrides)

    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    frames, audits = [], []
    for name in args.datasets:
        metrics, audit = run_dataset(name, args, device, final_parameters)
        frames.append(metrics)
        audits.append(audit)
    pd.concat(frames, ignore_index=True).to_csv(args.output / "all_metrics.csv", index=False)
    (args.output / "alignment_audit.json").write_text(
        json.dumps(audits, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "final_parameters.json").write_text(
        json.dumps({name: final_parameters[name] for name in args.datasets}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
