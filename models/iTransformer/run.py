"""Train single-asset models on the expanded team benchmark."""

import argparse
import copy
import json
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from team_data import DATASETS, LOOKBACK, SPLITS, TeamData, align_market, sha256


SEED = 42
BATCH = 64
LSTM_BATCH = 4
LSTM_WIDTH = 64
EPOCHS = 15
PATIENCE = 4
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 1e-4
WIDTH = 96
HEADS = 4
FEEDFORWARD = 160
DROPOUT = 0.1


class SingleAssetITransformer(nn.Module):
    """Predict each asset independently using a shared model."""

    def __init__(self, steps):
        super().__init__()
        self.embedding = nn.Linear(LOOKBACK, WIDTH)
        layer = nn.TransformerEncoderLayer(
            WIDTH, HEADS, dim_feedforward=FEEDFORWARD, dropout=DROPOUT,
            activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=1, norm=nn.LayerNorm(WIDTH), enable_nested_tensor=False)
        self.head = nn.Linear(WIDTH, steps)

    def forward(self, windows):
        batch_dates, assets, lookback = windows.shape
        # Give each asset window its own batch item with a single token.
        tokens = self.embedding(windows.reshape(batch_dates * assets, 1, lookback))
        return self.head(self.encoder(tokens)).reshape(batch_dates, assets, -1)


class SingleAssetLSTM(nn.Module):
    """Share one recurrent model across independently processed asset windows."""

    def __init__(self, steps):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=LSTM_WIDTH, batch_first=True)
        self.head = nn.Linear(LSTM_WIDTH, steps)

    def forward(self, windows):
        batch_dates, assets, lookback = windows.shape
        sequences = windows.reshape(batch_dates * assets, lookback, 1)
        _, (hidden, _) = self.lstm(sequences)
        return self.head(hidden[-1]).reshape(batch_dates, assets, -1)


def row_correlations(x, y):
    count = np.isfinite(x).sum(axis=1)
    cx = x - (np.nansum(x, axis=1) / np.maximum(count, 1))[:, None]
    cy = y - (np.nansum(y, axis=1) / np.maximum(count, 1))[:, None]
    numerator = np.nansum(cx * cy, axis=1)
    denominator = np.sqrt(np.nansum(cx**2, axis=1) * np.nansum(cy**2, axis=1))
    return np.divide(numerator, denominator, out=np.full(len(x), np.nan),
                     where=(count >= 3) & (denominator > 0))


def mean_and_ratio(values):
    observed = values[np.isfinite(values)]
    mean = float(observed.mean()) if len(observed) else np.nan
    std = float(observed.std(ddof=1)) if len(observed) >= 2 else np.nan
    return mean, mean / std if std > 0 else np.nan, len(observed)


def scores(frame):
    pairs = frame.loc[np.isfinite(frame.score) & np.isfinite(frame.label)]
    actual = pairs.pivot(index="signal_time", columns="instrument", values="label")
    forecast = pairs.pivot(index="signal_time", columns="instrument", values="score")
    ic = row_correlations(forecast.to_numpy(), actual.to_numpy())
    rank_ic = row_correlations(forecast.rank(axis=1).to_numpy(), actual.rank(axis=1).to_numpy())
    ic_mean, icir, n_ic = mean_and_ratio(ic)
    rank_mean, rank_icir, n_rank = mean_and_ratio(rank_ic)
    error = pairs.score.to_numpy() - pairs.label.to_numpy()
    mse = float(np.mean(error**2)) if len(error) else np.nan
    eligible = int(np.isfinite(frame.label).sum())
    predicted = int(np.isfinite(frame.score).sum())
    return dict(eligible=eligible, predicted=predicted,
                coverage=len(pairs) / eligible if eligible else np.nan,
                mae=float(np.mean(np.abs(error))) if len(error) else np.nan,
                mse=mse, rmse=np.sqrt(mse), ic=ic_mean, rank_ic=rank_mean, icir=icir,
                rank_icir=rank_icir,
                rank_ic_positive_rate=float((rank_ic > 0).sum() / n_rank) if n_rank else np.nan,
                ic_periods=n_ic, rank_ic_periods=n_rank, n=len(pairs))


def evaluate(predictions):
    results = []
    for (split, horizon), part in predictions.groupby(["split", "horizon"], sort=False):
        results.append({"split": split, "regime": "all", "horizon": horizon, **scores(part)})
        if split == "test":
            for regime, subset in part.groupby("regime", sort=False):
                results.append({"split": split, "regime": regime, "horizon": horizon, **scores(subset)})
    return pd.DataFrame(results)


class ForecastInputs:
    def __init__(self, market, batch_dates):
        self.batch_dates = batch_dates
        # Fit a common units conversion only on historical path values in the training interval.
        train_target = market.future[market.is_train]
        self.scale = float(np.nanstd(train_target))
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Invalid training return scale")
        self.x = torch.from_numpy(
            np.where(market.have_history[..., None], market.x / self.scale, 0).astype(np.float32))
        self.steps = market.future.shape[-1]
        self.train_dates = np.flatnonzero(market.is_train & np.isfinite(market.future).any(axis=(1, 2)))
        targets = market.future[self.train_dates] / self.scale
        known = np.isfinite(targets)
        train_set = TensorDataset(self.x[self.train_dates],
                                  torch.from_numpy(np.where(known, targets, 0).astype(np.float32)),
                                  torch.from_numpy(known))
        self.loader = DataLoader(train_set, batch_size=self.batch_dates, shuffle=True, num_workers=0,
                                 generator=torch.Generator().manual_seed(SEED))

    @torch.inference_mode()
    def cumulative_paths(self, model, dates):
        model.eval()
        output = np.full((len(self.x), self.x.shape[1], self.steps + 1), np.nan)
        for start in range(0, len(dates), self.batch_dates):
            idx = dates[start:start + self.batch_dates]
            predicted = model(self.x[idx]).numpy().astype(np.float64) * self.scale
            if not np.isfinite(predicted).all():
                raise ValueError("Model produced nonfinite path forecasts")
            output[idx, :, 0] = 0
            output[idx, :, 1:] = np.cumsum(predicted, axis=-1)
        return output


def attach_scores(market, rows, cumulative):
    sample = market.sample.loc[rows]
    ti, ai = market.time_row[rows], market.asset_col[rows]
    values = (cumulative[ti, ai, sample.right.to_numpy(dtype=int)]
              - cumulative[ti, ai, sample.left.to_numpy(dtype=int)])
    if not np.isfinite(values).all():
        raise ValueError("Score table contains nonfinite values")
    return sample.assign(score=values)


def train(market, inputs, model_class):
    torch.manual_seed(SEED)
    model = model_class(inputs.steps)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    valid = (market.sample.split.eq("valid") & market.sample.horizon.eq("1")).to_numpy()
    valid_dates = np.unique(market.time_row[valid])
    best, best_state, best_epoch = (-np.inf, -np.inf), None, 0
    history = []
    for epoch in range(1, EPOCHS + 1):
        t0 = perf_counter()
        model.train()
        loss_sum, observations = 0.0, 0
        for x, y, known in inputs.loader:
            optimizer.zero_grad(set_to_none=True)
            predictions = model(x)
            loss = nn.functional.mse_loss(predictions[known], y[known])
            if not torch.isfinite(loss):
                raise ValueError("Training loss is nonfinite")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            n = int(known.sum())
            loss_sum += float(loss.detach()) * n
            observations += n
        validation = scores(attach_scores(market, valid, inputs.cumulative_paths(model, valid_dates)))
        ri, mae = validation["rank_ic"], validation["mae"]
        quality = (ri if np.isfinite(ri) else -np.inf, -mae if np.isfinite(mae) else -np.inf)
        history.append({"epoch": epoch, "train_mse": loss_sum / observations * inputs.scale**2,
                        "seconds": perf_counter() - t0, **{f"valid_{k}": v for k, v in validation.items()}})
        if model_class is SingleAssetLSTM:
            print(f"  {market.name} epoch {epoch:02d}: validation Rank IC={ri:+.5f}, "
                  f"MAE={mae:.6f}, {history[-1]['seconds']:.1f}s", flush=True)
        if quality > best:
            best, best_state, best_epoch = quality, copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= PATIENCE:
            break
    if best_state is None:
        raise ValueError("No usable validation checkpoint")
    model.load_state_dict(best_state)
    return model, best_epoch, history


def export_interface(predictions, folder):
    for (split, horizon), part in predictions.groupby(["split", "horizon"], sort=False):
        if split == "train":
            continue
        filename = f"{split}_{'trade' if horizon == 'trade' else 'h' + horizon}.csv"
        scores_table = (part.rename(columns={"signal_time": "datetime"})
                        [["datetime", "instrument", "score"]].sort_values(["datetime", "instrument"]))
        if scores_table.duplicated(["datetime", "instrument"]).any():
            raise ValueError(f"Nonunique interface key: {filename}")
        scores_table.to_csv(folder / filename, index=False, encoding="utf-8")


def run_dataset(team, name, output, model_type):
    market = align_market(team, name)
    print(f"{name}: {len(market.sample):,} shared rows, {len(market.instruments)} assets", flush=True)
    if model_type == "lstm":
        model_class, batch_dates = SingleAssetLSTM, LSTM_BATCH
        architecture = {"architecture": "lstm", "hidden_size": LSTM_WIDTH, "dropout": 0.0}
    else:
        model_class, batch_dates = SingleAssetITransformer, BATCH
        architecture = {"hidden_size": WIDTH, "attention_heads": HEADS,
                        "ffn_width": FEEDFORWARD, "dropout": DROPOUT}
    inputs = ForecastInputs(market, batch_dates)
    model, best_epoch, history = train(market, inputs, model_class)
    selected = np.ones(len(market.sample), dtype=bool)
    pred = attach_scores(market, selected,
                         inputs.cumulative_paths(model, np.unique(market.time_row)))
    destination = output / name
    interface = destination / "interface"
    interface.mkdir(parents=True, exist_ok=True)
    (destination / "samples.parquet").write_bytes(team.read(market.audit["common_sample_file"]))
    coverage = market.sample.groupby(["split", "horizon"]).size().rename("samples")
    coverage.to_csv(destination / "coverage.csv")
    for split in SPLITS:
        pred.loc[pred.split.eq(split)].to_parquet(destination / f"predictions_{split}.parquet", index=False)
    export_interface(pred, interface)
    training_seconds = sum(r["seconds"] for r in history)
    config = {"input_mode": "single_asset", "lookback": LOOKBACK,
              "forecast_steps": inputs.steps, "layers": 1, **architecture,
              "parameters": sum(parameter.numel() for parameter in model.parameters()),
              "return_scale": inputs.scale, "scale_fit_split": "train", "instruments": market.instruments}
    torch.save({"state_dict": model.state_dict(), "configuration": config, "seed": SEED},
               destination / "best_weights.pt")
    pd.DataFrame(history).to_csv(destination / "training_history.csv", index=False)
    details = {**market.audit, "seed": SEED, "batch_dates": batch_dates, "max_epochs": EPOCHS,
               "patience": PATIENCE, "optimizer": "AdamW", "learning_rate": LEARNING_RATE,
               "weight_decay": WEIGHT_DECAY, "epochs": len(history), "selected_epoch": best_epoch,
               "training_dates": len(inputs.train_dates), "training_seconds": training_seconds,
               "selection_rule": "highest validation horizon=1 Rank IC; lowest MAE breaks ties",
               "configuration": config}
    (destination / "training.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metrics = evaluate(pred)
    metrics.to_csv(destination / "metrics.csv", index=False)
    short = metrics.query("split == 'test' and horizon == '1' and regime == 'all'").iloc[0]
    print(f"  {len(history)} epochs, best={best_epoch}, {training_seconds:.2f}s, "
          f"test h1 MAE={short.mae:.6f}, Rank IC={short.rank_ic:+.5f}", flush=True)
    return market.audit, metrics.assign(dataset=name)


def main(default_model="itransformer"):
    parser = argparse.ArgumentParser(description=__doc__)
    model_dir = Path(__file__).resolve().parent
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--project-root", type=Path, default=model_dir.parents[1],
                        help="Repository containing the split Parquets and generated model sample manifests")
    source.add_argument("--team-zip", type=Path, help="Archive of the prepared repository")
    parser.add_argument("--model", choices=("itransformer", "lstm"), default=default_model)
    parser.add_argument("--output", type=Path,
                        help="Results directory for this run")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    args = parser.parse_args()
    if args.output is None:
        output_root = model_dir.parent / "LSTM" if args.model == "lstm" else model_dir
        args.output = output_root / "reproduced"
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    audits, metrics = [], []
    with (ZipFile(args.team_zip) if args.team_zip else nullcontext()) as archive:
        team = TeamData(args.team_zip or args.project_root, archive)
        for name in args.datasets:
            audit, results = run_dataset(team, name, args.output, args.model)
            audits.append(audit)
            metrics.append(results)
    provenance = ({"source_archive": args.team_zip.name, "source_sha256": sha256(args.team_zip.read_bytes())}
                  if args.team_zip else {"source_project": args.project_root.resolve().name})
    (args.output / "alignment_audit.json").write_text(
        json.dumps({**provenance,
                    "versions": {"torch": str(torch.__version__), "numpy": np.__version__,
                                 "pandas": pd.__version__, "pyarrow": pyarrow.__version__},
                    "datasets": audits}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.concat(metrics, ignore_index=True).to_csv(args.output / "all_metrics.csv", index=False)
    print(f"Completed {len(audits)} aligned datasets", flush=True)


if __name__ == "__main__":
    main()
