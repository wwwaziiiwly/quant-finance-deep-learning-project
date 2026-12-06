"""Run original Chronos zero-shot and supervised fine-tuning, one market at a time."""
import argparse
from dataclasses import replace
import json
import sys
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from chronos import ChronosPipeline

SHARED_DATA = Path(__file__).resolve().parents[2] / "data"
sys.path.insert(0, str(SHARED_DATA))
from data import DATASETS, load_market, windows
from evaluate import scores, backtest

SEED = 42


def pipeline(path, device):
    return ChronosPipeline.from_pretrained(str(path), device_map=device)


def predict(pipe, sample, context, paths, batch):
    torch.manual_seed(SEED)
    pipe.model.eval()
    by_window = sample.groupby("window", sort=False)
    groups = sample.groupby("window", sort=False).right.max()
    predictions = pd.Series(index=sample.index, dtype=float)
    for width, group in groups.groupby(groups):
        keys = group.index.to_numpy()
        for index in range(0, len(keys), batch):
            chunk = keys[index:index + batch]
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=pipe.model.device.type == "cpu"):
                forecasts = pipe.predict(torch.from_numpy(context[chunk]), int(width), num_samples=paths).numpy()
            for key, forecast in zip(chunk, forecasts):
                for row in by_window.get_group(key).itertuples():
                    predictions.loc[row.Index] = np.median(forecast[:, row.left:row.right].sum(axis=1))
    return sample.assign(score=predictions)


def fit(pipe, sample, context, future, args):
    model = pipe.model.model
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    keys = sample.loc[sample.split.eq("train"), "window"].unique()
    validation = sample[sample.split.eq("valid") & sample.horizon.eq("1")]
    tokenizer = replace(pipe.tokenizer.config, prediction_length=future.shape[1]).create_tokenizer()
    candidates = []
    best = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for start in range(0, len(keys), args.train_batch):
            ids = keys[start:start + args.train_batch]
            values = torch.from_numpy(context[ids])
            target = torch.from_numpy(future[ids])
            tokens, mask, scale = pipe.tokenizer.context_input_transform(values)
            labels, label_mask = tokenizer.label_input_transform(target, scale)
            shorter = ~torch.isfinite(target).all(dim=1)
            label_mask[shorter, -1] = False
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=args.device == "cpu"):
                loss = model(input_ids=tokens.to(args.device), attention_mask=mask.to(args.device),
                             labels=labels.masked_fill(~label_mask, -100).to(args.device)).loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        result = scores(predict(pipe, validation, context, args.paths, args.batch))
        rank = (result["rank_ic"], -result["mae"])
        candidates.append({"epoch": epoch, **result})
        if best is None or rank > best[0]:
            best = (rank, epoch, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        print(f"  epoch {epoch}: validation RankIC={result['rank_ic']:.5f}", flush=True)
    model.load_state_dict(best[2])
    return {"selected_epoch": best[1], "validation": candidates}


def prepare(name, args):
    market = load_market(name)
    sample, context, future = windows(market, name)
    out = args.output / name
    out.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(out / "samples.parquet", index=False)
    counts = sample.groupby(["split", "horizon"]).size().rename("samples").reset_index()
    counts.to_csv(out / "coverage.csv", index=False)
    return market, sample, context, future, out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--paths", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--train-batch", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--pilot", action="store_true", help="Run one chronological signal per split for a CPU pilot")
    args = parser.parse_args()
    if not args.prepare_only and args.weights is None:
        parser.error("--weights is required for model runs")
    torch.set_num_threads(args.threads)
    for name in args.datasets:
        torch.manual_seed(SEED)
        start = time.monotonic()
        print(name, flush=True)
        market, sample, context, future, out = prepare(name, args)
        if args.prepare_only:
            continue
        if args.pilot:
            start_times = sample.groupby("split").signal_time.transform("min")
            sample = sample[sample.signal_time.eq(start_times)]
            out = args.output / name / "pilot"
            out.mkdir(exist_ok=True)
        checkpoint = out / "checkpoint"
        training = out / "training.json"
        if not args.pilot and training.exists() and (checkpoint / "config.json").exists():
            meta = json.loads(training.read_text())
            pipe = pipeline(checkpoint, args.device)
        else:
            pipe = pipeline(args.weights, args.device)
            meta = fit(pipe, sample, context, future, args)
            if not args.pilot:
                pipe.model.model.save_pretrained(checkpoint)
            training.write_text(json.dumps(meta, indent=2))
        for mode, model in [("FT", pipe), ("ZS", pipeline(args.weights, args.device))]:
            parts = []
            for split in ("test", "valid", "train"):
                destination = out / f"predictions_{mode}_{split}.parquet"
                if destination.exists() and not args.pilot:
                    result = pd.read_parquet(destination)
                else:
                    result = predict(model, sample[sample.split.eq(split)], context, args.paths, args.batch)
                    temporary = destination.with_suffix(".tmp")
                    result.to_parquet(temporary, index=False)
                    temporary.replace(destination)
                parts.append(result)
                print(f"  {mode} {split}: {len(result)} predictions", flush=True)
            result = pd.concat(parts)
            trades = result[result.split.eq("test") & result.horizon.eq("trade")]
            if not args.pilot:
                backtest(market, trades, name).to_csv(out / f"nav_{mode}.csv", index=False)
            print(f"  {mode}: {len(result)} predictions, {time.monotonic()-start:.0f}s", flush=True)
        meta.update(seed=SEED, paths=args.paths, learning_rate=args.lr, seconds=time.monotonic()-start)
        (out / "training.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
