"""Unified Q5/Q10 Qlib runner; all groups have 10% volume capacity."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from project_paths import PROJECT_ROOT, verify_frozen_inputs


def main(fixed_groups: int | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument(
        "--groups",
        type=int,
        choices=(fixed_groups,) if fixed_groups else (5, 10),
        required=fixed_groups is None,
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument(
        "--check-inputs-only",
        action="store_true",
        help="只检查49份输入的路径和SHA-256，不创建结果。",
    )
    args = parser.parse_args()
    n = fixed_groups or args.groups
    root = args.project_root.expanduser().resolve()
    print("Frozen input SHA-256 verified:", verify_frozen_inputs(root), flush=True)
    if args.check_inputs_only:
        return
    from prediction_panel import DATASETS, MODEL_SPECS, load_common_panel, _assign_groups, KEYS
    from refreshed_inputs import prepare_quotes

    panel, audit = load_common_panel(root)
    if not audit.min_cross_section.ge(100).all():
        raise ValueError("Too few assets in common panel")
    print(
        audit[["dataset", "common_rows", "signal_times", "min_cross_section"]].to_string(
            index=False
        ),
        flush=True,
    )
    if args.preflight_only:
        with TemporaryDirectory(prefix="qlib_preflight_") as temp:
            for dataset in DATASETS:
                data = panel.loc[panel.dataset.eq(dataset)]
                for model in MODEL_SPECS:
                    scores = data[KEYS + [f"score_{model}"]].rename(
                        columns={f"score_{model}": "score"}
                    )
                    groups = _assign_groups(scores, n)
                    if set(groups.group) != {*range(1, n + 1)}:
                        raise ValueError(f"{dataset}/{model}: incomplete group assignments")
                schedule, calendar, quotes, codes = prepare_quotes(
                    root, dataset, data, Path(temp) / dataset
                )
                if (
                    len(schedule) != data.entry_time.nunique()
                    or not codes
                    or calendar.empty
                    or quotes.empty
                ):
                    raise ValueError(f"{dataset}: incomplete quote construction")
                print(
                    f"PREFLIGHT {dataset}: {len(schedule)} schedules, {len(codes)} assets, Q{n} groups",
                    flush=True,
                )
        return
    out = (
        (args.output or root / "backtest" / "outputs" / ("五分组" if n == 5 else "十分组"))
        .expanduser()
        .resolve()
    )
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(
            f"Output not empty: {out}. Choose an empty output for the new common specification."
        )
    out.mkdir(parents=True, exist_ok=False) if not out.exists() else None
    from run_group_complete import run

    for dataset in DATASETS:
        print("RUN", dataset, "Q" + str(n), flush=True)
        run(root, out / "qlib_results" / dataset, n, datasets=[dataset], volume_cap=0.1)
        # Matched top-group capacity sensitivity, same costs and baseline.
        run(
            root,
            out / "无容量约束对照" / dataset,
            n,
            datasets=[dataset],
            volume_cap=None,
            top_only=True,
        )
    from analyze_group_results import analyze

    analyze(out / "qlib_results", out, n)
    print("COMPLETE", out, flush=True)


if __name__ == "__main__":
    main()
