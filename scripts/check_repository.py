"""Check the submitted inputs, entry points and saved results without running Qlib."""

import argparse
import ast
import csv
import json
from pathlib import Path
import re
import sys


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(root):
    sys.path.insert(0, str(root / "backtest"))
    from project_paths import DATASETS, MODEL_SPECS, file_sha256, verify_frozen_inputs

    input_count = verify_frozen_inputs(root)
    sources = []
    for folder in ("backtest", "models", "scripts"):
        for path in (root / folder).rglob("*.py"):
            if any(
                part.startswith(".") or part in ("outputs", "__pycache__")
                for part in path.relative_to(root).parts
            ):
                continue
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
            sources.append(path)

    def requirement_files(path, seen):
        if path in seen:
            return
        seen.add(path)
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("-r "):
                requirement_files((path.parent / line[3:].strip()).resolve(), seen)

    dependencies = set()
    requirement_files(root / "requirements.txt", dependencies)
    index = json.loads((root / "docs/results_index.json").read_text(encoding="utf-8"))
    for item in index["formal"].values():
        for relative in item["artifacts"].values():
            if not (root / relative).is_file():
                raise FileNotFoundError("正式结果缺失：" + relative)

    account_count = 0
    identity = {}
    for group, name in ((5, "q5"), (10, "q10")):
        folder = root / index["formal"][name]["root"]
        for dataset in DATASETS:
            for scenario, expected_count in (
                ("qlib_results", 3 + 5 * (group + 2)),
                ("无容量约束对照", 18),
            ):
                base = folder / scenario / dataset
                env = json.loads((base / "audit/run_environment.json").read_text(encoding="utf-8"))
                expected_cap = 0.1 if scenario == "qlib_results" else None
                if (
                    env["groups"] != group
                    or env["risk_degree"] != 0.98
                    or env["volume_constraints"] != expected_cap
                    or env.get("nonzero_observed_volume_required") is not True
                ):
                    raise ValueError(f"Q{group}/{dataset}/{scenario} 的执行口径不一致")
                rows = read_csv(base / "portfolio_metrics_all.csv")
                keys = {(r["model"], int(r["group"]), float(r["cost_multiplier"])) for r in rows}
                if len(rows) != expected_count or len(keys) != expected_count:
                    raise ValueError(f"Q{group}/{dataset}/{scenario} 的账户数量不完整或重复")
                for row in rows:
                    if float(row["minimum_cash"]) < -0.01 or any(
                        row[field] != "True"
                        for field in (
                            "account_nav_reconciled",
                            "cost_reconciled",
                            "period_return_product_reconciled",
                        )
                    ):
                        raise ValueError(f"Q{group}/{dataset}/{scenario} 的账户审计未通过")
                fingerprints = read_csv(base / "audit/input_fingerprints.csv")
                if len(fingerprints) != len(MODEL_SPECS):
                    raise ValueError(f"Q{group}/{dataset}/{scenario} 缺少预测指纹")
                for row in fingerprints:
                    folder_path, filename = MODEL_SPECS[row["model"]]
                    path = root / folder_path / dataset / filename
                    if file_sha256(path) != row["sha256"]:
                        raise ValueError("已保存结果与当前预测不同：" + str(path.relative_to(root)))
                account_count += len(rows)
            panel = file_sha256(folder / "qlib_results" / dataset / "common_test_panel.parquet")
            if group == 5:
                identity[dataset] = panel
            elif identity[dataset] != panel:
                raise ValueError(f"{dataset} 的 Q5/Q10 共同样本不一致")

    markdown = [root / "README.md", root / "backtest/README.md", *(root / "docs").glob("*.md")]
    for path in markdown:
        for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            if target.startswith(("https://", "http://", "#", "mailto:")):
                continue
            relative = target.split("#", 1)[0]
            if relative and not (path.parent / relative).exists():
                raise FileNotFoundError(f"{path.relative_to(root)} 的链接失效：{target}")
    return {
        "frozen_inputs": input_count,
        "python_files": len(sources),
        "saved_accounts": account_count,
        "matched_panels": len(identity),
        "requirements_files": len(dependencies),
        "status": "passed",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    try:
        result = check(args.project_root.expanduser().resolve())
    except (OSError, ValueError, KeyError, SyntaxError) as error:
        parser.exit(1, f"检查未通过：{error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
