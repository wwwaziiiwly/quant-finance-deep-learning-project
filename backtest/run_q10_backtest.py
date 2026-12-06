"""十分组（Q10）正式回测入口，复用项目的统一 Qlib 执行逻辑。

在仓库根目录运行：python backtest/run_q10_backtest.py
主表为三个模型、六套数据的 Q10 组合，同时执行 Q1–Q10、基准与成本测试。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import subprocess


N_GROUPS = 10
DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_q10_backtest(project_root: str | Path, output_dir: str | Path | None = None):
    """运行 Q10，返回统一引擎生成的模型—数据集指标表。"""
    root = Path(project_root).expanduser().resolve()
    engine_dir = root / "backtest"
    required = [root / "data" / "data.py", engine_dir / "run_q10_complete.py",
                engine_dir / "analyze_q10_results.py"]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "找不到项目文件：" + "、".join(missing)
            + "。请将代码包解压到仓库根目录，或通过 --project-root 指定仓库根目录。"
        )

    output = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else root / "backtest" / "outputs" / "十分组_qlib"
    )
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"输出目录已存在且非空：{output}。为避免混入旧版 Q10 结果，"
            "请通过 --output 指定一个新的空目录。"
        )
    # 从指定的仓库加载统一引擎；--help 无需导入 Qlib 或绘图库。
    sys.path.insert(0, str(engine_dir))
    from run_q10_complete import run

    run(root, output)
    metrics, _returns = run(root, output / '容量约束测试', volume_cap=0.1, q10_only=True)
    subprocess.run([sys.executable, str(engine_dir / 'analyze_q10_results.py'),
                    '--project-root', str(root), '--results', str(output)], check=True)
    return metrics.loc[metrics.model.ne('EW') & metrics.group.eq(N_GROUPS) & metrics.cost_multiplier.eq(1)].copy()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="运行三模型、六数据集的 Qlib 十分组回测。")
    parser.add_argument(
        "--project-root", type=Path, default=DEFAULT_PROJECT_ROOT,
        help="仓库根目录，默认根据 backtest/ 中的脚本位置自动定位。",
    )
    parser.add_argument(
        "--output", type=Path,
        help="输出目录；默认写入仓库 backtest/outputs/十分组_qlib/。相对路径按当前工作目录解析。",
    )
    args = parser.parse_args(argv)
    try:
        metrics = run_q10_backtest(args.project_root, args.output)
    except FileExistsError as error:
        parser.exit(2, f"输出目录错误：{error}\n")
    except FileNotFoundError as error:
        parser.exit(2, f"文件路径错误：{error}\n")
    except ModuleNotFoundError as error:
        parser.exit(
            2,
            f"缺少运行依赖 {error.name}。请使用已安装项目依赖和 pyqlib 0.9.7 的 Python 环境。\n",
        )

    output = (
        args.output.expanduser().resolve()
        if args.output is not None
        else args.project_root.expanduser().resolve() / "backtest" / "outputs" / "十分组_qlib"
    )
    print(metrics.to_string(index=False))
    print(f"十分组回测结果已保存到：{output}")


if __name__ == "__main__":
    main()
