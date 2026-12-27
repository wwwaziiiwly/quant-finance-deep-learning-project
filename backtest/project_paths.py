"""Repository paths and frozen-input checks shared by the command-line tools."""

import hashlib
import json
from pathlib import Path

BACKTEST_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKTEST_DIR.parent
CONFIG = json.loads((BACKTEST_DIR / "qlib_backtest_config.json").read_text(encoding="utf-8"))
DATASETS = CONFIG["datasets"]
MODEL_SPECS = {name: (item["root"], item["filename"]) for name, item in CONFIG["models"].items()}
DATA_LOADER = CONFIG["data_loader"]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_frozen_inputs(root: Path) -> int:
    """Check the configured paths against the original 49 content fingerprints."""
    root = Path(root).expanduser().resolve()
    manifest = json.loads((BACKTEST_DIR / "frozen_inputs.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    configured = {DATA_LOADER} | {
        f"{folder}/{dataset}/{filename}"
        for folder, filename in MODEL_SPECS.values()
        for dataset in DATASETS
    }
    if configured - files.keys():
        raise ValueError("配置引用了未登记的输入：" + ", ".join(sorted(configured - files.keys())))
    for relative, expected in files.items():
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(
                f"缺少输入：{relative}。请检查 --project-root 和仓库下载是否完整。"
            )
        if file_sha256(path) != expected:
            raise ValueError(f"输入版本不一致：{relative}。请使用 README 中约定的数据与预测版本。")
    return len(files)
