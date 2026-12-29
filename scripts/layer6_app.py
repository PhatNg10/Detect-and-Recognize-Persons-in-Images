"""Mở app demo trên trình duyệt (tầng 6).

Chạy (PowerShell, tại thư mục repo):
    $env:PYTHONIOENCODING = "utf-8"
    python scripts/layer6_app.py configs/app.yaml

Dừng app: bấm Ctrl+C trong cửa sổ PowerShell.
"""
import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # để import được gói src

from src.layer6_app.download import ensure_models  # noqa: E402
from src.layer6_app.ui import launch  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ensure_models(cfg)
    launch(cfg)


if __name__ == "__main__":
    main()
