"""Chuyển WIDER Person gốc sang format YOLO 1 lớp `person` trong dataset/widerperson/.

Chạy (đặt PYTHONIOENCODING=utf-8 trước để in được tiếng Việt ra console Windows):
    PowerShell:  $env:PYTHONIOENCODING = "utf-8"
    Git Bash:    export PYTHONIOENCODING=utf-8
    python scripts/layer1_prepare_widerperson.py configs/layer1_prepare_widerperson.yaml --src "D:\\WIDER Person"

Thư mục nguồn chỉ được đọc, không bị sửa.
"""
import argparse
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # để import được gói src

from src.layer1_data import widerperson as wp  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path, help="file YAML tham số")
    ap.add_argument("--src", type=Path, required=True, help="thư mục WIDER Person gốc (chỉ đọc)")
    ap.add_argument("--overwrite", action="store_true", help="xóa dataset/widerperson cũ rồi tạo lại")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    t0 = time.time()
    records = wp.prepare(args.src, cfg, args.overwrite)
    stats = wp.write_stats(records, cfg, args.src)
    samples = wp.write_samples(records, args.src, cfg)
    print(f"Xong trong {time.time() - t0:.0f} s")
    print(f"Dataset: {wp.WIDERPERSON_DIR}")
    print(f"Thống kê: {stats}")
    for p in samples:
        print(f"Minh họa: {p}")


if __name__ == "__main__":
    main()
