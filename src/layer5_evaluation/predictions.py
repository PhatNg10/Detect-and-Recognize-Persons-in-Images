"""Đọc/ghi file dự đoán của một lần chạy detector. Mọi mô hình (kể cả M3 sau này) ghi cùng định dạng,
nên một bộ chấm dùng chung được cho cả 3.

logs/predictions/<run_name>/
    <split>.csv          image_id,x1,y1,x2,y2,score (pixel của ảnh gốc)
    <split>_timing.csv   image_id,ms (thời gian predict, không tính đọc ảnh)
    meta.yaml            mô hình, enhance, máy chạy
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from src.utils.paths import PREDICTIONS_DIR


def run_dir(run_name: str) -> Path:
    return PREDICTIONS_DIR / run_name


def write_split(run_name: str, split: str, preds: dict[str, np.ndarray], ms: dict[str, float]) -> None:
    d = run_dir(run_name)
    d.mkdir(parents=True, exist_ok=True)
    with (d / f"{split}.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["image_id", "x1", "y1", "x2", "y2", "score"])
        for img_id, dets in preds.items():
            for x1, y1, x2, y2, s in dets:
                wr.writerow([img_id, f"{x1:.1f}", f"{y1:.1f}", f"{x2:.1f}", f"{y2:.1f}", f"{s:.5f}"])
    with (d / f"{split}_timing.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["image_id", "ms"])
        for img_id, t in ms.items():
            wr.writerow([img_id, f"{t:.2f}"])


def read_split(run_name: str, split: str) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Trả về (dự đoán theo ảnh, thời gian theo ảnh). Ảnh không có box vẫn có mặt trong cả hai dict."""
    d = run_dir(run_name)
    rows = defaultdict(list)
    with (d / f"{split}.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[r["image_id"]].append([float(r[k]) for k in ("x1", "y1", "x2", "y2", "score")])
    with (d / f"{split}_timing.csv").open(encoding="utf-8") as f:
        ms = {r["image_id"]: float(r["ms"]) for r in csv.DictReader(f)}
    preds = {i: np.array(rows[i], np.float32).reshape(-1, 5) for i in ms}
    return preds, ms


def write_meta(run_name: str, meta: dict) -> None:
    d = run_dir(run_name)
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.yaml").write_text(yaml.safe_dump(meta, sort_keys=False, allow_unicode=True), encoding="utf-8")


def read_meta(run_name: str) -> dict:
    return yaml.safe_load((run_dir(run_name) / "meta.yaml").read_text(encoding="utf-8"))
