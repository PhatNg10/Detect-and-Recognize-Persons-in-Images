"""Đọc dataset đã chuẩn bị ở tầng 1 (format YOLO): danh sách ảnh, kích thước ảnh, box người theo pixel."""
import csv
from pathlib import Path

import numpy as np

from src.utils.paths import WIDERPERSON_DIR


def read_yolo_boxes(label_path: Path, w: int, h: int) -> np.ndarray:
    """Nhãn YOLO (class cx cy bw bh, chuẩn hóa) -> box pixel x1 y1 x2 y2."""
    rows = [line.split() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        return np.zeros((0, 4), np.float32)
    a = np.array([[float(v) for v in r[1:5]] for r in rows], np.float32)
    cx, cy, bw, bh = a[:, 0] * w, a[:, 1] * h, a[:, 2] * w, a[:, 3] * h
    return np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)


def list_pairs(ds_dir: Path, split: str) -> list[tuple[Path, Path]]:
    imgs = sorted((ds_dir / "images" / split).glob("*.jpg"))
    return [(p, ds_dir / "labels" / split / (p.stem + ".txt")) for p in imgs]


def read_index() -> list[dict]:
    """index.csv của tầng 1: mỗi ảnh một dòng (image_id, split, width, height, số box gốc từng lớp...)."""
    with (WIDERPERSON_DIR / "index.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def image_sizes() -> dict[str, tuple[int, int]]:
    """(rộng, cao) mọi ảnh. Bản enhance giữ nguyên kích thước nên dùng chung."""
    return {r["image_id"]: (int(r["width"]), int(r["height"])) for r in read_index()}


def ground_truth(split: str) -> dict[str, np.ndarray]:
    """Box người (pixel) của mọi ảnh trong split. Nhãn bản enhance giống hệt bản gốc nên luôn đọc bản gốc."""
    sizes = image_sizes()
    return {img.stem: read_yolo_boxes(lab, *sizes[img.stem]) for img, lab in list_pairs(WIDERPERSON_DIR, split)}
