"""Danh sách mô hình app dùng được, nạp mô hình (giữ vài cái trong bộ nhớ) và ngưỡng điểm của từng mô hình."""
import json
import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np
import yaml

from src.layer3_detectors.m2_hog_svm.detector import CONFIG_FILE, WEIGHTS_FILE
from src.layer3_detectors.m3_rtdetr.detector import BEST_WEIGHTS
from src.layer3_detectors.registry import load_detector
from src.utils.paths import BENCHMARK_DETECTION_DIR, CHECKPOINTS_DIR, CONFIGS_DIR

SHORT_NAMES = {"m1_hog_opencv": "M1 HOG OpenCV", "m2_hog_svm": "M2 HOG + SVM",
               "m3_rtdetr": "M3 RT-DETR", "m4_yolo26m": "M4 YOLO26m"}
HOG_FAMILIES = ("m1_hog_opencv", "m2_hog_svm")


@dataclass(frozen=True)
class ModelEntry:
    key: str                  # tên lần chạy, trùng tên file trong benchmarks/detection/
    family: str               # khóa `model` trong config mô hình
    label: str                # tên hiển thị
    enhance: bool
    config: Path | None       # config mô hình (bản train sẵn)
    checkpoint: Path | None   # thư mục checkpoint (bản train trên WIDER Person)
    threshold: float
    has_benchmark: bool       # False: chưa có ngưỡng từ tầng 5, đang dùng fallback_threshold
    ap50: float | None

    @property
    def is_hog(self) -> bool:
        return self.family in HOG_FAMILIES


def _benchmark(key: str) -> tuple[float | None, float | None]:
    path = BENCHMARK_DETECTION_DIR / f"{key}.json"
    if not path.exists():
        return None, None
    d = json.loads(path.read_text(encoding="utf-8"))
    return float(d["threshold"]["threshold"]), float(d["groups"]["all"]["AP50"])


def _entry(key, family, label, enhance, config, checkpoint, fallback) -> ModelEntry:
    thr, ap50 = _benchmark(key)
    return ModelEntry(key, family, label, enhance, config, checkpoint,
                      fallback if thr is None else thr, thr is not None, ap50)


def _date_of(name: str) -> str:
    m = re.search(r"_(\d{4})(\d{2})(\d{2})_\d{6}$", name)
    return f" ({m[3]}/{m[2]})" if m else ""


def _checkpoint_entry(folder: Path, fallback: float) -> ModelEntry | None:
    """None nếu thư mục không phải checkpoint dùng được (thiếu config, thiếu trọng số, họ mô hình lạ)."""
    cfg_path = folder / CONFIG_FILE
    if not cfg_path.exists():
        return None
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    family, run = cfg["model"]["model"], cfg["run"]
    weights = folder / (WEIGHTS_FILE if family in HOG_FAMILIES else BEST_WEIGHTS)
    if family not in SHORT_NAMES or not weights.exists():
        return None
    enhance = bool(run["enhance"])
    parts = [SHORT_NAMES[family], "train lại" if family in HOG_FAMILIES else f"fine-tune {cfg['train_stats']['imgsz_used']}"]
    parts.append("enhance" if enhance else "ảnh gốc")
    if run.get("augment") is False:
        parts.append("không augment")
    return _entry(folder.name, family, ", ".join(parts) + _date_of(folder.name), enhance, None, folder, fallback)


def list_models(cfg: dict) -> "OrderedDict[str, ModelEntry]":
    """Các checkpoint trong checkpoints/ rồi tới mô hình train sẵn khai báo trong config app."""
    out: OrderedDict[str, ModelEntry] = OrderedDict()
    for folder in sorted(p for p in CHECKPOINTS_DIR.iterdir() if p.is_dir()):
        e = _checkpoint_entry(folder, cfg["fallback_threshold"])
        if e:
            out[e.key] = e
    for b in cfg["builtin_models"]:
        family, enhance = b["model"], bool(b["enhance"])
        tag = "" if family in HOG_FAMILIES else "_coco"  # giống run_name của load_detector()
        key = f"{family}{tag}_{'enh' if enhance else 'raw'}"
        label = ", ".join([SHORT_NAMES[family]] + (["gốc COCO"] if tag else []) + ["enhance" if enhance else "ảnh gốc"])
        out[key] = _entry(key, family, label, enhance, CONFIGS_DIR / f"{family}.yaml", None, cfg["fallback_threshold"])
    return out


def best_of(models: dict[str, ModelEntry], family: str) -> str:
    """Bản AP50 cao nhất của một họ mô hình; họ đó không có bản nào thì lấy trong tất cả."""
    pool = [e for e in models.values() if e.family == family] or list(models.values())
    return max(pool, key=lambda e: e.ap50 or 0.0).key


class ModelStore:
    """Nạp mô hình khi cần, giữ tối đa `capacity` cái. predict() khóa để hai yêu cầu không dùng GPU cùng lúc."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.loaded: OrderedDict[str, object] = OrderedDict()
        self.lock = Lock()

    def _get(self, entry: ModelEntry, img: np.ndarray):
        if entry.key in self.loaded:
            self.loaded.move_to_end(entry.key)
            return self.loaded[entry.key]
        while len(self.loaded) >= self.capacity:
            self.loaded.popitem(last=False)
        det, _, _ = load_detector(entry.config, entry.checkpoint, entry.enhance)
        det.predict(img)  # chạy nháp một lần để thời gian đo sau đó không gồm chi phí khởi động GPU
        self.loaded[entry.key] = det
        return det

    def prepare(self, entry: ModelEntry, img: np.ndarray):
        """Nạp sẵn mô hình; img là ảnh sắp xử lý, dùng để chạy nháp nếu mô hình vừa được nạp."""
        with self.lock:
            return self._get(entry, img)

    def predict(self, entry: ModelEntry, img: np.ndarray) -> np.ndarray:
        with self.lock:
            return self._get(entry, img).predict(img)
