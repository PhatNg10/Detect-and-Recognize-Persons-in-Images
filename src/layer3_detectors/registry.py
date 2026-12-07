"""Tạo detector theo khóa `model` trong config mô hình. Tầng 4-6 chỉ gọi build_detector() và predict()."""
from pathlib import Path

import yaml

from src.layer3_detectors.m1_hog_opencv.detector import HogOpenCVDetector
from src.layer3_detectors.m2_hog_svm.detector import CONFIG_FILE, HogSvmDetector


def build_detector(model_cfg: dict | None = None, checkpoint_dir: Path | None = None):
    """M1 cần config mô hình; M2 cần thư mục checkpoint (config lấy từ config.yaml trong đó)."""
    if checkpoint_dir is not None:
        model_cfg = yaml.safe_load((checkpoint_dir / CONFIG_FILE).read_text(encoding="utf-8"))["model"]
    if model_cfg is None:
        raise ValueError("Cần config mô hình hoặc thư mục checkpoint")
    name = model_cfg["model"]
    if name == HogOpenCVDetector.name:
        return HogOpenCVDetector(model_cfg)
    if name == HogSvmDetector.name:
        if checkpoint_dir is None:
            raise ValueError("M2 cần --checkpoint (thư mục do scripts/layer3_train_m2_hog_svm.py tạo)")
        return HogSvmDetector.from_checkpoint(checkpoint_dir)
    raise ValueError(f"model không hợp lệ: {name}")
