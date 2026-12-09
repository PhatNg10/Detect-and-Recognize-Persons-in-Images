"""M2: cùng đặc trưng HOG với M1, nhưng bộ trọng số SVM được train lại trên WIDER Person."""
from pathlib import Path

import numpy as np
import yaml

from src.layer3_detectors.common import hog_detect, new_hog, shrink_boxes

WEIGHTS_FILE = "svm_detector.npy"  # vector [w_1..w_3780, bias], định dạng setSVMDetector của OpenCV
CONFIG_FILE = "config.yaml"


class HogSvmDetector:
    name = "m2_hog_svm"

    def __init__(self, model_cfg: dict, weights: np.ndarray):
        self.params = model_cfg["detect"]
        self.hog = new_hog()
        self.hog.setSVMDetector(weights.astype(np.float32))

    @classmethod
    def from_checkpoint(cls, ckpt_dir: Path) -> "HogSvmDetector":
        cfg = yaml.safe_load((ckpt_dir / CONFIG_FILE).read_text(encoding="utf-8"))
        return cls(cfg["model"], np.load(ckpt_dir / WEIGHTS_FILE))

    def predict(self, img: np.ndarray) -> np.ndarray:
        # quét và NMS trên cửa sổ đầy đủ, chỉ thu box ở đầu ra (hard negative mining lúc train dùng cửa sổ đầy đủ)
        dets = hog_detect(self.hog, img, self.params)
        return shrink_boxes(dets, self.params["box_shrink_w"], self.params["box_shrink_h"])
