"""Tạo detector theo khóa `model` trong config mô hình. Tầng 4-6 chỉ gọi build_detector() và predict()."""
from pathlib import Path

import yaml

from src.layer3_detectors.m1_hog_opencv.detector import HogOpenCVDetector
from src.layer3_detectors.m2_hog_svm.detector import CONFIG_FILE, HogSvmDetector
from src.layer3_detectors.m3_rtdetr.detector import RTDETRDetector
from src.layer3_detectors.m4_yolo26m.detector import YOLO26Detector


def build_detector(model_cfg: dict | None = None, checkpoint_dir: Path | None = None):
    """M1 cần config mô hình; M2 cần thư mục checkpoint (config lấy từ config.yaml trong đó).
    M3, M4 có cả hai: config mô hình là bản pretrained COCO, thư mục checkpoint là bản fine-tune."""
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
    if name == RTDETRDetector.name:
        if checkpoint_dir is not None:
            return RTDETRDetector.from_checkpoint(checkpoint_dir)
        return RTDETRDetector.pretrained(model_cfg)
    if name == YOLO26Detector.name:
        if checkpoint_dir is not None:
            return YOLO26Detector.from_checkpoint(checkpoint_dir)
        return YOLO26Detector.pretrained(model_cfg)
    raise ValueError(f"model không hợp lệ: {name}")


def load_detector(config_path: Path | None, checkpoint_dir: Path | None, enhance: bool):
    """Dùng chung cho script đánh giá (tầng 5) và tracking (tầng 4).

    Trả về (detector, run_name, info). run_name đặt tên thư mục kết quả: M1 là m1_hog_opencv_<raw|enh>,
    M3 bản pretrained là m3_rtdetr_coco_<raw|enh> (M4 tương tự), M2, M3 và M4 bản fine-tune là tên thư mục checkpoint.
    Enhance đi theo cặp: checkpoint train trên bản nào thì chỉ được chạy với cùng bản đó, lệch thì báo lỗi.
    """
    if checkpoint_dir is not None:
        ckpt_run = yaml.safe_load((checkpoint_dir / CONFIG_FILE).read_text(encoding="utf-8"))["run"]
        if bool(ckpt_run["enhance"]) != bool(enhance):
            raise ValueError(f"{checkpoint_dir.name} train với enhance={ckpt_run['enhance']} "
                             f"nhưng config chạy đặt enhance={enhance}")
        det = build_detector(None, checkpoint_dir)
        return det, checkpoint_dir.name, {"model": det.name, "checkpoint": checkpoint_dir.name, "enhance": enhance}
    if config_path is None:
        raise ValueError("Cần --config (M1, M3, M4 pretrained) hoặc --checkpoint (M2, M3, M4 fine-tune)")
    model_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    det = build_detector(model_cfg)
    run_name = f"{det.name}_{'enh' if enhance else 'raw'}"
    return det, run_name, {"model": det.name, "checkpoint": None, "enhance": enhance}
