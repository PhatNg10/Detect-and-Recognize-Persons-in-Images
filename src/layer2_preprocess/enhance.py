"""Làm rõ ảnh có điều kiện: chỉ ảnh tối mới được CLAHE trên kênh L (không gian LAB).

Dùng chung cho tạo dataset enhance, đánh giá (tầng 5) và app (tầng 6), để cả ba áp đúng một cách
đo độ sáng, một ngưỡng và một tham số CLAHE.
"""
from pathlib import Path

import cv2
import numpy as np
import yaml


def brightness(img: np.ndarray) -> float:
    """Độ sáng = trung bình kênh L của LAB, thang 0-255 (OpenCV với ảnh uint8 đã co L về 0-255)."""
    return float(cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0].mean())


def is_dark(img: np.ndarray, threshold: float) -> bool:
    return brightness(img) <= threshold


def clahe_l(img: np.ndarray, clip_limit: float, tile: int) -> np.ndarray:
    """CLAHE trên kênh L, giữ nguyên kênh a, b (màu)."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def enhance_if_dark(img: np.ndarray, params: dict) -> tuple[np.ndarray, bool, float]:
    """params cần khóa threshold, clip_limit, tile (đọc từ enhance_params.yaml bằng load_params).

    Trả về (ảnh đầu ra, có phải ảnh tối không, độ sáng ảnh vào). Ảnh không tối trả về nguyên đối tượng vào.
    """
    b = brightness(img)
    if b <= params["threshold"]:
        return clahe_l(img, params["clip_limit"], params["tile"]), True, b
    return img, False, b


def save_params(path: Path, params: dict) -> None:
    path.write_text(yaml.safe_dump(params, sort_keys=False, allow_unicode=True), encoding="utf-8")


def load_params(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))
