"""Đếm người: theo từng ảnh/khung hình (số box có điểm >= ngưỡng) và theo cả video (số ID khác nhau)."""
import numpy as np


def count_above(dets: np.ndarray, threshold: float) -> int:
    return int((dets[:, 4] >= threshold).sum()) if len(dets) else 0


def filter_above(dets: np.ndarray, threshold: float) -> np.ndarray:
    return dets[dets[:, 4] >= threshold] if len(dets) else dets


class UniqueIdCounter:
    """Số người khác nhau đã xuất hiện trong video = số track ID khác nhau tracker đã xác nhận."""

    def __init__(self):
        self.ids: set[int] = set()

    def update(self, track_ids) -> int:
        self.ids.update(int(i) for i in track_ids)
        return len(self.ids)
