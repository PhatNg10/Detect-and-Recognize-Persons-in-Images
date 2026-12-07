"""Tracking bằng DeepSORT (gói deep-sort-realtime, embedder mặc định MobileNetV2), dùng chung cho M1, M2, M3.

Đầu vào mỗi khung: ảnh BGR và box detector (N, 5) [x1, y1, x2, y2, score] đã lọc theo ngưỡng.
Đầu ra: (M, 6) [x1, y1, x2, y2, track_id, score] gồm các track đã xác nhận và được cập nhật ở khung này.
"""
import numpy as np

TRACK_CLASS = "person"  # deep-sort-realtime cần tên lớp cho mỗi box; dự án chỉ có một lớp


class DeepSortTracker:
    def __init__(self, cfg: dict):
        from deep_sort_realtime.deepsort_tracker import DeepSort  # import muộn: chỉ cần khi tracking

        self.ds = DeepSort(
            max_age=cfg["max_age"],
            n_init=cfg["n_init"],
            max_iou_distance=cfg["max_iou_distance"],
            max_cosine_distance=cfg["max_cosine_distance"],
            nn_budget=cfg["nn_budget"],
            embedder="mobilenet",
            half=cfg["half"],
            bgr=True,
            embedder_gpu=cfg["embedder_gpu"],
        )

    def update(self, frame: np.ndarray, dets: np.ndarray) -> np.ndarray:
        raw = [([float(x1), float(y1), float(x2 - x1), float(y2 - y1)], float(s), TRACK_CLASS)
               for x1, y1, x2, y2, s in dets]
        tracks = self.ds.update_tracks(raw, frame=frame)
        out = []
        for t in tracks:
            if not t.is_confirmed() or t.time_since_update > 0:
                continue
            x1, y1, x2, y2 = t.to_ltrb()
            conf = t.get_det_conf()
            out.append([x1, y1, x2, y2, int(t.track_id), conf if conf is not None else 0.0])
        return np.array(out, np.float32).reshape(-1, 6)
