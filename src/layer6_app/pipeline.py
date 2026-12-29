"""Chạy pipeline cho app: gọi tầng 2 (enhance), tầng 3 (detector), tầng 4 (đếm, tracking, Re-ID).

Ảnh trong file này đều là BGR uint8. Giao diện (ui.py) đổi RGB <-> BGR ở hai đầu.
"""
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.layer1_data.mot17 import video_fps
from src.layer2_preprocess import enhance as en
from src.layer4_postprocess.counting import UniqueIdCounter, filter_above
from src.layer4_postprocess.tracking import DeepSortTracker
from src.layer6_app import visuals
from src.layer6_app.models import ModelEntry, ModelStore
from src.utils.paths import WIDERPERSON_ENHANCE_PARAMS

VIDEO_CODEC, VIDEO_EXT = "VP80", ".webm"  # trình duyệt phát được, OpenCV ghi được mà không cần cài ffmpeg


def enhance_params(entry: ModelEntry) -> dict | None:
    """Tham số enhance (tính trên tập train) nếu mô hình cần ảnh enhance, ngược lại None."""
    if not entry.enhance:
        return None
    if not WIDERPERSON_ENHANCE_PARAMS.exists():
        raise FileNotFoundError(f"Thiếu {WIDERPERSON_ENHANCE_PARAMS}: chạy scripts/layer2_enhance_dataset.py trước")
    return en.load_params(WIDERPERSON_ENHANCE_PARAMS)


@dataclass
class ImageResult:
    entry: ModelEntry
    original: np.ndarray
    work: np.ndarray            # ảnh sau bước enhance (trùng ảnh gốc nếu không enhance)
    brightness: float
    dark_threshold: float | None
    enhanced: bool
    model_input: np.ndarray     # hình minh họa đầu vào của mô hình
    dets: np.ndarray            # mọi box trước ngưỡng
    ms: float                   # enhance + phát hiện


def analyze(store: ModelStore, entry: ModelEntry, img: np.ndarray) -> ImageResult:
    params = enhance_params(entry)
    det = store.prepare(entry, img)  # nạp trước để thời gian đo không gồm thời gian nạp mô hình
    t0 = time.perf_counter()
    if params is None:
        work, dark = img, False
    else:
        work, dark, _ = en.enhance_if_dark(img, params)
    dets = store.predict(entry, work)
    ms = (time.perf_counter() - t0) * 1000
    return ImageResult(entry, img, work, en.brightness(img), params["threshold"] if params else None, dark,
                       visuals.model_input(entry, det, work), dets, ms)


def shrink_to(img: np.ndarray, max_side: int | None) -> np.ndarray:
    h, w = img.shape[:2]
    if not max_side or max(h, w) <= max_side:
        return img
    f = max_side / max(h, w)
    return cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)


@dataclass
class VideoStep:
    raw: np.ndarray             # khung hình trước enhance
    drawn: np.ndarray           # khung hình đã vẽ box và ID
    frame_no: int
    n_now: int
    n_total: int
    fps: float


class VideoRun:
    """Một lần chạy video hoặc webcam. steps() sinh kết quả từng khung; stop() để dừng sớm và vẫn giữ video đã ghi."""

    def __init__(self, store: ModelStore, entry: ModelEntry, threshold: float, source: str | int,
                 app_cfg: dict, tracker_cfg: dict, out_dir: Path):
        self.store, self.entry, self.threshold = store, entry, threshold
        self.source, self.cfg, self.tracker_cfg = source, app_cfg, tracker_cfg
        self.out_path = out_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{entry.family}{VIDEO_EXT}"
        self.stopped = False
        self.has_video = False
        self.counts: list[int] = []

    def stop(self) -> None:
        self.stopped = True

    def steps(self):
        params = enhance_params(self.entry)
        tracker, counter = DeepSortTracker(self.tracker_cfg), UniqueIdCounter()
        cap = cv2.VideoCapture(self.source)
        writer = None
        times: deque[float] = deque(maxlen=self.cfg["fps_window"])
        limit = self.cfg["video_max_frames"]
        try:
            if not cap.isOpened():
                raise IOError("Không mở được webcam" if isinstance(self.source, int) else "Không đọc được file video")
            live = isinstance(self.source, int)
            fps_out = (None if live else video_fps(self.source)) or self.cfg["video_default_fps"]
            if live:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # luôn lấy khung mới nhất, tránh hình bị trễ dần
            written, start = 0, None
            while not self.stopped and not (limit and len(self.counts) >= limit):
                ok, frame = cap.read()
                if not ok:
                    break
                frame = shrink_to(frame, self.cfg["video_max_side"])
                if not self.counts:
                    self.store.prepare(self.entry, frame)
                t0 = time.perf_counter()
                work = en.enhance_if_dark(frame, params)[0] if params else frame
                tracks = tracker.update(work, filter_above(self.store.predict(self.entry, work), self.threshold))
                times.append(time.perf_counter() - t0)
                total = counter.update(tracks[:, 4])
                self.counts.append(len(tracks))
                drawn = visuals.draw_tracks(work, tracks)
                if writer is None:
                    self.out_path.parent.mkdir(parents=True, exist_ok=True)
                    h, w = drawn.shape[:2]
                    writer = cv2.VideoWriter(str(self.out_path), cv2.VideoWriter_fourcc(*VIDEO_CODEC), fps_out, (w, h))
                    self.has_video = writer.isOpened()
                    start = time.perf_counter()
                # webcam: lặp hoặc bỏ khung theo giờ thật để video ghi ra không bị tua nhanh, chậm
                due = int((time.perf_counter() - start) * fps_out) + 1 if live else written + 1
                while self.has_video and written < due:
                    writer.write(drawn)
                    written += 1
                yield VideoStep(frame, drawn, len(self.counts), len(tracks), total, len(times) / sum(times))
        finally:
            cap.release()
            if writer is not None:
                writer.release()


def clip_boxes(img: np.ndarray, dets: np.ndarray) -> np.ndarray:
    """Kẹp box vào biên ảnh và bỏ box rỗng, để số ảnh cắt luôn khớp số box."""
    h, w = img.shape[:2]
    out = dets.copy()
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, w)
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, h)
    return out[(np.ceil(out[:, 2]) - np.floor(out[:, 0]) >= 2) & (np.ceil(out[:, 3]) - np.floor(out[:, 1]) >= 2)]


def find_people(store: ModelStore, entry: ModelEntry, img: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """(ảnh sau enhance, box sau ngưỡng đã kẹp vào ảnh) cho trang Re-ID."""
    params = enhance_params(entry)
    work = en.enhance_if_dark(img, params)[0] if params else img
    return work, clip_boxes(work, filter_above(store.predict(entry, work), threshold))


def box_at(dets: np.ndarray, x: float, y: float) -> int | None:
    """Box nhỏ nhất chứa điểm (x, y): khi hai người chồng nhau, người phía sau vẫn chọn được."""
    inside = (dets[:, 0] <= x) & (x <= dets[:, 2]) & (dets[:, 1] <= y) & (y <= dets[:, 3])
    if not inside.any():
        return None
    area = (dets[:, 2] - dets[:, 0]) * (dets[:, 3] - dets[:, 1])
    return int(np.where(inside, area, np.inf).argmin())
