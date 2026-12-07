"""Đọc MOT17 (video có nhãn ID) và video thường cho tracking.

Bản tải từ motchallenge.net có mỗi sequence 3 bản (-DPM, -FRCNN, -SDP) giống hệt nhau về ảnh và nhãn,
chỉ khác detection công khai mà dự án không dùng. Tìm theo tên gốc (vd MOT17-09) và ưu tiên bản -FRCNN.
"""
import configparser
from pathlib import Path

import cv2

from src.layer1_data.widerperson import imread
from src.utils.paths import MOT17_DIR

PREFERRED_SUFFIX = "-FRCNN"


def find_sequence(name: str) -> Path:
    """Thư mục sequence có gt/gt.txt, img1/ và seqinfo.ini, tìm trong dataset/mot17/."""
    cands = [p.parent for p in MOT17_DIR.rglob("seqinfo.ini")
             if p.parent.name.startswith(name) and (p.parent / "gt" / "gt.txt").exists()]
    if not cands:
        raise FileNotFoundError(f"Không thấy sequence {name} (có gt/gt.txt) trong {MOT17_DIR}")
    cands.sort(key=lambda p: (not p.name.endswith(PREFERRED_SUFFIX), p.name))
    return cands[0]


def seq_info(seq_dir: Path) -> dict:
    cp = configparser.ConfigParser()
    cp.read(seq_dir / "seqinfo.ini", encoding="utf-8")
    s = cp["Sequence"]
    return {"name": s["name"], "frames": int(s["seqLength"]), "fps": float(s["frameRate"]),
            "width": int(s["imWidth"]), "height": int(s["imHeight"]), "img_dir": s.get("imDir", "img1"),
            "img_ext": s.get("imExt", ".jpg")}


def iter_sequence(seq_dir: Path, max_frames=None):
    """Sinh (số khung bắt đầu từ 1, ảnh BGR) theo thứ tự."""
    info = seq_info(seq_dir)
    n = min(info["frames"], max_frames) if max_frames else info["frames"]
    for k in range(1, n + 1):
        yield k, imread(seq_dir / info["img_dir"] / f"{k:06d}{info['img_ext']}")


def iter_video(path: Path, max_frames=None):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Không mở được video {path}")
    k = 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and k >= max_frames):
            break
        k += 1
        yield k, frame
    cap.release()


def video_fps(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps
