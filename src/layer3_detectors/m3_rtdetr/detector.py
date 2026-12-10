"""M3: RT-DETR (Zhao và cộng sự, 2023) qua thư viện Ultralytics.

Hai cách dùng, cùng một lớp:
- Bản gốc: trọng số pretrained COCO (rtdetr-l.pt), chỉ giữ lớp person (lớp 0 của COCO). Không train.
- Bản cải tiến: checkpoint fine-tune trên WIDER Person (1 lớp person, cũng là lớp 0).
RT-DETR không cần NMS: mỗi query cho ra tối đa 1 box, tối đa num_queries (300) box mỗi ảnh.
"""
from pathlib import Path

import numpy as np
import yaml

CONFIG_FILE = "config.yaml"
BEST_WEIGHTS = Path("weights") / "best.pt"  # Ultralytics lưu trọng số tốt nhất (theo val) ở đây
PERSON_CLASS = 0  # lớp person: COCO và dataset của dự án đều là lớp 0


class RTDETRDetector:
    name = "m3_rtdetr"

    def __init__(self, model_cfg: dict, weights: str, imgsz: int, tag: str):
        from ultralytics import RTDETR  # import muộn: M1, M2 không cần Ultralytics

        self.model = RTDETR(weights)
        self.p = model_cfg["detect"]
        self.imgsz = imgsz
        self.name = f"{RTDETRDetector.name}_{tag}"

    @classmethod
    def pretrained(cls, model_cfg: dict) -> "RTDETRDetector":
        return cls(model_cfg, model_cfg["pretrained_weights"], model_cfg["detect"]["imgsz_pretrained"], "coco")

    @classmethod
    def from_checkpoint(cls, ckpt_dir: Path) -> "RTDETRDetector":
        cfg = yaml.safe_load((ckpt_dir / CONFIG_FILE).read_text(encoding="utf-8"))
        return cls(cfg["model"], str(ckpt_dir / BEST_WEIGHTS), cfg["train_stats"]["imgsz_used"], "ft")

    def predict(self, img: np.ndarray) -> np.ndarray:
        r = self.model.predict(img, imgsz=self.imgsz, conf=self.p["conf"], classes=[PERSON_CLASS],
                               max_det=self.p["max_det"], half=self.p["half"], verbose=False)[0]
        if len(r.boxes) == 0:
            return np.zeros((0, 5), np.float32)
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()[:, None]
        return np.hstack([xyxy, conf]).astype(np.float32)
