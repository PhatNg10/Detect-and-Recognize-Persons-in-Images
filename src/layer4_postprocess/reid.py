"""Re-ID: biến ảnh cắt một người thành vector đặc trưng, so khớp bằng cosine.

Công tắc reid_embedder (config chạy):
- default: MobileNetV2 pretrained ImageNet, đúng embedder mặc định của DeepSORT (chưa từng train cho Re-ID).
- osnet:   OSNet x1.0 của torchreid, trọng số chọn bằng osnet_weights: market (cùng miền với Market-1501)
           hoặc msmt17 (chéo miền). File trọng số đặt ở checkpoints/reid/ (xem src/utils/paths.py).
"""
import numpy as np

from src.utils.paths import OSNET_WEIGHTS

OSNET_ARCH = "osnet_x1_0"


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class DefaultEmbedder:
    def __init__(self, cfg: dict):
        from deep_sort_realtime.embedder.embedder_pytorch import MobileNetv2_Embedder

        self.model = MobileNetv2_Embedder(half=cfg["half"], max_batch_size=cfg["batch_size"],
                                          bgr=True, gpu=cfg["gpu"])

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, 1), np.float32)
        return l2_normalize(np.asarray(self.model.predict(crops), np.float32))


class OSNetEmbedder:
    def __init__(self, cfg: dict):
        import torch
        try:  # gói pip "torchreid" để mã trong torchreid.reid; bản cài từ GitHub để trong torchreid
            from torchreid.reid.utils import FeatureExtractor
        except ImportError:
            from torchreid.utils import FeatureExtractor
        weights = OSNET_WEIGHTS[cfg["osnet_weights"]]
        if not weights.exists():
            raise FileNotFoundError(f"Chưa có trọng số OSNet: {weights}")
        device = "cuda" if cfg["gpu"] and torch.cuda.is_available() else "cpu"
        self.batch = cfg["batch_size"]
        self.model = FeatureExtractor(model_name=OSNET_ARCH, model_path=str(weights), device=device)

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, 1), np.float32)
        feats = []
        for i in range(0, len(crops), self.batch):
            rgb = [c[:, :, ::-1].copy() for c in crops[i:i + self.batch]]  # torchreid nhận ảnh RGB
            feats.append(self.model(rgb).cpu().numpy())
        return l2_normalize(np.concatenate(feats).astype(np.float32))


def build_embedder(cfg: dict):
    if cfg["reid_embedder"] == "default":
        return DefaultEmbedder(cfg)
    if cfg["reid_embedder"] == "osnet":
        return OSNetEmbedder(cfg)
    raise ValueError(f"reid_embedder không hợp lệ: {cfg['reid_embedder']} (default | osnet)")


def crop_boxes(img: np.ndarray, boxes: np.ndarray) -> list[np.ndarray]:
    """Cắt từng box (x1 y1 x2 y2, pixel) ra khỏi ảnh, kẹp vào biên ảnh; box rỗng sau khi kẹp bị bỏ."""
    h, w = img.shape[:2]
    out = []
    for x1, y1, x2, y2 in boxes[:, :4]:
        a, b = max(int(x1), 0), max(int(y1), 0)
        c, d = min(int(np.ceil(x2)), w), min(int(np.ceil(y2)), h)
        if c > a and d > b:
            out.append(img[b:d, a:c])
    return out


def search(query: np.ndarray, gallery: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Xếp hạng gallery theo độ giống cosine với một query (vector đã chuẩn hóa). Trả về (thứ tự, độ giống)."""
    sims = gallery @ query
    order = np.argsort(-sims)
    return order, sims[order]
