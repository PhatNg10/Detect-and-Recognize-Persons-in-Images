"""Train M2: HOG + linear SVM trên tập train của WIDER Person (format YOLO), có hard negative mining.

Quy trình (theo Dalal-Triggs 2005):
1. Mẫu dương: cắt box người, nới về tỉ lệ 1:2 có lề, đưa về 64x128; thêm bản lật ngang nếu bật.
2. Mẫu âm ban đầu: cửa sổ ngẫu nhiên tỉ lệ 1:2 không trùng người (IoU với mọi box người < neg_max_iou).
3. Train linear SVM trên vector HOG 3780 chiều.
4. Hard negative mining: chạy detector vừa train trên một phần ảnh train, các box sai
   (IoU với mọi box người < hnm_max_iou) thành mẫu âm mới, train lại. Lặp hnm_rounds lần.
"""
import csv
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.svm import LinearSVC

from src.layer1_data.widerperson import imread
from src.layer3_detectors.common import HOG_WINDOW, hog_detect, iou_matrix, new_hog
from src.utils.paths import WIDERPERSON_DIR

WIN_W, WIN_H = HOG_WINDOW


def read_yolo_boxes(label_path: Path, w: int, h: int) -> np.ndarray:
    """Nhãn YOLO (class cx cy bw bh, chuẩn hóa) -> box pixel x1 y1 x2 y2."""
    rows = [line.split() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        return np.zeros((0, 4), np.float32)
    a = np.array([[float(v) for v in r[1:5]] for r in rows], np.float32)
    cx, cy, bw, bh = a[:, 0] * w, a[:, 1] * h, a[:, 2] * w, a[:, 3] * h
    return np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)


def list_pairs(ds_dir: Path, split: str) -> list[tuple[Path, Path]]:
    imgs = sorted((ds_dir / "images" / split).glob("*.jpg"))
    return [(p, ds_dir / "labels" / split / (p.stem + ".txt")) for p in imgs]


def image_sizes() -> dict[str, tuple[int, int]]:
    """(rộng, cao) mọi ảnh, đọc từ index.csv của tầng 1 (bản enhance giữ nguyên kích thước ảnh)."""
    with (WIDERPERSON_DIR / "index.csv").open(encoding="utf-8") as f:
        return {r["image_id"]: (int(r["width"]), int(r["height"])) for r in csv.DictReader(f)}


def crop_window(img: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
    """Cắt vùng (cho phép vượt biên, phần ngoài ảnh lấy bằng cách lặp mép) rồi đưa về 64x128."""
    h, w = img.shape[:2]
    ix1, iy1, ix2, iy2 = math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)
    pad = max(0, -ix1, -iy1, ix2 - w, iy2 - h)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        ix1, iy1, ix2, iy2 = ix1 + pad, iy1 + pad, ix2 + pad, iy2 + pad
    patch = img[iy1:iy2, ix1:ix2]
    interp = cv2.INTER_AREA if patch.shape[0] > WIN_H else cv2.INTER_LINEAR
    return cv2.resize(patch, (WIN_W, WIN_H), interpolation=interp)


def positive_window(box: np.ndarray, fill: float) -> tuple[float, float, float, float]:
    """Cửa sổ tỉ lệ 1:2 quanh box người, người chiếm `fill` chiều cao cửa sổ (Dalal-Triggs: 96/128)."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    wh = max(y2 - y1, 2 * (x2 - x1)) / fill
    return cx - wh / 4, cy - wh / 2, cx + wh / 4, cy + wh / 2


def hog_features(hog, patches: list[np.ndarray]) -> np.ndarray:
    return np.stack([hog.compute(p).reshape(-1) for p in patches]).astype(np.float32)


def collect_positives(pairs, cfg: dict, rng: random.Random, log) -> list[np.ndarray]:
    sizes = image_sizes()
    cands = []  # (chỉ số ảnh, box)
    for i, (img_p, lab_p) in enumerate(pairs):
        w, h = sizes[img_p.stem]
        for b in read_yolo_boxes(lab_p, w, h):
            bh, bw = b[3] - b[1], b[2] - b[0]
            if bh >= cfg["min_pos_height"] and bw / bh <= cfg["max_pos_aspect"]:
                cands.append((i, b))
    log(f"[dương] {len(cands)} box đạt điều kiện, lấy tối đa {cfg['max_pos']}")
    rng.shuffle(cands)
    cands = sorted(cands[: cfg["max_pos"]], key=lambda c: c[0])
    patches, cur, img = [], -1, None
    for k, (i, b) in enumerate(cands, 1):
        if i != cur:
            img, cur = imread(pairs[i][0]), i
        p = crop_window(img, *positive_window(b, cfg["pos_fill"]))
        patches.append(p)
        if cfg["pos_hflip"]:
            patches.append(cv2.flip(p, 1))
        if k % 2000 == 0:
            log(f"[dương] {k}/{len(cands)}")
    return patches


def collect_random_negatives(pairs, cfg: dict, rng: random.Random, log) -> list[np.ndarray]:
    per_img = math.ceil(cfg["neg_initial"] / len(pairs))
    patches = []
    for k, (img_p, lab_p) in enumerate(pairs, 1):
        img = imread(img_p)
        h, w = img.shape[:2]
        gt = read_yolo_boxes(lab_p, w, h)
        max_h = min(h, 2 * w)
        if max_h < cfg["neg_min_height"]:
            continue
        got = 0
        for _ in range(per_img * cfg["neg_attempts_per_window"]):
            wh = rng.uniform(cfg["neg_min_height"], max_h)
            x1, y1 = rng.uniform(0, w - wh / 2), rng.uniform(0, h - wh)
            win = np.array([[x1, y1, x1 + wh / 2, y1 + wh]], np.float32)
            if len(gt) and iou_matrix(win, gt).max() >= cfg["neg_max_iou"]:
                continue
            patches.append(crop_window(img, *win[0]))
            got += 1
            if got == per_img:
                break
        if k % 1000 == 0:
            log(f"[âm ngẫu nhiên] {k}/{len(pairs)} ảnh, {len(patches)} mẫu")
        if len(patches) >= cfg["neg_initial"]:
            break
    return patches[: cfg["neg_initial"]]


def fit_svm(pos: np.ndarray, neg: np.ndarray, cfg: dict, seed: int) -> tuple[np.ndarray, dict]:
    x = np.concatenate([pos, neg])
    y = np.concatenate([np.ones(len(pos), np.int8), np.zeros(len(neg), np.int8)])
    clf = LinearSVC(C=cfg["svm_c"], max_iter=cfg["svm_max_iter"], random_state=seed)
    clf.fit(x, y)
    weights = np.append(clf.coef_.ravel(), clf.intercept_[0]).astype(np.float32)
    score = clf.decision_function(x)
    stats = {"n_pos": int(len(pos)), "n_neg": int(len(neg)),
             "train_recall_pos": float((score[: len(pos)] > 0).mean()),
             "train_reject_neg": float((score[len(pos):] <= 0).mean())}
    return weights, stats


def mine_hard_negatives(pairs, weights: np.ndarray, cfg: dict, rng: random.Random, log) -> list[np.ndarray]:
    hog = new_hog()
    hog.setSVMDetector(weights)
    subset = rng.sample(range(len(pairs)), min(cfg["hnm_images"], len(pairs)))
    patches, n_fp = [], 0
    for k, i in enumerate(subset, 1):
        img = imread(pairs[i][0])
        h, w = img.shape[:2]
        gt = read_yolo_boxes(pairs[i][1], w, h)
        dets = hog_detect(hog, img, cfg["hnm_detect"])
        if len(dets) and len(gt):
            dets = dets[iou_matrix(dets[:, :4], gt).max(1) < cfg["hnm_max_iou"]]
        n_fp += len(dets)
        for d in dets[: cfg["hnm_max_per_image"]]:  # dets đã xếp theo score giảm dần sau nms
            patches.append(crop_window(img, *d[:4]))
        if k % 100 == 0:
            log(f"[hard negative] {k}/{len(subset)} ảnh, {len(patches)} mẫu (tổng box sai {n_fp})")
        if len(patches) >= cfg["hnm_max_total"]:
            break
    return patches[: cfg["hnm_max_total"]]


def train(ds_dir: Path, cfg: dict, seed: int, log=print) -> tuple[np.ndarray, dict]:
    """Trả về (vector SVM cho setSVMDetector, thống kê từng vòng)."""
    rng = random.Random(seed)
    np.random.seed(seed)
    hog = new_hog()
    pairs = list_pairs(ds_dir, "train")
    log(f"{len(pairs)} ảnh train trong {ds_dir}")
    t0 = time.time()
    pos = hog_features(hog, collect_positives(pairs, cfg, rng, log))
    neg = hog_features(hog, collect_random_negatives(pairs, cfg, rng, log))
    log(f"Đặc trưng: {len(pos)} dương, {len(neg)} âm, {pos.shape[1]} chiều ({time.time() - t0:.0f} s)")
    weights, st = fit_svm(pos, neg, cfg, seed)
    history = [{"round": 0, **st}]
    log(f"[vòng 0] {st}")
    for r in range(1, cfg["hnm_rounds"] + 1):
        hard = mine_hard_negatives(pairs, weights, cfg, rng, log)
        if not hard:
            log(f"[vòng {r}] không còn box sai, dừng")
            break
        neg = np.concatenate([neg, hog_features(hog, hard)])
        weights, st = fit_svm(pos, neg, cfg, seed)
        history.append({"round": r, "n_hard_added": len(hard), **st})
        log(f"[vòng {r}] thêm {len(hard)} mẫu âm khó; {st}")
    return weights, {"rounds": history, "seconds": round(time.time() - t0)}
