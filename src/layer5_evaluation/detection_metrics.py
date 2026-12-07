"""Bộ chấm detection dùng chung cho M1, M2, M3: AP (cách nội suy 101 điểm của COCO), AP@0.5:0.95,
recall, log-average miss rate (MR^-2, cách tính của Caltech Pedestrian), ngưỡng F1 tốt nhất và MAE đếm người.

Ghép box theo kiểu COCO: duyệt box dự đoán theo điểm giảm dần, ghép với box thật chưa ghép có IoU cao nhất
(>= ngưỡng IoU). Khi chỉ chấm một cỡ người, box thật ngoài khoảng cỡ được đánh dấu "bỏ qua": box dự đoán
ghép vào nó không tính đúng cũng không tính sai; box dự đoán không ghép được mà nằm ngoài khoảng cỡ cũng bị bỏ qua.
"""
import numpy as np

from src.layer3_detectors.common import iou_matrix

RECALL_POINTS = np.linspace(0, 1, 101)  # 101 mức recall của COCO


def box_area(b: np.ndarray) -> np.ndarray:
    return (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])


def match_image(dets: np.ndarray, gts: np.ndarray, iou_thr: float, area_rng=None):
    """Ghép một ảnh. Trả về (điểm, nhãn 1=đúng 0=sai, số box thật được tính) với box bị bỏ qua đã loại."""
    dets = dets[np.argsort(-dets[:, 4], kind="stable")] if len(dets) else dets
    gt_ign = np.zeros(len(gts), bool)
    if area_rng is not None and len(gts):
        a = box_area(gts)
        gt_ign = (a < area_rng[0]) | (a >= area_rng[1])
    n_pos = int((~gt_ign).sum())
    if len(dets) == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.int8), n_pos
    ious = iou_matrix(dets[:, :4], gts) if len(gts) else np.zeros((len(dets), 0))
    used = np.zeros(len(gts), bool)
    tp = np.zeros(len(dets), np.int8)
    ign = np.zeros(len(dets), bool)
    for i in range(len(dets)):
        best_j = -1
        if len(gts):
            row = np.where(used, -1.0, ious[i])
            # ưu tiên box thật không bị bỏ qua, giống COCO (box thật bỏ qua xếp sau)
            for pass_ign in (False, True):
                cand = np.where(gt_ign == pass_ign, row, -1.0)
                j = int(np.argmax(cand))
                if cand[j] >= iou_thr:
                    best_j = j
                    break
        if best_j >= 0:
            used[best_j] = True
            if gt_ign[best_j]:
                ign[i] = True
            else:
                tp[i] = 1
        elif area_rng is not None:
            a = box_area(dets[i:i + 1, :4])[0]
            ign[i] = a < area_rng[0] or a >= area_rng[1]
    keep = ~ign
    return dets[keep, 4], tp[keep], n_pos


def accumulate(preds: dict, gts: dict, ids, iou_thr: float, area_rng=None):
    """Gộp mọi ảnh trong ids. Trả về (điểm, nhãn đúng/sai đã xếp theo điểm giảm dần, tổng box thật)."""
    scores, labels, n_pos = [], [], 0
    for i in ids:
        s, t, n = match_image(preds[i], gts[i], iou_thr, area_rng)
        scores.append(s)
        labels.append(t)
        n_pos += n
    scores = np.concatenate(scores) if scores else np.zeros(0)
    labels = np.concatenate(labels) if labels else np.zeros(0, np.int8)
    order = np.argsort(-scores, kind="stable")
    return scores[order], labels[order], n_pos


def average_precision(labels: np.ndarray, n_pos: int) -> float:
    if n_pos == 0:
        return float("nan")
    if len(labels) == 0:
        return 0.0
    tp = np.cumsum(labels)
    fp = np.cumsum(1 - labels)
    rec = tp / n_pos
    prec = tp / np.maximum(tp + fp, 1e-9)
    prec = np.maximum.accumulate(prec[::-1])[::-1]  # đường bao precision không tăng
    idx = np.searchsorted(rec, RECALL_POINTS, side="left")
    return float(np.mean([prec[k] if k < len(prec) else 0.0 for k in idx]))


def miss_rate_lamr(labels: np.ndarray, n_pos: int, n_images: int, fppi_range, n_points: int) -> float:
    """MR^-2: trung bình nhân của miss rate tại n_points mức FPPI chia đều theo log trong fppi_range."""
    if n_pos == 0 or n_images == 0:
        return float("nan")
    refs = np.logspace(np.log10(fppi_range[0]), np.log10(fppi_range[1]), n_points)
    tp = np.cumsum(labels)
    fp = np.cumsum(1 - labels)
    fppi = fp / n_images
    mr = 1 - tp / n_pos
    out = []
    for r in refs:
        j = np.where(fppi <= r)[0]
        out.append(mr[j[-1]] if len(j) else 1.0)
    return float(np.exp(np.mean(np.log(np.maximum(out, 1e-10)))))


def best_f1_threshold(scores: np.ndarray, labels: np.ndarray, n_pos: int) -> dict:
    """Ngưỡng điểm cho F1 cao nhất (giữ mọi box có điểm >= ngưỡng)."""
    if len(scores) == 0 or n_pos == 0:
        return {"threshold": float("inf"), "f1": 0.0, "precision": 0.0, "recall": 0.0}
    tp = np.cumsum(labels)
    fp = np.cumsum(1 - labels)
    p = tp / (tp + fp)
    r = tp / n_pos
    f1 = 2 * p * r / np.maximum(p + r, 1e-9)
    # chỉ xét vị trí cuối của mỗi nhóm điểm bằng nhau, để ngưỡng tách được đúng tập box đó
    last = np.r_[scores[1:] != scores[:-1], True]
    k = int(np.argmax(np.where(last, f1, -1)))
    return {"threshold": float(scores[k]), "f1": float(f1[k]), "precision": float(p[k]), "recall": float(r[k])}


def prf_at(scores: np.ndarray, labels: np.ndarray, n_pos: int, thr: float) -> dict:
    keep = scores >= thr
    tp = int(labels[keep].sum())
    fp = int(keep.sum() - tp)
    p = tp / max(tp + fp, 1)
    r = tp / max(n_pos, 1)
    return {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9)}


def subset_metrics(preds, gts, ids, cfg: dict, area_rng=None) -> dict:
    ids = list(ids)
    s, t, n = accumulate(preds, gts, ids, cfg["iou_main"], area_rng)
    aps = [average_precision(accumulate(preds, gts, ids, thr, area_rng)[1], n) for thr in cfg["iou_range"]]
    return {
        "n_images": len(ids),
        "n_gt": n,
        "AP50": average_precision(t, n),
        "AP50_95": float(np.mean(aps)),
        "recall": float(t.sum() / n) if n else float("nan"),
        "MR2": miss_rate_lamr(t, n, len(ids), cfg["mr_fppi_range"], cfg["mr_points"]),
    }


def count_mae(preds, gts, ids, thr: float) -> dict:
    pred_n = np.array([(preds[i][:, 4] >= thr).sum() for i in ids])
    gt_n = np.array([len(gts[i]) for i in ids])
    return {"MAE": float(np.abs(pred_n - gt_n).mean()), "mean_gt_count": float(gt_n.mean()),
            "mean_pred_count": float(pred_n.mean())}
