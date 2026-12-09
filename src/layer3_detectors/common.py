"""Hợp đồng chung của tầng 3 và phần phát hiện HOG dùng chung cho M1, M2.

Hợp đồng đầu ra: mọi detector có predict(img) nhận ảnh BGR uint8 (H, W, 3) và trả về mảng
float32 kích thước (N, 5), mỗi dòng [x1, y1, x2, y2, score] theo pixel của ảnh vào.
score của M1, M2 là khoảng cách tới siêu phẳng SVM (không nằm trong 0..1).
"""
import cv2
import numpy as np

HOG_WINDOW = (64, 128)  # (rộng, cao) cửa sổ HOG của Dalal-Triggs, cố định theo detector mặc định của OpenCV


def require_hog() -> None:
    """OpenCV 5 đã chuyển HOGDescriptor sang gói contrib; báo lỗi rõ thay vì AttributeError."""
    if not hasattr(cv2, "HOGDescriptor"):
        raise ImportError(
            f"OpenCV {cv2.__version__} không có cv2.HOGDescriptor. "
            'Cài OpenCV 4.x: python -m pip install "opencv-python>=4.10,<5"'
        )


def new_hog() -> "cv2.HOGDescriptor":
    """HOG 64x128, block 16, block stride 8, cell 8, 9 bin: đúng cấu hình của getDefaultPeopleDetector."""
    require_hog()
    return cv2.HOGDescriptor()


def empty() -> np.ndarray:
    return np.zeros((0, 5), np.float32)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU giữa mỗi box của a (N, 4) và mỗi box của b (M, 4), định dạng x1 y1 x2 y2."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def nms(dets: np.ndarray, iou_thr: float) -> np.ndarray:
    """Non-maximum suppression: giữ box điểm cao nhất, bỏ các box trùng với nó quá iou_thr."""
    if len(dets) == 0:
        return dets
    order = np.argsort(-dets[:, 4])
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        rest = order[1:]
        order = rest[iou_matrix(dets[i:i + 1, :4], dets[rest, :4])[0] <= iou_thr]
    return dets[keep]


def shrink_boxes(dets: np.ndarray, fw: float, fh: float) -> np.ndarray:
    """Thu box quanh tâm: rộng x fw, cao x fh.

    Cửa sổ HOG 64x128 có lề quanh người (người cao khoảng 96/128 px theo Dalal-Triggs), nên box trả về
    rộng hơn box nhãn ôm sát người. Không thu thì một phát hiện đúng chỉ đạt IoU khoảng 0,47 với box nhãn,
    dưới ngưỡng 0,5, và bị tính là sai.
    """
    if len(dets) == 0:
        return dets
    out = dets.copy()
    cx, cy = (dets[:, 0] + dets[:, 2]) / 2, (dets[:, 1] + dets[:, 3]) / 2
    hw, hh = (dets[:, 2] - dets[:, 0]) * fw / 2, (dets[:, 3] - dets[:, 1]) * fh / 2
    out[:, 0], out[:, 2] = cx - hw, cx + hw
    out[:, 1], out[:, 3] = cy - hh, cy + hh
    return out


def hog_detect(hog, img: np.ndarray, p: dict) -> np.ndarray:
    """Quét cửa sổ trượt trên tháp ảnh (image pyramid) rồi NMS.

    p: khóa resize_long_side (null = giữ nguyên cỡ), win_stride, padding, scale, hit_threshold, nms_iou.
    groupThreshold=0 để OpenCV trả mọi cửa sổ thô; việc gộp box do nms() làm, giống nhau cho M1 và M2.
    """
    h, w = img.shape[:2]
    f = 1.0
    if p["resize_long_side"]:
        f = p["resize_long_side"] / max(h, w)
        img = cv2.resize(img, (round(w * f), round(h * f)),
                         interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
    if min(img.shape[:2]) < HOG_WINDOW[0] or img.shape[0] < HOG_WINDOW[1]:
        return empty()
    rects, weights = hog.detectMultiScale(
        img,
        hitThreshold=p["hit_threshold"],
        winStride=(p["win_stride"], p["win_stride"]),
        padding=(p["padding"], p["padding"]),
        scale=p["scale"],
        groupThreshold=0,
    )
    if len(rects) == 0:
        return empty()
    rects = np.asarray(rects, np.float32).reshape(-1, 4)
    dets = np.empty((len(rects), 5), np.float32)
    dets[:, 0] = rects[:, 0] / f
    dets[:, 1] = rects[:, 1] / f
    dets[:, 2] = (rects[:, 0] + rects[:, 2]) / f
    dets[:, 3] = (rects[:, 1] + rects[:, 3]) / f
    dets[:, 4] = np.asarray(weights, np.float32).reshape(-1)
    return nms(dets, p["nms_iou"])
