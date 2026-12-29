"""Hình và đoạn HTML mà app hiển thị: vẽ box, đầu vào mô hình, histogram, biểu đồ."""
import html

import cv2
import numpy as np

from src.layer6_app.models import ModelEntry

BLUE, RED, WHITE = (209, 95, 29), (38, 38, 217), (255, 255, 255)  # BGR
FONT = cv2.FONT_HERSHEY_SIMPLEX
HOG_CELL, HOG_BINS = 8, 9     # cell và số hướng của HOG Dalal-Triggs, đúng cấu hình M1, M2
HOG_VIEW_SIDE = 800           # hình HOG chỉ để xem: đưa cạnh dài về cỡ này rồi mới tính
HOG_VIEW_ZOOM = 2
VIEW_SIDE = 1100              # ảnh nhỏ được phóng tới cỡ này trước khi vẽ, để box và chữ không che người


# ------------------------------------------------------------------ vẽ lên ảnh
def _scale(img: np.ndarray) -> tuple[int, float]:
    """(độ dày nét, cỡ chữ) theo cỡ ảnh, để ảnh lớn thu nhỏ trên giao diện vẫn đọc được."""
    s = max(img.shape[:2])
    return max(1, round(s / 500)), max(0.4, s / 1900)


def _box(vis, box, color, label="", thick=None) -> None:
    t, fs = _scale(vis)
    x1, y1, x2, y2 = (int(round(float(v))) for v in box[:4])
    cv2.rectangle(vis, (x1, y1), (x2, y2), color, thick or t, cv2.LINE_AA)
    if not label:
        return
    (tw, th), _ = cv2.getTextSize(label, FONT, fs, t)
    top = max(y1 - th - 6, 0)
    left = min(max(x1, 0), max(vis.shape[1] - tw - 6, 0))
    cv2.rectangle(vis, (left, top), (left + tw + 6, top + th + 6), color, -1)
    ink = WHITE if sum(color) < 450 else (0, 0, 0)
    cv2.putText(vis, label, (left + 3, top + th + 2), FONT, fs, ink, t, cv2.LINE_AA)


def view_scale(img: np.ndarray) -> float:
    return max(1.0, VIEW_SIDE / max(img.shape[:2]))


def _canvas(img: np.ndarray, dets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bản sao để vẽ (đã phóng nếu ảnh nhỏ) và box theo cỡ đó."""
    f = view_scale(img)
    vis = img.copy() if f == 1 else cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    dets = dets.copy()
    dets[:, :4] *= f
    return vis, dets


def draw_dets(img: np.ndarray, dets: np.ndarray, labels: bool = True) -> np.ndarray:
    vis, dets = _canvas(img, dets)
    for d in dets[::-1]:  # box điểm cao vẽ sau cùng để nhãn không bị che
        _box(vis, d, BLUE, f"{d[4]:.2f}" if labels else "")
    return vis


def draw_before_threshold(img: np.ndarray, dets: np.ndarray, threshold: float) -> np.ndarray:
    """Đỏ nét mảnh: box sẽ bị loại; xanh: box được giữ."""
    vis, dets = _canvas(img, dets)
    for d in dets[dets[:, 4] < threshold]:
        _box(vis, d, RED, thick=1)
    for d in dets[dets[:, 4] >= threshold]:
        _box(vis, d, BLUE)
    return vis


def color_of(track_id: int) -> tuple[int, int, int]:
    return tuple(int(c) for c in np.random.default_rng(track_id).integers(64, 256, 3))


def draw_tracks(img: np.ndarray, tracks: np.ndarray) -> np.ndarray:
    vis = img.copy()
    for t in tracks:
        _box(vis, t, color_of(int(t[4])), f"ID {int(t[4])}")
    return vis


def draw_ranked(img: np.ndarray, dets: np.ndarray, labels: dict[int, str], chosen: int | None) -> np.ndarray:
    """Ảnh Re-ID: người đang chọn (hoặc hạng 1) viền đỏ đậm, các người khác viền xanh."""
    vis, dets = _canvas(img, dets)
    for i, d in enumerate(dets):
        if i != chosen:
            _box(vis, d, BLUE, labels.get(i, ""))
    if chosen is not None:
        _box(vis, dets[chosen], RED, labels.get(chosen, ""), thick=_scale(vis)[0] * 2)
    return vis


# ------------------------------------------------------------------ đầu vào của mô hình
def hog_view(img: np.ndarray) -> np.ndarray:
    """Hình HOG: mỗi cell 8x8 vẽ 9 nét theo hướng cạnh, nét càng sáng thì gradient hướng đó càng mạnh."""
    f = HOG_VIEW_SIDE / max(img.shape[:2])
    small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mag, ang = cv2.cartToPolar(cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=1), cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=1),
                               angleInDegrees=True)
    rows, cols = grey.shape[0] // HOG_CELL, grey.shape[1] // HOG_CELL
    bins = ((ang % 180) / (180 / HOG_BINS)).astype(int) % HOG_BINS
    hist = np.stack([(mag * (bins == b))[:rows * HOG_CELL, :cols * HOG_CELL]
                     .reshape(rows, HOG_CELL, cols, HOG_CELL).sum((1, 3)) for b in range(HOG_BINS)], -1)
    hist /= np.linalg.norm(hist, axis=-1, keepdims=True) + HOG_CELL * HOG_CELL  # số cộng thêm dìm vùng phẳng về đen
    step, half = HOG_CELL * HOG_VIEW_ZOOM, HOG_CELL * HOG_VIEW_ZOOM / 2 - 1
    out = np.zeros((rows * step, cols * step), np.uint8)
    for b in range(HOG_BINS):
        edge = np.deg2rad((b + 0.5) * 180 / HOG_BINS + 90)  # cạnh vuông góc với gradient
        dx, dy = half * np.cos(edge), half * np.sin(edge)
        layer = np.zeros_like(out)
        for r, c in zip(*np.nonzero(hist[..., b] > 0.1)):
            cx, cy = (c + 0.5) * step, (r + 0.5) * step
            cv2.line(layer, (round(cx - dx), round(cy - dy)), (round(cx + dx), round(cy + dy)),
                     int(255 * min(1.6 * hist[r, c, b], 1)), 1)
        out = np.maximum(out, layer)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def model_input(entry: ModelEntry, detector, img: np.ndarray) -> np.ndarray:
    """M1, M2: đặc trưng HOG. M3, M4: ảnh sau khi Ultralytics đổi cỡ (gọi đúng LetterBox mà thư viện dùng)."""
    if entry.is_hog:
        return hog_view(img)
    from ultralytics.data.augment import LetterBox

    size = (detector.imgsz, detector.imgsz)
    if entry.family == "m3_rtdetr":  # RT-DETR kéo giãn thành hình vuông
        return LetterBox(size, auto=False, scale_fill=True)(image=img)
    return LetterBox(size, auto=True, stride=32)(image=img)  # YOLO giữ tỉ lệ, đệm viền cho chia hết 32


# ------------------------------------------------------------------ HTML
def vn(x: float, digits: int) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def kpis(items: list[tuple[str, str, str]]) -> str:
    return '<div class="kpis">' + "".join(
        f'<div class="kpi"><span>{html.escape(k)}</span><strong>{html.escape(v)}</strong><small>{html.escape(s)}</small></div>'
        for k, v, s in items) + "</div>"


def note(text: str) -> str:
    return f'<p class="note">{html.escape(text)}</p>'


def bars(rows: list[tuple[str, float, str]], top: float) -> str:
    """Thanh ngang: (tên, giá trị, chữ ở cuối). top là giá trị ứng với thanh đầy."""
    return '<div class="bars">' + "".join(
        f'<div><span>{html.escape(n)}</span><i><b style="width:{min(max(v / top, 0), 1) * 100:.1f}%"></b></i>'
        f"<strong>{html.escape(t)}</strong></div>" for n, v, t in rows) + "</div>"


def histogram(img: np.ndarray, title: str, dark_threshold: float | None) -> str:
    """Histogram kênh L (0-255) gom 64 cột, có vạch ngưỡng ảnh tối nếu mô hình dùng enhance."""
    light = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0]
    h = np.bincount(light.ravel() // 4, minlength=64).astype(float)
    h /= h.max()
    cols = "".join(f'<rect x="{i * 4}" y="{70 - 66 * v:.1f}" width="3.4" height="{66 * v:.1f}"/>' for i, v in enumerate(h))
    mark = f'<line x1="{dark_threshold:.1f}" x2="{dark_threshold:.1f}" y1="0" y2="70"/>' if dark_threshold else ""
    foot = f" · vạch đỏ: ngưỡng ảnh tối {vn(dark_threshold, 1)}" if dark_threshold else ""
    return (f'<div class="hist"><h4>{html.escape(title)}</h4><svg viewBox="0 0 256 70" preserveAspectRatio="none" role="img" '
            f'aria-label="{html.escape(title)}">{cols}{mark}</svg><div class="ends"><span>0 (tối)</span>'
            f"<span>trung bình {vn(float(light.mean()), 1)}{foot}</span><span>255 (sáng)</span></div></div>")


def count_chart(counts: list[int]) -> str:
    """Số người theo khung hình. Video dài được gom còn tối đa 300 điểm (lấy trung bình)."""
    if len(counts) < 2:
        return ""
    y = np.array([c.mean() for c in np.array_split(np.array(counts, float), min(len(counts), 300))])
    top = max(float(np.max(counts)), 1.0)
    pts = " ".join(f"{i * 300 / (len(y) - 1):.1f},{58 - 54 * v / top:.1f}" for i, v in enumerate(y))
    return (f'<div class="hist line"><h4>Số người theo thời gian (cao nhất {int(top)})</h4>'
            f'<svg viewBox="0 0 300 60" preserveAspectRatio="none" role="img" aria-label="Số người theo khung hình">'
            f'<polyline points="{pts}"/></svg><div class="ends"><span>khung 1</span><span>khung {len(counts)}</span></div></div>')
