"""Đọc WIDER Person gốc, làm sạch nhãn, chia lại tập và ghi ra format YOLO 1 lớp `person`.

Định dạng nguồn: Annotations/<id>.jpg.txt, dòng đầu là N, mỗi dòng sau `class x1 y1 x2 y2` (pixel).
Lớp gốc: 1 pedestrian, 2 rider, 3 partially-visible, 4 ignore, 5 crowd.
"""
import csv
import math
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

from src.utils.paths import REPORTS_DATASET_DIR, WIDERPERSON_DIR

CLASS_NAMES = {1: "pedestrian", 2: "rider", 3: "partially-visible", 4: "ignore", 5: "crowd"}
PERSON_CLASSES = (1, 2, 3)
GREY_CLASSES = (4, 5)
SPLITS = ("train", "val", "test")
DROP_REASONS = ("degenerate", "duplicate", "masked")
# Màu BGR khi vẽ ảnh minh họa
CLASS_COLORS = {1: (0, 200, 0), 2: (255, 128, 0), 3: (0, 220, 255), 4: (0, 0, 255), 5: (255, 0, 255)}
PERSON_COLOR = (0, 200, 0)


# ---------------------------------------------------------------- đọc nguồn
def read_id_list(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_annotation(path: Path) -> list[tuple[int, float, float, float, float]]:
    lines = [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    n = int(lines[0][0])
    rows = [(int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4])) for r in lines[1:]]
    if len(rows) != n:
        raise ValueError(f"{path.name}: dòng đầu ghi {n} box nhưng có {len(rows)} dòng")
    return rows


def imread(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Không đọc được ảnh {path}")
    return img


def imwrite_jpeg(path: Path, img: np.ndarray, quality: int) -> None:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise IOError(f"Không mã hóa được {path}")
    buf.tofile(str(path))


def make_splits(src: Path, seed: int, val_size: int) -> dict[str, list[tuple[str, str]]]:
    """Trả về {split_mới: [(image_id, split_gốc), ...]}. test.txt gốc không có nhãn nên bỏ qua."""
    train_ids = sorted(read_id_list(src / "train.txt"))
    val_ids = sorted(read_id_list(src / "val.txt"))
    random.Random(seed).shuffle(train_ids)
    return {
        "train": [(i, "train") for i in sorted(train_ids[val_size:])],
        "val": [(i, "train") for i in sorted(train_ids[:val_size])],
        "test": [(i, "val") for i in val_ids],
    }


# ---------------------------------------------------------------- xử lý một ảnh
def int_region(x1, y1, x2, y2):
    """Vùng pixel phủ box (làm tròn ra ngoài)."""
    return math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)


def process_image(img_id: str, src: Path, cfg: dict):
    """Làm sạch nhãn một ảnh. Trả về (ảnh gốc, ảnh đã tô xám hoặc None, box person, bản ghi thống kê)."""
    img = imread(src / "Images" / f"{img_id}.jpg")
    h, w = img.shape[:2]
    raw = read_annotation(src / "Annotations" / f"{img_id}.jpg.txt")

    rec = {"w": w, "h": h, "raw": {c: 0 for c in CLASS_NAMES}, "drop": {r: 0 for r in DROP_REASONS},
           "clamped": 0}
    for cls, *_ in raw:
        rec["raw"][cls] += 1

    # 1) bỏ box trùng y hệt (cùng lớp, cùng tọa độ gốc)
    seen, unique = set(), []
    for box in raw:
        if box in seen:
            rec["drop"]["duplicate"] += 1
            continue
        seen.add(box)
        unique.append(box)

    # 2) kẹp box vào trong ảnh, 3) bỏ box suy biến
    boxes = []
    for cls, x1, y1, x2, y2 in unique:
        cx1, cy1 = min(max(x1, 0.0), w), min(max(y1, 0.0), h)
        cx2, cy2 = min(max(x2, 0.0), w), min(max(y2, 0.0), h)
        if (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2):
            rec["clamped"] += 1
        if cx2 - cx1 <= cfg["min_box_side"] or cy2 - cy1 <= cfg["min_box_side"]:
            rec["drop"]["degenerate"] += 1
            continue
        boxes.append((cls, cx1, cy1, cx2, cy2))

    # 4) tô xám vùng ignore/crowd rồi bỏ nhãn đó
    grey = [b for b in boxes if b[0] in GREY_CLASSES]
    full_mask = np.zeros((h, w), dtype=bool)  # hợp các box lớp 4-5, dùng cho mode full và để thống kê
    for _, *xyxy in grey:
        xa, ya, xb, yb = int_region(*xyxy)
        full_mask[ya:yb, xa:xb] = True
    mode = cfg["mask_mode"]
    if mode == "full":
        mask = full_mask
    elif mode == "keep_persons":
        mask = grey_mask_keep_persons(boxes, h, w)
    else:
        raise ValueError(f"mask_mode không hợp lệ: {mode!r} (chỉ nhận keep_persons | full)")
    rec["grey_boxes"] = len(grey)
    rec["has_grey"] = bool(mask.any())
    rec["grey_frac"] = float(mask.mean())

    # 5) box person nằm phần lớn trong hợp box lớp 4-5: mode full thì bỏ, mode keep_persons thì giữ
    persons = []
    rec["persons_in_grey"] = 0
    for cls, *xyxy in boxes:
        if cls not in PERSON_CLASSES:
            continue
        xa, ya, xb, yb = int_region(*xyxy)
        frac = float(full_mask[ya:yb, xa:xb].mean()) if grey else 0.0
        if frac > cfg["masked_overlap_max"]:
            rec["persons_in_grey"] += 1
            if mode == "full":
                rec["drop"]["masked"] += 1
                continue
        persons.append(tuple(xyxy))
    rec["n_person"] = len(persons)

    out = None
    if rec["has_grey"]:
        out = img.copy()
        out[mask] = cfg["fill_gray"]
    return img, out, persons, rec


def grey_mask_keep_persons(boxes, h: int, w: int) -> np.ndarray:
    """Cách b (mask_mode=keep_persons): vùng cần tô = box lớp 4-5 trừ đi mọi box người lớp 1-3.

    boxes: [(cls, x1, y1, x2, y2), ...] đã làm sạch. Không box người nào bị bỏ.
    """
    grey = np.zeros((h, w), dtype=bool)
    person = np.zeros((h, w), dtype=bool)
    for cls, *xyxy in boxes:
        xa, ya, xb, yb = int_region(*xyxy)
        if cls in GREY_CLASSES:
            grey[ya:yb, xa:xb] = True
        elif cls in PERSON_CLASSES:
            person[ya:yb, xa:xb] = True
    return grey & ~person


def yolo_lines(persons, w: int, h: int, decimals: int) -> list[str]:
    lines = []
    for x1, y1, x2, y2 in persons:
        vals = ((x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h)
        lines.append("0 " + " ".join(f"{v:.{decimals}f}" for v in vals))
    return lines


# ---------------------------------------------------------------- chạy toàn bộ
def prepare(src: Path, cfg: dict, overwrite: bool) -> list[dict]:
    out_dir = WIDERPERSON_DIR
    if out_dir.exists() and any(out_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{out_dir} đã có dữ liệu; thêm --overwrite để ghi đè")
        shutil.rmtree(out_dir)
    for split in SPLITS:
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    splits = make_splits(src, cfg["seed"], cfg["val_size"])
    records = []
    for split in SPLITS:
        items = splits[split]
        for k, (img_id, orig) in enumerate(items, 1):
            img, out, persons, rec = process_image(img_id, src, cfg)
            dst_img = out_dir / "images" / split / f"{img_id}.jpg"
            if out is None:
                shutil.copyfile(src / "Images" / f"{img_id}.jpg", dst_img)
            else:
                imwrite_jpeg(dst_img, out, cfg["jpeg_quality"])
            lines = yolo_lines(persons, rec["w"], rec["h"], cfg["label_decimals"])
            (out_dir / "labels" / split / f"{img_id}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8", newline="\n")
            rec.update(id=img_id, split=split, orig=orig,
                       box_wh=[(x2 - x1, y2 - y1) for x1, y1, x2, y2 in persons])
            records.append(rec)
            if k % 500 == 0 or k == len(items):
                print(f"[{split}] {k}/{len(items)}", flush=True)

    write_data_yaml(out_dir)
    write_index(out_dir / "index.csv", records)
    return records


def write_data_yaml(out_dir: Path) -> None:
    # Không ghi khóa `path`: Ultralytics khi đó lấy thư mục chứa data.yaml làm gốc,
    # nên train/val/test dưới đây là tương đối tới chính thư mục này.
    (out_dir / "data.yaml").write_text(
        "# WIDER Person, format YOLO, 1 lớp. Đường dẫn tương đối tới thư mục chứa file này.\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 1\n"
        "names: [person]\n", encoding="utf-8", newline="\n")


def write_index(path: Path, records: list[dict]) -> None:
    header = (["image_id", "split", "orig_split", "width", "height"]
              + [f"n_orig_c{c}_{CLASS_NAMES[c]}" for c in CLASS_NAMES]
              + ["n_person_out"] + [f"drop_{r}" for r in DROP_REASONS] + ["has_grey"])
    with path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(header)
        for r in records:
            wr.writerow([r["id"], r["split"], r["orig"], r["w"], r["h"]]
                        + [r["raw"][c] for c in CLASS_NAMES]
                        + [r["n_person"]] + [r["drop"][d] for d in DROP_REASONS]
                        + [str(r["has_grey"]).lower()])


# ---------------------------------------------------------------- thống kê
def write_stats(records: list[dict], cfg: dict, src: Path) -> Path:
    REPORTS_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    groups = {s: [r for r in records if r["split"] == s] for s in SPLITS}
    groups["all"] = records
    small = cfg["small_box_side"] ** 2
    rows_csv = []
    md = ["# Thống kê WIDER Person sau khi chuyển sang format YOLO", "",
          f"Nguồn: thư mục WIDER Person gốc (train 8000 + val 1000 có nhãn; test gốc không có nhãn, bỏ qua). "
          f"Seed chia tập: {cfg['seed']}. Lớp đầu ra: 1 lớp `person` (gộp lớp 1, 2, 3).", "",
          f"Cách tô vùng ignore/crowd: `mask_mode: {cfg['mask_mode']}` "
          + ("(tô box lớp 4, 5 trừ phần nằm trong box người lớp 1-3; không bỏ box người nào vì bị che)."
             if cfg["mask_mode"] == "keep_persons" else "(tô cả box lớp 4, 5)."), "",
          "Chia tập: val gốc (1000) thành test; train gốc (8000) xáo theo seed, "
          f"{cfg['val_size']} ảnh thành val, phần còn lại thành train.", ""]

    def add(split, metric, value):
        rows_csv.append((split, metric, value))
        return value

    # Số ảnh, số box person
    md += ["## Số ảnh và số box person", "",
           "| split | nguồn gốc | số ảnh | ảnh có vùng xám | % diện tích tô TB (ảnh có vùng xám) "
           "| ảnh không còn person | box person | TB/ảnh | trung vị/ảnh | max/ảnh |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for s, rs in groups.items():
        n = np.array([r["n_person"] for r in rs])
        orig = ", ".join(sorted({r["orig"] for r in rs}))
        md.append(f"| {s} | {orig} | {add(s, 'images', len(rs))} | "
                  f"{add(s, 'images_with_grey', sum(r['has_grey'] for r in rs))} | "
                  f"{add(s, 'grey_area_frac_mean', round(float(np.mean([r['grey_frac'] for r in rs if r['has_grey']] or [0])), 4)):.2%} | "
                  f"{add(s, 'images_no_person', int((n == 0).sum()))} | {add(s, 'person_boxes', int(n.sum()))} | "
                  f"{add(s, 'persons_per_image_mean', round(float(n.mean()), 2))} | "
                  f"{add(s, 'persons_per_image_median', float(np.median(n)))} | "
                  f"{add(s, 'persons_per_image_max', int(n.max()))} |")

    # Nhãn gốc
    md += ["", "## Số box gốc theo lớp (trước xử lý)", "",
           "| split | " + " | ".join(f"{c} {CLASS_NAMES[c]}" for c in CLASS_NAMES) + " |",
           "|---|" + "---|" * len(CLASS_NAMES)]
    for s, rs in groups.items():
        md.append(f"| {s} | " + " | ".join(
            str(add(s, f"orig_c{c}_{CLASS_NAMES[c]}", sum(r['raw'][c] for r in rs))) for c in CLASS_NAMES) + " |")

    # Box bị bỏ
    md += ["", "## Box bị bỏ hoặc biến đổi", "",
           "- duplicate: trùng y hệt lớp và tọa độ với box khác trong cùng ảnh.",
           f"- degenerate: sau khi kẹp vào ảnh còn rộng hoặc cao <= {cfg['min_box_side']} px.",
           (f"- masked: box person có > {cfg['masked_overlap_max']:.0%} diện tích nằm trong hợp box lớp 4, 5."
            if cfg["mask_mode"] == "full" else
            f"- masked: không áp dụng ở mode keep_persons (luôn 0). Số box person có > "
            f"{cfg['masked_overlap_max']:.0%} diện tích nằm trong hợp box lớp 4, 5 nhưng vẫn giữ: cột `person trong box 4-5 (giữ)`."),
           "- ignore/crowd -> vùng xám: box lớp 4, 5 hợp lệ, được tô xám lên ảnh rồi bỏ nhãn.",
           "- clamped: box có tọa độ vượt biên ảnh, đã kẹp lại (không bị bỏ vì lý do này).", "",
           "| split | " + " | ".join(DROP_REASONS) + " | ignore/crowd -> vùng xám | clamped | person trong box 4-5 (giữ) |",
           "|---|---|---|---|---|---|---|"]
    for s, rs in groups.items():
        cells = [add(s, f"drop_{d}", sum(r["drop"][d] for r in rs)) for d in DROP_REASONS]
        cells.append(add(s, "grey_boxes_painted", sum(r["grey_boxes"] for r in rs)))
        cells.append(add(s, "boxes_clamped", sum(r["clamped"] for r in rs)))
        cells.append(add(s, "persons_in_grey_kept",
                         sum(r["persons_in_grey"] for r in rs) if cfg["mask_mode"] == "keep_persons" else 0))
        md.append(f"| {s} | " + " | ".join(map(str, cells)) + " |")

    # Kích thước ảnh
    buckets = [(0, 640), (641, 1024), (1025, 2048), (2049, 10 ** 9)]
    bnames = ["<=640", "641-1024", "1025-2048", ">2048"]
    md += ["", "## Kích thước ảnh (pixel)", "",
           "| split | rộng min / trung vị / max | cao min / trung vị / max | "
           + " | ".join(f"cạnh dài {b}" for b in bnames) + " |",
           "|---|---|---|" + "---|" * len(bnames)]
    for s, rs in groups.items():
        W = np.array([r["w"] for r in rs]); H = np.array([r["h"] for r in rs]); L = np.maximum(W, H)
        add(s, "width_median", float(np.median(W))); add(s, "height_median", float(np.median(H)))
        cnt = [add(s, f"long_side_{n}", int(((L >= lo) & (L <= hi)).sum())) for (lo, hi), n in zip(buckets, bnames)]
        md.append(f"| {s} | {W.min()} / {np.median(W):.0f} / {W.max()} | {H.min()} / {np.median(H):.0f} / {H.max()} | "
                  + " | ".join(map(str, cnt)) + " |")

    # Kích thước box person
    side = cfg["small_box_side"]
    md += ["", "## Kích thước box person (pixel, trên ảnh gốc)", "",
           f"Nhỏ: diện tích < {side}x{side}; vừa: < 96x96; lớn: còn lại (quy ước COCO).", "",
           f"| split | box | nhỏ | vừa | lớn | cao < {side} px | cao p10 / p50 / p90 | rộng p50 |",
           "|---|---|---|---|---|---|---|---|"]
    for s, rs in groups.items():
        wh = np.array([b for r in rs for b in r["box_wh"]], dtype=float).reshape(-1, 2)
        area = wh[:, 0] * wh[:, 1]
        n = len(wh)
        p_small = add(s, "box_small_frac", round(float((area < small).mean()), 4))
        p_med = add(s, "box_medium_frac", round(float(((area >= small) & (area < 96 ** 2)).mean()), 4))
        p_large = add(s, "box_large_frac", round(float((area >= 96 ** 2).mean()), 4))
        p_lowh = add(s, "box_height_lt_small_frac", round(float((wh[:, 1] < side).mean()), 4))
        hp = np.percentile(wh[:, 1], [10, 50, 90])
        add(s, "box_height_p50", float(hp[1]))
        md.append(f"| {s} | {n} | {p_small:.1%} | {p_med:.1%} | {p_large:.1%} | {p_lowh:.1%} | "
                  f"{hp[0]:.0f} / {hp[1]:.0f} / {hp[2]:.0f} | {np.median(wh[:, 0]):.0f} |")

    md_path = REPORTS_DATASET_DIR / "widerperson_stats.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    with (REPORTS_DATASET_DIR / "widerperson_stats.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["split", "metric", "value"])
        wr.writerows(rows_csv)
    return md_path


# ---------------------------------------------------------------- ảnh minh họa
def _draw(img, boxes, colors, legend, max_side):
    img = img.copy()
    t = max(1, round(max(img.shape[:2]) / 500))
    for (x1, y1, x2, y2), col in zip(boxes, colors):
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), col, t)
    scale = min(1.0, max_side / max(img.shape[:2]))
    if scale < 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    y = 8
    for text, col in legend:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (6, y), (14 + tw, y + th + 10), (0, 0, 0), -1)
        cv2.putText(img, text, (10, y + th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
        y += th + 14
    return img


def write_samples(records: list[dict], src: Path, cfg: dict) -> list[Path]:
    out_dir = REPORTS_DATASET_DIR / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    chosen, picks = set(), []
    criteria = [("grey", lambda r: r["grey_frac"]),            # vùng ignore/crowd lớn nhất
                ("crowded", lambda r: r["n_person"]),          # đông người nhất
                ("masked", lambda r: r["persons_in_grey"])]    # nhiều box person nằm trong box 4-5 nhất
    for name, key in criteria:
        r = max((r for r in records if r["id"] not in chosen), key=key)
        chosen.add(r["id"])
        picks.append((name, r))

    paths = []
    for k, (name, r) in enumerate(picks, 1):
        raw = read_annotation(src / "Annotations" / f"{r['id']}.jpg.txt")
        before = _draw(imread(src / "Images" / f"{r['id']}.jpg"), [b[1:] for b in raw],
                       [CLASS_COLORS[b[0]] for b in raw],
                       [(f"goc {r['id']}: {len(raw)} box", (255, 255, 255))]
                       + [(f"{c} {CLASS_NAMES[c]}: {r['raw'][c]}", CLASS_COLORS[c]) for c in CLASS_NAMES],
                       cfg["sample_max_side"])
        lab = (WIDERPERSON_DIR / "labels" / r["split"] / f"{r['id']}.txt").read_text(encoding="utf-8").split("\n")
        after_img = imread(WIDERPERSON_DIR / "images" / r["split"] / f"{r['id']}.jpg")
        H, W = after_img.shape[:2]
        boxes = []
        for line in filter(None, lab):
            _, cx, cy, bw, bh = map(float, line.split())
            boxes.append(((cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H))
        d = r["drop"]
        after = _draw(after_img, boxes, [PERSON_COLOR] * len(boxes),
                      [(f"sau xu ly ({r['split']}): {len(boxes)} person", PERSON_COLOR),
                       (f"bo: masked {d['masked']}, dup {d['duplicate']}, degen {d['degenerate']}; "
                        f"person trong box 4-5: {r['persons_in_grey']}",
                        (255, 255, 255))],
                      cfg["sample_max_side"])
        for tag, im in (("before", before), ("after", after)):
            p = out_dir / f"{k}_{name}_{r['id']}_{tag}.jpg"
            imwrite_jpeg(p, im, cfg["jpeg_quality"])
            paths.append(p)
    return paths
