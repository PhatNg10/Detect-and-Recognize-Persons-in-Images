"""Tạo dataset/widerperson_enhanced/: bản sao dataset/widerperson/ với ảnh tối đã CLAHE trên kênh L.

Ngưỡng tối chỉ tính từ tập train (percentile dark_percentile của độ sáng), áp nguyên cho val và test.
Ảnh không tối và nhãn được copy nguyên byte. dataset/widerperson/ chỉ được đọc.

Chạy:
    PowerShell:  $env:PYTHONIOENCODING = "utf-8"
    python scripts/layer2_enhance_dataset.py configs/layer2_enhance.yaml [--overwrite]
"""
import argparse
import csv
import filecmp
import random
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # để import được gói src

from src.layer1_data.widerperson import SPLITS, imread, imwrite_jpeg  # noqa: E402
from src.layer2_preprocess import enhance as en  # noqa: E402
from src.utils.paths import (REPORTS_DATASET_DIR, WIDERPERSON_DIR,  # noqa: E402
                             WIDERPERSON_ENHANCE_PARAMS, WIDERPERSON_ENHANCED_DIR)

SRC, DST = WIDERPERSON_DIR, WIDERPERSON_ENHANCED_DIR
STATS_PERCENTILES = (0, 5, 12, 50, 100)  # min / p5 / p12 / median / max trong bảng thống kê


def list_images(split: str) -> list[Path]:
    return sorted((SRC / "images" / split).glob("*.jpg"))


def measure(images: dict[str, list[Path]]) -> dict[tuple[str, str], float]:
    """Độ sáng mọi ảnh gốc, khóa (split, tên file)."""
    out = {}
    for split in SPLITS:
        for k, p in enumerate(images[split], 1):
            out[(split, p.name)] = en.brightness(imread(p))
            if k % 1000 == 0 or k == len(images[split]):
                print(f"[đo độ sáng {split}] {k}/{len(images[split])}", flush=True)
    return out


def build(images, bright, params, cfg) -> dict[tuple[str, str], float]:
    """Ghi ảnh, nhãn, data.yaml. Trả về độ sáng sau enhance của các ảnh tối."""
    after = {}
    for split in SPLITS:
        (DST / "images" / split).mkdir(parents=True, exist_ok=True)
        (DST / "labels" / split).mkdir(parents=True, exist_ok=True)
        for k, p in enumerate(images[split], 1):
            dst = DST / "images" / split / p.name
            if bright[(split, p.name)] <= params["threshold"]:
                img = imread(p)
                out = en.clahe_l(img, params["clip_limit"], params["tile"])
                imwrite_jpeg(dst, out, cfg["jpeg_quality"])
                after[(split, p.name)] = en.brightness(out)
            else:
                shutil.copyfile(p, dst)
            lab = p.with_suffix(".txt").name
            shutil.copyfile(SRC / "labels" / split / lab, DST / "labels" / split / lab)
            if k % 1000 == 0 or k == len(images[split]):
                print(f"[ghi {split}] {k}/{len(images[split])}", flush=True)
    shutil.copyfile(SRC / "data.yaml", DST / "data.yaml")
    return after


def self_check(images, bright, threshold) -> list[str]:
    lines, ok = [], True
    for split in SPLITS:
        n_src_img = len(images[split])
        n_src_lab = len(list((SRC / "labels" / split).glob("*.txt")))
        n_img = len(list((DST / "images" / split).glob("*.jpg")))
        n_lab = len(list((DST / "labels" / split).glob("*.txt")))
        lab_names = [p.name for p in (SRC / "labels" / split).glob("*.txt")]
        _, lab_diff, lab_err = filecmp.cmpfiles(SRC / "labels" / split, DST / "labels" / split, lab_names, shallow=False)
        keep = [p.name for p in images[split] if bright[(split, p.name)] > threshold]
        _, img_diff, img_err = filecmp.cmpfiles(SRC / "images" / split, DST / "images" / split, keep, shallow=False)
        dark = [p.name for p in images[split] if bright[(split, p.name)] <= threshold]
        bad_dark = [n for n in dark
                    if imread(DST / "images" / split / n).shape != imread(SRC / "images" / split / n).shape]
        s_ok = (n_img == n_src_img and n_lab == n_src_lab and not lab_diff and not lab_err
                and not img_diff and not img_err and not bad_dark)
        ok &= s_ok
        lines.append(f"{split}: ảnh {n_img}/{n_src_img}, nhãn {n_lab}/{n_src_lab}; "
                     f"nhãn khác byte {len(lab_diff) + len(lab_err)}; "
                     f"ảnh không tối khác byte {len(img_diff) + len(img_err)}/{len(keep)}; "
                     f"ảnh tối sai kích thước {len(bad_dark)}/{len(dark)} -> {'OK' if s_ok else 'LỖI'}")
    yaml_ok = filecmp.cmp(SRC / "data.yaml", DST / "data.yaml", shallow=False)
    ok &= yaml_ok
    lines.append(f"data.yaml giống byte bản gốc: {'OK' if yaml_ok else 'LỖI'}")
    lines.append(f"Tổng: {'ĐẠT' if ok else 'KHÔNG ĐẠT'}")
    return lines


def write_index(images, bright, threshold) -> Path:
    path = DST / "enhance_index.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["file", "split", "brightness", "is_dark"])
        for split in SPLITS:
            for p in images[split]:
                b = bright[(split, p.name)]
                wr.writerow([p.name, split, f"{b:.3f}", str(b <= threshold).lower()])
    return path


def write_stats(images, bright, after, params, check) -> Path:
    REPORTS_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    thr = params["threshold"]
    md = ["# Enhance có điều kiện trên WIDER Person (tầng 2)", "",
          "Độ sáng = trung bình kênh L của LAB, thang 0-255. "
          f"Ngưỡng tối = percentile {params['dark_percentile']} độ sáng tập train = **{thr:.3f}**; "
          "ảnh có độ sáng <= ngưỡng là ảnh tối. Ngưỡng chỉ tính từ train, áp nguyên cho val và test.", "",
          f"Ảnh tối: CLAHE trên kênh L (clipLimit {params['clip_limit']}, tile {params['tile']}x{params['tile']}), "
          "ghi JPEG. Ảnh không tối và nhãn: copy nguyên byte.", "",
          "## Phân bố độ sáng ảnh gốc", "",
          "| split | số ảnh | min | p5 | p12 | median | max |", "|---|---|---|---|---|---|---|"]
    for split in SPLITS:
        b = np.array([bright[(split, p.name)] for p in images[split]])
        q = np.percentile(b, STATS_PERCENTILES)
        md.append(f"| {split} | {len(b)} | " + " | ".join(f"{v:.1f}" for v in q) + " |")
    md += ["", "## Ảnh tối theo tập", "",
           "Ảnh tối của test là tập con để đo riêng hiệu quả enhance ở tầng 5.", "",
           "| split | ảnh tối | % | độ sáng trung vị ảnh tối trước | sau CLAHE |", "|---|---|---|---|---|"]
    for split in SPLITS:
        b = [bright[(split, p.name)] for p in images[split]]
        d = [x for x in b if x <= thr]
        a = [v for (s, _), v in after.items() if s == split]
        md.append(f"| {split} | {len(d)} | {len(d) / len(b):.1%} | "
                  f"{np.median(d) if d else float('nan'):.1f} | {np.median(a) if a else float('nan'):.1f} |")
    md += ["", "## Tự kiểm tra", ""] + [f"- {line}" for line in check]
    path = REPORTS_DATASET_DIR / "widerperson_enhance_stats.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return path


def _label(img, text):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(img, (6, 6), (16 + tw, 18 + th), (0, 0, 0), -1)
    cv2.putText(img, text, (11, 12 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def write_samples(images, bright, after, params, cfg) -> list[Path]:
    out_dir = REPORTS_DATASET_DIR / "enhance_samples"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    dark = sorted((n for (s, n) in after if s == "train"), key=lambda n: -bright[("train", n)])
    near = dark[:cfg["n_near_threshold"]]
    rest = random.Random(cfg["seed"]).sample(dark[len(near):], min(cfg["n_samples"] - len(near), len(dark) - len(near)))
    picks = [("near", n) for n in near] + [("rand", n) for n in sorted(rest, key=lambda n: bright[("train", n)])]
    h = cfg["sample_height"]
    paths = []
    for k, (tag, name) in enumerate(picks, 1):
        halves = []
        for path, text in ((SRC / "images" / "train" / name, f"truoc  L={bright[('train', name)]:.1f}"),
                           (DST / "images" / "train" / name, f"sau CLAHE  L={after[('train', name)]:.1f}")):
            img = imread(path)
            img = cv2.resize(img, (round(img.shape[1] * h / img.shape[0]), h), interpolation=cv2.INTER_AREA)
            halves.append(_label(img, text))
        p = out_dir / f"{k:02d}_{tag}_{Path(name).stem}.jpg"
        imwrite_jpeg(p, cv2.hconcat(halves), cfg["jpeg_quality"])
        paths.append(p)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path, help="file YAML tham số")
    ap.add_argument("--overwrite", action="store_true", help="xóa dataset/widerperson_enhanced cũ rồi tạo lại")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    if DST.exists() and any(DST.iterdir()):
        if not args.overwrite:
            raise FileExistsError(f"{DST} đã có dữ liệu; thêm --overwrite để ghi đè")
        shutil.rmtree(DST)
    DST.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    images = {s: list_images(s) for s in SPLITS}
    bright = measure(images)
    train_b = [bright[("train", p.name)] for p in images["train"]]
    params = {"threshold": round(float(np.percentile(train_b, cfg["dark_percentile"])), 3),
              "dark_percentile": cfg["dark_percentile"], "clip_limit": cfg["clip_limit"], "tile": cfg["tile"]}
    en.save_params(WIDERPERSON_ENHANCE_PARAMS, params)
    print(f"Ngưỡng tối (p{cfg['dark_percentile']} train): {params['threshold']}")

    after = build(images, bright, params, cfg)
    index = write_index(images, bright, params["threshold"])
    check = self_check(images, bright, params["threshold"])
    stats = write_stats(images, bright, after, params, check)
    samples = write_samples(images, bright, after, params, cfg)

    print(f"Xong trong {time.time() - t0:.0f} s")
    print("Tự kiểm tra:")
    for line in check:
        print("  " + line)
    print(f"Dataset: {DST}\nTham số: {WIDERPERSON_ENHANCE_PARAMS}\nIndex: {index}\nThống kê: {stats}")
    print(f"Ảnh mẫu: {samples[0].parent} ({len(samples)} ảnh)")


if __name__ == "__main__":
    main()
