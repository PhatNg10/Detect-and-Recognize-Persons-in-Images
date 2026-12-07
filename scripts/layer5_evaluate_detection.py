"""Chấm điểm một lần chạy detector từ file dự đoán trong logs/predictions/<run_name>/.

Chạy (PowerShell, tại thư mục repo):
    $env:PYTHONIOENCODING = "utf-8"
    python scripts/layer5_evaluate_detection.py m1_hog_opencv_raw configs/eval_detection.yaml

Các bước:
1. Chọn ngưỡng điểm cho F1 cao nhất trên val (IoU iou_main). Ngưỡng này dùng cho đếm người, tracking và app.
2. Trên test: AP50, AP50_95, recall, MR^-2 cho toàn bộ ảnh, ảnh tối, ảnh có người bị che, người nhỏ/vừa/lớn;
   precision/recall/F1 tại ngưỡng; MAE đếm người; thời gian predict.
Ghi benchmarks/detection/<run_name>.json, .md và cập nhật một dòng trong benchmarks/detection/summary.csv.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # để import được gói src

from src.layer1_data.yolo_labels import ground_truth, read_index  # noqa: E402
from src.layer5_evaluation import detection_metrics as dm  # noqa: E402
from src.layer5_evaluation import predictions as pr  # noqa: E402
from src.utils.paths import BENCHMARK_DETECTION_DIR, WIDERPERSON_ENHANCED_DIR  # noqa: E402

OCCLUDED_COLUMN = "n_orig_c3_partially-visible"  # cột của index.csv tầng 1: số box lớp 3 gốc
SUMMARY_FIELDS = ["run_name", "model", "enhance", "threshold", "AP50", "AP50_95", "recall", "MR2",
                  "AP50_dark", "AP50_occluded", "AP50_small", "AP50_medium", "AP50_large",
                  "count_MAE", "ms_per_image", "fps", "on_kaggle"]


def image_groups(test_ids: list[str]) -> dict[str, list[str]]:
    groups = {"all": test_ids}
    test = set(test_ids)
    groups["occluded"] = [r["image_id"] for r in read_index()
                          if r["image_id"] in test and int(r[OCCLUDED_COLUMN]) > 0]
    enh_index = WIDERPERSON_ENHANCED_DIR / "enhance_index.csv"
    if enh_index.exists():
        with enh_index.open(encoding="utf-8") as f:
            groups["dark"] = [Path(r["file"]).stem for r in csv.DictReader(f)
                              if r["split"] == "test" and r["is_dark"] == "true" and Path(r["file"]).stem in test]
    else:
        print(f"Không thấy {enh_index}: bỏ qua nhóm ảnh tối")
    return groups


def fmt(v) -> str:
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.4f}" if isinstance(v, float) else str(v)


def write_markdown(path: Path, res: dict) -> None:
    lines = [f"# {res['run_name']}", "",
             f"- Mô hình: {res['model']}, enhance: {res['enhance']}, checkpoint: {res['checkpoint']}",
             f"- Ngưỡng điểm (F1 tốt nhất trên val): {res['threshold']['threshold']:.5f} "
             f"(val F1 {res['threshold']['f1']:.4f})",
             f"- Tốc độ: {res['speed']['ms_mean']:.1f} ms/ảnh (trung vị {res['speed']['ms_median']:.1f}), "
             f"{res['speed']['fps']:.2f} FPS, máy: {res['machine']['platform']}, Kaggle: {res['machine']['on_kaggle']}",
             "", "| nhóm | số ảnh | số box thật | AP50 | AP50_95 | recall | MR^-2 |", "|---|---|---|---|---|---|---|"]
    for g, m in res["groups"].items():
        lines.append(f"| {g} | {m['n_images']} | {m['n_gt']} | {fmt(m['AP50'])} | {fmt(m['AP50_95'])} | "
                     f"{fmt(m['recall'])} | {fmt(m['MR2'])} |")
    t, c = res["test_at_threshold"], res["count"]
    lines += ["", f"Tại ngưỡng trên test: precision {t['precision']:.4f}, recall {t['recall']:.4f}, F1 {t['f1']:.4f}",
              f"Đếm người trên test: MAE {c['MAE']:.2f} (trung bình thật {c['mean_gt_count']:.2f}, "
              f"dự đoán {c['mean_pred_count']:.2f} người/ảnh)", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def update_summary(path: Path, row: dict) -> None:
    rows = []
    if path.exists():
        with path.open(encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["run_name"] != row["run_name"]]
    rows.append(row)
    with path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        wr.writeheader()
        wr.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_name", help="tên thư mục trong logs/predictions/")
    ap.add_argument("eval_config", type=Path)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.eval_config.read_text(encoding="utf-8"))
    meta = pr.read_meta(args.run_name)

    val_pred, _ = pr.read_split(args.run_name, "val")
    val_gt = ground_truth("val")
    val_ids = list(val_pred)
    s, t, n = dm.accumulate(val_pred, val_gt, val_ids, cfg["iou_main"])
    thr = dm.best_f1_threshold(s, t, n)
    print(f"Ngưỡng F1 tốt nhất trên val ({len(val_ids)} ảnh): {thr}")

    test_pred, test_ms = pr.read_split(args.run_name, "test")
    test_gt = ground_truth("test")
    test_ids = list(test_pred)
    groups = {}
    for g, ids in image_groups(test_ids).items():
        groups[g] = dm.subset_metrics(test_pred, test_gt, ids, cfg)
        print(g, groups[g])
    a_s, a_m = cfg["size_small"] ** 2, cfg["size_medium"] ** 2
    for g, rng in (("small", (0, a_s)), ("medium", (a_s, a_m)), ("large", (a_m, float("inf")))):
        groups[g] = dm.subset_metrics(test_pred, test_gt, test_ids, cfg, rng)
        print(g, groups[g])

    s, t, n = dm.accumulate(test_pred, test_gt, test_ids, cfg["iou_main"])
    at_thr = dm.prf_at(s, t, n, thr["threshold"])
    count = dm.count_mae(test_pred, test_gt, test_ids, thr["threshold"])
    ms = np.array(list(test_ms.values()))
    speed = {"ms_mean": float(ms.mean()), "ms_median": float(np.median(ms)), "fps": float(1000 / ms.mean())}

    res = {"run_name": args.run_name, "model": meta["model"], "enhance": meta["enhance"],
           "checkpoint": meta["checkpoint"], "eval_config": cfg, "threshold": thr, "groups": groups,
           "test_at_threshold": at_thr, "count": count, "speed": speed, "machine": meta["machine"]}
    BENCHMARK_DETECTION_DIR.mkdir(parents=True, exist_ok=True)
    out = BENCHMARK_DETECTION_DIR / f"{args.run_name}.json"
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(out.with_suffix(".md"), res)
    update_summary(BENCHMARK_DETECTION_DIR / "summary.csv", {
        "run_name": args.run_name, "model": meta["model"], "enhance": meta["enhance"],
        "threshold": f"{thr['threshold']:.5f}",
        **{k: fmt(groups["all"][k]) for k in ("AP50", "AP50_95", "recall", "MR2")},
        **{f"AP50_{g}": fmt(groups[g]["AP50"]) if g in groups else "-"
           for g in ("dark", "occluded", "small", "medium", "large")},
        "count_MAE": f"{count['MAE']:.3f}", "ms_per_image": f"{speed['ms_mean']:.1f}",
        "fps": f"{speed['fps']:.2f}", "on_kaggle": meta["machine"]["on_kaggle"]})
    print(f"Kết quả: {out} và {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
