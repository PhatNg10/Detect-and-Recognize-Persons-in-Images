"""Chấm tracking (HOTA, MOTA, IDF1, IDSW) bằng TrackEval, bộ chấm chính thức của MOTChallenge.

Chạy (PowerShell, tại thư mục repo):
    $env:PYTHONIOENCODING = "utf-8"
    python scripts/layer5_evaluate_tracking.py m1_hog_opencv_raw__deepsort

Đọc logs/tracking/<run_name>/data/<sequence>.txt do layer4_track.py tạo, so với gt/gt.txt của MOT17.
Ghi benchmarks/tracking/<run_name>.json, .md và cập nhật benchmarks/tracking/summary.csv.
Cài TrackEval: python -m pip install git+https://github.com/JonathonLuiten/TrackEval.git
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # để import được gói src

from src.layer1_data import mot17  # noqa: E402
from src.utils.paths import BENCHMARK_TRACKING_DIR, TRACKING_LOGS_DIR  # noqa: E402

# TrackEval còn dùng np.float, np.int, np.bool đã bị NumPy >= 1.24 xóa; khai báo lại trước khi import
for _alias, _type in (("float", float), ("int", int), ("bool", bool)):
    if not hasattr(np, _alias):
        setattr(np, _alias, _type)

import trackeval  # noqa: E402

CLASS = "pedestrian"
SUMMARY_FIELDS = ["run_name", "sequence", "HOTA", "MOTA", "IDF1", "IDSW", "fps_total", "det_ms", "track_ms",
                  "unique_ids"]


def evaluate(run_name: str, seq_dirs: list[Path]) -> dict:
    gt_root = seq_dirs[0].parent
    if any(d.parent != gt_root for d in seq_dirs):
        raise ValueError("Các sequence phải nằm chung một thư mục cha trong dataset/mot17/")
    eval_cfg = trackeval.Evaluator.get_default_eval_config()
    eval_cfg.update({"USE_PARALLEL": False, "PRINT_CONFIG": False, "PRINT_RESULTS": False,
                     "PLOT_CURVES": False, "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False,
                     "PRINT_ONLY_COMBINED": False, "TIME_PROGRESS": False})
    ds_cfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    ds_cfg.update({"GT_FOLDER": str(gt_root), "TRACKERS_FOLDER": str(TRACKING_LOGS_DIR),
                   "TRACKERS_TO_EVAL": [run_name], "BENCHMARK": "MOT17", "SPLIT_TO_EVAL": "train",
                   "SKIP_SPLIT_FOL": True, "TRACKER_SUB_FOLDER": "data", "OUTPUT_SUB_FOLDER": "trackeval",
                   "SEQ_INFO": {d.name: None for d in seq_dirs}, "PRINT_CONFIG": False})
    evaluator = trackeval.Evaluator(eval_cfg)
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
    res, msg = evaluator.evaluate([trackeval.datasets.MotChallenge2DBox(ds_cfg)], metrics)
    per_seq = res["MotChallenge2DBox"][run_name]
    if not per_seq:
        raise RuntimeError(f"TrackEval không trả kết quả: {msg}")
    out = {}
    for seq, r in per_seq.items():
        c = r[CLASS]
        out[seq] = {"HOTA": float(np.mean(c["HOTA"]["HOTA"])), "DetA": float(np.mean(c["HOTA"]["DetA"])),
                    "AssA": float(np.mean(c["HOTA"]["AssA"])), "MOTA": float(c["CLEAR"]["MOTA"]),
                    "IDF1": float(c["Identity"]["IDF1"]), "IDSW": int(c["CLEAR"]["IDSW"]),
                    "FP": int(c["CLEAR"]["CLR_FP"]), "FN": int(c["CLEAR"]["CLR_FN"])}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_name", help="tên thư mục trong logs/tracking/")
    args = ap.parse_args()
    run_dir = TRACKING_LOGS_DIR / args.run_name
    summary = yaml.safe_load((run_dir / "summary.yaml").read_text(encoding="utf-8"))
    seq_names = [p.stem for p in sorted((run_dir / "data").glob("*.txt"))]
    seq_dirs = [mot17.find_sequence(n) for n in seq_names]
    for n, d in zip(seq_names, seq_dirs):
        if d.name != n:
            raise ValueError(f"File kết quả {n}.txt không khớp tên thư mục sequence {d.name}")
    scores = evaluate(args.run_name, seq_dirs)
    for seq, m in scores.items():
        m.update({k: summary["sequences"][seq][k] for k in ("fps_total", "det_ms", "track_ms", "unique_ids")}
                 if seq in summary["sequences"] else {})
        print(seq, m)

    BENCHMARK_TRACKING_DIR.mkdir(parents=True, exist_ok=True)
    out = BENCHMARK_TRACKING_DIR / f"{args.run_name}.json"
    out.write_text(json.dumps({"run_name": args.run_name, "detector_run": summary["detector_run"],
                               "threshold": summary["threshold"], "sequences": scores},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [f"# {args.run_name}", "", f"Ngưỡng điểm detector: {summary['threshold']:.5f}", "",
             "| sequence | HOTA | MOTA | IDF1 | IDSW | FP | FN | FPS | detect ms | track ms | số ID |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for seq, m in scores.items():
        speed = (f"{m['fps_total']:.2f} | {m['det_ms']:.0f} | {m['track_ms']:.0f} | {m['unique_ids']}"
                 if "fps_total" in m else "- | - | - | -")  # dòng COMBINED_SEQ không có số đo tốc độ
        lines.append(f"| {seq} | {m['HOTA']:.4f} | {m['MOTA']:.4f} | {m['IDF1']:.4f} | {m['IDSW']} | {m['FP']} | "
                     f"{m['FN']} | {speed} |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary_csv = BENCHMARK_TRACKING_DIR / "summary.csv"
    rows = []
    if summary_csv.exists():
        with summary_csv.open(encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["run_name"] != args.run_name]
    for seq, m in scores.items():
        rows.append({"run_name": args.run_name, "sequence": seq,
                     **{k: (f"{m[k]:.4f}" if isinstance(m.get(k), float) else m.get(k, "-"))
                        for k in SUMMARY_FIELDS[2:]}})
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    print(f"Kết quả: {out}")


if __name__ == "__main__":
    main()
