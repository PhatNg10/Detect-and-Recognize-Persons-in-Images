"""Detector + DeepSORT trên các sequence MOT17 (để chấm điểm) hoặc trên một video bất kỳ (để demo).

Chạy (PowerShell, tại thư mục repo):
    $env:PYTHONIOENCODING = "utf-8"
    M1: python scripts/layer4_track.py configs/run_track.yaml configs/deepsort.yaml --config configs/m1_hog_opencv.yaml
    M2: python scripts/layer4_track.py configs/run_track.yaml configs/deepsort.yaml --checkpoint checkpoints/m2_hog_svm_raw_<thời gian>
    M3: --config configs/m3_rtdetr.yaml (pretrained COCO) hoặc --checkpoint checkpoints/m3_rtdetr_<...>
    Video riêng: thêm --video <đường dẫn video> (bỏ qua danh sách sequences trong config, không chấm điểm)

Phải chạy layer5_evaluate_detection.py cho detector đó trước: ngưỡng điểm lấy từ
benchmarks/detection/<run_name>.json (ngưỡng F1 tốt nhất trên val).

Kết quả trong logs/tracking/<run_name>__deepsort/:
    data/<sequence>.txt   định dạng MOTChallenge: frame,id,x,y,w,h,conf,-1,-1,-1 (để TrackEval chấm)
    <sequence>_A.csv      log điểm A, sau detector: frame, n_det, enhance_ms, det_ms
    <sequence>_B.csv      log điểm B, sau tracker: frame, n_tracks, n_unique_ids, track_ms
    summary.yaml          số khung, thời gian trung bình từng khâu, FPS, số người khác nhau
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # để import được gói src

from src.layer1_data import mot17  # noqa: E402
from src.layer2_preprocess import enhance as en  # noqa: E402
from src.layer3_detectors.registry import load_detector  # noqa: E402
from src.layer4_postprocess.counting import UniqueIdCounter, filter_above  # noqa: E402
from src.layer4_postprocess.tracking import DeepSortTracker  # noqa: E402
from src.utils.paths import (BENCHMARK_DETECTION_DIR, REPORTS_TRACKING_DIR,  # noqa: E402
                             TRACKING_LOGS_DIR, WIDERPERSON_ENHANCE_PARAMS)

TRACKER_TAG = "deepsort"
VIDEO_CODEC = "mp4v"


def color_of(track_id: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(track_id)
    return tuple(int(c) for c in rng.integers(64, 256, 3))


def draw(frame, tracks, n_now, n_unique):
    vis = frame.copy()
    for x1, y1, x2, y2, tid, _ in tracks:
        c = color_of(int(tid))
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), c, 2)
        cv2.putText(vis, str(int(tid)), (int(x1), max(int(y1) - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
    cv2.putText(vis, f"now: {n_now}  total: {n_unique}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    return vis


def run_one(name, frames, fps, det, threshold, enh_params, trk_cfg, out_dir, writer_path):
    tracker = DeepSortTracker(trk_cfg)
    counter = UniqueIdCounter()
    (out_dir / "data").mkdir(parents=True, exist_ok=True)
    mot_f = (out_dir / "data" / f"{name}.txt").open("w", encoding="utf-8")
    a_f = (out_dir / f"{name}_A.csv").open("w", newline="", encoding="utf-8")
    b_f = (out_dir / f"{name}_B.csv").open("w", newline="", encoding="utf-8")
    a_w, b_w = csv.writer(a_f), csv.writer(b_f)
    a_w.writerow(["frame", "n_det", "enhance_ms", "det_ms"])
    b_w.writerow(["frame", "n_tracks", "n_unique_ids", "track_ms"])
    writer = None
    t_enh, t_det, t_trk, n = [], [], [], 0
    for k, frame in frames:
        t0 = time.perf_counter()
        if enh_params is not None:
            frame, _, _ = en.enhance_if_dark(frame, enh_params)
        t1 = time.perf_counter()
        dets = filter_above(det.predict(frame), threshold)
        t2 = time.perf_counter()
        tracks = tracker.update(frame, dets)
        t3 = time.perf_counter()
        n_unique = counter.update(tracks[:, 4])
        t_enh.append((t1 - t0) * 1000)
        t_det.append((t2 - t1) * 1000)
        t_trk.append((t3 - t2) * 1000)
        a_w.writerow([k, len(dets), f"{t_enh[-1]:.2f}", f"{t_det[-1]:.2f}"])
        b_w.writerow([k, len(tracks), n_unique, f"{t_trk[-1]:.2f}"])
        for x1, y1, x2, y2, tid, s in tracks:
            mot_f.write(f"{k},{int(tid)},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{s:.4f},-1,-1,-1\n")
        if writer_path is not None:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(writer_path), cv2.VideoWriter_fourcc(*VIDEO_CODEC), fps, (w, h))
            writer.write(draw(frame, tracks, len(tracks), n_unique))
        n = k
        if k % 100 == 0:
            print(f"[{name}] khung {k}: {len(dets)} box, {len(tracks)} track, "
                  f"{np.mean(t_det):.0f} ms detect + {np.mean(t_trk):.0f} ms track", flush=True)
    for f in (mot_f, a_f, b_f):
        f.close()
    if writer is not None:
        writer.release()
    total = np.array(t_enh) + np.array(t_det) + np.array(t_trk)
    return {"frames": n, "unique_ids": len(counter.ids), "enhance_ms": float(np.mean(t_enh)),
            "det_ms": float(np.mean(t_det)), "track_ms": float(np.mean(t_trk)),
            "fps_total": float(1000 / total.mean()) if n else 0.0,
            "video": str(writer_path.name) if writer_path else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_config", type=Path)
    ap.add_argument("tracker_config", type=Path)
    ap.add_argument("--config", type=Path, help="config mô hình (M1, M3 pretrained)")
    ap.add_argument("--checkpoint", type=Path, help="thư mục checkpoint (M2, M3 fine-tune)")
    ap.add_argument("--video", type=Path, help="video riêng để demo, thay cho các sequence MOT17")
    args = ap.parse_args()
    run_cfg = yaml.safe_load(args.run_config.read_text(encoding="utf-8"))
    trk_cfg = yaml.safe_load(args.tracker_config.read_text(encoding="utf-8"))
    det, det_run, _ = load_detector(args.config, args.checkpoint, run_cfg["enhance"])

    bench = BENCHMARK_DETECTION_DIR / f"{det_run}.json"
    if not bench.exists():
        raise FileNotFoundError(f"Chưa có {bench}: chạy layer5_predict_detection.py rồi layer5_evaluate_detection.py trước")
    threshold = json.loads(bench.read_text(encoding="utf-8"))["threshold"]["threshold"]
    enh_params = en.load_params(WIDERPERSON_ENHANCE_PARAMS) if run_cfg["enhance"] else None
    run_name = f"{det_run}__{TRACKER_TAG}"
    out_dir = TRACKING_LOGS_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    REPORTS_TRACKING_DIR.mkdir(parents=True, exist_ok=True)
    print(f"{run_name}: ngưỡng điểm {threshold:.5f}")

    jobs = []
    if args.video:
        jobs.append((args.video.stem, mot17.iter_video(args.video, run_cfg["max_frames"]), mot17.video_fps(args.video)))
    else:
        for s in run_cfg["sequences"]:
            seq_dir = mot17.find_sequence(s)
            info = mot17.seq_info(seq_dir)
            jobs.append((seq_dir.name, mot17.iter_sequence(seq_dir, run_cfg["max_frames"]), info["fps"]))

    summary_path = out_dir / "summary.yaml"
    summary = yaml.safe_load(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    summary.update({"detector_run": det_run, "threshold": threshold, "run_config": run_cfg, "tracker_config": trk_cfg})
    summary.setdefault("sequences", {})
    for name, frames, fps in jobs:
        vid = REPORTS_TRACKING_DIR / f"{run_name}_{name}.mp4" if run_cfg["save_video"] else None
        summary["sequences"][name] = run_one(name, frames, fps, det, threshold, enh_params, trk_cfg, out_dir, vid)
        print(f"[{name}] {summary['sequences'][name]}")
    summary_path.write_text(yaml.safe_dump(summary, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"Kết quả: {out_dir}")
    if not args.video:
        print(f"Chấm điểm: python scripts/layer5_evaluate_tracking.py {run_name}")


if __name__ == "__main__":
    main()
