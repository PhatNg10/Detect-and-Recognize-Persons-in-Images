"""Chạy một detector trên val + test, ghi dự đoán và thời gian từng ảnh vào logs/predictions/<run_name>/.

Chạy (PowerShell, tại thư mục repo):
    $env:PYTHONIOENCODING = "utf-8"
    M1: python scripts/layer5_predict_detection.py configs/run_eval_detection.yaml --config configs/m1_hog_opencv.yaml
    M2: python scripts/layer5_predict_detection.py configs/run_eval_detection.yaml --checkpoint checkpoints/m2_hog_svm_raw_<thời gian>
    M3 pretrained COCO: python scripts/layer5_predict_detection.py configs/run_eval_detection.yaml --config configs/m3_rtdetr.yaml
    M3 fine-tune: python scripts/layer5_predict_detection.py configs/run_eval_detection.yaml --checkpoint checkpoints/m3_rtdetr_raw_aug_960_<thời gian>
Bản enhance: dùng configs/run_eval_detection_enh.yaml (ảnh đọc từ dataset/widerperson_enhanced, đã enhance sẵn).
Sau đó chấm điểm bằng scripts/layer5_evaluate_detection.py <run_name>.
"""
import argparse
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # để import được gói src

from src.layer1_data.widerperson import imread  # noqa: E402
from src.layer3_detectors.registry import load_detector  # noqa: E402
from src.layer5_evaluation import predictions as pr  # noqa: E402
from src.utils.paths import widerperson_dir  # noqa: E402


def machine_info() -> dict:
    """Thông tin máy để đọc đúng số liệu tốc độ (không ghi tên máy hay tên người dùng)."""
    return {"platform": platform.platform(), "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(), "opencv": cv2.__version__, "python": platform.python_version(),
            "on_kaggle": bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")), "gpu": gpu_name()}


def gpu_name() -> str | None:
    """Tên GPU nếu có (M3 chạy trên GPU; M1, M2 chỉ dùng CPU nên cột này chỉ để tham khảo)."""
    try:
        import torch
    except ImportError:
        return None
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_config", type=Path)
    ap.add_argument("--config", type=Path, help="config mô hình (M1, M3 pretrained)")
    ap.add_argument("--checkpoint", type=Path, help="thư mục checkpoint (M2, M3 fine-tune)")
    args = ap.parse_args()
    run_cfg = yaml.safe_load(args.run_config.read_text(encoding="utf-8"))
    det, run_name, info = load_detector(args.config, args.checkpoint, run_cfg["enhance"])
    ds = widerperson_dir(run_cfg["enhance"])
    print(f"{run_name}: ảnh từ {ds}")

    for split in run_cfg["splits"]:
        imgs = sorted((ds / "images" / split).glob("*.jpg"))
        if run_cfg["max_images"]:
            imgs = imgs[: run_cfg["max_images"]]
        for p in imgs[: run_cfg["warmup_images"]]:
            det.predict(imread(p))
        preds, ms = {}, {}
        t_all = time.time()
        for k, p in enumerate(imgs, 1):
            img = imread(p)
            t0 = time.perf_counter()
            preds[p.stem] = det.predict(img)
            ms[p.stem] = (time.perf_counter() - t0) * 1000
            if k % 100 == 0 or k == len(imgs):
                print(f"[{split}] {k}/{len(imgs)}  {sum(ms.values()) / k:.0f} ms/ảnh", flush=True)
        pr.write_split(run_name, split, preds, ms)
        print(f"[{split}] xong trong {time.time() - t_all:.0f} s")

    pr.write_meta(run_name, {**info, "run_name": run_name, "run_config": run_cfg,
                             "date": time.strftime("%Y-%m-%d %H:%M"), "machine": machine_info()})
    print(f"Dự đoán: {pr.run_dir(run_name)}")
    print(f"Chấm điểm: python scripts/layer5_evaluate_detection.py {run_name} configs/eval_detection.yaml")


if __name__ == "__main__":
    main()
