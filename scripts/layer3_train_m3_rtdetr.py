"""Fine-tune M3 (RT-DETR, pretrained COCO) trên WIDER Person, lưu vào
checkpoints/m3_rtdetr_<enh|raw>_<aug|noaug>_<imgsz>_<thời gian>/.

Chạy (cần GPU; trên Kaggle dùng notebooks/kaggle_m3_rtdetr.ipynb):
    $env:PYTHONIOENCODING = "utf-8"
    python scripts/layer3_train_m3_rtdetr.py configs/run_train_m3_raw.yaml configs/m3_rtdetr.yaml

Thư mục checkpoint gồm weights/best.pt (trọng số tốt nhất theo mAP trên val), results.csv và biểu đồ
results.png hoặc results.svg tùy bản Ultralytics (loss, precision, recall, mAP theo từng epoch), args.yaml (toàn bộ tham số Ultralytics đã dùng),
config.yaml (config chạy + config mô hình + thống kê train) và train_log.txt.
imgsz trong tên thư mục là imgsz thực dùng (có thể nhỏ hơn config nếu hết VRAM).
"""
import argparse
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # để import được gói src

from src.layer3_detectors.m3_rtdetr.detector import CONFIG_FILE, RTDETRDetector  # noqa: E402
from src.layer3_detectors.m3_rtdetr.train import train  # noqa: E402
from src.utils.paths import CHECKPOINTS_DIR, widerperson_dir  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_config", type=Path, help="config chạy (seed, enhance, augment, imgsz, epochs...)")
    ap.add_argument("model_config", type=Path, help="config mô hình M3")
    args = ap.parse_args()
    run_cfg = yaml.safe_load(args.run_config.read_text(encoding="utf-8"))
    model_cfg = yaml.safe_load(args.model_config.read_text(encoding="utf-8"))
    if model_cfg["model"] != RTDETRDetector.name:
        raise ValueError(f"{args.model_config} không phải config M3")

    ds_dir = widerperson_dir(run_cfg["enhance"])
    tag = f"{'enh' if run_cfg['enhance'] else 'raw'}_{'aug' if run_cfg['augment'] else 'noaug'}"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    work = CHECKPOINTS_DIR / f"m3_rtdetr_{tag}_{stamp}"  # Ultralytics ghi vào đây, đổi tên khi biết imgsz thực dùng
    lines = []

    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        lines.append(line)

    log(f"Dataset: {ds_dir}")
    t0 = time.time()
    stats = train(ds_dir, run_cfg, model_cfg, work, log)
    stats["seconds"] = round(time.time() - t0)
    out = CHECKPOINTS_DIR / f"m3_rtdetr_{tag}_{stats['imgsz_used']}_{stamp}"
    work.rename(out)
    (out / CONFIG_FILE).write_text(
        yaml.safe_dump({"run": run_cfg, "model": model_cfg, "train_stats": stats},
                       sort_keys=False, allow_unicode=True), encoding="utf-8")
    if stats["stopped_on_nan_epoch"]:
        log(f"Loss NaN ở epoch {stats['stopped_on_nan_epoch']}, checkpoint dùng best.pt của epoch {stats['best_epoch']}")
    log(f"Xong trong {stats['seconds']} s ({stats['epochs_done']} epoch). Checkpoint: {out}")
    (out / "train_log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
