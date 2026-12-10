"""Fine-tune RT-DETR trên WIDER Person bằng Ultralytics. Hết VRAM thì tự lùi về imgsz nhỏ hơn và chạy lại."""
import csv
import shutil
import time
from pathlib import Path

import torch
import yaml

from src.layer3_detectors.m3_rtdetr.detector import CONFIG_FILE

OOM_MARKERS = ("out of memory", "CUDA error: out of memory")


def is_oom(e: BaseException) -> bool:
    return isinstance(e, torch.cuda.OutOfMemoryError) or any(m in str(e) for m in OOM_MARKERS)


def time_guard(limit_hours: float, log):
    """Callback cuối mỗi epoch: dừng khi thêm một epoch nữa sẽ vượt giới hạn giờ (best.pt, last.pt đã lưu).

    Không dùng tham số `time` của Ultralytics vì khi có `time`, Ultralytics bỏ qua `epochs` và tự kéo dài
    số epoch cho đủ số giờ.
    """
    t0 = time.time()

    def on_fit_epoch_end(trainer):
        done = trainer.epoch + 1 - trainer.start_epoch
        elapsed = time.time() - t0
        if elapsed + elapsed / done > limit_hours * 3600 and not trainer.stop:
            log(f"Dừng sau epoch {trainer.epoch + 1}: thêm một epoch sẽ vượt {limit_hours} giờ")
            trainer.stop = True

    return on_fit_epoch_end


def recorder(actual: dict):
    """Ghi giá trị thực dùng: optimizer=auto thì Ultralytics tự chọn optimizer, lr (args.yaml vẫn ghi auto),
    và nếu hết VRAM ở epoch đầu thì Ultralytics tự giảm batch."""

    def on_train_start(trainer):
        g = trainer.optimizer.param_groups[0]
        actual.update(optimizer=type(trainer.optimizer).__name__, lr0=float(g.get("initial_lr", g["lr"])),
                      momentum=float(g.get("momentum", g.get("betas", [None])[0]) or 0))

    def on_train_end(trainer):
        actual["batch_used"] = int(trainer.batch_size)

    return on_train_start, on_train_end


def train(ds_dir: Path, run_cfg: dict, model_cfg: dict, out_dir: Path, log=print) -> dict:
    """Train vào out_dir (Ultralytics ghi weights/, results.csv, results.png...). Trả về thống kê train."""
    from ultralytics import RTDETR

    aug = {} if run_cfg["augment"] else model_cfg["augment_off"]
    sizes = [run_cfg["imgsz"]] + [s for s in model_cfg["oom_fallback_imgsz"] if s < run_cfg["imgsz"]]
    last_err = None
    for imgsz in sizes:
        if out_dir.exists():
            shutil.rmtree(out_dir)  # lần thử trước hết VRAM: xóa kết quả dở
        log(f"Train RT-DETR imgsz={imgsz}, batch={run_cfg['batch']}, augment={run_cfg['augment']}")
        try:
            model = RTDETR(model_cfg["pretrained_weights"])
            model.add_callback("on_fit_epoch_end", time_guard(run_cfg["time_limit_hours"], log))
            actual = {}
            start_cb, end_cb = recorder(actual)
            model.add_callback("on_train_start", start_cb)
            model.add_callback("on_train_end", end_cb)
            model.train(
                data=str(ds_dir / "data.yaml"), imgsz=imgsz, epochs=run_cfg["epochs"], patience=run_cfg["patience"],
                batch=run_cfg["batch"], seed=run_cfg["seed"], deterministic=True,
                workers=model_cfg["workers"], optimizer=model_cfg["optimizer"],
                project=str(out_dir.parent), name=out_dir.name, exist_ok=True, plots=True, verbose=True, **aug,
            )
            break
        except Exception as e:  # noqa: BLE001 - chỉ nuốt lỗi hết bộ nhớ, lỗi khác ném lại
            if not is_oom(e):
                raise
            last_err = e
            log(f"Hết VRAM ở imgsz={imgsz}, thử imgsz nhỏ hơn")
            torch.cuda.empty_cache()
    else:
        raise RuntimeError(f"Hết VRAM ở mọi imgsz {sizes}") from last_err

    args = yaml.safe_load((out_dir / "args.yaml").read_text(encoding="utf-8"))
    with (out_dir / "results.csv").open(encoding="utf-8") as f:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    best = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))  # Ultralytics chọn best.pt theo fitness = mAP50-95 trên val
    return {"imgsz_used": imgsz, "imgsz_requested": run_cfg["imgsz"], "epochs_done": len(rows),
            "best_epoch": int(float(best["epoch"])), "best_val_mAP50": float(best["metrics/mAP50(B)"]),
            "best_val_mAP50_95": float(best["metrics/mAP50-95(B)"]),
            "batch_requested": run_cfg["batch"], "batch_used": actual.get("batch_used"),
            "optimizer": actual.get("optimizer"), "lr0": actual.get("lr0"), "momentum": actual.get("momentum"),
            "weight_decay": args.get("weight_decay"), "epochs_requested": run_cfg["epochs"],
            "results_csv": "results.csv", "results_png": "results.png", "config_file": CONFIG_FILE}
