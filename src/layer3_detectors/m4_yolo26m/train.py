"""Fine-tune YOLO26m trên WIDER Person bằng Ultralytics, cùng quy trình với M3.

Các callback (giới hạn giờ, dừng khi trọng số NaN, ghi optimizer thực dùng) lấy nguyên từ M3.
"""
import csv
import shutil
from pathlib import Path

import torch
import yaml

from src.layer3_detectors.m3_rtdetr.train import NanStop, find_results_plot, is_oom, nan_guard, recorder, time_guard
from src.layer3_detectors.m4_yolo26m.detector import CONFIG_FILE


def attention_in_fp32() -> None:
    """Chạy lớp attention (trong C2PSA và C3k2 cuối) ở fp32 khi train bằng AMP; các lớp khác vẫn fp16.

    Phòng ngừa: M3 từng bị tích query x key vượt giới hạn fp16 làm mAP về 0. Chưa ghi nhận lỗi này ở YOLO26,
    nhưng phép nhân cùng loại nên chặn trước.
    """
    from ultralytics.nn.modules.block import Attention

    if getattr(Attention.forward, "fp32", False):
        return
    original = Attention.forward

    def forward(self, x):
        if next(self.parameters()).dtype != torch.float32:  # mô hình đã chuyển hẳn sang fp16 để suy luận
            return original(self, x)
        with torch.autocast(x.device.type, enabled=False):
            return original(self, x.float())

    forward.fp32 = True
    Attention.forward = forward


def train(ds_dir: Path, run_cfg: dict, model_cfg: dict, out_dir: Path, log=print) -> dict:
    """Train vào out_dir (Ultralytics ghi weights/, results.csv, biểu đồ results...). Trả về thống kê train."""
    from ultralytics import YOLO

    if model_cfg["attention_fp32"]:
        attention_in_fp32()
    aug = {} if run_cfg["augment"] else model_cfg["augment_off"]
    sizes = [run_cfg["imgsz"]] + [s for s in model_cfg["oom_fallback_imgsz"] if s < run_cfg["imgsz"]]
    last_err = None
    nan_epoch = None
    for imgsz in sizes:
        if out_dir.exists():
            shutil.rmtree(out_dir)  # lần thử trước hết VRAM: xóa kết quả dở
        log(f"Train YOLO26m imgsz={imgsz}, batch={run_cfg['batch']}, augment={run_cfg['augment']}")
        try:
            model = YOLO(model_cfg["pretrained_weights"])
            model.add_callback("on_fit_epoch_end", time_guard(run_cfg["time_limit_hours"], log))
            model.add_callback("on_train_epoch_end", nan_guard(log))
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
        except NanStop as e:
            if not (out_dir / "weights" / "best.pt").exists():
                raise RuntimeError("Trọng số thành NaN trước khi có best.pt nào") from e
            nan_epoch = e.args[0]
            try:  # Ultralytics bỏ qua bước vẽ biểu đồ cuối khi train bị ngắt
                from ultralytics.utils.plotting import plot_results
                plot_results(file=out_dir / "results.csv")
            except Exception as pe:  # noqa: BLE001 - thiếu biểu đồ không làm hỏng checkpoint
                log(f"Không vẽ được biểu đồ results: {pe}")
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
    best = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))  # Ultralytics chọn best.pt theo mAP50-95 trên val
    return {"imgsz_used": imgsz, "imgsz_requested": run_cfg["imgsz"], "epochs_done": len(rows),
            "best_epoch": int(float(best["epoch"])), "best_val_mAP50": float(best["metrics/mAP50(B)"]),
            "best_val_mAP50_95": float(best["metrics/mAP50-95(B)"]),
            "batch_requested": run_cfg["batch"], "batch_used": actual.get("batch_used"),
            "optimizer": actual.get("optimizer"), "lr0": actual.get("lr0"), "momentum": actual.get("momentum"),
            "weight_decay": args.get("weight_decay"), "epochs_requested": run_cfg["epochs"],
            "stopped_on_nan_epoch": nan_epoch,
            "results_csv": "results.csv", "results_plot": find_results_plot(out_dir), "config_file": CONFIG_FILE}
