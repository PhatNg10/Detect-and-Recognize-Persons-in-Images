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


def encoder_in_fp32() -> None:
    """Chạy lớp attention của encoder (AIFI) ở fp32 khi train bằng AMP; các lớp khác vẫn fp16.

    Trong lúc train, tích query x key của lớp này có thể vượt 65504 (giới hạn fp16) và cho ra NaN. GradScaler bỏ qua
    bước cập nhật trọng số, nhưng thống kê BatchNorm của các lớp phía sau đã nhận NaN và không tự phục hồi: loss train
    vẫn bình thường, còn mAP trên val bằng 0 (abl_raw_noaug ngày 25/12). Sửa ở mức class để bản EMA dùng khi
    validate cũng được áp dụng và checkpoint vẫn lưu, nạp như bình thường.
    """
    from ultralytics.nn.modules.transformer import AIFI

    if getattr(AIFI.forward, "fp32", False):
        return
    original = AIFI.forward

    def forward(self, x):
        if next(self.parameters()).dtype != torch.float32:  # mô hình đã chuyển hẳn sang fp16 để suy luận
            return original(self, x)
        with torch.autocast(x.device.type, enabled=False):
            return original(self, x.float())

    forward.fp32 = True
    AIFI.forward = forward


class NanStop(Exception):
    """Trọng số hoặc thống kê BatchNorm của mô hình đã thành NaN/Inf: dừng train ngay, giữ best.pt của các epoch trước."""


def nan_guard(log):
    """Callback cuối phần train của mỗi epoch (trước validate và trước khi lưu last.pt, best.pt).

    Khi loss thành NaN, Ultralytics 8.4 vẫn train tiếp vài epoch rồi mới thử nạp lại last.pt, mà last.pt lúc đó đã
    lưu trọng số hỏng, nên phiên Kaggle mất thêm hàng giờ rồi báo lỗi và không còn output. Ở đây kiểm tra trọng số
    và thống kê BatchNorm (buffer), không kiểm tra loss: loss trung bình có thể NaN do một batch tràn số fp16 mà
    GradScaler đã bỏ qua bước cập nhật, khi đó trọng số vẫn tốt và không cần dừng.
    """

    def on_train_epoch_end(trainer):
        bad = any(not torch.isfinite(v).all() for v in trainer.model.state_dict().values())
        if bad:
            log(f"Trọng số hoặc thống kê BatchNorm thành NaN/Inf ở epoch {trainer.epoch + 1}: dừng train, giữ best.pt của các epoch trước")
            raise NanStop(trainer.epoch + 1)

    return on_train_epoch_end


def find_results_plot(out_dir: Path) -> str | None:
    """Biểu đồ loss, mAP theo epoch: Ultralytics bản cũ lưu results.png, bản 8.4.2xx lưu results.svg."""
    return next((n for n in ("results.png", "results.svg") if (out_dir / n).exists()), None)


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
    """Train vào out_dir (Ultralytics ghi weights/, results.csv, biểu đồ results...). Trả về thống kê train."""
    from ultralytics import RTDETR

    if model_cfg["encoder_fp32"]:
        encoder_in_fp32()
    aug = {} if run_cfg["augment"] else model_cfg["augment_off"]
    sizes = [run_cfg["imgsz"]] + [s for s in model_cfg["oom_fallback_imgsz"] if s < run_cfg["imgsz"]]
    last_err = None
    nan_epoch = None
    for imgsz in sizes:
        if out_dir.exists():
            shutil.rmtree(out_dir)  # lần thử trước hết VRAM: xóa kết quả dở
        log(f"Train RT-DETR imgsz={imgsz}, batch={run_cfg['batch']}, augment={run_cfg['augment']}")
        try:
            model = RTDETR(model_cfg["pretrained_weights"])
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
    best = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))  # Ultralytics chọn best.pt theo fitness = mAP50-95 trên val
    return {"imgsz_used": imgsz, "imgsz_requested": run_cfg["imgsz"], "epochs_done": len(rows),
            "best_epoch": int(float(best["epoch"])), "best_val_mAP50": float(best["metrics/mAP50(B)"]),
            "best_val_mAP50_95": float(best["metrics/mAP50-95(B)"]),
            "batch_requested": run_cfg["batch"], "batch_used": actual.get("batch_used"),
            "optimizer": actual.get("optimizer"), "lr0": actual.get("lr0"), "momentum": actual.get("momentum"),
            "weight_decay": args.get("weight_decay"), "epochs_requested": run_cfg["epochs"],
            "stopped_on_nan_epoch": nan_epoch,
            "results_csv": "results.csv", "results_plot": find_results_plot(out_dir), "config_file": CONFIG_FILE}
