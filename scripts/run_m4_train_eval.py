"""Train M4 (YOLO26m) trên máy, rồi dự đoán val + test và chấm điểm; cùng quy trình với scripts/run_m3_train_eval.py.

Chạy (PowerShell, tại thư mục repo):
    .venv\\Scripts\\python.exe scripts/run_m4_train_eval.py configs/run_train_m4_raw_aug.yaml

Toàn bộ output lưu ở logs/m4_train/.
"""
import argparse
import sys
import time
from pathlib import Path

import yaml

from run_m3_train_eval import EVAL_CONFIG, PREDICT_CONFIG, run  # cùng thư mục scripts/; import này cũng thêm gốc repo vào sys.path

from src.utils.paths import CHECKPOINTS_DIR, CONFIGS_DIR, LOGS_DIR

MODEL_CONFIG = CONFIGS_DIR / "m4_yolo26m.yaml"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_config", type=Path, help="config train")
    args = ap.parse_args()
    path = args.run_config.resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    log_dir = LOGS_DIR / "m4_train"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{path.stem}_{time.strftime('%Y%m%d_%H%M%S')}.log"
    t0 = time.time()
    with log_path.open("w", encoding="utf-8") as f:
        before = set(CHECKPOINTS_DIR.glob("m4_yolo26m_*"))
        run(f, "layer3_train_m4_yolo26m.py", path, MODEL_CONFIG)
        ckpt = (set(CHECKPOINTS_DIR.glob("m4_yolo26m_*")) - before).pop()
        run(f, "layer5_predict_detection.py", PREDICT_CONFIG[bool(cfg["enhance"])], "--checkpoint", ckpt)
        run(f, "layer5_evaluate_detection.py", ckpt.name, EVAL_CONFIG)
    print(f"\nXong trong {(time.time() - t0) / 3600:.1f} giờ. Checkpoint {ckpt.name}, log {log_path.name}")


if __name__ == "__main__":
    main()
