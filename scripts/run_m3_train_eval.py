"""Chạy lần lượt nhiều config M3 trên máy: train, dự đoán val + test, chấm điểm (giống ô train của notebook Kaggle).

Chạy (PowerShell, tại thư mục repo):
    .venv\\Scripts\\python.exe scripts/run_m3_train_eval.py configs/run_train_m3_abl_raw_aug.yaml configs/run_train_m3_abl_enh_noaug.yaml

Một config lỗi thì ghi lại rồi chạy config tiếp theo. Toàn bộ output của mỗi config lưu ở logs/m3_train/.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # để import được gói src

from src.utils.paths import CHECKPOINTS_DIR, CONFIGS_DIR, LOGS_DIR, REPO_ROOT  # noqa: E402

MODEL_CONFIG = CONFIGS_DIR / "m3_rtdetr.yaml"
EVAL_CONFIG = CONFIGS_DIR / "eval_detection.yaml"
PREDICT_CONFIG = {False: CONFIGS_DIR / "run_eval_detection.yaml", True: CONFIGS_DIR / "run_eval_detection_enh.yaml"}


def run(log_file, script: str, *args) -> None:
    """Chạy một script của dự án, in output ra màn hình và ghi vào log_file; lỗi thì raise."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    cmd = [sys.executable, str(REPO_ROOT / "scripts" / script), *map(str, args)]
    p = subprocess.Popen(cmd, cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace")
    for line in p.stdout:
        print(line, end="", flush=True)
        log_file.write(line)
        log_file.flush()
    if p.wait() != 0:
        raise RuntimeError(f"{script} dừng với mã {p.returncode}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_configs", type=Path, nargs="+", help="các config train, chạy theo thứ tự")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    configs = [(c.resolve(), yaml.safe_load(c.read_text(encoding="utf-8"))) for c in args.run_configs]
    log_dir = LOGS_DIR / "m3_train"
    log_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for path, cfg in configs:
        t0 = time.time()
        log_path = log_dir / f"{path.stem}_{time.strftime('%Y%m%d_%H%M%S')}.log"
        try:
            with log_path.open("w", encoding="utf-8") as f:
                before = set(CHECKPOINTS_DIR.glob("m3_rtdetr_*"))
                run(f, "layer3_train_m3_rtdetr.py", path, MODEL_CONFIG)
                ckpt = (set(CHECKPOINTS_DIR.glob("m3_rtdetr_*")) - before).pop()
                run(f, "layer5_predict_detection.py", PREDICT_CONFIG[bool(cfg["enhance"])], "--checkpoint", ckpt)
                run(f, "layer5_evaluate_detection.py", ckpt.name, EVAL_CONFIG)
            status = f"xong, checkpoint {ckpt.name}"
        except Exception as e:  # noqa: BLE001 - một config lỗi không làm dừng các config sau
            status = f"LỖI: {e}"
        results.append(f"{path.name}: {status} ({(time.time() - t0) / 3600:.1f} giờ, log {log_path.name})")
    print("\n" + "\n".join(results))
    if any("LỖI" in r for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
