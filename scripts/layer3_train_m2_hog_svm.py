"""Train M2 (HOG + linear SVM) trên tập train WIDER Person, lưu vào checkpoints/m2_hog_svm_<enh|raw>_<thời gian>/.

Chạy (PowerShell, tại thư mục repo):
    $env:PYTHONIOENCODING = "utf-8"
    python scripts/layer3_train_m2_hog_svm.py configs/run_train_m2_hog_svm.yaml configs/m2_hog_svm.yaml

Thư mục checkpoint gồm svm_detector.npy (trọng số), config.yaml (config chạy + config mô hình + thống kê train)
và train_log.txt.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # để import được gói src

from src.layer3_detectors.m2_hog_svm.detector import CONFIG_FILE, WEIGHTS_FILE  # noqa: E402
from src.layer3_detectors.m2_hog_svm.train import train  # noqa: E402
from src.utils.paths import CHECKPOINTS_DIR, widerperson_dir  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_config", type=Path, help="config chạy (seed, enhance)")
    ap.add_argument("model_config", type=Path, help="config mô hình M2")
    args = ap.parse_args()
    run_cfg = yaml.safe_load(args.run_config.read_text(encoding="utf-8"))
    model_cfg = yaml.safe_load(args.model_config.read_text(encoding="utf-8"))
    if model_cfg["model"] != "m2_hog_svm":
        raise ValueError(f"{args.model_config} không phải config M2")

    ds_dir = widerperson_dir(run_cfg["enhance"])
    tag = "enh" if run_cfg["enhance"] else "raw"
    out = CHECKPOINTS_DIR / f"m2_hog_svm_{tag}_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    log_f = (out / "train_log.txt").open("w", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    weights, stats = train(ds_dir, model_cfg["train"], run_cfg["seed"], log)
    np.save(out / WEIGHTS_FILE, weights)
    (out / CONFIG_FILE).write_text(
        yaml.safe_dump({"run": run_cfg, "model": model_cfg, "train_stats": stats},
                       sort_keys=False, allow_unicode=True), encoding="utf-8")
    log(f"Xong trong {stats['seconds']} s. Checkpoint: {out}")
    log_f.close()


if __name__ == "__main__":
    main()
