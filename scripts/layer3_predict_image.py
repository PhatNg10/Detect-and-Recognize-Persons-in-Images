"""Chạy M1 hoặc M2 trên một ảnh để kiểm tra nhanh; ghi ảnh đã vẽ box vào reports/layer3/.

Chạy (PowerShell, tại thư mục repo):
    $env:PYTHONIOENCODING = "utf-8"
    M1: python scripts/layer3_predict_image.py --config configs/m1_hog_opencv.yaml --image dataset/widerperson/images/test/000040.jpg
    M2: python scripts/layer3_predict_image.py --checkpoint checkpoints/m2_hog_svm_raw_<thời gian> --image <ảnh>

Với M2, nếu checkpoint được train trên bản enhance thì ảnh vào cũng được enhance có điều kiện
bằng đúng ngưỡng trong dataset/widerperson_enhanced/enhance_params.yaml (enhance đi theo cặp).
Đây chỉ là bước xem thử; số liệu đánh giá do tầng 5 tính.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # để import được gói src

from src.layer1_data.widerperson import imread, imwrite_jpeg  # noqa: E402
from src.layer2_preprocess import enhance as en  # noqa: E402
from src.layer3_detectors.m2_hog_svm.detector import CONFIG_FILE  # noqa: E402
from src.layer3_detectors.registry import build_detector  # noqa: E402
from src.utils.paths import REPORTS_LAYER3_DIR, WIDERPERSON_ENHANCE_PARAMS  # noqa: E402

BOX_COLOR = (0, 200, 0)
JPEG_QUALITY = 90  # chỉ dùng cho ảnh xem thử


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, help="config mô hình (M1)")
    ap.add_argument("--checkpoint", type=Path, help="thư mục checkpoint (M2)")
    ap.add_argument("--image", type=Path, required=True)
    args = ap.parse_args()

    model_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) if args.config else None
    det = build_detector(model_cfg, args.checkpoint)
    img = imread(args.image)
    if args.checkpoint:
        run_cfg = yaml.safe_load((args.checkpoint / CONFIG_FILE).read_text(encoding="utf-8"))["run"]
        if run_cfg["enhance"]:
            img, dark, b = en.enhance_if_dark(img, en.load_params(WIDERPERSON_ENHANCE_PARAMS))
            print(f"Độ sáng {b:.1f}, {'đã' if dark else 'không'} enhance")

    t0 = time.perf_counter()
    dets = det.predict(img)
    ms = (time.perf_counter() - t0) * 1000
    print(f"{det.name}: {len(dets)} box, {ms:.0f} ms, ảnh {img.shape[1]}x{img.shape[0]}")

    vis = img.copy()
    for x1, y1, x2, y2, s in dets:
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), BOX_COLOR, 2)
        cv2.putText(vis, f"{s:.2f}", (int(x1), max(int(y1) - 3, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, BOX_COLOR, 1)
    REPORTS_LAYER3_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_LAYER3_DIR / f"{det.name}_{args.image.stem}.jpg"
    imwrite_jpeg(out, vis, JPEG_QUALITY)
    print(f"Ảnh: {out}")


if __name__ == "__main__":
    main()
