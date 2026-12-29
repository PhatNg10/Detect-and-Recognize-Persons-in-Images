"""Khai báo MỘT lần mọi đường dẫn của dự án, tính từ gốc repo (không ghi cứng ổ đĩa)."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

CONFIGS_DIR = REPO_ROOT / "configs"
DATASET_DIR = REPO_ROOT / "dataset"
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"
LOGS_DIR = REPO_ROOT / "logs"
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"
REPORTS_DIR = REPO_ROOT / "reports"

# WIDER Person sau khi chuyển sang format YOLO
WIDERPERSON_DIR = DATASET_DIR / "widerperson"
# Bản sao WIDER Person với ảnh tối đã CLAHE (tầng 2)
WIDERPERSON_ENHANCED_DIR = DATASET_DIR / "widerperson_enhanced"
WIDERPERSON_ENHANCE_PARAMS = WIDERPERSON_ENHANCED_DIR / "enhance_params.yaml"
# Thống kê và ảnh minh họa dataset cho báo cáo
REPORTS_DATASET_DIR = REPORTS_DIR / "dataset"
# Hình kiểm tra nhanh của tầng 3 (ảnh đã vẽ box dự đoán)
REPORTS_LAYER3_DIR = REPORTS_DIR / "layer3"


def widerperson_dir(enhance: bool) -> Path:
    """Thư mục dataset theo công tắc enhance của config chạy: bản enhance hoặc bản gốc."""
    return WIDERPERSON_ENHANCED_DIR if enhance else WIDERPERSON_DIR

# Dataset của tầng 4 (đặt đúng tên thư mục này trong dataset/)
MARKET1501_DIR = DATASET_DIR / "market1501"   # chứa query/ và bounding_box_test/
MOT17_DIR = DATASET_DIR / "mot17"             # chứa các thư mục sequence MOT17-xx-<detector>/ (có gt/, img1/, seqinfo.ini)
# Trọng số OSNet của torchreid (tải tay, đổi tên đúng như dưới)
REID_WEIGHTS_DIR = CHECKPOINTS_DIR / "reid"
OSNET_WEIGHTS = {
    "market": REID_WEIGHTS_DIR / "osnet_x1_0_market.pth",   # train trên Market-1501: đo cùng miền
    "msmt17": REID_WEIGHTS_DIR / "osnet_x1_0_msmt17.pth",   # train trên MSMT17: đo chéo miền
}
# Kết quả chi tiết (không đẩy) và tổng hợp (có đẩy)
PREDICTIONS_DIR = LOGS_DIR / "predictions"     # dự đoán từng ảnh của mỗi lần chạy detector
TRACKING_LOGS_DIR = LOGS_DIR / "tracking"      # file MOT, log A (sau detector), log B (sau tracker)
BENCHMARK_DETECTION_DIR = BENCHMARKS_DIR / "detection"
BENCHMARK_TRACKING_DIR = BENCHMARKS_DIR / "tracking"
BENCHMARK_REID_DIR = BENCHMARKS_DIR / "reid"
REPORTS_TRACKING_DIR = REPORTS_DIR / "tracking"  # video kết quả tracking
# Tầng 6: video kết quả do app ghi ra
REPORTS_APP_DIR = REPORTS_DIR / "app"
