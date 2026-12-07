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
