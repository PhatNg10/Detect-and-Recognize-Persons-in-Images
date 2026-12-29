"""Tải các mô hình đã train từ GitHub Releases khi máy chưa có (checkpoints/ không nằm trong repo)."""
import hashlib
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from src.layer3_detectors.m2_hog_svm.detector import CONFIG_FILE
from src.layer3_detectors.m3_rtdetr.detector import BEST_WEIGHTS
from src.utils.paths import CHECKPOINTS_DIR, REPO_ROOT

RELEASE_URL = "https://github.com/{repo}/releases/download/{tag}/{name}.zip"
CHUNK = 1 << 20  # đọc từng 1 MB


def _fetch(url: str, out: Path, label: str) -> str:
    """Tải url vào file out, in tiến độ, trả về mã SHA-256."""
    digest, done = hashlib.sha256(), 0
    with urllib.request.urlopen(url, timeout=60) as r, out.open("wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        while chunk := r.read(CHUNK):
            f.write(chunk)
            digest.update(chunk)
            done += len(chunk)
            print(f"\r  {label}: {done >> 20}/{total >> 20} MB", end="", flush=True)
    print()
    return digest.hexdigest()


def _unpack(archive: Path) -> None:
    """Giải nén vào repo. File đã có trên máy được giữ nguyên."""
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            target = REPO_ROOT / name
            if name.endswith("/") or target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + ".part")
            part.write_bytes(z.read(name))
            part.replace(target)  # đổi tên sau khi ghi đủ, để lần tải dở không để lại file hỏng


def ensure_models(cfg: dict) -> None:
    """Tải các mô hình trong published_models chưa có trên máy. Lỗi mạng không chặn app: mô hình khác vẫn dùng được."""
    if not cfg["download_models"]:
        return
    missing = [m for m in cfg["published_models"]
               if not ((CHECKPOINTS_DIR / m["name"] / BEST_WEIGHTS).exists() and (CHECKPOINTS_DIR / m["name"] / CONFIG_FILE).exists())]
    if missing:
        print(f"Tải {len(missing)} mô hình đã train (chỉ một lần):", flush=True)
    for m in missing:
        url = RELEASE_URL.format(repo=cfg["release_repo"], tag=cfg["release_tag"], name=m["name"])
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "model.zip"
            try:
                if _fetch(url, archive, m["name"]) != m["sha256"]:
                    raise OSError("file tải về không khớp mã SHA-256")
                _unpack(archive)
            except (OSError, zipfile.BadZipFile) as err:
                print(f"  Không tải được {m['name']}: {err}. Mở lại app để tải tiếp.", flush=True)
