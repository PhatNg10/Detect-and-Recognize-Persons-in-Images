"""Đọc Market-1501 theo giao thức chuẩn: query/ là ảnh truy vấn, bounding_box_test/ là gallery.

Tên file dạng 0001_c1s1_001051_00.jpg: 0001 là ID người, c1 là camera. ID -1 là ảnh rác (junk),
ID 0000 là ảnh gây nhiễu (distractor).
"""
import re
from pathlib import Path

from src.utils.paths import MARKET1501_DIR

NAME_RE = re.compile(r"([-\d]+)_c(\d)")
JUNK_ID = -1


def read_split(sub: str) -> list[tuple[Path, int, int]]:
    """Danh sách (đường dẫn ảnh, ID người, camera) của query hoặc bounding_box_test."""
    d = MARKET1501_DIR / sub
    if not d.is_dir():
        raise FileNotFoundError(f"Không thấy {d}")
    out = []
    for p in sorted(d.glob("*.jpg")):
        m = NAME_RE.match(p.name)
        if m:
            out.append((p, int(m.group(1)), int(m.group(2))))
    return out
