"""檔案資訊工具。"""
from __future__ import annotations

import hashlib


def file_fingerprint(content: bytes) -> str:
    """SHA-256 指紋，日後載入專案時用來確認是同一份資料。"""
    return hashlib.sha256(content).hexdigest()


def format_size(n_bytes: int) -> str:
    size = float(n_bytes)
    for unit in ["B", "KB", "MB"]:
        if size < 1024:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"
