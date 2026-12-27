"""把 core/report.py 組好的報告轉成 PDF。

做法：圖表用 kaleido 轉成 PNG → 組成 A4 版面的 HTML → 以本機 Chrome／Edge 的無頭模式列印成 PDF。
不需要額外的 Python 套件，也不需要另外安裝中文字型（使用瀏覽器本身的字型）。
找不到瀏覽器、或 PDF 產生失敗時，改提供自含的 HTML 報告（可用任何瀏覽器開啟後列印成 PDF），並說明原因。
全部在本機執行，不連網。
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from core import graph_engine as ge
from core import graph_spec as gs
from core import report as rp
from utils import export_manager

BROWSER_ENV = "SGA_BROWSER"
PDF_TIMEOUT = 90  # 秒
PNG_WIDTH, PNG_HEIGHT = 820, 500
HEATMAP_SIZE = (640, 560)

_WINDOWS_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]
_PATH_NAMES = ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome", "msedge", "microsoft-edge"]


@dataclass
class ReportResult:
    content: rp.ReportContent
    html: str  # 自含 HTML（圖表為 PNG 時內嵌 base64；否則內嵌互動圖）
    pdf: bytes | None = None
    pages: int = 0
    images: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    chart_mode: str = "png"  # png 或 html（kaleido 不可用時）


# ---------------------------------------------------------------- 瀏覽器
def find_browser() -> str | None:
    """依序找：環境變數 SGA_BROWSER、plotly 使用的 Chrome（choreographer）、Windows 常見安裝路徑、PATH。"""
    env = os.environ.get(BROWSER_ENV, "").strip().strip('"')
    if env and Path(env).is_file():
        return env
    try:
        from choreographer.browsers.chromium import Chromium  # kaleido 使用的瀏覽器探測

        found = Chromium.find_browser(skip_local=False)
        if found and Path(str(found)).is_file():
            return str(found)
    except Exception:
        pass
    for path in _WINDOWS_CANDIDATES:
        if Path(path).is_file():
            return path
    for name in _PATH_NAMES:
        found = shutil.which(name)
        if found:
            return found
    return None


def count_pages(pdf: bytes) -> int:
    """數 PDF 的頁面物件（Chrome 輸出的 PDF 以 /Type /Page 標記每一頁，/Pages 是頁面樹，不算）。"""
    return len(re.findall(rb"/Type\s*/Page(?![A-Za-z])", pdf))


def html_to_pdf(html: str, browser: str | None = None, timeout: int = PDF_TIMEOUT) -> bytes:
    """以無頭瀏覽器列印 HTML。失敗時丟 ExportError（訊息可直接顯示）。"""
    browser = browser or find_browser()
    if not browser:
        raise export_manager.ExportError("找不到 Chrome 或 Edge，無法產生 PDF。")
    with tempfile.TemporaryDirectory(prefix="sga_pdf_") as tmp:
        src, out, profile = Path(tmp) / "report.html", Path(tmp) / "report.pdf", Path(tmp) / "profile"
        src.write_text(html, encoding="utf-8")
        cmd = [browser, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run", "--disable-extensions",
               "--no-pdf-header-footer", f"--user-data-dir={profile}", f"--print-to-pdf={out}", src.as_uri()]
        if sys.platform.startswith("linux") and hasattr(os, "geteuid") and os.geteuid() == 0:
            cmd.insert(1, "--no-sandbox")  # 在 root 帳號的容器中 Chrome 必須關閉 sandbox
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise export_manager.ExportError(f"瀏覽器在 {timeout} 秒內沒有完成 PDF 列印。") from exc
        except OSError as exc:
            raise export_manager.ExportError(f"無法啟動瀏覽器：{exc}") from exc
        if not out.is_file() or out.stat().st_size < 1000:
            tail = (proc.stderr or b"").decode("utf-8", "replace").strip().splitlines()[-1:] or [""]
            raise export_manager.ExportError(f"瀏覽器沒有產生 PDF（結束代碼 {proc.returncode}）。{tail[0][:160]}")
        data = out.read_bytes()
    if not data.startswith(b"%PDF"):
        raise export_manager.ExportError("瀏覽器輸出的檔案不是有效的 PDF。")
    return data


# ---------------------------------------------------------------- 圖表
def _heatmap_spec(content: rp.ReportContent) -> dict:
    return {**gs.DEFAULT_SPEC, "chart": "heatmap", "cols": list(content.heatmap_columns), "method": content.options.method,
            "show_values": True, "show_sig": True, "show_legend": True}


def _pair_spec(item: rp.ChartItem) -> dict:
    return {**gs.DEFAULT_SPEC, "chart": "regression", "x": item.x, "y": item.y, "degree": 1, "show_ci": True, "show_equation": True,
            "show_legend": False}


def _figure(df: pd.DataFrame, schema: dict, spec: dict, size: tuple[int, int]):
    fig = ge.build_figure(df, schema, spec, mode="light", transparent=False).fig
    fig.update_layout(title=None, width=size[0], height=size[1])
    return fig


def build_visuals(content: rp.ReportContent, df: pd.DataFrame, schema: dict, prefer_png: bool = True) -> tuple[dict, str, list[str]]:
    """產生報告用的圖。回傳 (images, 模式, 備註)。PNG 失敗（kaleido／Chrome 不可用）時整份改用內嵌的互動圖。"""
    notes: list[str] = []
    jobs: list[tuple[str, dict, tuple[int, int]]] = []
    if len(content.heatmap_columns) >= 2:
        jobs.append(("heatmap", _heatmap_spec(content), HEATMAP_SIZE))
    jobs += [(it.key, _pair_spec(it), (PNG_WIDTH, PNG_HEIGHT)) for it in content.charts]
    images: dict = {}
    mode = "png" if prefer_png else "html"
    for key, spec, size in jobs:
        try:
            fig = _figure(df, schema, spec, size)
        except (ge.GraphIncomplete, ge.GraphError) as exc:
            notes.append(f"圖表「{key}」無法產生：{exc}")
            continue
        if mode == "png":
            try:
                images[key] = ("png", export_manager.figure_to_png_bytes(fig, size[0], size[1], 2))
                continue
            except export_manager.ExportError as exc:
                mode = "html"
                notes.append("圖表轉成 PNG 失敗（kaleido 需要 Chrome 或 Chromium），報告改用內嵌的互動圖：" + str(exc).splitlines()[0])
        fig.update_layout(width=None, height=330)
        first = not any(v[0] == "html" for v in images.values())
        images[key] = ("html", fig.to_html(full_html=False, include_plotlyjs=True if first else False,
                                           config={"displaylogo": False, "responsive": True}))
    if mode == "html":  # 已經轉成 PNG 的圖也換成互動圖，版面才一致
        for key, spec, size in jobs:
            if key in images and images[key][0] == "png":
                try:
                    fig = _figure(df, schema, spec, size)
                    fig.update_layout(width=None, height=330)
                    first = not any(v[0] == "html" for v in images.values())
                    images[key] = ("html", fig.to_html(full_html=False, include_plotlyjs=True if first else False,
                                                       config={"displaylogo": False, "responsive": True}))
                except (ge.GraphIncomplete, ge.GraphError):
                    images.pop(key, None)
    return images, mode, notes


# ---------------------------------------------------------------- 主流程
def generate(df: pd.DataFrame, schema: dict, columns: list[str], options: rp.ReportOptions, file_name: str, source_label: str,
             rows_raw: int, steps: list[str], make_pdf: bool = True, browser: str | None = None) -> ReportResult:
    """產生報告。可預期的錯誤丟 rp.ReportError；PDF 產生不了時 result.pdf 為 None，原因寫在 result.notes。"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    content = rp.build_content(df, schema, columns, options, file_name, source_label, rows_raw, steps, now)
    images, mode, notes = build_visuals(content, df, schema, prefer_png=True)
    notes = content.notes + notes
    html = rp.render_html(content, images)
    result = ReportResult(content, html, None, 0, images, notes, mode)
    if not make_pdf:
        return result
    if mode == "html":
        result.notes.append("因為圖表無法轉成圖片，未產生 PDF；請下載 HTML 報告，用瀏覽器開啟後「列印 → 另存為 PDF」。")
        return result
    try:
        pdf = html_to_pdf(html, browser)
    except export_manager.ExportError as exc:
        result.notes.append(f"PDF 未產生：{exc} 請下載 HTML 報告，用瀏覽器開啟後「列印 → 另存為 PDF」；"
                            f"或設定環境變數 {BROWSER_ENV} 指向 chrome.exe／msedge.exe。")
        return result
    result.pdf, result.pages = pdf, count_pages(pdf)
    return result


def default_file_stem(file_name: str) -> str:
    stem = Path(file_name).stem if file_name else "report"
    stem = "".join(ch if (ch.isalnum() or ch in " ._-") else "_" for ch in stem).strip(" .") or "report"
    return f"{stem}_高相關報告"
