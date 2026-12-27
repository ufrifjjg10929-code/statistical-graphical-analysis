"""匯出 Excel / CSV。"""
from __future__ import annotations

import io

import pandas as pd

EXCEL_MAX_ROWS = 1_048_575  # 扣掉標題列


class ExportError(Exception):
    """可直接顯示給使用者的匯出錯誤。"""


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """utf-8-sig（含 BOM），Excel 直接開啟中文不會亂碼。"""
    return df.to_csv(index=False).encode("utf-8-sig")


def to_excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    for name, df in sheets.items():
        if len(df) > EXCEL_MAX_ROWS:
            raise ExportError(f"「{name}」有 {len(df):,} 列，超過 Excel 的上限，請改匯出 CSV。")
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name[:31], index=False)
            for row in writer.sheets[name[:31]].iter_rows():
                for cell in row:
                    if cell.data_type == "f":  # 資料中以 = 開頭的文字，不讓 Excel 當公式執行
                        cell.data_type = "s"
    return buffer.getvalue()


# ---------------------------------------------------------------- 圖表匯出與圖表設定檔
CONFIG_TYPE = "sga_graph_config"
CONFIG_VERSION = 1


def figure_to_png_bytes(fig, width: int = 1200, height: int | None = None, scale: int = 2) -> bytes:
    """以 kaleido 輸出 PNG。kaleido 需要本機有 Chrome / Chromium，沒有時給出可操作的說明。"""
    try:
        return fig.to_image(format="png", width=width, height=height or fig.layout.height or 600, scale=scale)
    except Exception as exc:  # kaleido / Chrome 的各種失敗都轉成同一種提示
        raise ExportError(
            "伺服器端 PNG 匯出失敗（kaleido 需要本機安裝 Chrome 或 Chromium）。\n"
            "替代方式 1：使用圖表右上角工具列的相機圖示，直接下載 PNG。\n"
            "替代方式 2：在 Anaconda Prompt 執行 `plotly_get_chrome` 安裝 Chrome 後重試。\n"
            f"原始錯誤：{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"
        ) from exc


def figure_to_html_bytes(fig, title: str = "Statistical Graphical Analysis 圖表") -> bytes:
    """獨立的 HTML（內含 plotly.js，離線也能開，互動功能完整）。"""
    html = fig.to_html(include_plotlyjs=True, full_html=True, config={"displaylogo": False, "scrollZoom": True, "responsive": True})
    return html.replace("<head>", f'<head><meta charset="utf-8"><title>{title}</title>', 1).encode("utf-8")


def spec_to_json_bytes(spec: dict, name: str = "") -> bytes:
    import json

    from core import graph_spec as gs

    payload = {"type": CONFIG_TYPE, "version": CONFIG_VERSION, "name": name, "spec": {k: spec.get(k, gs.DEFAULT_SPEC[k]) for k in gs.SPEC_FIELDS}}
    return json.dumps(payload, ensure_ascii=False, indent=2, default=str).encode("utf-8")


def spec_from_json_bytes(content: bytes) -> tuple[str, dict]:
    """讀取圖表設定檔，回傳 (名稱, spec)。只保留已知欄位並檢查數值範圍。"""
    import json

    from core import graph_spec as gs

    try:
        payload = json.loads(content.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ExportError("無法讀取設定檔：不是有效的 JSON。") from exc
    if not isinstance(payload, dict) or payload.get("type") != CONFIG_TYPE or not isinstance(payload.get("spec"), dict):
        raise ExportError("這不是 Statistical Graphical Analysis 的圖表設定檔。")
    raw = payload["spec"]
    spec = {k: raw[k] for k in gs.SPEC_FIELDS if k in raw}
    if spec.get("chart") not in gs.CHART_ORDER:
        raise ExportError(f"設定檔中的圖表類型無法辨識：{spec.get('chart')}")
    try:
        if "point_size" in spec:
            spec["point_size"] = int(min(max(float(spec["point_size"]), 2), 30))
        if "opacity" in spec:
            spec["opacity"] = float(min(max(float(spec["opacity"]), 0.05), 1.0))
        if "degree" in spec:
            spec["degree"] = int(spec["degree"]) if int(spec["degree"]) in (1, 2, 3) else 1
        if "bins" in spec:
            spec["bins"] = int(min(max(int(spec["bins"]), 0), 200))
    except (TypeError, ValueError) as exc:
        raise ExportError("設定檔中的數值格式不正確。") from exc
    wrong = [k for k, v in spec.items() if isinstance(gs.DEFAULT_SPEC[k], bool) and not isinstance(v, bool)]
    if wrong:
        raise ExportError(f"設定檔中的選項格式不正確（應為 true／false）：{'、'.join(wrong)}")
    if "cols" in spec and not isinstance(spec["cols"], list):
        raise ExportError("設定檔中的「數值欄位」格式不正確。")
    return str(payload.get("name") or ""), spec
