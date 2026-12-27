"""「專案與匯出」頁用的匯出組裝：處理後資料、三種分析結果的 Excel、圖表 HTML／PNG，以及全部打包成 ZIP。

不直接讀寫 st.session_state：呼叫端把資料與設定傳進來，所以可以單獨測試。
各分析頁面的設定（settings）就是 session_state 中 gb_s_／ds_s_／co_s_／rg_s_ 開頭的值；
還沒開過的頁面沒有設定，這裡用與頁面相同的預設值，並在說明中註明。
"""
from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from core import correlation as co
from core import descriptive_stats as ds
from core import graph_engine as ge
from core import graph_spec as gs
from core import regression as rg
from core import residual_diagnostics as rd
from core.pipeline import Pipeline
from utils import export_manager
from utils import regression_panel as panel

SOURCE_LABELS = {"processed": "處理後資料（Processed）", "raw": "原始資料（Raw，已依欄位型態轉換）"}
GetState = Callable[[str], tuple[pd.DataFrame, dict]]


@dataclass
class Bundle:
    files: dict[str, bytes] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------- 設定與預設值
def _source(settings: dict, prefix: str) -> str:
    value = settings.get(prefix + "source", "processed")
    return value if value in SOURCE_LABELS else "processed"


def _numeric(df: pd.DataFrame, schema: dict) -> list[str]:
    return [c for c in df.columns if schema[c]["role"] == "Numeric"]


def descriptive_settings(get_state: GetState, settings: dict) -> tuple[dict, bool]:
    """描述統計用的設定；回傳 (設定, 是否為預設值)。與描述統計頁相同的預設：前 6 個 Numeric 欄位。"""
    source = _source(settings, "ds_s_")
    df, schema = get_state(source)
    numeric = _numeric(df, schema)
    chosen = [c for c in (settings.get("ds_s_vars") or []) if c in numeric]
    used_default = not chosen
    by = settings.get("ds_s_by")
    return {"source": source, "chosen": chosen or numeric[:6], "by": by if by in df.columns and by not in chosen else None, "overall": bool(settings.get("ds_s_overall", True))}, used_default


def correlation_settings(get_state: GetState, settings: dict) -> tuple[dict, bool]:
    source = _source(settings, "co_s_")
    df, schema = get_state(source)
    numeric = _numeric(df, schema)
    chosen = [c for c in (settings.get("co_s_cols") or []) if c in numeric]
    used_default = len(chosen) < co.MIN_COLUMNS
    method = settings.get("co_s_method", "pearson")
    alpha = settings.get("co_s_alpha", 0.05)
    return {"source": source, "chosen": chosen if not used_default else numeric[:8], "method": method if method in co.METHODS else "pearson",
            "alpha": float(alpha) if isinstance(alpha, (int, float)) else 0.05}, used_default


def regression_settings(get_state: GetState, settings: dict) -> tuple[rg.ModelSpec | None, str, bool]:
    """迴歸用的設定；預設與迴歸頁相同：Y 是最後一個 Numeric 欄位、X 是其餘欄位的前 3 個。回傳 (ModelSpec 或 None, 資料來源, 是否預設)。"""
    source = _source(settings, "rg_s_")
    df, schema = get_state(source)
    numeric = _numeric(df, schema)
    y = settings.get("rg_s_y")
    xs = [c for c in (settings.get("rg_s_x") or []) if c in numeric and c != y]
    used_default = y not in numeric or not xs
    if y not in numeric:
        y = numeric[-1] if numeric else None
    if y is None or len(numeric) < 2:
        return None, source, True
    if not xs:
        xs = [c for c in numeric if c != y][:3]
    try:
        degree = int(settings.get("rg_s_degree", 1))
        alpha = float(settings.get("rg_s_alpha", 0.05))
    except (TypeError, ValueError):
        degree, alpha = 1, 0.05
    spec = rg.ModelSpec(y, tuple(xs), degree if degree in rg.DEGREES else 1, bool(settings.get("rg_s_interaction", False)) and len(xs) >= 2,
                        bool(settings.get("rg_s_intercept", True)), alpha if 0 < alpha < 1 else 0.05)
    return spec, source, used_default


def graph_spec_from_settings(settings: dict) -> dict:
    """與 Graph Builder 頁相同的方式，從各個 widget 的值組成圖表設定。"""
    spec = {name: settings.get("gb_s_" + name, gs.DEFAULT_SPEC[name]) for name in gs.SPEC_FIELDS}
    spec["cols"] = list(spec["cols"] or [])
    spec["color_single"] = settings.get("gb_s_color_pick", "") if settings.get("gb_s_use_custom") else ""
    return spec


# ---------------------------------------------------------------------- 資料
def processed_sheets(file_name: str, pipeline: Pipeline, source: str, source_label: str) -> dict[str, pd.DataFrame]:
    state = pipeline.current if source == "processed" else pipeline.base
    steps = pd.DataFrame(pipeline.history()) if pipeline.steps else pd.DataFrame({"說明": ["尚未執行任何前處理步驟（處理後資料等同原始資料）"]})
    schema = pd.DataFrame([{"欄位": c, "資料型態": info["dtype"], "分析角色": info["role"]} for c, info in state.schema.items()])
    setup = pd.DataFrame({
        "項目": ["原始檔案", "匯出內容", "列數", "欄數", "已套用的前處理步驟數", "說明"],
        "內容": [file_name, source_label, len(state.df), state.df.shape[1], pipeline.pointer, "處理後資料不會覆蓋原始資料；原始檔案維持原樣。"],
    })
    return {"資料": state.df, "前處理步驟": steps, "欄位型態": schema, "說明": setup}


# ---------------------------------------------------------------------- 分析結果
def descriptive_workbook(get_state: GetState, settings: dict) -> tuple[bytes | None, str]:
    cfg, default = descriptive_settings(get_state, settings)
    df, schema = get_state(cfg["source"])
    if not cfg["chosen"]:
        return None, "描述統計：沒有 Numeric 欄位，未產生。"
    try:
        result = ds.describe(df, schema, cfg["chosen"], by=cfg["by"], include_overall=cfg["overall"])
        data = export_manager.to_excel_bytes(ds.export_sheets(result, SOURCE_LABELS[cfg["source"]], len(df), cfg["chosen"], cfg["by"]))
    except (ds.DescribeError, export_manager.ExportError) as exc:
        return None, f"描述統計：未產生（{exc}）"
    return data, "描述統計：" + ("尚未在「描述統計」頁設定，使用預設（前 6 個 Numeric 欄位）。" if default else "使用「描述統計」頁目前的設定。")


def correlation_workbook(get_state: GetState, settings: dict) -> tuple[bytes | None, str]:
    cfg, default = correlation_settings(get_state, settings)
    df, schema = get_state(cfg["source"])
    if len(cfg["chosen"]) < co.MIN_COLUMNS:
        return None, f"相關矩陣：Numeric 欄位不足 {co.MIN_COLUMNS} 個，未產生。"
    try:
        analysis = co.correlation_analysis(df, cfg["chosen"], cfg["method"], schema)
        pairs = co.pairs_table(analysis, cfg["alpha"], "abs_r")
        data = export_manager.to_excel_bytes(co.export_sheets(analysis, pairs, SOURCE_LABELS[cfg["source"]], cfg["method"], cfg["alpha"], cfg["chosen"]))
    except (co.CorrelationError, export_manager.ExportError) as exc:
        return None, f"相關矩陣：未產生（{exc}）"
    return data, "相關矩陣：" + ("尚未在「相關性分析」頁設定，使用預設（前 8 個 Numeric 欄位、Pearson）。" if default else "使用「相關性分析」頁目前的設定。")


def regression_workbook(get_state: GetState, settings: dict) -> tuple[bytes | None, str]:
    spec, source, default = regression_settings(get_state, settings)
    if spec is None:
        return None, "迴歸結果：Numeric 欄位不足（至少 2 個），未產生。"
    df, schema = get_state(source)
    try:
        result = rg.fit(df, schema, spec)
        diag = rd.diagnose(result, df, schema, spec.alpha)
        data = export_manager.to_excel_bytes(panel.export_sheets(result, diag, SOURCE_LABELS[source]))
    except (rg.RegressionError, export_manager.ExportError) as exc:
        return None, f"迴歸結果：未產生（{exc}）"
    text = f"Y = {spec.y}，X = {'、'.join(spec.xs)}，階數 {spec.degree}"
    return data, "迴歸結果：" + (f"尚未在「迴歸分析」頁設定，使用預設（{text}）。" if default else f"使用「迴歸分析」頁目前的設定（{text}）。")


# ---------------------------------------------------------------------- 圖表
def render_graph(get_state: GetState, spec: dict, source: str, kind: str, title: str) -> bytes:
    """kind：html 或 png。一律淺色、實色背景。設定不完整或不合理時丟 ge.GraphIncomplete／ge.GraphError。"""
    df, schema = get_state(source)
    fig = ge.build_figure(df, schema, spec, mode="light", transparent=False).fig
    if kind == "png":
        return export_manager.figure_to_png_bytes(fig, 1200, fig.layout.height, 2)
    return export_manager.figure_to_html_bytes(fig, title or "Statistical Graphical Analysis 圖表")


def graph_files(get_state: GetState, settings: dict, saved_configs: dict[str, dict], include_png: bool) -> tuple[dict[str, bytes], list[str]]:
    """目前 Graph Builder 的圖，加上所有已儲存的圖表設定，各輸出一份 HTML（可選 PNG）。"""
    files: dict[str, bytes] = {}
    notes: list[str] = []
    jobs: list[tuple[str, dict, str]] = []
    current = graph_spec_from_settings(settings)
    missing = [slot for slot in gs.REQUIRED.get(current["chart"], []) if not current.get(slot)]
    if missing:
        notes.append("圖表：Graph Builder 目前沒有完整的設定，沒有輸出「目前的圖」。")
    else:
        jobs.append(("目前的圖", current, settings.get("gb_s_source", "processed")))
    for name, spec in saved_configs.items():
        full = {**gs.DEFAULT_SPEC, **spec}
        jobs.append((name, full, settings.get("gb_s_source", "processed")))
    used: set[str] = set()
    for name, spec, source in jobs:
        source = source if source in SOURCE_LABELS else "processed"
        stem = "".join(ch if (ch.isalnum() or ch in " ._-") else "_" for ch in name).strip(" .") or "chart"
        base, n = stem, 2
        while stem in used:
            stem, n = f"{base}_{n}", n + 1
        used.add(stem)
        kinds = ["html"] + (["png"] if include_png else [])
        for kind in kinds:
            try:
                files[f"圖表/{stem}.{kind}"] = render_graph(get_state, spec, source, kind, spec.get("title") or name)
            except (ge.GraphIncomplete, ge.GraphError) as exc:
                notes.append(f"圖表「{name}」：未輸出（{exc}）")
                break
            except export_manager.ExportError as exc:
                notes.append(f"圖表「{name}」：{kind.upper()} 未輸出（{str(exc).splitlines()[0]}）")
    return files, notes


# ---------------------------------------------------------------------- 全部打包
def build_zip(file_name: str, pipeline: Pipeline, get_state: GetState, settings: dict, saved_configs: dict[str, dict], project_bytes: bytes | None,
              include_png: bool = False) -> tuple[bytes, list[str]]:
    """把處理後資料（CSV＋Excel）、三種分析結果、圖表與專案檔打成一個 ZIP；回傳 (ZIP 內容, 說明列表)。"""
    notes: list[str] = []
    entries: dict[str, bytes] = {}
    stem = file_name.rsplit(".", 1)[0] or "data"
    state = pipeline.current
    try:
        entries[f"處理後資料/{stem}_處理後.csv"] = export_manager.to_csv_bytes(state.df)
        entries[f"處理後資料/{stem}_處理後.xlsx"] = export_manager.to_excel_bytes(processed_sheets(file_name, pipeline, "processed", SOURCE_LABELS["processed"]))
    except export_manager.ExportError as exc:
        notes.append(f"處理後資料：Excel 未產生（{exc}）")
    for label, builder, name in (("描述統計", descriptive_workbook, "描述統計.xlsx"), ("相關矩陣", correlation_workbook, "相關矩陣.xlsx"),
                                 ("迴歸結果", regression_workbook, "迴歸結果.xlsx")):
        data, note = builder(get_state, settings)
        notes.append(note)
        if data is not None:
            entries[f"分析結果/{name}"] = data
    figures, figure_notes = graph_files(get_state, settings, saved_configs, include_png)
    entries.update(figures)
    notes += figure_notes
    if project_bytes is not None:
        entries["專案檔.sga.json"] = project_bytes
    entries["說明.txt"] = ("Statistical Graphical Analysis 匯出內容\n\n" + "\n".join(f"- {n}" for n in notes) + "\n\n"
                         "圖表檔一律使用淺色、實色背景。分析結果只描述資料中的關聯，不是因果證明。\n").encode("utf-8")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return buffer.getvalue(), notes

