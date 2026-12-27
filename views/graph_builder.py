"""Graph Builder：欄位選擇式的互動繪圖。

版面：左＝資料欄位區；中＝圖表設定區（欄位選擇器與選項）；下方＝圖表顯示區。
Python 的 Streamlit 沒有穩定的欄位拖曳元件，因此以選擇器取代拖曳（Phase 0 已同意）。
"""
import json
import re

import pandas as pd
import streamlit as st

from core import graph_engine as ge
from core import graph_spec as gs
from utils import export_manager
from utils import session_manager as session

PREFIX = "gb_s_"  # 圖表設定相關的 widget key 前綴；app.py 會在換頁時保留這些值
ROLE_TAGS = {"Numeric": "🔢 Numeric", "Categorical": "🏷️ Categorical", "DateTime": "📅 DateTime", "Identifier": "🆔 Identifier"}
SLOT_SHORT = {"x": "X", "y": "Y", "color": "顏色", "size": "大小", "facet": "Facet", "cols": "欄位"}
PLOT_CONFIG = {
    "displaylogo": False, "scrollZoom": True, "responsive": True,
    "toImageButtonOptions": {"format": "png", "filename": "sga_chart", "scale": 2},
    "modeBarButtonsToRemove": ["lasso2d"],
}

st.title("Graph Builder")
session.show_flash()

dataset, pipeline = session.get_dataset(), session.get_pipeline()
if dataset is None or pipeline is None:
    st.info("尚未匯入資料。請先到左側「資料匯入」上傳檔案。")
    st.stop()


def sk(name: str) -> str:
    return PREFIX + name


def ensure(name: str, default, valid=None) -> str:
    """確保 session_state 有合法的值（不傳 default 給 widget，避免 Streamlit 的雙重設定警告）。"""
    key = sk(name)
    current = st.session_state.get(key, "__missing__")
    if isinstance(current, str) and current == "__missing__" or (valid is not None and current not in valid):
        st.session_state[key] = default
    return key


def theme_mode() -> str:
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


def apply_spec(spec: dict, columns: list[str], label: str) -> None:
    """按鈕的 callback：把設定寫回各個 widget。找不到的欄位會被清除並提醒。"""
    missing = []
    for name in gs.SPEC_FIELDS:
        if name not in spec or name == "color_single":
            continue
        value = spec[name]
        if name in ("x", "y", "color", "size", "facet") and value:
            if value not in columns:
                missing.append(value)
                value = None
        elif name == "cols":
            missing += [c for c in value if c not in columns]
            value = [c for c in value if c in columns]
        st.session_state[sk(name)] = value
    st.session_state[sk("use_custom")] = bool(spec.get("color_single"))
    if spec.get("color_single"):
        st.session_state[sk("color_pick")] = spec["color_single"]
    session.flash(f"已載入圖表設定：{label}", "success")
    if missing:
        session.flash("目前資料中找不到這些欄位，已清除：" + "、".join(dict.fromkeys(missing)), "warning")


# ================================================================== 資料來源
source = st.radio(
    "資料來源", ["processed", "raw"], horizontal=True, key=ensure("source", "processed", ["processed", "raw"]),
    format_func={"processed": "處理後資料（Processed）", "raw": "原始資料（Raw，已依欄位型態轉換）"}.get,
)
if source == "processed":
    df, schema = pipeline.current.df, pipeline.current.schema
else:
    df, schema = pipeline.base.df, pipeline.base.schema
levels = {c: int(df[c].nunique(dropna=True)) for c in df.columns}
st.caption(f"{len(df):,} 列 × {df.shape[1]} 欄。Hover 看數值，滾輪縮放，拖曳平移；右上角工具列可下載 PNG。")

fields_col, config_col = st.columns([1, 2.3], gap="large")
fields_box = fields_col.container()

# ================================================================== 圖表設定區
with config_col:
    st.markdown("**圖表設定**")
    chart = st.selectbox("圖表類型", gs.CHART_ORDER, format_func=gs.CHART_NAMES.get, key=ensure("chart", "scatter", gs.CHART_ORDER))
    roles = gs.SLOT_ROLES[chart]

    def eligible(slot: str) -> tuple[list[str], list[str]]:
        allowed = roles[slot]
        category_like = slot in ("color", "facet") or (slot == "x" and chart in ("box", "violin", "bar"))
        cap = {"color": gs.MAX_COLOR_GROUPS, "facet": gs.MAX_FACETS, "x": gs.MAX_X_LEVELS}.get(slot)
        keep, hidden = [], []
        for c in df.columns:
            role = schema[c]["role"]
            if role not in allowed:
                continue
            if category_like and role != "DateTime" and not (chart == "scatter" and slot == "color" and role == "Numeric") and levels[c] > cap:
                if role != "Numeric":  # 連續數值欄本來就不適合分組，不必逐一列出
                    hidden.append(f"{c}（{levels[c]} 種）")
                continue
            keep.append(c)
        return keep, hidden

    def default_for(slot: str, options: list[str]) -> str | None:
        numeric = [c for c in options if schema[c]["role"] == "Numeric"]
        if slot == "x":
            pool = numeric if chart not in ("box", "violin", "bar") else [c for c in options if schema[c]["role"] == "Categorical"]
            return (pool or [None])[0]
        if slot == "y":
            used = st.session_state.get(sk("x"))
            return next((c for c in options if c != used and schema[c]["role"] == "Numeric"), None)
        return None

    def render_slot(slot: str) -> None:
        options, hidden = eligible(slot)
        choices = [None] + options
        key = ensure(slot, default_for(slot, options), choices)
        st.selectbox(
            gs.SLOT_LABELS[slot] + ("" if slot in gs.REQUIRED[chart] else "（選填）"), choices, key=key,
            format_func=lambda c: "（無）" if c is None else f"{c}（{schema[c]['role']}）", placeholder="（未選擇）",
        )
        hint = gs.SLOT_HINTS.get(chart, {}).get(slot)
        if hint:
            st.caption(hint)
        if hidden:
            st.caption("未列出（值的種類超過上限）：" + "、".join(hidden))

    slots = [s for s in ("x", "y", "color", "size", "facet") if s in roles]
    for i in range(0, len(slots), 2):
        for column, slot in zip(st.columns(2), slots[i : i + 2]):
            with column:
                render_slot(slot)
    if "cols" in roles:
        numeric_cols = [c for c in df.columns if schema[c]["role"] == "Numeric"]
        low, high = gs.COLS_LIMITS[chart]
        current = [c for c in st.session_state.get(sk("cols"), []) if c in numeric_cols]
        st.session_state[sk("cols")] = current or numeric_cols[: min(6, high)]
        st.multiselect(f"{gs.SLOT_LABELS['cols']}（{low}～{high} 個）", numeric_cols, key=sk("cols"), placeholder="選擇數值欄位")

    # ---------------------------------------------------------- 圖表選項
    st.markdown("**圖表選項**")
    option_columns = st.columns(3)
    for i, name in enumerate(gs.OPTIONS[chart]):
        with option_columns[i % 3]:
            if name in ("show_mean", "show_sd", "show_ci", "markers", "show_values", "show_sig", "show_box", "show_equation", "show_upper", "y_from_zero"):
                labels = {
                    "show_mean": "顯示平均值", "show_sd": "顯示標準差（±1 SD）", "show_ci": "顯示 95% 信賴區間", "markers": "顯示資料點標記",
                    "show_values": "在格子中顯示數值", "show_sig": "數值後標示顯著性（* P<0.05、** P<0.01、*** P<0.001）", "show_box": "小提琴內顯示箱形", "show_equation": "顯示方程式與 R²",
                    "show_upper": "同時顯示上三角", "y_from_zero": "Y 軸從 0 開始",
                }
                st.checkbox(labels[name], key=ensure(name, gs.DEFAULT_SPEC[name]))
            elif name == "bins":
                st.number_input("區間數（0＝自動）", min_value=0, max_value=200, step=1, key=ensure(name, 0))
            elif name == "barmode":
                st.selectbox("分組呈現", list(gs.BARMODE_NAMES), format_func=gs.BARMODE_NAMES.get, key=ensure(name, "overlay", list(gs.BARMODE_NAMES)))
            elif name == "histnorm":
                st.selectbox("縱軸", list(gs.HISTNORM_NAMES), format_func=gs.HISTNORM_NAMES.get, key=ensure(name, "count", list(gs.HISTNORM_NAMES)))
            elif name == "points":
                st.selectbox("資料點", list(gs.POINTS_NAMES), format_func=gs.POINTS_NAMES.get, key=ensure(name, "outliers", list(gs.POINTS_NAMES)))
            elif name == "agg":
                aggs = ["mean", "median", "sum", "count"] if chart == "bar" else ["none", "mean", "median"]
                st.selectbox("彙總方式", aggs, format_func=gs.AGG_NAMES.get, key=ensure(name, "mean", aggs))
            elif name == "method":
                st.selectbox("相關係數", list(gs.METHOD_NAMES), format_func=gs.METHOD_NAMES.get, key=ensure(name, "pearson", list(gs.METHOD_NAMES)))
            elif name == "degree":
                st.selectbox("模型次數", [1, 2, 3], format_func=gs.DEGREE_NAMES.get, key=ensure(name, 1, [1, 2, 3]))
            elif name == "resid_axis":
                st.selectbox("橫軸", list(gs.RESID_AXIS_NAMES), format_func=gs.RESID_AXIS_NAMES.get, key=ensure(name, "predicted", list(gs.RESID_AXIS_NAMES)))

    with st.expander("外觀：標題、軸標題、點與顏色", key="gbx_look"):
        a, b, c = st.columns(3)
        a.text_input("圖表標題（留空＝自動）", key=ensure("title", ""))
        b.text_input("X 軸標題（留空＝欄位名稱）", key=ensure("x_title", ""))
        c.text_input("Y 軸標題（留空＝欄位名稱）", key=ensure("y_title", ""))
        a, b, c = st.columns(3)
        a.slider("點的大小", 3, 16, key=ensure("point_size", 7))
        b.slider("透明度", 0.2, 1.0, step=0.05, key=ensure("opacity", 0.8))
        c.checkbox("顯示圖例", key=ensure("show_legend", True))
        a, b = st.columns(2)
        a.checkbox("自訂單一顏色（未使用「顏色／分組」時）", key=ensure("use_custom", False))
        if st.session_state[sk("use_custom")]:
            b.color_picker("顏色", key=ensure("color_pick", ge.CATEGORICAL["light"][0]))

# ---------------------------------------------------------------- 組合目前設定
spec = {name: st.session_state.get(sk(name), gs.DEFAULT_SPEC[name]) for name in gs.SPEC_FIELDS}
spec["chart"] = chart
spec["cols"] = list(spec["cols"] or [])
spec["color_single"] = st.session_state.get(sk("color_pick"), "") if st.session_state.get(sk("use_custom")) else ""

# ================================================================== 資料欄位區
usage: dict[str, list[str]] = {}
for slot in roles:
    value = spec.get(slot)
    for column in (value if slot == "cols" else [value] if value else []):
        usage.setdefault(column, []).append(SLOT_SHORT[slot])
with fields_box:
    st.markdown("**資料欄位**")
    st.dataframe(
        pd.DataFrame(
            {"欄位": list(df.columns), "角色": [ROLE_TAGS[schema[c]["role"]] for c in df.columns], "用於": ["、".join(usage.get(c, [])) for c in df.columns]}
        ),
        hide_index=True, width="stretch", height=min(35 * len(df.columns) + 38, 420),
    )
    st.caption("Identifier（Lot、Wafer 等識別碼）只能當分組使用，不會被當成數值計算。請用右側選擇器配置欄位。")

# ================================================================== 圖表顯示區
st.divider()
result = None
try:
    result = ge.build_figure(df, schema, spec, mode=theme_mode())
except ge.GraphIncomplete as exc:
    st.info(str(exc))
except ge.GraphError as exc:
    st.warning(str(exc))
except Exception as exc:  # 理論上不該發生；顯示出來讓使用者回報，而不是整頁當掉
    st.error(f"繪圖時發生非預期的錯誤：{type(exc).__name__}: {exc}")

if result is not None:
    st.plotly_chart(result.fig, width="stretch", theme=None, config=PLOT_CONFIG, key="gb_chart")
    for note in result.notes:
        st.caption(note)
    if result.table is not None:
        with st.expander(result.table_title or "統計摘要", expanded=chart in ("regression", "residual"), key="gbx_table"):
            st.dataframe(result.table, hide_index=True, width="stretch")

    # ------------------------------------------------------------ 匯出
    with st.expander("匯出圖表（PNG／HTML）", key="gbx_export"):
        st.caption("匯出的檔案一律使用淺色、實色背景，方便貼進報告。也可用圖表右上角的相機圖示下載目前畫面的 PNG。")
        token = json.dumps({"s": spec, "src": source, "v": [session.dataset_version(), pipeline.version]}, sort_keys=True, default=str)
        store = st.session_state.setdefault("gbstore_exports", {})
        stem = re.sub(r"[^\w .\-]", "_", dataset.file_name.rsplit(".", 1)[0]).strip() or "chart"

        def export_cell(label: str, kind: str, build, file_name: str, mime: str) -> None:
            if st.button(f"產生 {label}", key=f"gbbtn_gen_{kind}"):
                with st.spinner("產生檔案中…"):
                    try:
                        figure = ge.build_figure(df, schema, spec, mode="light", transparent=False).fig
                        store[kind] = {"token": token, "bytes": build(figure)}
                    except export_manager.ExportError as exc:
                        store.pop(kind, None)
                        st.error(str(exc))
            entry = store.get(kind)
            if entry and entry["token"] == token:
                st.download_button(f"下載 {file_name}", entry["bytes"], file_name, mime, key=f"gbbtn_dl_{kind}")
            elif entry:
                st.caption("圖表設定已變動，請重新產生。")

        left, right = st.columns(2)
        with left:
            export_cell("PNG", "png", lambda f: export_manager.figure_to_png_bytes(f, 1200, f.layout.height, 2), f"{stem}_{chart}.png", "image/png")
        with right:
            export_cell("HTML", "html", lambda f: export_manager.figure_to_html_bytes(f, spec.get("title") or "Statistical Graphical Analysis 圖表"), f"{stem}_{chart}.html", "text/html")

# ================================================================== 圖表設定保存
with st.expander("圖表設定：保存與載入", key="gbx_config"):
    st.caption("設定存在這次瀏覽器工作階段中；重新整理頁面會清除。要長期保存請下載 JSON 檔（Phase 6 會整合進專案檔）。")
    saved = st.session_state.setdefault("gbstore_saved", {})
    columns_now = list(df.columns)
    name = st.text_input("設定名稱", key="gbbtn_name", placeholder="例如：膜厚 vs HF Power（依腔體）")
    c1, c2 = st.columns(2)
    if c1.button("儲存目前設定", key="gbbtn_save", disabled=not name.strip()):
        saved[name.strip()] = dict(spec)
        st.success(f"已儲存「{name.strip()}」。")
    c2.download_button("下載目前設定（JSON）", export_manager.spec_to_json_bytes(spec, name.strip()), "sga_graph_config.json", "application/json", key="gbbtn_dl_json")

    if saved:
        pick = st.selectbox("已儲存的設定", list(saved), key="gbbtn_pick")
        d1, d2 = st.columns(2)
        d1.button("載入", key="gbbtn_load", on_click=apply_spec, args=(saved[pick], columns_now, pick))
        if d2.button("刪除", key="gbbtn_delete"):
            saved.pop(pick, None)
            st.rerun()
    uploaded = st.file_uploader("或上傳設定檔（.json）", type=["json"], key="gbbtn_upload")
    if uploaded is not None:
        try:
            label, loaded = export_manager.spec_from_json_bytes(uploaded.getvalue())
        except export_manager.ExportError as exc:
            st.error(str(exc))
        else:
            st.button(f"套用上傳的設定{'：' + label if label else ''}", key="gbbtn_apply_upload", on_click=apply_spec, args=(loaded, columns_now, label or uploaded.name))
