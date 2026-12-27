"""資料前處理頁面。

Raw Data 永遠不被修改：所有處理都記錄成「步驟」，由 Pipeline 從原始資料重播出 Processed Data。
每個動作都先預覽（顯示影響筆數），按下套用才會寫入處理紀錄，並可 Undo / Redo。
"""
import re
import zlib

import numpy as np
import pandas as pd
import streamlit as st

from core import data_processor as dp
from core import data_restructure as dr
from core import data_transformer as dtf
from core import data_validator as validator
from core.graph_engine import outlier_boxplot
from core.pipeline import make_step
from core.process_types import ProcessError, numeric_array, unique_name
from utils import export_manager
from utils import session_manager as session

st.title("資料前處理")
session.show_flash()

dataset = session.get_dataset()
pipeline = session.get_pipeline()
if dataset is None or pipeline is None:
    st.info("尚未匯入資料。請先到左側「資料匯入」上傳檔案。")
    st.stop()

state = pipeline.current
schema = state.schema
MAX_PREVIEW_ROWS = 100
MAX_CHOICES = 2000  # 類別值超過這個數量時，改用文字輸入


def key(name: str) -> str:
    """widget key 含資料版本與處理版本：資料或步驟一變動，所有輸入元件就回到預設值，避免殘留已不存在的欄位。"""
    return f"dp_{name}_{session.dataset_version()}_{pipeline.version}"


def label(column: str) -> str:
    return f"{column}（{schema[column]['role']}）"


def columns_with_role(*roles: str) -> list[str]:
    return [c for c in state.df.columns if schema[c]["role"] in roles]


def show_preview_rows(df: pd.DataFrame, caption: str) -> None:
    st.caption(f"{caption}（最多顯示 {MAX_PREVIEW_ROWS} 筆；最左側數字為原始資料中的列索引）")
    st.dataframe(df.head(MAX_PREVIEW_ROWS), width="stretch")


def run_step(step: dict, button_label: str, name: str, confirm_text: str | None = None) -> None:
    """預覽 → （必要時）使用者確認 → 套用。"""
    try:
        result = pipeline.preview(step)
    except ProcessError as exc:
        st.warning(str(exc))
        return
    new_state, detail = result
    st.info(
        f"**預覽**：{detail}\n\n"
        f"資料列 {len(state.df):,} → {len(new_state.df):,}；欄位 {state.df.shape[1]} → {new_state.df.shape[1]}。"
        "尚未套用。"
    )
    confirmed = st.checkbox(confirm_text, key=key(f"{name}_confirm")) if confirm_text else True
    if st.button(button_label, type="primary", disabled=not confirmed, key=key(f"{name}_apply")):
        pipeline.apply(step, result)
        session.flash(f"已套用：{pipeline.steps[-1]['label']}　→　{detail}")
        st.rerun()


# ================================================================== 狀態列與 Undo / Redo
def status_bar() -> None:
    raw_rows, raw_cols = pipeline.base.df.shape
    rows, cols = state.df.shape
    c1, c2, c3 = st.columns(3)
    c1.metric("原始資料（Raw）", f"{raw_rows:,} 列 × {raw_cols} 欄")
    c2.metric(
        "處理後資料（Processed）",
        f"{rows:,} 列 × {cols} 欄",
        delta=f"{rows - raw_rows:+,} 列" if rows != raw_rows else None,
        delta_color="off",
    )
    c3.metric("已套用步驟", f"{pipeline.pointer} / {len(pipeline.steps)}")

    b1, b2, b3, _ = st.columns([1, 1, 1.5, 5])
    if b1.button("↶ Undo", disabled=not pipeline.can_undo, key="dp_undo", help="復原上一個步驟"):
        undone = pipeline.steps[pipeline.pointer - 1]["label"]
        pipeline.undo()
        session.flash(f"已復原：{undone}", "info")
        st.rerun()
    if b2.button("↷ Redo", disabled=not pipeline.can_redo, key="dp_redo", help="重做剛復原的步驟"):
        redone = pipeline.steps[pipeline.pointer]["label"]
        pipeline.redo()
        session.flash(f"已重做：{redone}", "info")
        st.rerun()
    if b3.button("回到原始資料", disabled=pipeline.pointer == 0, key="dp_restore", help="停用所有步驟，資料回到匯入時的樣子；步驟仍保留，可用 Redo 逐步還原"):
        pipeline.restore_raw()
        session.flash("已回到原始資料。處理步驟仍保留，可按 Redo 逐步還原；若再套用新步驟，這些步驟會被捨棄。", "info")
        st.rerun()


# ================================================================== 缺失值
def missing_section() -> None:
    df = state.df
    counts = df.isna().sum()
    table = pd.DataFrame(
        {
            "欄位": df.columns,
            "分析角色": [schema[c]["role"] for c in df.columns],
            "資料型態": [schema[c]["dtype"] for c in df.columns],
            "缺失筆數": counts.to_numpy(),
            "缺失比例 (%)": (counts / len(df) * 100).round(2).to_numpy(),
            "有效筆數": (len(df) - counts).to_numpy(),
        }
    )
    table = table[table["缺失筆數"] > 0]
    if table.empty:
        st.success("目前的資料沒有缺失值，不需要處理。")
        return
    st.markdown("**各欄位缺失值**（處理前請先確認）")
    st.dataframe(table, hide_index=True, width="stretch")
    rows_with_missing = int(df.isna().any(axis=1).sum())
    st.caption(f"共有 {int(counts.sum()):,} 個缺失儲存格，分布在 {rows_with_missing:,} 列。")

    names = {"keep": "保留缺失值，不處理", **dp.MISSING_METHOD_NAMES}
    method = st.radio("處理方式", list(names), format_func=names.get, key=key("miss_method"))
    if method == "keep":
        st.info("不會修改資料。後續的統計、相關性與迴歸會自動排除含缺失值的資料。")
        return

    missing_columns = table["欄位"].tolist()
    if method == "drop":
        allowed = missing_columns
    elif method in ("mean", "median"):
        allowed = [c for c in missing_columns if schema[c]["role"] == "Numeric"]
    else:
        allowed = [c for c in missing_columns if schema[c]["role"] in ("Numeric", "Categorical", "DateTime")]
    blocked = [c for c in missing_columns if c not in allowed]
    if blocked:
        reason = {
            "mean": "平均值只能用在 Numeric 欄位",
            "median": "中位數只能用在 Numeric 欄位",
        }.get(method, "識別碼（Identifier）不可用統計值或固定值填補，會產生不存在的編號")
        st.caption(f"以下欄位不適用此方式（{reason}）：{'、'.join(label(c) for c in blocked)}")
    if not allowed:
        st.info("沒有適合此處理方式的欄位，請改選其他方式。")
        return

    columns = st.multiselect(
        "套用欄位" if method != "drop" else "只要這些欄位任一個缺失，就刪除該列",
        allowed,
        default=[] if method == "drop" else allowed,
        format_func=label,
        key=key(f"miss_cols_{method}"),
    )
    value = None
    if method == "custom":
        value = st.text_input("自訂填補值", key=key("miss_value"), help="數值欄位請輸入數字；日期欄位請用 2026-01-05 格式。")
    if not columns:
        st.info("請選擇要處理的欄位。")
        return
    run_step(make_step("missing", method=method, columns=columns, value=value), "套用缺失值處理", "miss")


# ================================================================== 重複資料
def duplicate_section() -> None:
    original_columns = [c for c in state.df.columns if c not in state.derived]
    scope = st.radio(
        "判斷重複的依據",
        ["all", "subset"],
        format_func={"all": "整列完全相同（所有原始欄位）", "subset": "只比對指定欄位（例如 Lot ID ＋ Wafer ID）"}.get,
        horizontal=True,
        key=key("dup_scope"),
    )
    columns: list[str] = []
    if scope == "subset":
        columns = st.multiselect("比對欄位", original_columns, format_func=label, key=key("dup_cols"))
        if not columns:
            st.info("請選擇至少一個欄位。")
            return
    keep = st.selectbox("重複時保留", list(dp.KEEP_OPTIONS), format_func=dp.KEEP_OPTIONS.get, key=key("dup_keep"))

    mask = dp.duplicate_mask(state, columns or None, keep)
    n = int(mask.sum())
    c1, c2 = st.columns(2)
    c1.metric("重複資料列數", f"{n:,}")
    c2.metric("佔全部資料比例", f"{n / len(state.df) * 100:.2f} %")
    if n == 0:
        st.success("沒有找到重複資料。")
        return
    shown = state.df[mask]
    if columns:
        try:
            shown = shown.sort_values(columns, kind="stable")
        except TypeError:
            pass
    show_preview_rows(shown, "重複的資料列" + ("（已依比對欄位排序，方便對照）" if columns else ""))

    action = st.radio(
        "處理方式",
        ["drop", "mark"],
        format_func={"drop": "刪除重複資料", "mark": "保留全部資料，只新增「重複標記」欄位"}.get,
        key=key("dup_action"),
    )
    if action == "drop" and keep == "none":
        st.warning("「全部視為重複」搭配刪除，會連原本應保留的那一筆也一併刪掉。")
    run_step(make_step("duplicates", columns=columns, keep=keep, action=action), "套用重複資料處理", "dup")


# ================================================================== 離群值
OUTLIER_HELP = {
    "iqr": "下限 = Q1 − k×IQR，上限 = Q3 + k×IQR；k 預設 1.5。四分位數採 JMP 的 (n+1)p 定義。",
    "zscore": "標記 |z| 大於門檻者，z = (x − 平均值) ÷ 樣本標準差（n−1）；門檻預設 3。極端值會拉大標準差，因此對很極端的資料較不敏感。",
    "mad": "修正 Z 分數 = 0.6745 × (x − 中位數) ÷ MAD，標記絕對值大於門檻者（預設 3.5）；以中位數為中心，較不受極端值影響。",
    "custom": "依照自訂的下限／上限判定，超出範圍者視為離群值（可只設其中一端）。",
}
OUTLIER_ACTIONS = {
    "flag": "只標記（新增「欄位名_離群標記」欄，不改變資料列）　← 預設",
    "remove": "刪除離群值所在的資料列",
    "set_missing": "將離群值改為缺失值（保留該列）",
}


def outlier_section() -> None:
    numeric = columns_with_role("Numeric")
    if not numeric:
        st.info("沒有 Numeric 欄位可以檢查離群值。識別碼（Identifier）與類別欄位不會進入離群值判定。")
        return
    columns = st.multiselect("要檢查的數值欄位", numeric, default=numeric[:1], key=key("out_cols"))
    method = st.selectbox("判定方法", dp.OUTLIER_METHODS, format_func=dp.OUTLIER_METHOD_NAMES.get, key=key("out_method"))
    st.caption(OUTLIER_HELP[method])
    if not columns:
        st.info("請選擇至少一個欄位。")
        return

    params: dict = {"method": method}
    if method == "custom":
        first = numeric_array(state.df[columns[0]])
        first = first[np.isfinite(first)]
        low_default, high_default = (float(first.min()), float(first.max())) if first.size else (0.0, 0.0)
        a, b = st.columns(2)
        if a.checkbox("設定下限", value=True, key=key("out_use_low")):
            params["lower"] = float(a.number_input("下限", value=low_default, format="%g", key=key("out_low")))
        if b.checkbox("設定上限", value=True, key=key("out_use_high")):
            params["upper"] = float(b.number_input("上限", value=high_default, format="%g", key=key("out_high")))
        if not ("lower" in params or "upper" in params):
            st.info("請至少設定下限或上限。")
            return
    else:
        title = {"iqr": "IQR 倍數 k", "zscore": "Z-Score 門檻", "mad": "修正 Z 分數門檻"}[method]
        params["threshold"] = float(
            st.number_input(title, min_value=0.1, value=dp.OUTLIER_DEFAULTS[method], step=0.1, format="%g", key=key(f"out_thr_{method}"))
        )

    results, rows = {}, []
    for column in columns:
        try:
            result = dp.detect_outliers(numeric_array(state.df[column]), method, params)
            results[column] = result
            count = int(result["mask"].sum())
            rows.append(
                {
                    "欄位": column, "有效筆數": result["n_valid"], "離群筆數": count,
                    "離群比例 (%)": round(count / result["n_valid"] * 100, 2),
                    "下限": result["lower"], "上限": result["upper"], "狀態": "正常",
                }
            )
        except ProcessError as exc:
            rows.append({"欄位": column, "有效筆數": None, "離群筆數": None, "離群比例 (%)": None, "下限": None, "上限": None, "狀態": str(exc)})
    st.markdown(f"**判定結果**（{dp.OUTLIER_METHOD_NAMES[method]}）")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    if results:
        chosen = st.selectbox("查看欄位的箱形圖與離群資料", list(results), key=key("out_view"))
        result = results[chosen]
        st.plotly_chart(
            outlier_boxplot(numeric_array(state.df[chosen]), result["mask"], result["lower"], result["upper"], chosen, labels=state.df.index),
            width="stretch",
            key=key("out_plot"),
        )
        flagged = state.df[result["mask"]]
        if flagged.empty:
            st.success(f"「{chosen}」沒有離群值。")
        else:
            show_preview_rows(flagged, f"「{chosen}」的離群資料列（共 {len(flagged):,} 筆）")

    action = st.radio("處理方式", list(OUTLIER_ACTIONS), format_func=OUTLIER_ACTIONS.get, key=key("out_action"))
    confirm = None if action == "flag" else "我已檢視上方的離群資料，確認要執行這項處理（可用 Undo 復原）"
    run_step(make_step("outlier", columns=columns, action=action, **params), "套用離群值處理", "out", confirm)


# ================================================================== 資料篩選
def condition_widget(index: int) -> dict | None:
    """回傳一個條件；輸入不完整時回傳 None。"""
    columns = list(state.df.columns)
    c1, c2, c3, c4 = st.columns([2, 2, 2, 2])
    column = c1.selectbox(f"條件 {index + 1}：欄位", columns, format_func=label, key=key(f"flt_col_{index}"))
    role = schema[column]["role"]
    operators = dp.OPS_BY_ROLE[role]
    op = c2.selectbox("條件", list(operators), format_func=operators.get, key=key(f"flt_op_{index}_{column}"))
    tag = f"{index}_{column}_{op}"
    condition = {"column": column, "op": op}
    if op in dp.MISSING_OPS:
        return condition

    series = state.df[column]
    if role == "Numeric":
        valid = numeric_array(series)
        valid = valid[np.isfinite(valid)]
        low, mid, high = (float(valid.min()), float(np.median(valid)), float(valid.max())) if valid.size else (0.0, 0.0, 0.0)
        if op == "between":
            first = c3.number_input("最小值", value=low, format="%g", key=key(f"flt_v1_{tag}"))
            second = c4.number_input("最大值", value=mid, format="%g", key=key(f"flt_v2_{tag}"))
            condition["value"] = [float(first), float(second)]
        else:
            condition["value"] = float(c3.number_input("比較值", value=mid, format="%g", key=key(f"flt_v1_{tag}")))
    elif role == "DateTime":
        valid = series.dropna()
        if valid.empty:
            c3.warning("此欄位沒有有效日期。")
            return None
        first_day, last_day = valid.min().date(), valid.max().date()
        if op == "between":
            start = c3.date_input("起日", value=first_day, min_value=first_day, max_value=last_day, key=key(f"flt_v1_{tag}"))
            end = c4.date_input("迄日", value=last_day, min_value=first_day, max_value=last_day, key=key(f"flt_v2_{tag}"))
            condition["value"] = [start.isoformat(), end.isoformat()]
        else:
            day = c3.date_input("日期", value=first_day, min_value=first_day, max_value=last_day, key=key(f"flt_v1_{tag}"))
            condition["value"] = day.isoformat()
    else:
        options = sorted(series.dropna().astype(str).unique())
        if len(options) <= MAX_CHOICES:
            condition["value"] = c3.multiselect("值", options, key=key(f"flt_v1_{tag}"))
        else:
            text = c3.text_area(f"值（共 {len(options):,} 種，請每行輸入一個）", key=key(f"flt_v1_{tag}"))
            condition["value"] = [line.strip() for line in text.splitlines() if line.strip()]
        if not condition["value"]:
            c4.caption("請選擇至少一個值")
            return None
    return condition


def filter_section() -> None:
    count = int(st.number_input("條件數量", min_value=1, max_value=5, value=1, step=1, key=key("flt_n")))
    conditions = []
    for i in range(count):
        condition = condition_widget(i)
        if condition is not None:
            try:
                matched = int(dp.condition_mask(state, condition).sum())
                st.caption(f"條件 {i + 1}（{dp.describe_condition(condition)}）：符合 {matched:,} 列")
            except ProcessError as exc:
                st.warning(f"條件 {i + 1}：{exc}")
                condition = None
        conditions.append(condition)
    if any(c is None for c in conditions):
        st.info("請完成所有條件的設定。")
        return

    combine = "AND"
    if count > 1:
        combine = st.radio(
            "多個條件的組合方式", ["AND", "OR"], horizontal=True, key=key("flt_combine"),
            format_func={"AND": "AND（全部條件都要符合）", "OR": "OR（符合任一條件即可）"}.get,
        )
    action = st.radio(
        "處理方式", ["keep", "drop"], horizontal=True, key=key("flt_action"),
        format_func={"keep": "只保留符合條件的資料", "drop": "刪除符合條件的資料"}.get,
    )
    st.caption("缺失值不會符合任何數值／日期／類別條件（只有「是缺失值」例外）。")

    masks = [dp.condition_mask(state, c) for c in conditions]
    matched_mask = np.logical_and.reduce(masks) if combine == "AND" else np.logical_or.reduce(masks)
    with st.expander(f"符合條件的資料（{int(matched_mask.sum()):,} 列）"):
        show_preview_rows(state.df[matched_mask], "符合條件的資料列")
    run_step(make_step("filter", conditions=conditions, combine=combine, action=action), "套用篩選", "flt")


# ================================================================== 欄位轉換
SINGLE_METHODS = [m for m in dtf.TRANSFORM_METHODS if m != "formula"]
ARITHMETIC = {"+": ("加", "add"), "-": ("減", "sub"), "*": ("乘", "mul"), "/": ("除", "div")}


def new_name_input(default: str, tag: str) -> str:
    return st.text_input("新欄位名稱", value=unique_name(state.df, default), key=key(f"tr_name_{tag}"))


def transform_section() -> None:
    st.caption("轉換結果一律新增為新欄位，不會覆蓋原本的欄位。執行前會檢查是否符合數學條件（例如 Log 需要正數）。")
    numeric = columns_with_role("Numeric")
    if not numeric:
        st.info("沒有 Numeric 欄位可以轉換。")
        return
    mode = st.radio(
        "轉換類型", ["single", "arithmetic", "formula"], horizontal=True, key=key("tr_mode"),
        format_func={"single": "單欄轉換", "arithmetic": "欄位加減乘除", "formula": "自訂公式"}.get,
    )

    if mode == "single":
        c1, c2 = st.columns(2)
        method = c1.selectbox("轉換方式", SINGLE_METHODS, format_func=dtf.METHOD_NAMES.get, key=key("tr_method"))
        column = c2.selectbox("欄位", numeric, key=key("tr_col"))
        name = new_name_input(f"{column}_{dtf.METHOD_SUFFIX[method]}", f"single_{method}_{column}")
        step = make_step("transform", method=method, column=column, new_name=name)
    elif mode == "arithmetic":
        c1, c2, c3 = st.columns([3, 1.5, 3])
        left = c1.selectbox("欄位 A", numeric, key=key("tr_a"))
        symbol = c2.selectbox("運算", list(ARITHMETIC), format_func=lambda s: f"{ARITHMETIC[s][0]}（{s}）", key=key("tr_op"))
        operand = c3.radio("B 是", ["column", "constant"], horizontal=True, format_func={"column": "欄位", "constant": "常數"}.get, key=key("tr_operand"))
        if operand == "column":
            right = c3.selectbox("欄位 B", numeric, index=min(1, len(numeric) - 1), key=key("tr_b"))
            formula, tail = f"[{left}] {symbol} [{right}]", right
        else:
            constant = float(c3.number_input("常數 B", value=1.0, format="%g", key=key("tr_const")))
            formula, tail = f"[{left}] {symbol} {constant!r}", f"{constant:g}"
        st.caption(f"公式：`{formula}`")
        name = new_name_input(f"{left}_{ARITHMETIC[symbol][1]}_{tail}", f"arith_{left}_{symbol}_{operand}")
        step = make_step("transform", method="formula", formula=formula, new_name=name)
    else:
        formula = st.text_input("公式", placeholder="例如：[Avg Thickness] / [HF Power] * 100", key=key("tr_formula"))
        st.caption(
            "欄位以中括號引用，例如 `[HF Power]`（只能用 Numeric 欄位）。支援 `+  -  *  /  **` 與括號；"
            f"函數：{'、'.join(dtf.FUNCTION_NAMES)}；常數：pi、e。任一引用欄位缺失時，結果為缺失。"
        )
        st.caption("可用欄位：" + "　".join(f"`[{c}]`" for c in numeric))
        if not formula.strip():
            st.info("請輸入公式。")
            return
        name = new_name_input("公式結果", "formula")
        step = make_step("transform", method="formula", formula=formula, new_name=name)
    run_step(step, "新增轉換欄位", "tr")


# ================================================================== 資料結構整理
def structure_section() -> None:
    df = state.df
    st.markdown("**目前資料的前 10 列**（最左側「列」是目前表格中的位置，從 1 開始；欄位名稱是目前的標題）")
    head = df.head(10).copy()
    head.index = pd.RangeIndex(1, len(head) + 1, name="列")
    st.dataframe(head.astype(str).replace({"nan": "", "NaT": "", "<NA>": "", "None": ""}), width="stretch")
    st.caption("若第一列是報表標題、真正的欄位名稱在下面幾列，請選「指定某一列為欄位名稱」；其上方的列會一起移除。")

    action = st.radio("要做什麼", dr.STRUCTURE_ACTIONS, format_func=dr.STRUCTURE_ACTION_NAMES.get, horizontal=True, key=key("st_action"))
    if action == "header":
        limit = min(len(df) - 1, dr.MAX_HEADER_ROW)
        row = int(st.number_input("欄位名稱在第幾列", 1, max(limit, 1), 1, 1, key=key("st_row"), help="這一列的內容會變成欄位名稱，這一列與其上方的所有列都會移除。"))
        names, notes = dr.header_names(df.iloc[row - 1])
        st.caption("新的欄位名稱：" + "｜".join(names[:12]) + ("…" if len(names) > 12 else ""))
        if notes:
            st.caption("；".join(notes[:3]))
        step = make_step("structure", action="header", row=row)
    elif action == "drop_top_rows":
        n = int(st.number_input("刪除最前面幾列", 1, max(len(df) - 1, 1), 1, 1, key=key("st_n")))
        step = make_step("structure", action="drop_top_rows", n=n)
    elif action == "drop_columns":
        columns = st.multiselect("要刪除的欄位", list(df.columns), key=key("st_cols"), format_func=label)
        if not columns:
            st.info("請選擇要刪除的欄位。")
            return
        step = make_step("structure", action="drop_columns", columns=columns)
    elif action == "drop_empty":
        blank = dr._is_blank(df)
        empty_rows, empty_cols = int(blank.all(axis=1).sum()), [c for c in df.columns if blank[c].all()]
        st.caption(f"目前有 {empty_rows:,} 列全空、{len(empty_cols)} 欄全空" + (f"（{'、'.join(empty_cols[:5])}）" if empty_cols else "") + "。")
        c1, c2 = st.columns(2)
        rows = c1.checkbox("刪除全空的列", value=True, key=key("st_rows"))
        cols = c2.checkbox("刪除全空的欄", value=False, key=key("st_ecols"))
        step = make_step("structure", action="drop_empty", rows=bool(rows), columns=bool(cols))
    else:
        c1, c2 = st.columns(2)
        column = c1.selectbox("欄位", list(df.columns), key=key("st_tcol"), format_func=lambda c: f"{c}（目前 {schema[c]['dtype']}）")
        dtype = c2.selectbox("改成", validator.DATA_TYPES, index=validator.DATA_TYPES.index(schema[column]["dtype"]), key=key(f"st_dtype_{column}"))
        st.caption("無法轉換的內容會變成缺失值，預覽會顯示筆數。")
        step = make_step("structure", action="set_type", column=column, dtype=dtype)
    run_step(step, "套用結構整理", "struct")


# ================================================================== 欄位分割
def split_section() -> None:
    candidates = columns_with_role("Categorical", "Identifier")
    if not candidates:
        st.info("沒有可分割的文字欄位（只有 Categorical／Identifier 欄位能分割）。")
        return
    st.caption("把一格裡含多筆資料的欄位（例如「測試001,女,2000-01-01,臺灣測試市A區」）依分隔符號切成多個新欄位。新欄位的型態會自動判斷。")
    column = st.selectbox("要分割的欄位", candidates, key=key("sp_col"), format_func=label)
    samples = state.df[column].dropna().astype(str).head(3).tolist()
    st.caption("範例內容：" + "　｜　".join(samples))

    c1, c2 = st.columns([2, 1])
    presets = c1.multiselect("分隔符號", list(dr.DELIMITER_PRESETS), default=["逗號 ,"], key=key("sp_presets"))
    custom = c2.text_input("其他分隔符號（選填）", "", key=key("sp_custom"), help="可輸入多個字元，例如 ` - `（含前後空白）。空白會原樣保留。")
    delimiters = [dr.DELIMITER_PRESETS[p] for p in presets] + ([custom] if custom else [])
    if not delimiters:
        st.info("請選擇或輸入分隔符號。")
        return

    counts = dr.count_parts(state.df[column], delimiters)
    if counts.empty or int(counts.index.max()) < 2:
        st.warning("所選分隔符號在這個欄位的內容中都找不到，無法分割。請換一個分隔符號或欄位。")
        return
    total = int(counts.sum())
    table = pd.DataFrame({"份數": counts.index.astype(int), "筆數": counts.to_numpy(), "比例 (%)": (counts / total * 100).round(2).to_numpy()})
    st.markdown("**每格會切出幾份**")
    st.dataframe(table, hide_index=True, width="stretch")
    mode = int(counts.idxmax())
    parts = int(st.number_input(
        "切成幾欄", 2, dr.MAX_SPLIT_PARTS, int(min(max(mode, 2), dr.MAX_SPLIT_PARTS)), 1, key=key(f"sp_parts_{column}"),
        help="預設是最常見的份數。份數比欄數多的列，多出來的內容會留在最後一欄；份數不足的列，後面的欄位為缺失值。",
    ))
    if parts < int(counts.index.max()):
        st.caption(f"有些列能切出更多份（最多 {int(counts.index.max())} 份）；多出的內容會一起放在最後一欄。")

    sig = zlib.crc32(repr((column, delimiters, parts)).encode("utf-8"))
    defaults = dr.default_names(column, delimiters, parts, list(state.df.columns))
    st.markdown("**新欄位名稱**（已存在的名稱會自動加編號；可自行修改）")
    names = []
    for start in range(0, parts, 4):
        row = st.columns(4)
        for offset, col in enumerate(row):
            i = start + offset
            if i < parts:
                names.append(col.text_input(f"第 {i + 1} 欄", defaults[i], key=key(f"sp_name_{sig}_{i}")))
    keep = st.checkbox("保留原欄位", value=False, key=key("sp_keep"), help="不勾選時，分割後會刪除原欄位（原始資料不受影響，也可以 Undo）。切出的內容會自動去除前後空白。")

    try:
        pieces = dr.split_values(state.df[column].head(8), delimiters, parts)
        pieces.columns = [n or f"（第 {i + 1} 欄）" for i, n in enumerate(names)]
        pieces.index = state.df[column].head(8).index
        st.caption("切割結果預覽（前 8 列）")
        st.dataframe(pieces.astype(str).replace({"nan": "", "<NA>": ""}), width="stretch")
    except ProcessError as exc:
        st.warning(str(exc))
        return
    run_step(make_step("split", column=column, delimiters=delimiters, names=names, keep_original=bool(keep)), "套用欄位分割", "split")


# ================================================================== 處理紀錄與匯出
def safe_stem() -> str:
    stem = dataset.file_name.rsplit(".", 1)[0]
    return re.sub(r"[^\w .\-]", "_", stem).strip() or "data"


def export_block(title: str, fmt: str, build, file_name: str, mime: str) -> None:
    """兩段式：先按「產生」才建立檔案（Excel 較慢），再按「下載」。處理內容變動後需重新產生。"""
    token = (session.dataset_version(), pipeline.version)
    store = st.session_state.setdefault("dp_exports", {})
    if st.button(f"產生{title}", key=key(f"gen_{fmt}")):
        with st.spinner("產生檔案中…"):
            try:
                store[fmt] = {"token": token, "bytes": build()}
            except export_manager.ExportError as exc:
                store.pop(fmt, None)
                st.error(str(exc))
    entry = store.get(fmt)
    if entry and entry["token"] == token:
        st.download_button(f"下載 {file_name}", entry["bytes"], file_name, mime, key=key(f"dl_{fmt}"))
    elif entry:
        st.caption("處理內容已變動，請重新產生檔案。")


def history_section() -> None:
    st.markdown("**處理紀錄**")
    if not pipeline.steps:
        st.info("尚未套用任何處理步驟。")
    else:
        st.dataframe(pd.DataFrame(pipeline.history()), hide_index=True, width="stretch")
        st.caption("已復原的步驟在套用新步驟後會被捨棄。")
        with st.expander("步驟內容（JSON，Phase 6 專案保存會使用）"):
            st.json([{"type": s["type"], "params": s["params"]} for s in pipeline.steps])

    st.divider()
    st.markdown("**匯出處理後資料**")
    st.caption(f"匯出的是目前的 Processed Data（{len(state.df):,} 列 × {state.df.shape[1]} 欄）。Excel 另附「處理步驟」與「欄位資訊」工作表。")

    def build_excel() -> bytes:
        history = pd.DataFrame(pipeline.history()) if pipeline.steps else pd.DataFrame({"說明": ["未套用任何處理步驟"]})
        return export_manager.to_excel_bytes(
            {"處理後資料": state.df, "處理步驟": history, "欄位資訊": validator.summarize_columns(state.df, schema)}
        )

    c1, c2 = st.columns(2)
    with c1:
        export_block("處理後 Excel", "xlsx", build_excel, f"{safe_stem()}_processed.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    with c2:
        export_block("處理後 CSV", "csv", lambda: export_manager.to_csv_bytes(state.df), f"{safe_stem()}_processed.csv", "text/csv")


# ================================================================== 頁面組裝
status_bar()
st.divider()

SECTIONS = {
    "資料結構": structure_section,
    "欄位分割": split_section,
    "缺失值": missing_section,
    "重複資料": duplicate_section,
    "離群值": outlier_section,
    "資料篩選": filter_section,
    "欄位轉換": transform_section,
    "處理紀錄與匯出": history_section,
}
selected = st.segmented_control("處理項目", list(SECTIONS), default="缺失值", key="dp_section", label_visibility="collapsed") or "缺失值"
SECTIONS[selected]()

st.divider()
with st.expander("資料預覽與欄位資訊"):
    which = st.radio(
        "顯示", ["processed", "raw"], horizontal=True, key=key("view_which"),
        format_func={"processed": "處理後資料（Processed）", "raw": "原始資料（Raw，已依欄位型態轉換）"}.get,
    )
    show_preview_rows(state.df if which == "processed" else pipeline.base.df, "資料預覽")
    st.markdown("**欄位資訊（處理後）**")
    st.dataframe(validator.summarize_columns(state.df, schema), hide_index=True, width="stretch")
