"""描述統計頁：選擇數值欄位、可選分組欄位，顯示 15 項統計並匯出 Excel / CSV。"""
import pandas as pd
import streamlit as st

from core import descriptive_stats as ds
from utils import export_manager, table_display
from utils import session_manager as session

st.title("描述統計")
session.show_flash()

sk, ensure = session.widget_keys("ds_s_")
df, schema, source = session.select_source(ensure)

numeric = [c for c in df.columns if schema[c]["role"] == "Numeric"]
identifiers = [c for c in df.columns if schema[c]["role"] == "Identifier"]
if not numeric:
    st.warning("目前的資料中沒有 Numeric 欄位，無法計算描述統計。請到「資料匯入」檢查欄位型態。")
    st.stop()
st.caption(f"{len(df):,} 列 × {df.shape[1]} 欄；可分析的 Numeric 欄位 {len(numeric)} 個。")
if identifiers:
    st.caption("不納入計算的識別碼欄位：" + "、".join(identifiers) + "（Lot、Wafer 等識別碼即使是數字，也不能算平均或標準差，只能當分組）。")

# ---------------------------------------------------------------- 設定
# 第一次進入頁面才填預設值；使用者自己清空選擇時要尊重（只是顯示提示），不能自動選回去。
previous = st.session_state.get(sk("vars"))
if previous is None:
    st.session_state[sk("vars")] = numeric[: min(6, len(numeric))]
else:
    kept = [c for c in previous if c in numeric]
    st.session_state[sk("vars")] = kept if kept or not previous else numeric[: min(6, len(numeric))]  # 原選的欄位都不存在了才重設
left, right = st.columns([2, 1], gap="large")
with left:
    chosen = st.multiselect("分析的數值欄位（可多選）", numeric, key=sk("vars"), placeholder="選擇數值欄位")

group_options, hidden = [], []
for c in df.columns:
    if schema[c]["role"] in ("Categorical", "Identifier"):
        levels = int(df[c].nunique(dropna=True))
        if levels <= ds.MAX_GROUPS:
            group_options.append(c)
        else:
            hidden.append(f"{c}（{levels} 種）")
with right:
    choices = [None] + group_options
    by = st.selectbox(
        "依此欄位分組（選填）", choices, key=ensure("by", None, choices),
        format_func=lambda c: "（不分組）" if c is None else f"{c}（{schema[c]['role']}）", placeholder="（不分組）",
    )
    if hidden:
        st.caption(f"未列出（分組超過 {ds.MAX_GROUPS} 種）：" + "、".join(hidden))
options = st.columns(2)
overall = options[0].checkbox("分組時同時顯示「(全部)」", key=ensure("overall", True), disabled=by is None)
flipped = options[1].checkbox("轉置表格（統計項目為列）", key=ensure("flip", False))

if not chosen:
    st.info("請至少選擇一個數值欄位。")
    st.stop()
if by in chosen:
    st.warning("分組欄位不能同時是要分析的變數。")
    st.stop()

try:
    result = ds.describe(df, schema, chosen, by=by, include_overall=overall)
except ds.DescribeError as exc:
    st.warning(str(exc))
    st.stop()

# ---------------------------------------------------------------- 結果
st.subheader("統計結果")
table = result.table
shown = ds.transpose_for_display(table) if flipped else table
int_cols = [] if flipped else ["N", "Missing"]
formats = {c: "{:.6g}" for c in shown.columns if c not in ("分組", "變數", "說明", "統計項目") + tuple(int_cols)}
formats.update({c: "{:d}" for c in int_cols})
table_display.show_table(shown, formats, height=int(min(620, 60 + 35 * len(shown))))
for note in result.notes:
    st.caption(note)

if result.remarks:
    st.markdown("**結果提醒**")
    st.markdown("\n".join(f"- {line}" for line in result.remarks))
else:
    st.caption("沒有需要特別提醒的項目（無明顯偏態、尾端異常、缺失過多或樣本過少）。")

with st.expander("各統計項目的定義"):
    st.dataframe(pd.DataFrame({"統計項目": ds.STAT_ORDER, "說明": [ds.STAT_HELP[s] for s in ds.STAT_ORDER]}), hide_index=True, width="stretch")
    st.caption("描述統計只描述手上這批資料的樣子，不能單獨用來判斷製程是否穩定、不同組別是否有差異；比較組別請搭配圖形（Graph Builder 的盒鬚圖、直方圖）一起看。")

# ---------------------------------------------------------------- 匯出
st.subheader("匯出")
columns = st.columns(2)
try:
    columns[0].download_button(
        "下載 Excel（.xlsx）", export_manager.to_excel_bytes(ds.export_sheets(result, session.SOURCE_NAMES[source], len(df), chosen, by)),
        file_name="描述統計.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch",
    )
except export_manager.ExportError as exc:
    columns[0].warning(str(exc))
columns[1].download_button("下載 CSV", export_manager.to_csv_bytes(table), file_name="描述統計.csv", mime="text/csv", width="stretch")
