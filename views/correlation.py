"""相關性分析頁：相關矩陣＋P 值＋熱圖、配對排序、目標欄位篩選、單一配對解讀，
以及「類別對數值的影響」「二次項與交互作用」兩個補充分頁（相關係數看不到的關係）。"""
import pandas as pd
import streamlit as st

from core import correlation as co
from core import graph_engine as ge
from core import graph_spec as gs
from core.process_types import numeric_array
from utils import effects_panels, export_manager, table_display
from utils import session_manager as session

PLOT_CONFIG = {
    "displaylogo": False, "scrollZoom": True, "responsive": True,
    "toImageButtonOptions": {"format": "png", "filename": "sga_correlation", "scale": 2},
}
ALPHAS = [0.10, 0.05, 0.01]
STAT_FORMAT = {"相關係數": "{:.4f}", "P 值": "{:.3g}", "校正 P 值（Bonferroni）": "{:.3g}"}

st.title("相關性分析")
session.show_flash()

sk, ensure = session.widget_keys("co_s_")
df, schema, source = session.select_source(ensure)
numeric = [c for c in df.columns if schema[c]["role"] == "Numeric"]
identifiers = [c for c in df.columns if schema[c]["role"] == "Identifier"]
if len(numeric) < co.MIN_COLUMNS:
    st.warning(f"相關性分析至少需要 {co.MIN_COLUMNS} 個 Numeric 欄位，目前只有 {len(numeric)} 個。請到「資料匯入」檢查欄位型態。")
    st.stop()
st.caption(f"{len(df):,} 列 × {df.shape[1]} 欄；可分析的 Numeric 欄位 {len(numeric)} 個。")
if identifiers:
    st.caption("不納入計算的識別碼欄位：" + "、".join(identifiers) + "（識別碼即使是數字，也不能當連續數值算相關）。")
mode = session.theme_mode()
token = session.data_token(source)


def cached(key: tuple, build):
    """只保留最近幾筆計算結果；資料、處理步驟或設定改變就重算。"""
    store = st.session_state.setdefault("co_cache", {})
    full = (token, *key)
    if full not in store:
        if len(store) >= 16:
            store.pop(next(iter(store)))
        store[full] = build()
    return store[full]


# ---------------------------------------------------------------- 設定
top = st.columns([1.2, 1, 3], gap="large")
method = top[0].selectbox("相關係數", list(co.METHODS), format_func=co.METHOD_NAMES.get, key=ensure("method", "pearson", list(co.METHODS)))
alpha = top[1].selectbox("顯著水準 α", ALPHAS, key=ensure("alpha", 0.05, ALPHAS), format_func=lambda a: f"{a:g}")
# 第一次進入頁面才填預設值；使用者自己清空選擇時要尊重（只是顯示提示），不能自動選回去。
previous = st.session_state.get(sk("cols"))
if previous is None:
    st.session_state[sk("cols")] = numeric[: min(8, len(numeric))]
else:
    kept = [c for c in previous if c in numeric]
    st.session_state[sk("cols")] = kept if kept or not previous else numeric[: min(8, len(numeric))]  # 原選的欄位都不存在了才重設
chosen = top[2].multiselect(f"分析的數值欄位（{co.MIN_COLUMNS}～{co.MAX_COLUMNS} 個）", numeric, key=sk("cols"), placeholder="選擇數值欄位")

tab_heat, tab_pairs, tab_target, tab_detail, tab_cat, tab_terms = st.tabs(
    ["熱圖與矩陣", "配對排序", "目標欄位", "單一配對解讀", "類別對數值的影響", "二次項與交互作用"]
)
# 後兩個分頁用自己的欄位選擇，不受上面的相關係數與欄位選擇影響，所以先畫；前四個分頁若算不出來，只在各自的分頁顯示原因。
with tab_cat:
    st.caption("這個分頁用自己的欄位選擇，不受上方「相關係數」與「分析的數值欄位」影響；資料來源與顯著水準 α 共用。")
    effects_panels.categorical_panel(df, schema, ensure, sk, mode, cached, alpha)
with tab_terms:
    st.caption("這個分頁用自己的欄位選擇，不受上方「相關係數」與「分析的數值欄位」影響；資料來源與顯著水準 α 共用。")
    effects_panels.term_panel(df, schema, ensure, sk, mode, cached, alpha)


def stop_correlation_tabs(show_message) -> None:
    for tab in (tab_heat, tab_pairs, tab_target, tab_detail):
        with tab:
            show_message()
    st.stop()


if len(chosen) < co.MIN_COLUMNS:
    stop_correlation_tabs(lambda: st.info(f"請至少選擇 {co.MIN_COLUMNS} 個數值欄位。"))
analysis = None
problem = ""
try:
    analysis = cached(("analysis", method, tuple(chosen)), lambda: co.correlation_analysis(df, chosen, method, schema))
except co.CorrelationError as exc:
    problem = str(exc)
if analysis is None:
    stop_correlation_tabs(lambda: st.warning(problem))
symbol = co.METHOD_SYMBOL[method]
pairs_all = co.pairs_table(analysis, alpha, "abs_r")


def show(table: pd.DataFrame, height: int | None = None):
    table_display.show_table(table, {k: v for k, v in STAT_FORMAT.items() if k in table.columns}, height=height)


# ================================================================== 熱圖與矩陣
with tab_heat:
    opts = st.columns(2)
    show_values = opts[0].checkbox("在格子中顯示數值", key=ensure("show_values", True))
    show_sig = opts[1].checkbox("數值後標示顯著性（* P<0.05、** P<0.01、*** P<0.001）", key=ensure("show_sig", True))
    spec = {**gs.DEFAULT_SPEC, "chart": "heatmap", "cols": chosen, "method": method, "show_values": show_values, "show_sig": show_sig}
    try:
        heat = ge.build_figure(df, schema, spec, mode=mode, transparent=True)
        st.plotly_chart(heat.fig, theme=None, config=PLOT_CONFIG, width="stretch")
    except (ge.GraphError, ge.GraphIncomplete) as exc:
        st.warning(str(exc))
    for note in analysis.notes:
        st.caption(note)
    view = st.segmented_control("矩陣內容", ["r", "P", "n"], key=ensure("matrix_view", "r", ["r", "P", "n"]),
                                format_func={"r": f"相關係數 {symbol}", "P": "P 值", "n": "有效筆數 n"}.get)
    matrix = {"P": analysis.p, "n": analysis.n}.get(view, analysis.r)
    fmt = {"P": "{:.3g}", "n": "{:d}"}.get(view, "{:.4f}")
    table_display.show_table(matrix, {c: fmt for c in matrix.columns}, hide_index=False)
    st.caption("對角線的 P 值不適用（欄位與自己的相關恆為 1）。每一格各自排除缺失值，所以 n 可能不同。")

    sheets = co.export_sheets(analysis, pairs_all, session.SOURCE_NAMES[source], method, alpha, chosen)
    try:
        st.download_button("下載相關矩陣 Excel（含 r、P 值、n、配對排序）", export_manager.to_excel_bytes(sheets), file_name="相關矩陣.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    except export_manager.ExportError as exc:
        st.warning(str(exc))

# ================================================================== 配對排序
with tab_pairs:
    sort = st.selectbox("排序方式", list(co.SORT_OPTIONS), format_func=co.SORT_OPTIONS.get, key=ensure("sort", "abs_r", list(co.SORT_OPTIONS)))
    cols2 = st.columns([2, 1])
    minimum = cols2[0].slider("只顯示相關係數絕對值 ≥", 0.0, 1.0, step=0.05, key=ensure("min_abs", 0.0))
    only_sig = cols2[1].checkbox(f"只顯示顯著（P < {alpha:g}）", key=ensure("only_sig", False))
    table = co.sort_table(pairs_all, sort)
    table = table[table["相關係數"].abs().fillna(0) >= minimum]
    if only_sig:
        table = table[table[f"顯著（α={alpha:g}）"] == "是"]
    st.caption(f"共 {len(pairs_all)} 對欄位，符合條件 {len(table)} 對。")
    show(table, height=int(min(560, 60 + 35 * max(len(table), 1))))
    st.caption("強度分級（只是常見的參考分級，不是統計檢定）：|相關係數| < 0.2 極弱或幾乎無、0.2～0.4 弱、0.4～0.6 中等、0.6～0.8 強、≥ 0.8 很強。"
               f"檢定 {len(pairs_all)} 對時，即使全都沒有關係，預期也有約 {len(pairs_all) * alpha:.1f} 對會「顯著」；請參考校正 P 值。")
    st.download_button("下載配對排序 CSV", export_manager.to_csv_bytes(table), file_name="相關配對排序.csv", mime="text/csv")

# ================================================================== 目標欄位
with tab_target:
    target = st.selectbox("目標欄位", numeric, key=ensure("target", numeric[0], numeric))
    threshold = st.slider("高度相關的門檻（|相關係數| ≥）", 0.1, 0.95, step=0.05, key=ensure("threshold", 0.5))
    others = [c for c in numeric if c != target]
    try:
        ranked = cached(("target", method, target, alpha), lambda: co.target_table(df, schema, target, numeric, method, alpha))
    except co.CorrelationError as exc:
        ranked = None
        st.warning(str(exc))
    if ranked is not None:
        ranked = ranked.assign(**{"達門檻": ranked["相關係數"].abs().ge(threshold).map({True: "是", False: "否"})})
        hits = ranked[ranked["達門檻"] == "是"]
        st.caption(f"與「{target}」比較的欄位共 {len(others)} 個（全部 Numeric 欄位，不限於上面選的欄位）；達到門檻 {len(hits)} 個。")
        if hits.empty:
            best = ranked.iloc[0]
            st.info(f"沒有欄位達到門檻 {threshold:g}。最高的是 {best['變數']}（{symbol} = {best['相關係數']:.3f}）。")
        else:
            st.plotly_chart(ge.target_bar_figure(hits.head(30), target, method, threshold, mode=mode), theme=None, config=PLOT_CONFIG, width="stretch")
            if len(hits) > 30:
                st.caption(f"圖中只畫前 30 個，其餘請見下表（共 {len(hits)} 個達門檻）。")
        show(ranked, height=int(min(560, 60 + 35 * len(ranked))))
        st.caption("與目標欄位高度相關，只代表資料中一起變動，不表示它們造成目標欄位的變化；也可能是被同一個第三因素帶動（例如同一個機台、配方或時間）。")
        st.download_button("下載目標欄位相關 CSV", export_manager.to_csv_bytes(ranked), file_name=f"與{target}的相關.csv", mime="text/csv")

# ================================================================== 單一配對解讀
with tab_detail:
    pair = st.columns(2)
    x_name = pair[0].selectbox("欄位 1", chosen, key=ensure("pair_x", chosen[0], chosen))
    y_options = [c for c in chosen if c != x_name]
    y_name = pair[1].selectbox("欄位 2", y_options, key=ensure("pair_y", y_options[0], y_options))
    xv, yv = numeric_array(df[x_name]), numeric_array(df[y_name])
    compare = co.compare_methods(xv, yv)
    st.markdown("**三種相關係數並列**")
    show(compare)
    r, p, n = co.pair_stat(xv, yv, method)
    st.markdown(f"**{co.METHOD_NAMES[method]}的解讀**")
    st.markdown("\n".join(f"- {line}" for line in co.interpret_pair(x_name, y_name, r, p, n, method, alpha)))
    warning = co.method_disagreement(compare)
    if warning:
        st.warning(warning)
    try:
        plot = ge.build_figure(df, schema, {**gs.DEFAULT_SPEC, "chart": "regression", "x": x_name, "y": y_name, "degree": 1, "show_ci": True,
                                           "show_equation": False}, mode=mode, transparent=True)
        st.plotly_chart(plot.fig, theme=None, config=PLOT_CONFIG, width="stretch")
    except (ge.GraphError, ge.GraphIncomplete) as exc:
        st.caption(f"無法繪製散佈圖：{exc}")

# ================================================================== 限制
with st.expander("統計結果的限制（請務必閱讀）", expanded=True):
    st.markdown("\n".join(f"- {line}" for line in co.LIMITATIONS))
