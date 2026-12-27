"""迴歸分析頁各分頁的版面：模型結果、殘差診斷、共線性與異常點、說明與限制，以及 Excel 匯出。

統計計算在 core/regression.py、core/residual_diagnostics.py，圖表在 core/regression_figures.py；這裡只負責 Streamlit 版面。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from core import graph_engine as ge
from core import regression as rg
from core import prediction as pr
from core import regression_figures as rf
from core import residual_diagnostics as rd
from core.regression import RegressionResult
from core.residual_diagnostics import Diagnostics
from utils import export_manager, table_display

PLOT_CONFIG = {
    "displaylogo": False, "scrollZoom": True, "responsive": True,
    "toImageButtonOptions": {"format": "png", "filename": "sga_regression", "scale": 2},
}
NONE_CHOICE = "(不著色)"
P_FORMAT = "{:.3g}"
COEF_FORMATS = {"估計值": "{:.5g}", "標準誤": "{:.4g}", "t": "{:+.3f}", "P 值": P_FORMAT, "標準化估計值": "{:+.3f}"}
ANOVA_FORMATS = {"平方和 SS": "{:.6g}", "自由度": "{:.0f}", "均方 MS": "{:.6g}", "F": "{:.4f}", "Prob > F": P_FORMAT}
TABLE_PREVIEW_ROWS = 200
MIME_XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def format_p(value) -> str:
    """P 值的顯示文字：極小的值在浮點數中會變成 0，這時顯示「< 1e-300」而不是「0」（P 值不可能剛好是 0）。"""
    if value is None or not np.isfinite(value):
        return table_display.NA_TEXT
    return "< 1e-300" if value < 1e-300 else f"{value:.3g}"


def _show(table: pd.DataFrame, formats: dict[str, str], height: int | None = None) -> None:
    formats = {k: v for k, v in formats.items() if k in table.columns}
    p_columns = [k for k, v in formats.items() if v == P_FORMAT]
    if p_columns:
        table = table.copy()
        for column in p_columns:
            table[column] = [format_p(v) for v in table[column]]
            formats[column] = "{}"
    table_display.show_table(table, formats, height=height, wide=("項目", "X", "檢查項目", "方法", "結論"))


def _plot(fig) -> None:
    st.plotly_chart(fig, theme=None, config=PLOT_CONFIG, width="stretch")


def _bullets(lines: list[str]) -> None:
    if lines:
        st.markdown("\n".join(f"- {line}" for line in lines))


def _ci_formats(result: RegressionResult) -> dict[str, str]:
    level = f"{(1 - result.spec.alpha) * 100:g}%"
    return {f"{level} CI 下限": "{:.5g}", f"{level} CI 上限": "{:.5g}"}


def _p_label(p: float) -> str:
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}"


# ====================================================================== 模型結果
def model_tab(result: RegressionResult, diag: Diagnostics, mode: str) -> None:
    m = result.metrics
    st.markdown(f"**{result.name}**　Y = {result.spec.y}；有效資料 {result.n} 筆；{result.p} 個參數（含截距）；誤差自由度 {result.df_resid}")
    for note in result.notes:
        st.caption(f"⚠ {note}")

    row1 = st.columns(4)
    row1[0].metric("R²", f"{m['r2']:.4f}")
    row1[1].metric("Adjusted R²", f"{m['adj_r2']:.4f}")
    row1[2].metric("RMSE", f"{m['rmse']:.5g}")
    row1[3].metric("MAE", f"{m['mae']:.5g}")
    row2 = st.columns(4)
    row2[0].metric("F 統計量", f"{m['f']:.4g}")
    row2[1].metric("Prob > F", _p_label(m["f_p"]))
    row2[2].metric("有效筆數 n", f"{result.n:,}")
    row2[3].metric("Y 的標準差", f"{m['sd_y']:.5g}")
    st.caption("RMSE ＝ √(SSE ÷ (n − 參數個數))，與 JMP 的 Root Mean Square Error 相同；MAE 是平均絕對殘差。這些都是用建模資料算的（樣本內）。")

    st.markdown("**模型方程式**" + ("（X 已先減去平均值；括號內的數字是該 X 的平均）" if result.spec.intercept else "（沒有截距，X 未置中）"))
    st.code(result.equation, language=None, wrap_lines=True)
    if result.raw_equation:
        with st.expander("原始單位的方程式（直接代入 X 的實際數值）", key="rg_raw_equation"):
            st.code(result.raw_equation, language=None, wrap_lines=True)
            st.caption("與上面的方程式完全等價（預測值逐筆相同，已自動檢查）。高次項的係數會很小，請保留足夠的有效位數再使用。")
            if result.raw_coefficients is not None:
                _show(result.raw_coefficients, {"係數（原始單位）": "{:.8g}"})

    st.markdown("**係數表**")
    _show(result.coefficients, COEF_FORMATS | _ci_formats(result))
    st.caption("標準化估計值＝估計值 × 該項標準差 ÷ Y 的標準差，單位相同，可以比較各項的相對大小；截距沒有。方向：＋表示該項增加時 Y 的預測值增加。")
    if len(result.coefficients) > 1:
        _plot(rf.coefficient_figure(result, mode, True))

    st.markdown("**變異數分析（ANOVA）**")
    _show(result.anova, ANOVA_FORMATS)

    st.markdown("**模型解讀**")
    _bullets(rg.interpret_model(result))

    with st.expander("實際值與預測值（逐筆）", key="rg_pred_table"):
        table = diag.table[["列索引", "實際值", "預測值", "殘差"]]
        _show(table.head(TABLE_PREVIEW_ROWS), {"實際值": "{:.6g}", "預測值": "{:.6g}", "殘差": "{:+.5g}"}, height=360)
        if len(table) > TABLE_PREVIEW_ROWS:
            st.caption(f"只顯示前 {TABLE_PREVIEW_ROWS} 筆；完整資料請下載 Excel（「殘差與影響值」工作表）。")
        st.caption("「列索引」是資料表中的原始列編號（從 0 起算）；Y 或 X 缺失的列不會出現在這裡。")


# ====================================================================== 殘差診斷
def color_choices(df: pd.DataFrame, schema: dict, result: RegressionResult) -> tuple[list[str], list[str]]:
    """可用來替殘差圖著色的欄位（Categorical／Identifier、組數不超過上限），以及不能用的欄位與原因。"""
    usable, rejected = [], []
    for c in df.columns:
        if schema[c]["role"] not in ("Categorical", "Identifier"):
            continue
        levels = int(df[c].loc[result.index].nunique(dropna=True))
        if levels < 2:
            rejected.append(f"{c}（只有 {levels} 種值）")
        elif levels > rf.MAX_GROUP_LEVELS:
            rejected.append(f"{c}（{levels} 種值，超過 {rf.MAX_GROUP_LEVELS} 種）")
        else:
            usable.append(c)
    return usable, rejected


def diagnostics_tab(result: RegressionResult, diag: Diagnostics, df: pd.DataFrame, schema: dict, mode: str, ensure) -> None:
    st.markdown("殘差 ＝ 實際值 − 預測值。模型若合適，殘差應該像隨機雜訊：沒有彎曲、沒有漏斗形、大致對稱、沒有成群的偏離。**圖形比檢定的 P 值更值得相信**，檢定只是輔助。")
    usable, rejected = color_choices(df, schema, result)
    options = [NONE_CHOICE, *usable]
    choice = st.selectbox("殘差圖的著色欄位（選填）", options, key=ensure("color", NONE_CHOICE, options),
                          help="用 Chamber、Recipe 等類別欄位替點著色，可以直接看出殘差是否集中在某些組別。")
    if rejected:
        st.caption("不能用來著色的欄位：" + "；".join(rejected))
    groups, group_name = None, None
    if choice != NONE_CHOICE:
        try:
            groups, group_name = rf.group_array(result, df, schema, choice), choice
        except ge.GraphError as exc:
            st.warning(str(exc))

    st.markdown("**殘差摘要**")
    _show(diag.summary, {"數值": "{:.5g}"})
    st.markdown("**殘差檢定**")
    _show(diag.tests, {"統計量": "{:.4g}", "P 值": P_FORMAT})
    for note in diag.notes:
        st.caption(note)

    st.divider()
    st.markdown("#### 1. 殘差 vs 預測值（Residual by Predicted）")
    _plot(rf.residual_vs_predicted_figure(result, diag, mode, True, groups, group_name))
    _bullets(rd.interpret_residual_vs_predicted(diag, result))

    st.divider()
    st.markdown("#### 2. 殘差常態機率圖（Normal Q-Q Plot）")
    _plot(rf.qq_figure(result, diag, mode, True))
    _bullets(rd.interpret_qq(diag, result))

    st.divider()
    st.markdown("#### 3. 殘差直方圖（Residual Histogram）")
    bins = st.slider("直方圖組數（0 ＝ 自動）", 0, 80, key=ensure("bins", 0))
    _plot(rf.residual_histogram_figure(result, diag, mode, True, bins=bins or None))
    _bullets(rd.interpret_histogram(diag, result))

    st.divider()
    st.markdown("#### 4. 實際值 vs 預測值（Actual vs Predicted）")
    _plot(rf.actual_vs_predicted_figure(result, diag, mode, True, groups, group_name))
    _bullets(rd.interpret_actual_vs_predicted(diag, result))

    st.divider()
    st.markdown("#### 5. 殘差 vs 各個 X（Residual vs Each Predictor）")
    _plot(rf.residual_vs_x_figure(result, diag, mode, True, groups, group_name))
    _show(diag.per_x, {"高一階項 P": P_FORMAT, "|殘差| 與 X 的 Spearman ρ": "{:+.3f}", "變異趨勢 P": P_FORMAT})
    _bullets(rd.interpret_per_predictor(diag, result))

    if diag.factor_screen is not None and not diag.factor_screen.table.empty:
        st.divider()
        st.markdown("#### 6. 殘差在各類別欄位的組別之間有沒有差異")
        st.caption("把「殘差」當成 Y，逐一檢查 Chamber、Recipe、Lot 等類別欄位：如果某個欄位的組別之間殘差明顯不同，代表模型沒有解釋掉它造成的系統性差異。")
        _show(diag.factor_screen.table, {"η²": "{:.3f}", "ω²": "{:.3f}", "F": "{:.3f}", "ANOVA P": P_FORMAT, "Welch P": P_FORMAT, "Kruskal-Wallis P": P_FORMAT,
                                         "Levene P（變異是否不同）": P_FORMAT, "校正 P（Bonferroni）": P_FORMAT})
        _bullets(rd.interpret_factor_check(diag, result))

    st.info(
        "請記得：**R² 高不代表模型正確**；**P 值顯著不代表有實際工程意義**；殘差診斷是評估模型是否適用的重要步驟；"
        "相關性與迴歸結果**不等同因果證明**，預測能力也不等於因果解釋。"
    )


# ====================================================================== 共線性與異常點
def influence_tab(result: RegressionResult, diag: Diagnostics, mode: str) -> None:
    st.markdown("**共線性診斷（VIF）**")
    _show(diag.vif, {"VIF": "{:.2f}"})
    st.caption(
        f"VIF 衡量「這一項能被其他項解釋掉多少」：1 表示完全獨立；≥ {rd.VIF_NOTICE:g} 需要留意，≥ {rd.VIF_SEVERE:g} 表示共線性嚴重，係數的標準誤會被放大、估計值不穩定。"
        "本頁的高次項與交互作用都是用「置中後」的 X 建立，可以大幅降低它們與一次項之間的共線性；"
        "VIF 由設計矩陣的相關矩陣計算（不含截距），與 statsmodels 的算法一致。"
    )
    high = diag.vif[diag.vif["VIF"] >= rd.VIF_NOTICE]
    if high.empty:
        st.markdown("- 所有項目的 VIF 都低於 5，沒有明顯的共線性問題。")
    else:
        names = "、".join(f"{r['項目']}（{r['VIF']:.1f}）" for _, r in high.iterrows())
        st.markdown(f"- VIF 偏高的項目：{names}。共線性會讓個別係數不穩定，但**不一定**影響整體預測；可以考慮移除其中一個 X、合併相近的 X，或增加 X 組合的實驗點。")

    st.divider()
    st.markdown("**異常點與影響點**")
    _plot(rf.influence_figure(result, diag, mode, True))
    t = diag.thresholds
    st.caption(
        f"離群：|外部學生化殘差| > {t['residual']:g}（該點的殘差特別大）；高槓桿：槓桿值 > 2p/n = {t['leverage']:.3f}（X 的組合離其他資料很遠）；"
        f"高影響：Cook's D > 4/n = {t['cooks']:.3f}（拿掉這一筆，模型會明顯改變）。這些是常用的經驗門檻，不是統計檢定，被標記的資料只是「值得檢查」，不代表資料有錯，更不應該自動刪除。"
    )
    if diag.flagged.empty:
        st.success("沒有資料被標記。")
    else:
        st.markdown(f"被標記的資料共 {len(diag.flagged)} 筆（依 Cook's D 由大到小）")
        _show(diag.flagged.head(TABLE_PREVIEW_ROWS), {"實際值": "{:.6g}", "預測值": "{:.6g}", "殘差": "{:+.5g}", "標準化殘差": "{:+.3f}", "外部學生化殘差": "{:+.3f}", "槓桿值": "{:.4f}", "Cook's D": "{:.4f}"}, height=360)
        st.caption("確認方式：回到「資料前處理」用「列索引」所在的列檢查是否為輸入錯誤、量測異常或特殊製程條件；處理後再重新建立模型，比較係數是否明顯改變。")


# ====================================================================== 說明與限制
def limits_tab(result: RegressionResult) -> None:
    st.markdown("#### 模型怎麼建立")
    st.markdown(
        "- **估計方法**：普通最小平方法（OLS），統計量由 statsmodels 計算，並與獨立的矩陣公式交叉驗證。\n"
        "- **R²**：1 − SSE ÷ SST；**Adjusted R²**：1 − (1 − R²) × (n − 1) ÷ (n − p)；**RMSE**：√(SSE ÷ (n − p))，p 是參數個數（含截距）。\n"
        "- **多項式與交互作用**：有截距時，每個 X 先減去平均值再取平方、立方（(X − 平均)²），交互作用是置中後的 Xᵢ × Xⱼ。置中不會改變模型的預測，但讓一次項係數有意義（在平均值處的斜率），也大幅降低共線性。\n"
        "- **沒有截距**：X 不置中、R² 以 Σy² 為基準，無法與有截距的模型比較；除非有明確的物理理由（X = 0 時 Y 必為 0），否則請保留截距。\n"
        "- **缺失值**：Y 或任一 X 缺失（或 ±Inf）的列會被排除，數量會在上方註明。\n"
        "- **標準誤與信賴區間**：假設殘差獨立、變異固定、近似常態；違反時，P 值與信賴區間不可靠（請看殘差診斷）。"
    )
    st.markdown("#### 使用上的限制")
    st.markdown(
        "- **相關與迴歸不等於因果**：係數描述的是資料中的關聯。沒放進模型的因素（機台、配方、時間、批次）可能同時影響 X 與 Y；要確認因果需要實驗設計（DOE）或製程知識。\n"
        "- **R² 高不代表模型正確**：高次項、更多的 X 一定讓 R² 上升；請看 Adjusted R²、殘差圖與 RMSE。\n"
        "- **P 值顯著不代表有實際意義**：n 很大時極小的影響也會顯著；請對照係數大小與 X 的實際變動範圍。\n"
        "- **只在資料範圍內可信**：超出 X 的範圍外插（尤其是二次、三次曲線）可能非常離譜。\n"
        "- **多重共線性**：X 彼此高度相關時，個別係數不穩定、符號甚至會反轉，但整體預測可能仍然正常。\n"
        "- **樣本內誤差**：RMSE、R² 都是用建模資料算的；用在新資料時誤差通常更大。資料夠多時，建議保留一部分資料驗證。\n"
        "- **資料不獨立**：同一片晶圓上的多個點、同一批次的多片晶圓，彼此不是獨立觀察值，P 值會偏樂觀（偽重複）。\n"
        "- **本版範圍**：數值 X 的線性迴歸（含 2、3 次多項式與交互作用）。類別欄位（Chamber、Recipe）目前不是模型的 X，請用殘差診斷的第 6 項與「相關性分析」的「類別對數值的影響」檢查。"
    )
    st.markdown("#### 殘差診斷的判讀方式")
    st.markdown(
        "- **殘差 vs 預測值**：理想是隨機散布。彎曲（弧形）＝模型形式不足，可考慮二次項或遺漏的 X；漏斗形＝變異不固定，可考慮對 Y 取 log 或加權；成群＝有被遺漏的分組因素。\n"
        "- **Normal Q-Q**：點沿著 y = x 的虛線＝近似常態；兩端翹起＝尾端較厚（離群點）；整體彎曲＝偏態。\n"
        "- **殘差直方圖**：應大致對稱的鐘形；明顯偏一邊或有孤立的小柱＝偏態或離群。\n"
        "- **實際值 vs 預測值**：點應該沿著 y = x 的線；LOWESS 平滑線明顯彎離 y = x ＝系統性偏差。\n"
        "- **殘差 vs 各 X**：每個 X 的殘差都應該沒有彎曲；某個 X 有弧形＝這個 X 還有沒被模型抓到的曲線關係。\n"
        "- **檢定的 P 值**：n 大時什麼都顯著、n 小時什麼都不顯著，僅供參考；同時看了多個檢定，偶然達標的機率會上升。"
    )


# ====================================================================== 預測
def _input_step(low: float, high: float) -> float:
    span = high - low
    if not np.isfinite(span) or span <= 0:
        return 1.0
    return float(10 ** np.floor(np.log10(span / 50)))


def _reset_inputs(values: dict[str, float]) -> None:
    for key, value in values.items():
        st.session_state[key] = value


def _status_message(status: str, detail: str) -> None:
    if status == pr.STATUS_OK:
        st.success("輸入的組合在建模資料的範圍內，預測值是「內插」。")
    elif status == pr.STATUS_HIDDEN:
        st.warning(f"{status}：{detail}。預測值僅供參考。")
    elif status == pr.STATUS_OUT:
        st.warning(f"**{status}**：{detail}。這是外插，預測值與區間都不可靠，請勿直接採用。")
    else:
        st.warning(f"{status}：{detail}")


def prediction_tab(result: RegressionResult, diag: Diagnostics, mode: str, ensure, source_label: str) -> None:
    spec = result.spec
    st.markdown(f"用目前的模型（**{result.name}**）預測 **{spec.y}**。填入各 X 的數值，立刻得到預測值與區間；模型改變（X、階數、交互作用、截距）時，這裡會自動換成新的模型。")
    ranges = pr.x_ranges(result)
    defaults = pr.default_inputs(result)

    st.markdown("**1. 單一點預測**")
    cols = st.columns(min(len(spec.xs), 4))
    values: dict[str, float] = {}
    for i, x in enumerate(spec.xs):
        low, high = float(ranges.loc[ranges["X"] == x, "最小值"].iloc[0]), float(ranges.loc[ranges["X"] == x, "最大值"].iloc[0])
        values[x] = cols[i % len(cols)].number_input(
            x, key=ensure(f"pred_{x}", defaults[x]), step=_input_step(low, high), format="%.6g",
            help=f"建模資料的範圍：{low:.6g} ～ {high:.6g}（平均 {defaults[x]:.6g}）；超出範圍就是外插。")
    st.button("全部設為平均值", key="rg_pred_reset", on_click=_reset_inputs, args=({"rg_s_" + f"pred_{x}": defaults[x] for x in spec.xs},),
              help="把所有 X 設回建模資料的平均值（模型的中心點）。")

    alpha_options = [0.10, 0.05, 0.01]
    level_alpha = st.selectbox("區間的信心水準", alpha_options, key=ensure("pred_alpha", spec.alpha if spec.alpha in alpha_options else 0.05, alpha_options),
                               format_func=lambda a: f"{(1 - a) * 100:g}%")
    try:
        one = pr.predict_one(result, values, level_alpha)
    except pr.PredictionError as exc:
        st.warning(str(exc))
        return
    row = one.table.iloc[0]
    ci_lo, ci_hi = one.ci_columns
    pi_lo, pi_hi = one.pi_columns
    if not np.isfinite(row["預測值"]):
        st.warning(f"{row['外插檢查']}：{row['說明']}")
        return
    m1, m2, m3 = st.columns(3)
    m1.metric(f"{spec.y} 預測值", f"{row['預測值']:.6g}")
    m2.metric(f"{one.level} 信賴區間（平均值）", f"{row[ci_lo]:.5g} ～ {row[ci_hi]:.5g}",
              help="條件完全相同的許多次製程，Y 的「平均值」有這個信心水準會落在這個區間。反映的是模型估計的不確定性。")
    m3.metric(f"{one.level} 預測區間（單筆）", f"{row[pi_lo]:.5g} ～ {row[pi_hi]:.5g}",
              help="在這個條件下「下一筆實際量測」有這個信心水準會落在這個區間。除了模型的不確定性，還包含製程與量測本身的隨機變異，所以比信賴區間寬。")
    _status_message(row["外插檢查"], row["說明"])
    for note in one.notes:
        if "外插" not in note and "隱性" not in note:
            st.caption(f"⚠ {note}")
    st.caption(f"RMSE = {result.metrics['rmse']:.5g}；槓桿值 h₀ = {row['槓桿值 h₀']:.4g}（建模資料中最大為 {one.max_leverage:.4g}；超過就是組合少見）。"
               "區間假設殘差獨立、變異固定、近似常態；若殘差診斷發現問題，區間就不可靠。預測是模型推算的結果，不是因果保證，也不保證這個製程條件在實務上可行。")

    with st.expander("這個預測值是怎麼算出來的（各項的貢獻）", key="rg_pred_contrib"):
        parts = pr.term_contributions(result, values)
        _show(parts, {"項目的值": "{:.6g}", "係數": "{:.6g}", "貢獻": "{:+.6g}"})
        st.caption("貢獻 ＝ 係數 × 該項的值；各項加總就是預測值。" + ("有截距時，X 先減去平均值再取次方或相乘（與建模時相同），所以「項目的值」是置中後的數字。" if spec.intercept else "沒有截距，X 未置中。"))

    st.divider()
    st.markdown("**2. 單一 X 掃描（Prediction Profile）**")
    sweep_x = st.selectbox("掃描哪一個 X", list(spec.xs), key=ensure("pred_sweep", spec.xs[0], list(spec.xs)),
                           help="其他 X 固定在上面輸入的數值，看預測值隨這個 X 怎麼變化；適合找製程視窗，也能看出曲線的彎曲與交互作用。")
    try:
        swept = pr.sweep(result, values, sweep_x, alpha=level_alpha)
        _plot(rf.prediction_profile_figure(result, swept, sweep_x, {"x": values[sweep_x], "y": float(row["預測值"])}, mode, True))
    except pr.PredictionError as exc:
        st.warning(str(exc))
    else:
        st.caption("深色帶是信賴區間、淺色帶是預測區間；灰底是超出建模範圍的外插區，曲線與區間在那裡不可信。有交互作用時，改變其他 X 的輸入，曲線的形狀與斜率會跟著改變。")

    st.divider()
    st.markdown("**3. 多組條件批次預測**")
    st.caption("在表格中直接輸入或從 Excel 貼上多列 X 數值（可新增列），下方即時算出每一列的預測值與區間。")
    seed = pd.DataFrame([defaults])[list(spec.xs)]  # 起始只放一列平均值；資料與模型不變時，編輯內容由表格自己保存
    edited = st.data_editor(
        seed, num_rows="dynamic", width="stretch", key=f"rg_pred_editor_{'|'.join(spec.xs)}", hide_index=True,
        column_config={x: st.column_config.NumberColumn(x, format="%.6g", required=False) for x in spec.xs},
    )
    batch_ready = edited.dropna(how="all")
    if batch_ready.empty:
        st.info("表格是空的：請至少輸入一列。")
        return
    try:
        batch = pr.predict(result, batch_ready.reset_index(drop=True), level_alpha)
    except pr.PredictionError as exc:
        st.warning(str(exc))
        return
    shown = batch.table.copy()
    shown.insert(0, "列", np.arange(1, len(shown) + 1))
    first = ["列", *spec.xs, "預測值", *batch.ci_columns, *batch.pi_columns, "外插檢查"]  # 結果與外插檢查排在前面，表格太寬時也看得到
    shown = shown[first + [c for c in shown.columns if c not in first]]
    formats = {x: "{:.6g}" for x in spec.xs}
    formats.update({"預測值": "{:.6g}", "平均反應標準誤": "{:.4g}", "槓桿值 h₀": "{:.4g}"})
    formats.update({c: "{:.6g}" for c in (*batch.ci_columns, *batch.pi_columns)})
    table_display.show_table(shown, formats, wide=("外插檢查", "說明"))
    for note in batch.notes:
        st.caption(f"⚠ {note}")
    try:
        sheets = {
            "預測結果": shown,
            "建模資料的X範圍": batch.ranges,
            "說明": pd.DataFrame({
                "項目": ["模型", "Y", "資料來源", "信心水準", "信賴區間", "預測區間", "外插檢查", "限制"],
                "內容": [result.name, spec.y, source_label, batch.level, "Y 的平均值會落在這個區間", "下一筆實際量測會落在這個區間（包含隨機變異，比信賴區間寬）",
                       f"超出任一 X 的建模範圍＝外插；槓桿值 h₀ 大於建模資料最大值（{batch.max_leverage:.4g}）＝組合少見（隱性外插）",
                       "區間假設殘差獨立、變異固定、近似常態；預測是模型推算，不是因果保證。"],
            }),
        }
        st.download_button("下載預測結果 Excel", export_manager.to_excel_bytes(sheets), file_name="迴歸預測結果.xlsx", mime=MIME_XLSX, key="rg_pred_download")
    except export_manager.ExportError as exc:
        st.warning(str(exc))


# ====================================================================== 匯出
def export_sheets(result: RegressionResult, diag: Diagnostics, source_label: str, color_note: str = "") -> dict[str, pd.DataFrame]:
    m = result.metrics
    summary = pd.DataFrame({
        "項目": ["模型", "Y", "X", "階數", "交互作用", "截距", "有效筆數 n", "參數個數 p", "誤差自由度", "R²", "Adjusted R²", "RMSE", "MAE", "F", "Prob > F", "Y 平均", "Y 標準差", "方程式（置中）", "方程式（原始單位）"],
        "內容": [result.name, result.spec.y, "、".join(result.spec.xs), result.spec.degree, "是" if result.spec.interactions else "否", "有" if result.spec.intercept else "無",
               result.n, result.p, result.df_resid, m["r2"], m["adj_r2"], m["rmse"], m["mae"], m["f"], m["f_p"], m["mean_y"], m["sd_y"], result.equation, result.raw_equation or "（不提供）"],
    })
    sheets = {"模型摘要": summary, "係數": result.coefficients, "ANOVA": result.anova}
    if result.raw_coefficients is not None:
        sheets["原始單位係數"] = result.raw_coefficients
    sheets["殘差與影響值"] = diag.table
    sheets["被標記的資料"] = diag.flagged
    sheets["診斷檢定"] = diag.tests
    sheets["殘差摘要"] = diag.summary
    sheets["VIF"] = diag.vif
    sheets["各X殘差檢查"] = diag.per_x
    if diag.factor_screen is not None and not diag.factor_screen.table.empty:
        sheets["殘差依類別欄位"] = diag.factor_screen.table
    sheets["設定與說明"] = pd.DataFrame({
        "項目": ["資料來源", "顯著水準 α", "估計方法", "多項式／交互作用", "缺失值處理", "VIF", "異常點門檻", "說明"],
        "內容": [source_label, result.spec.alpha, "OLS（statsmodels）",
               "有截距時 X 先置中再取次方，交互作用為置中後的乘積；原始單位係數由等價轉換取得", f"排除 Y 或任一 X 缺失的列（{result.n_missing_rows} 列）",
               "設計矩陣（不含截距）相關矩陣的反矩陣對角線", f"|外部學生化殘差| > {diag.thresholds['residual']:g}；槓桿 > 2p/n；Cook's D > 4/n（經驗門檻）",
               "迴歸結果描述資料中的關聯，不是因果證明；請搭配殘差診斷判斷模型適用性。" + (f" {color_note}" if color_note else "")],
    })
    return sheets


def export_button(result: RegressionResult, diag: Diagnostics, source_label: str) -> None:
    try:
        st.download_button("下載迴歸結果 Excel（係數、ANOVA、殘差與影響值、診斷檢定、VIF）", export_manager.to_excel_bytes(export_sheets(result, diag, source_label)),
                           file_name="迴歸結果.xlsx", mime=MIME_XLSX)
    except export_manager.ExportError as exc:
        st.warning(str(exc))
