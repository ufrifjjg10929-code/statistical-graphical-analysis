"""相關性分析頁的兩個分頁內容：

1. 類別對數值的影響（Chamber、Recipe、Lot 等類別／識別碼欄位對數值欄位的影響）。
2. 二次項與交互作用（曲線與 X₁×X₂ 的影響）。

統計計算在 core/group_effects.py、core/term_screening.py，圖表在 core/effect_figures.py；這裡只負責 Streamlit 版面。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from core import effect_figures as ef
from core import group_effects as gx
from core import term_screening as ts
from utils import export_manager, table_display

PLOT_CONFIG = {
    "displaylogo": False, "scrollZoom": True, "responsive": True,
    "toImageButtonOptions": {"format": "png", "filename": "sga_effect", "scale": 2},
}
NONE_CHOICE = "(不使用)"
P_FORMAT = "{:.3g}"


def _show(table: pd.DataFrame, formats: dict[str, str], height: int | None = None) -> None:
    table_display.show_table(table, {k: v for k, v in formats.items() if k in table.columns}, height=height)


def _plot(fig) -> None:
    st.plotly_chart(fig, theme=None, config=PLOT_CONFIG, width="stretch")


def _sig_col(table: pd.DataFrame) -> str:
    return next(c for c in table.columns if c.startswith("顯著"))


# ====================================================================== 類別對數值
GROUP_FORMATS = {"平均": "{:.6g}", "標準差": "{:.6g}", "中位數": "{:.6g}", "平均 95% CI 下限": "{:.6g}", "平均 95% CI 上限": "{:.6g}", "與整體平均的差": "{:+.4g}"}
SCREEN_FORMATS = {"η²": "{:.3f}", "ω²": "{:.3f}", "F": "{:.3f}", "ANOVA P": P_FORMAT, "Welch P": P_FORMAT, "Kruskal-Wallis P": P_FORMAT,
                  "Levene P（變異是否不同）": P_FORMAT, "校正 P（Bonferroni）": P_FORMAT}


def categorical_panel(df: pd.DataFrame, schema: dict, ensure, sk, mode: str, cached, alpha: float) -> None:
    numeric = [c for c in df.columns if schema[c]["role"] == "Numeric"]
    factors = [c for c in df.columns if schema[c]["role"] in ("Categorical", "Identifier")]
    st.markdown("相關係數只能用在連續數值。製程異常常來自**特定 Chamber、Recipe 或 Lot**，這時要看「各組的平均有沒有差異」：把類別欄位當分組，比較數值欄位的各組平均。")
    if not numeric:
        st.info("沒有 Numeric 欄位可比較。")
        return
    if not factors:
        st.info("沒有 Categorical 或 Identifier 欄位可當分組。請到「資料匯入」確認欄位型態。")
        return
    y = st.selectbox("要比較的數值欄位 Y", numeric, key=ensure("eff_y", numeric[0], numeric))
    try:
        screen = cached(("cat_screen", y, alpha), lambda: gx.screen_factors(df, schema, y, alpha=alpha))
    except gx.EffectError as exc:
        st.warning(str(exc))
        return
    if screen.table.empty:
        st.warning("沒有可分析的類別欄位。")
        for name, reason in screen.skipped:
            st.caption(f"{name}：{reason}")
        return

    st.markdown(f"**各類別欄位對「{y}」的影響**（共 {len(screen.table)} 個欄位，依 ω² 由大到小）")
    _plot(ef.effect_size_figure(screen.table, y, mode=mode))
    _show(screen.table, SCREEN_FORMATS)
    for note in screen.notes:
        st.caption(note)
    if screen.skipped:
        with st.expander(f"未納入分析的欄位（{len(screen.skipped)} 個）", key="co_eff_skipped"):
            for name, reason in screen.skipped:
                st.write(f"- **{name}**：{reason}")
    st.caption("η² 是「組別解釋的變異比例」（類似 R²），ω² 是較不偏誤的版本；效果大小的分級（極小／小／中／大）只是常見的參考，不是檢定。"
               "ANOVA P 檢定各組平均是否全相同；各組變異不同時請看 Welch P；資料不像常態或有離群值時請看 Kruskal-Wallis P。")

    # ---------------------------------------------------------- 單一類別欄位
    st.divider()
    options = list(screen.effects)
    ranked = screen.table["類別欄位"].tolist()
    factor = st.selectbox("檢視的類別欄位", ranked, key=ensure("eff_factor", ranked[0], ranked))
    effect = screen.effects[factor]
    st.markdown(f"**{y} 依 {factor} 分組**")
    _plot(ef.group_figure(effect, mode=mode))
    st.markdown("\n".join(f"- {line}" for line in gx.interpret_factor(effect, alpha)))
    for note in effect.notes:
        st.caption(note)
    groups = gx.group_table(effect)
    _show(groups, GROUP_FORMATS)
    rest = gx.level_vs_rest(effect, alpha)
    st.markdown("**各組 vs 其餘組**（找出特定組別：該組與其他所有資料比較，P 值已用 Bonferroni 校正）")
    _show(rest, {"該組平均": "{:.6g}", "其餘平均": "{:.6g}", "差（該組−其餘）": "{:+.4g}", "P 值（Welch t）": P_FORMAT, "校正 P 值（Bonferroni）": P_FORMAT})
    tukey = None
    with st.expander("兩兩比較（Tukey HSD）", key="co_eff_tukey"):
        try:
            tukey = gx.pairwise_tukey(effect, alpha)
            _show(tukey, {"平均差（A−B）": "{:+.4g}", "95% CI 下限": "{:.4g}", "95% CI 上限": "{:.4g}", "P 值（Tukey）": P_FORMAT})
            st.caption("Tukey HSD 假設各組變異相近；它同時控制所有兩兩比較的假陽性。")
        except gx.EffectError as exc:
            st.caption(str(exc))

    # ---------------------------------------------------------- 兩因子
    st.divider()
    st.markdown("**同時看兩個類別欄位（例如 Chamber × Recipe）**")
    others = [c for c in options if c != factor]
    second_options = [NONE_CHOICE, *others]
    second = st.selectbox(f"第二個類別欄位（與「{factor}」一起分析，選填）", second_options, key=ensure("eff_second", NONE_CHOICE, second_options))
    two = None
    if second != NONE_CHOICE:
        try:
            two = cached(("two_way", y, factor, second), lambda: gx.two_way(df, schema, y, factor, second, alpha))
        except gx.EffectError as exc:
            st.warning(str(exc))
        if two is not None:
            _plot(ef.cell_mean_figure(two, mode=mode))
            _show(two.anova, {"平方和 SS": "{:.6g}", "F": "{:.3f}", "P 值": P_FORMAT, "偏 η²": "{:.3f}"})
            st.markdown("\n".join(f"- {line}" for line in gx.interpret_two_way(two, alpha)))
            for note in two.notes:
                st.caption(note)

    # ---------------------------------------------------------- 匯出
    sheets = {
        "類別欄位篩選": screen.table, f"各組統計_{factor}"[:31]: groups, f"各組vs其餘_{factor}"[:31]: rest,
        "設定與說明": pd.DataFrame({"項目": ["數值欄位 Y", "檢視的類別欄位", "顯著水準 α", "方法", "效果大小"],
                               "內容": [y, factor, alpha, "單因子 ANOVA（F）、Welch ANOVA、Kruskal-Wallis、Levene；Tukey HSD；各組 vs 其餘（Welch t，Bonferroni）；兩因子 ANOVA 為 Type II 平方和",
                                      "η²＝組間平方和／總平方和；ω² 為較不偏誤的版本；分級（極小／小／中／大）只是參考"]}),
    }
    if tukey is not None:
        sheets["Tukey兩兩比較"] = tukey
    if two is not None:
        sheets["兩因子ANOVA"] = two.anova
        sheets["各組合平均"] = two.means.reset_index(names=two.a)
        sheets["各組合筆數"] = two.counts.reset_index(names=two.a)
    try:
        st.download_button("下載類別影響分析 Excel", export_manager.to_excel_bytes(sheets), file_name="類別對數值的影響.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    except export_manager.ExportError as exc:
        st.warning(str(exc))
    with st.expander("這個分析的限制", expanded=True, key="co_eff_limits"):
        st.markdown(
            "- 各組平均有差異，**不代表是該類別造成的**：Chamber 不同時，可能同時也跑不同 Recipe、不同時段、不同 Lot；請用兩因子分析或依其他欄位分組交叉檢查。\n"
            "- 組數很多（例如 Wafer ID）時，每組樣本少，η² 會被高估；請以 ω² 與 P 值判斷。\n"
            "- 組別的樣本數要夠才可靠；樣本少於 5 筆的組別，平均值非常不穩定。\n"
            "- ANOVA 假設各組殘差近似常態、變異相近；不符合時請以 Welch P、Kruskal-Wallis P 為準。\n"
            "- 同時檢查多個類別欄位會增加假陽性，請看校正 P。\n"
            "- 統計顯著不等於有工程意義：請同時看各組平均差的大小。"
        )


# ====================================================================== 二次項與交互作用
TERM_FORMATS = {"估計值（Y 單位／1 SD）": "{:.4g}", "標準誤": "{:.3g}", "t": "{:+.2f}", "P 值": P_FORMAT, "ΔR²（獨有貢獻）": "{:.4f}"}
MODEL_FORMATS = {"R²": "{:.4f}", "Adjusted R²": "{:.4f}", "RMSE": "{:.5g}", "新增項的 F": "{:.3f}", "新增項的 P 值": P_FORMAT}


def term_panel(df: pd.DataFrame, schema: dict, ensure, sk, mode: str, cached, alpha: float) -> None:
    numeric = [c for c in df.columns if schema[c]["role"] == "Numeric"]
    st.markdown("相關係數只看兩個欄位之間的**直線**關係。這裡檢查兩件事：**二次項**（Y 隨 X 是否呈曲線）與**交互作用**（X₁ 的效果是否隨 X₂ 的高低而改變，例如 HF Power × LF Power 對厚度）。")
    if len(numeric) < 2:
        st.info("至少需要 2 個 Numeric 欄位（1 個 Y、1 個以上的 X）。")
        return
    y = st.selectbox("Y（要解釋的數值欄位）", numeric, key=ensure("term_y", numeric[-1], numeric))
    x_candidates = [c for c in numeric if c != y]
    previous = st.session_state.get(sk("term_x"))
    if previous is None:
        st.session_state[sk("term_x")] = x_candidates[: min(4, len(x_candidates))]
    else:
        kept = [c for c in previous if c in x_candidates]
        st.session_state[sk("term_x")] = kept if kept or not previous else x_candidates[: min(4, len(x_candidates))]
    xs = st.multiselect(f"X（製程參數，1～{ts.MAX_X} 個）", x_candidates, key=sk("term_x"), placeholder="選擇數值欄位")
    opts = st.columns(2)
    squares = opts[0].checkbox("包含二次項（X²）", key=ensure("term_sq", True))
    interactions = opts[1].checkbox("包含交互作用（X₁ × X₂）", key=ensure("term_ix", True))
    if not xs:
        st.info("請至少選擇 1 個 X 欄位。")
        return
    try:
        result = cached(("terms", y, tuple(xs), squares, interactions, alpha), lambda: ts.screen(df, schema, y, xs, squares, interactions, alpha))
    except ts.ScreenError as exc:
        st.warning(str(exc))
        return

    st.markdown(f"**模型比較**（{result.n} 筆完整資料）：逐步加入二次項與交互作用，看 R² 與誤差是否明顯改善")
    _show(result.models, MODEL_FORMATS)
    st.caption("「新增項的 P 值」是 F 檢定：這一步新加入的所有項，整體上是否讓模型明顯變好。")
    st.markdown("\n".join(f"- {line}" for line in ts.interpret_terms(result, alpha)))

    st.markdown("**各項的效應篩選**")
    _plot(ef.term_pareto_figure(result, alpha, mode=mode))
    _show(result.terms, TERM_FORMATS, height=int(min(560, 60 + 35 * len(result.terms))))
    for note in result.notes:
        st.caption(note)

    # ---------------------------------------------------------- 單一項目的圖
    detail_terms = [t for t in ts.build_terms(xs, squares, interactions) if t.kind != "main"]
    if detail_terms:
        st.divider()
        labels = {t.label: t for t in detail_terms}
        ranked = [r for r in result.terms["項目"] if r in labels]
        picked = st.selectbox("檢視單一項目（依 |t| 由大到小）", ranked, key=ensure("term_pick", ranked[0], ranked))
        term = labels[picked]
        try:
            if term.kind == "square":
                d = cached(("quad", y, term.names[0]), lambda: ts.quadratic_detail(df, schema, y, term.names[0]))
                _plot(ef.quadratic_figure(d, mode=mode))
                p_text = "< 0.0001" if d.p_quad < 1e-4 else f"{d.p_quad:.4f}"
                st.markdown(
                    f"- 只看「{d.x}」一個變數：二次項 P {p_text}，使 R² 由 {d.r2_linear:.4f} 增加到 {d.r2_quad:.4f}（ΔR² = {d.delta_r2:.4f}），曲線{d.shape}。\n"
                    f"- 原始單位的二次項係數 = {d.coef_quad:.4g}（Y／{d.x}²）。"
                    + (f"\n- 曲線的極值落在 {d.x} ≈ {d.vertex:.4g}（在資料範圍內）。" if d.vertex is not None else f"\n- 曲線的極值不在資料範圍內：在目前的 {d.x} 範圍裡，Y 是單方向變化，只是上升或下降的速度改變。")
                )
            else:
                xi, xj = term.names
                d = cached(("inter", y, xi, xj), lambda: ts.interaction_detail(df, schema, y, xi, xj))
                _plot(ef.interaction_figure(d, mode=mode))
                p_text = "< 0.0001" if d.p_interaction < 1e-4 else f"{d.p_interaction:.4f}"
                st.markdown(
                    f"- 只看「{xi}」「{xj}」兩個變數：交互作用 P {p_text}，獨有貢獻 ΔR² = {d.delta_r2:.4f}；原始單位的交互作用係數 = {d.coef_interaction:.4g}。\n"
                    f"- 三條擬合線越不平行，交互作用越大；下表是 {xj} 在不同高低時，{xi} 對 {y} 的斜率（Y 每增加 1 單位 {xi}）。"
                )
                _show(d.slopes, {c: "{:.4g}" for c in d.slopes.columns if "斜率" in c or "標準誤" in c or c.endswith("的值")} | {"P 值": P_FORMAT})
        except ts.ScreenError as exc:
            st.warning(str(exc))

    sheets = {
        "效應篩選": result.terms, "模型比較": result.models,
        "設定與說明": pd.DataFrame({"項目": ["Y", "X", "包含二次項", "包含交互作用", "有效筆數", "顯著水準 α", "標準化", "估計值單位"],
                               "內容": [y, "、".join(xs), "是" if squares else "否", "是" if interactions else "否", result.n, alpha,
                                      "X 先減平均、除以標準差（Z）；二次項為 Z² 再減其平均；交互作用為 Zᵢ×Zⱼ", "Y 的單位／X 的 1 個標準差（二次項與交互作用為對應項增加 1 單位時）"]}),
    }
    try:
        st.download_button("下載二次項與交互作用 Excel", export_manager.to_excel_bytes(sheets), file_name="二次項與交互作用.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    except export_manager.ExportError as exc:
        st.warning(str(exc))
    with st.expander("這個分析的限制", expanded=True, key="co_term_limits"):
        st.markdown(
            "- 這是**篩選**：用來判斷哪些二次項、交互作用值得放進正式模型。完整的迴歸結果（係數信賴區間、RMSE、殘差診斷、VIF）在「迴歸分析」頁。\n"
            "- 一次檢定很多項，會有一些項只是碰巧顯著；請搭配 ΔR² 的大小，並用重複實驗或確認實驗驗證。\n"
            "- 曲線與交互作用只在資料涵蓋的範圍內可信；超出範圍的外插（尤其是二次曲線）可能很離譜。\n"
            "- 製程資料的 X 常彼此相關（例如 HF 與 LF Power 一起調），這會讓個別項的估計不穩定；若 X 的組合沒有被充分涵蓋，交互作用幾乎無法判斷。\n"
            "- 顯著與 R² 的提高都不代表因果；也不代表模型的假設（殘差常態、等變異）成立。"
        )
