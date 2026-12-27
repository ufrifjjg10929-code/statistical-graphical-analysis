"""殘差診斷（Residual Diagnostics）：判斷迴歸模型「適不適用」。不依賴 Streamlit / Plotly。

迴歸的 P 值與信賴區間建立在幾個假設上：形式正確（沒有漏掉曲線或交互作用）、殘差變異固定、殘差大致常態、沒有少數點主導結果。
這裡用圖形搭配檢定來檢查，並把結果翻成白話。檢定只是輔助：n 很大時，很小的偏離也會「顯著」；n 很小時，明顯的偏離也可能檢不出來。
所以每項解讀都要和圖一起看。

提供：
- residual_table：每一列的預測值、殘差、標準化殘差、外部學生化殘差、槓桿值、Cook's D 與標記
- 常態性（Shapiro-Wilk；n > 5000 改用 D'Agostino K²）、異質變異（Breusch-Pagan／Koenker、|殘差| 與預測值的 Spearman）、
  模型形式（Ramsey RESET，預測值的 2、3 次方）
- VIF（多重共線性）
- 各 X 的殘差檢查（曲度、變異是否隨 X 改變）
- 殘差依類別／識別碼欄位的檢查（例如殘差是否因 Chamber、Recipe 而系統性偏移）
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan

from core import group_effects as gx
from core.regression import RegressionResult, scaled_design

OUTLIER_RESIDUAL = 3.0  # |外部學生化殘差| 超過這個值標記為離群
VIF_NOTICE, VIF_SEVERE = 5.0, 10.0
SHAPIRO_MAX_N = 5000
LARGE_N = 300


@dataclass
class Diagnostics:
    alpha: float
    table: pd.DataFrame
    summary: pd.DataFrame
    tests: pd.DataFrame
    vif: pd.DataFrame
    per_x: pd.DataFrame
    flagged: pd.DataFrame
    thresholds: dict[str, float]
    values: dict[str, float]
    factor_screen: gx.ScreenResult | None = None
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------- 逐列的殘差與影響值
def residual_table(result: RegressionResult) -> tuple[pd.DataFrame, dict[str, float]]:
    n, p = result.n, result.p
    influence = result.model.get_influence()
    leverage = np.asarray(influence.hat_matrix_diag, dtype=float)
    internal = np.asarray(influence.resid_studentized_internal, dtype=float)
    external = np.asarray(influence.resid_studentized_external, dtype=float)
    cooks = np.asarray(influence.cooks_distance[0], dtype=float)
    thresholds = {"residual": OUTLIER_RESIDUAL, "leverage": 2.0 * p / n, "cooks": 4.0 / n}
    labels = []
    for e, h, c in zip(external, leverage, cooks):
        marks = []
        if abs(e) > thresholds["residual"]:
            marks.append("離群（殘差大）")
        if h > thresholds["leverage"]:
            marks.append("高槓桿")
        if c > thresholds["cooks"]:
            marks.append("高影響（Cook's D）")
        labels.append("、".join(marks))
    table = pd.DataFrame({
        "列索引": result.index, "實際值": result.y, "預測值": result.fitted, "殘差": result.resid,
        "標準化殘差": internal, "外部學生化殘差": external, "槓桿值": leverage, "Cook's D": cooks, "標記": labels,
    })
    return table, thresholds


# ---------------------------------------------------------------------- 檢定
def _normality(resid: np.ndarray) -> tuple[str, float, float]:
    n = len(resid)
    if n < 3 or not np.ptp(resid) > 0:
        return "Shapiro-Wilk", float("nan"), float("nan")
    if n <= SHAPIRO_MAX_N:
        w, p = stats.shapiro(resid)
        return "Shapiro-Wilk（統計量 W）", float(w), float(p)
    if n >= 8:
        k2, p = stats.normaltest(resid)
        return "D'Agostino K²（n > 5000，Shapiro-Wilk 不適用）", float(k2), float(p)
    return "Shapiro-Wilk", float("nan"), float("nan")


def _breusch_pagan(result: RegressionResult) -> tuple[float, float]:
    """Koenker 版本：LM = n·R²（殘差平方對設計矩陣各欄的輔助迴歸）。沒有截距的模型補上常數欄。"""
    design = scaled_design(result.design)
    exog = design if result.spec.intercept else sm.add_constant(design, has_constant="add")
    if exog.shape[1] < 2 or result.n <= exog.shape[1]:
        return float("nan"), float("nan")
    try:
        lm, p, _, _ = het_breuschpagan(result.resid, exog)
        return float(lm), float(p)
    except Exception:  # 數值問題：不給無意義的數字
        return float("nan"), float("nan")


def _reset(result: RegressionResult) -> tuple[float, float]:
    """Ramsey RESET：把預測值的 2、3 次方加進模型，F 檢定它們是否有貢獻（有貢獻 = 模型形式可能不足）。
    預測值先標準化（有截距時減平均、除以標準差；無截距時只除以最大絕對值）再取次方——數學上與直接取預測值的次方等價，
    但預測值很大（例如厚度約 1000 Å）時，原始的 ŷ²、ŷ³ 幾乎與設計矩陣共線，數值上不可靠。"""
    if result.df_resid <= 3:
        return float("nan"), float("nan")
    fitted = result.fitted
    if result.spec.intercept:
        z = fitted - fitted.mean()
        scale = float(z.std())
    else:
        z = fitted
        scale = float(np.abs(fitted).max())
    if not scale > 0:
        return float("nan"), float("nan")
    z = z / scale
    aug = np.column_stack([scaled_design(result.design), z**2, z**3])
    aug = aug / np.linalg.norm(aug, axis=0)
    df2 = result.n - aug.shape[1]
    if df2 <= 0 or np.linalg.matrix_rank(aug) < aug.shape[1]:
        return float("nan"), float("nan")
    beta = np.linalg.lstsq(aug, result.y, rcond=None)[0]
    sse1 = float(((result.y - aug @ beta) ** 2).sum())
    if sse1 <= 1e-12 * max(result.metrics["sst"], 1e-300):
        return float("nan"), float("nan")
    f = ((result.metrics["sse"] - sse1) / 2.0) / (sse1 / df2)
    return float(f), float(stats.f.sf(f, 2, df2))


def _spearman(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    if len(a) < 4 or not np.ptp(a) > 0 or not np.ptp(b) > 0:
        return float("nan"), float("nan")
    rho, p = stats.spearmanr(a, b)
    return float(rho), float(p)


def _conclusion(p: float, alpha: float, ok: str, bad: str) -> str:
    if not np.isfinite(p):
        return "無法計算"
    return ok if p >= alpha else bad


# ---------------------------------------------------------------------- VIF
def vif_table(result: RegressionResult) -> pd.DataFrame:
    """VIF_j = 1 / (1 − R²_j)：第 j 項被其他項解釋的程度。由設計矩陣（不含截距欄）的相關矩陣反矩陣對角線得到。"""
    names = result.design_names[1:] if result.spec.intercept else list(result.design_names)
    cols = result.design[:, 1:] if result.spec.intercept else result.design
    if cols.shape[1] < 2:
        return pd.DataFrame({"項目": names, "VIF": [np.nan] * len(names), "判讀": ["只有 1 個項目，不適用"] * len(names)})
    corr = np.corrcoef(cols, rowvar=False)
    try:
        values = np.diag(np.linalg.inv(corr))
    except np.linalg.LinAlgError:
        values = np.full(len(names), np.inf)
    reading = ["嚴重共線（≥ 10）" if v >= VIF_SEVERE else "偏高（5～10）" if v >= VIF_NOTICE else "正常（< 5）" for v in values]
    return pd.DataFrame({"項目": names, "VIF": values, "判讀": reading})


# ---------------------------------------------------------------------- 各 X 的殘差檢查
ORDER_NAMES = {2: "二次項", 3: "三次項", 4: "四次項"}


def per_predictor(result: RegressionResult) -> pd.DataFrame:
    """逐個 X 檢查殘差：① 殘差對 X 的「再高一階」項（模型是一次就看二次，二次就看三次…）是否還有貢獻——
    有貢獻代表 X 與 Y 的關係比目前的模型更彎；② |殘差| 是否隨 X 增大或減小（變異不固定）。
    （模型已經包含的項，殘差與它必然正交，檢查它沒有意義，所以看高一階。）"""
    rows = []
    abs_resid = np.abs(result.resid)
    next_power = result.spec.degree + 1
    for x in result.spec.xs:
        raw = result.x_raw[x]
        c = (raw - raw.mean()) / raw.std(ddof=1)  # 標準化後再取次方：X 的尺度不影響結果，也避免高次方的數值問題
        p_value, coef = float("nan"), float("nan")
        if result.n > next_power + 2:
            try:
                design = np.column_stack([c**k for k in range(0, next_power + 1)])
                aux = sm.OLS(result.resid, design).fit()
                p_value, coef = float(aux.pvalues[next_power]), float(aux.params[next_power])
            except Exception:
                pass
        direction = "—"
        if next_power == 2 and np.isfinite(coef):
            direction = "開口向下" if coef < 0 else "開口向上"
        rho, rho_p = _spearman(raw, abs_resid)
        rows.append({"X": x, "檢查的高一階項": f"{x}{ {2: '²', 3: '³', 4: '⁴'}[next_power] }", "高一階項 P": p_value, "曲度方向": direction,
                     "|殘差| 與 X 的 Spearman ρ": rho, "變異趨勢 P": rho_p})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- 殘差依類別欄位
def factor_check(result: RegressionResult, df: pd.DataFrame, schema: dict, alpha: float) -> gx.ScreenResult | None:
    """殘差對每個 Categorical／Identifier 欄位做 ANOVA。若某個欄位（例如 Chamber）解釋了殘差的變異，
    代表模型沒有掌握到這個欄位造成的系統性差異。沒有類別欄位時回傳 None。"""
    factors = [c for c in df.columns if schema[c]["role"] in ("Categorical", "Identifier")]
    if not factors:
        return None
    name = "殘差"
    while name in factors:
        name += "_"
    frame = df.loc[result.index, factors].copy()
    frame[name] = result.resid
    schema2 = {c: schema[c] for c in factors}
    schema2[name] = {"dtype": "Float", "role": "Numeric"}
    try:
        return gx.screen_factors(frame, schema2, name, alpha=alpha)
    except gx.EffectError:
        return None


# ---------------------------------------------------------------------- 主函式
def diagnose(result: RegressionResult, df: pd.DataFrame | None = None, schema: dict | None = None, alpha: float | None = None) -> Diagnostics:
    alpha = result.spec.alpha if alpha is None else alpha
    table, thresholds = residual_table(result)
    resid = result.resid
    n = result.n
    method, w, p_norm = _normality(resid)
    lm, p_bp = _breusch_pagan(result)
    rho, p_rho = _spearman(result.fitted, np.abs(resid))
    f_reset, p_reset = _reset(result)
    skew = float(stats.skew(resid, bias=False)) if n >= 3 and np.ptp(resid) > 0 else float("nan")
    kurt = float(stats.kurtosis(resid, bias=False)) if n >= 4 and np.ptp(resid) > 0 else float("nan")
    tests = pd.DataFrame([
        {"檢查項目": "殘差常態性", "方法": method, "統計量": w, "P 值": p_norm,
         "結論": _conclusion(p_norm, alpha, "沒有足夠證據偏離常態", "殘差可能偏離常態（看 Q-Q 圖與直方圖判斷是偏態、尾端還是離群點）")},
        {"檢查項目": "異質變異（變異是否固定）", "方法": "Breusch-Pagan（Koenker：LM = n·R²）", "統計量": lm, "P 值": p_bp,
         "結論": _conclusion(p_bp, alpha, "沒有明顯的異質變異", "殘差的變異可能隨預測值或 X 改變（漏斗形）")},
        {"檢查項目": "異質變異（趨勢）", "方法": "|殘差| 與預測值的 Spearman ρ", "統計量": rho, "P 值": p_rho,
         "結論": _conclusion(p_rho, alpha, "沒有明顯的變異趨勢", ("預測值越大，殘差可能越分散（變異可能不固定）" if rho > 0 else "預測值越大，殘差可能越集中（變異可能不固定）") if np.isfinite(rho) else "")},
        {"檢查項目": "模型形式", "方法": "Ramsey RESET（預測值² 與 ³）", "統計量": f_reset, "P 值": p_reset,
         "結論": _conclusion(p_reset, alpha, "沒有明顯的形式不足", "模型形式可能不足（有未被解釋的曲線關係，或遺漏了某些項目）")},
    ])
    internal = table["標準化殘差"].to_numpy()
    n_outlier = int((table["外部學生化殘差"].abs() > thresholds["residual"]).sum())
    n_lever = int((table["槓桿值"] > thresholds["leverage"]).sum())
    n_cook = int((table["Cook's D"] > thresholds["cooks"]).sum())
    summary = pd.DataFrame([
        ("殘差平均", float(resid.mean()), "有截距時理論上為 0（數值誤差除外）"),
        ("殘差標準差（n−1）", float(resid.std(ddof=1)), "殘差本身的散布（描述用）"),
        ("RMSE（√(SSE ÷ (n−p))）", result.metrics["rmse"], "迴歸的殘差標準誤，與 JMP 的 Root Mean Square Error 相同"),
        ("MAE", result.metrics["mae"], "平均絕對殘差"),
        ("最大絕對殘差", float(np.abs(resid).max()), "最差的一筆預測誤差"),
        ("殘差偏態 G1", skew, "0 表示對稱；> 0 右尾較長"),
        ("殘差超額峰度 G2", kurt, "0 表示與常態相同；> 0 尾端較厚（離群點較多）"),
        (f"|外部學生化殘差| > {thresholds['residual']:g} 的筆數", float(n_outlier), "離群（殘差特別大）的點"),
        (f"槓桿值 > 2p/n（{thresholds['leverage']:.3f}）的筆數", float(n_lever), "X 的組合離其他資料很遠，對迴歸線有較大的拉力"),
        (f"Cook's D > 4/n（{thresholds['cooks']:.3f}）的筆數", float(n_cook), "拿掉這一筆，模型會明顯改變"),
    ], columns=["項目", "數值", "說明"])
    flagged = table[table["標記"] != ""].copy()
    flagged["_order"] = flagged["Cook's D"]
    flagged = flagged.sort_values("_order", ascending=False).drop(columns="_order").reset_index(drop=True)
    notes = []
    if n > LARGE_N:
        notes.append(f"n = {n} 偏大：檢定會把很小、實務上不重要的偏離也判為顯著，請以圖為主，並看偏離的實際大小（例如偏態、峰度、RMSE）。")
    elif n < 30:
        notes.append(f"n = {n} 偏小：檢定的檢出力很低，沒有檢出不代表假設成立；圖形上的明顯規律比 P 值更值得相信。")
    if method.startswith("D'Agostino"):
        notes.append("n 超過 5000，Shapiro-Wilk 的 P 值不再可靠，改用 D'Agostino K² 檢定。")
    notes.append("下列檢定同時檢查多個假設，P 值只是提示，不是通過／不通過的判定；沒有一個檢定能證明模型「正確」。")
    values = {"skew": skew, "kurt": kurt, "p_norm": p_norm, "p_bp": p_bp, "rho": rho, "p_rho": p_rho, "p_reset": p_reset,
              "n_outlier": float(n_outlier), "n_lever": float(n_lever), "n_cook": float(n_cook),
              "n_beyond3": float((np.abs(internal) > 3).sum())}
    diag = Diagnostics(
        alpha=alpha, table=table, summary=summary, tests=tests, vif=vif_table(result), per_x=per_predictor(result), flagged=flagged,
        thresholds=thresholds, values=values, notes=notes,
    )
    if df is not None and schema is not None:
        diag.factor_screen = factor_check(result, df, schema, alpha)
    return diag


# ---------------------------------------------------------------------- 逐圖解讀
def _p(p: float) -> str:
    return "P < 0.0001" if p < 0.0001 else f"P = {p:.4f}"


def interpret_residual_vs_predicted(d: Diagnostics, result: RegressionResult) -> list[str]:
    a, v = d.alpha, d.values
    lines = []
    found = False
    if np.isfinite(v["p_reset"]) and v["p_reset"] < a:
        lines.append(f"殘差與預測值之間可能有未被模型解釋的規律（RESET {_p(v['p_reset'])}）：殘差若呈現弧形（先正後負再正），表示還有曲線關係或遺漏的項目，可以考慮加入二次項或交互作用，或檢查是否需要 log 轉換。")
        found = True
    if np.isfinite(v["p_bp"]) and v["p_bp"] < a:
        direction = ""
        if np.isfinite(v["rho"]) and np.isfinite(v["p_rho"]) and v["p_rho"] < a:
            direction = "預測值越大殘差越分散（漏斗向右張開）" if v["rho"] > 0 else "預測值越大殘差越集中（漏斗向左張開）"
        lines.append(f"殘差的變異可能不固定（Breusch-Pagan {_p(v['p_bp'])}）{'：' + direction if direction else ''}。變異不固定時，係數估計仍然無偏，但標準誤、P 值與信賴區間不可靠；可考慮轉換 Y（例如 log）或分組建模。")
        found = True
    elif np.isfinite(v["p_rho"]) and v["p_rho"] < a:
        lines.append(f"|殘差| 與預測值有單調趨勢（Spearman ρ = {v['rho']:+.2f}，{_p(v['p_rho'])}）：殘差的散布可能隨預測值改變。")
        found = True
    if v["n_outlier"] > 0:
        lines.append(f"有 {int(v['n_outlier'])} 筆的殘差特別大（|外部學生化殘差| > {d.thresholds['residual']:g}），圖中以空心菱形標示，請到「共線性與異常點」分頁確認這些點是否為量測問題或特殊條件。")
        found = True
    if not found:
        lines.append("沒有檢出明顯的規律：殘差大致隨機散布在 0 的兩側，沒有明顯的弧形或漏斗形。仍請目視確認，檢定不是證明。")
    hits = d.per_x[d.per_x["高一階項 P"] < a]["X"].tolist()
    if hits and not (np.isfinite(v["p_reset"]) and v["p_reset"] < a):
        lines.append(f"但要注意：RESET 只看沿著預測值的彎曲，只有一個 X 彎曲時常常檢不出來。「殘差 vs 各 X」檢出 {'、'.join(hits)} 的殘差仍有曲度，請到下方「殘差 vs 各個 X」確認。")
    lines.append("理想的殘差圖：點隨機散布、沒有弧形、沒有漏斗形、沒有成群的偏離。")
    return lines


def interpret_qq(d: Diagnostics, result: RegressionResult) -> list[str]:
    a, v = d.alpha, d.values
    lines = []
    if np.isfinite(v["p_norm"]):
        if v["p_norm"] < a:
            lines.append(f"常態性檢定顯示殘差可能偏離常態（{_p(v['p_norm'])}）。")
        else:
            lines.append(f"常態性檢定沒有足夠證據顯示偏離常態（{_p(v['p_norm'])}）；這不等於證明是常態。")
    expected = result.n * 0.0027
    lines.append(f"落在 ±3 倍標準差之外的點有 {int(v['n_beyond3'])} 筆（常態分布下預期約 {expected:.1f} 筆）。")
    if np.isfinite(v["kurt"]):
        if v["kurt"] > 1:
            lines.append(f"超額峰度 {v['kurt']:+.2f}：尾端比常態厚，Q-Q 圖兩端會翹離直線，通常表示有離群點或混合了不同群體（例如不同 Chamber）。")
        elif v["kurt"] < -1:
            lines.append(f"超額峰度 {v['kurt']:+.2f}：尾端比常態薄（分布較平），Q-Q 圖兩端會向內收。")
    if np.isfinite(v["skew"]) and abs(v["skew"]) > 0.5:
        lines.append(f"偏態 {v['skew']:+.2f}：殘差{'右' if v['skew'] > 0 else '左'}尾較長，Q-Q 圖會呈{'向上彎' if v['skew'] > 0 else '向下彎'}的弧形。")
    lines.append("看法：點越貼近虛線（以 RMSE 為標準差的常態），越接近常態；只有兩端少數點偏離，通常影響不大；整條彎曲則表示分布偏斜。迴歸係數對輕微偏離常態不太敏感（n 夠大時），但預測區間與小樣本的 P 值會受影響。")
    return lines


def interpret_histogram(d: Diagnostics, result: RegressionResult) -> list[str]:
    v = d.values
    lines = []
    if np.isfinite(v["skew"]):
        if abs(v["skew"]) <= 0.5:
            lines.append(f"殘差大致對稱（偏態 {v['skew']:+.2f}）。")
        else:
            lines.append(f"殘差不對稱：偏態 {v['skew']:+.2f}，{'右' if v['skew'] > 0 else '左'}尾較長，表示模型在某一側的預測誤差特別大。")
    if np.isfinite(v["kurt"]):
        if v["kurt"] > 1:
            lines.append(f"尾端偏厚（超額峰度 {v['kurt']:+.2f}）：有一些特別大的殘差。")
        elif v["kurt"] < -1:
            lines.append(f"分布偏平（超額峰度 {v['kurt']:+.2f}）。")
        else:
            lines.append(f"峰度正常（超額峰度 {v['kurt']:+.2f}）。")
    if v["n_outlier"] > 0:
        lines.append(f"有 {int(v['n_outlier'])} 筆殘差特別大（離群），請檢查來源。")
    lines.append("橘色曲線是以 RMSE 為標準差的常態分布；長條與曲線越貼合越接近常態。長條出現兩個峰時，通常代表資料混合了兩個群體（例如不同機台或配方）。")
    return lines


def interpret_actual_vs_predicted(d: Diagnostics, result: RegressionResult) -> list[str]:
    m = result.metrics
    ratio = m["rmse"] / m["sd_y"]
    lines = [f"R² = {m['r2']:.3f}：點越貼近對角線（實際 = 預測），預測越準。RMSE = {m['rmse']:.4g}，約為 {result.spec.y} 標準差的 {ratio * 100:.0f}%；虛線是 ±2 倍 RMSE，約 95% 的點應落在其中。"]
    inside = float((np.abs(result.resid) <= 2 * m["rmse"]).mean())
    lines.append(f"實際有 {inside * 100:.1f}% 的點落在 ±2 RMSE 內。")
    lines.append("這是用建模資料算的（樣本內表現）：模型越複雜（項目越多）、資料越少，樣本內越準，但對新資料的預測越可能變差。需要驗證預測能力時，應該保留一部分資料不參與建模。")
    lines.append("預測準不代表因果：這張圖只說明模型與資料吻合的程度。")
    return lines


def interpret_per_predictor(d: Diagnostics, result: RegressionResult) -> list[str]:
    a = d.alpha
    lines = []
    curved = d.per_x[d.per_x["高一階項 P"] < a]
    for _, row in curved.iterrows():
        shape = f"，{row['曲度方向']}" if row["曲度方向"] != "—" else ""
        lines.append(f"{row['X']}：殘差對「{row['檢查的高一階項']}」仍有顯著的貢獻（{_p(row['高一階項 P'])}{shape}）：{row['X']} 與 {result.spec.y} 的關係可能比目前的模型更彎，可考慮提高階數（先看「相關性分析」的「二次項與交互作用」確認）。")
    varying = d.per_x[d.per_x["變異趨勢 P"] < a]
    for _, row in varying.iterrows():
        lines.append(f"{row['X']}：|殘差| 隨 {row['X']} {'增大' if row['|殘差| 與 X 的 Spearman ρ'] > 0 else '減小'}（ρ = {row['|殘差| 與 X 的 Spearman ρ']:+.2f}，{_p(row['變異趨勢 P'])}）：這個 X 的範圍越{'高' if row['|殘差| 與 X 的 Spearman ρ'] > 0 else '低'}，預測越不穩定。")
    if not lines:
        lines.append("沒有檢出任何 X 的殘差有明顯的曲度（更高一階）或變異趨勢。")
    if len(result.spec.xs) > 1:
        lines.append(f"這裡逐個 X 各檢查 2 項，共 {2 * len(result.spec.xs)} 個檢定；以 α = {a:g} 判斷，預期即使完全沒問題，也可能有 {2 * len(result.spec.xs) * a:.1f} 個偶然達標。請以圖形為準。")
    return lines


def interpret_factor_check(d: Diagnostics, result: RegressionResult) -> list[str]:
    screen = d.factor_screen
    if screen is None or screen.table.empty:
        return []
    sig_col = next(c for c in screen.table.columns if c.startswith("顯著"))
    hits = screen.table[screen.table[sig_col] == "是"]
    lines = []
    if hits.empty:
        lines.append(f"殘差在各個類別欄位的組別之間沒有顯著差異（校正後）：模型沒有留下明顯的組別效應。")
    else:
        for _, row in hits.iterrows():
            lines.append(
                f"殘差在「{row['類別欄位']}」的組別之間有顯著差異（ω² = {row['ω²']:.3f}，校正 {_p(row['校正 P（Bonferroni）'])}）：模型沒有解釋掉「{row['類別欄位']}」造成的系統性差異。"
                f"可以到「相關性分析」的「類別對數值的影響」看是哪一組偏高或偏低，並考慮分組建模；這只是資料中的差異，不代表是該組別造成的。"
            )
    return lines
