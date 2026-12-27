"""類別欄位（Categorical／Identifier）對數值欄位的影響分析。不依賴 Streamlit / Plotly。

製程資料常見的問題是「異常是否來自特定 Chamber、Recipe、Lot」。相關係數只能用在連續數值，
這裡改用「各組平均是否有差異」來衡量類別欄位對數值的影響：

- 單因子變異數分析（One-way ANOVA）：F 檢定。SSB = Σ nᵢ(x̄ᵢ − x̄)²，SSW = Σ Σ (x − x̄ᵢ)²，
  F = [SSB/(k−1)] / [SSW/(N−k)]。
- η²（eta squared）= SSB / SST：數值的總變異中，與「分在哪一組」有關的比例（0～1，類似 R²）。
  ω²（omega squared）是較不偏誤的版本：(SSB − (k−1)·MSW) / (SST + MSW)，小於 0 時取 0。
- Welch ANOVA：各組變異不相等時仍可使用；Kruskal-Wallis：不假設常態的等級檢定；
  Levene（Brown-Forsythe，以中位數為中心）：檢定各組變異是否相同。
- Tukey HSD：兩兩比較各組平均（假設各組變異相近）；「各組 vs 其餘組」：每一組與其他所有資料做 Welch t 檢定，
  再以 Bonferroni 校正，適合組數很多（如 Wafer）時找出特定組別。
- 兩因子 ANOVA（Type II 平方和）：同時看兩個類別欄位（例如 Chamber × Recipe）的主效應與交互作用。

這些方法只能說「各組平均有沒有差」，不能說明差異的原因（可能是其他欄位造成的混雜）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats.contingency import association

from core.process_types import numeric_array

MAX_LEVELS = 30  # 一個類別欄位最多幾組
MIN_GROUP_N = 2  # 每組至少幾筆才納入
MAX_TUKEY_LEVELS = 12  # Tukey 兩兩比較最多幾組（C(12,2) = 66 對）
ETA_BINS = [(0.01, "極小"), (0.06, "小"), (0.14, "中")]  # Cohen 慣例，僅供參考
MISSING_LABEL = "(缺失)"


class EffectError(Exception):
    """使用者可讀的錯誤訊息。"""


def effect_size_label(size: float) -> str:
    """η² / ω² 的參考分級（Cohen：0.01 小、0.06 中、0.14 大的慣例，這裡再加「極小」）。只是參考，不是檢定。
    組數多時 η² 會被高估（極端情形每組 1 筆時 η² = 1），所以頁面以較不偏誤的 ω² 來分級。"""
    if size is None or not np.isfinite(size):
        return "—"
    for limit, label in ETA_BINS:
        if size < limit:
            return label
    return "大"


@dataclass
class GroupEffect:
    y: str
    factor: str
    levels: list[str]
    groups: dict[str, np.ndarray]
    n: int
    k: int
    grand_mean: float
    ss_between: float
    ss_within: float
    f: float
    p: float
    eta2: float
    omega2: float
    welch_p: float
    kruskal_p: float
    levene_p: float
    excluded: dict[str, int] = field(default_factory=dict)  # 因樣本太少而排除的組別 → 筆數
    n_missing_factor: int = 0
    n_missing_y: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def df_between(self) -> int:
        return self.k - 1

    @property
    def df_within(self) -> int:
        return self.n - self.k


def level_order(series: pd.Series) -> list[str]:
    """類別水準的顯示順序：Category 沿用其順序，其他依文字排序；缺失值不在內。"""
    present = series.dropna()
    seen = set(present.astype(str))
    if isinstance(series.dtype, pd.CategoricalDtype):
        return [str(c) for c in series.cat.categories if str(c) in seen]
    return sorted(seen)


def _validate(df: pd.DataFrame, schema: dict, y: str, factor: str) -> None:
    for name in (y, factor):
        if name not in df.columns:
            raise EffectError(f"找不到欄位：{name}")
    if schema[y]["role"] != "Numeric":
        raise EffectError(f"「{y}」的角色是 {schema[y]['role']}，要比較的數值欄位必須是 Numeric。")
    if schema[factor]["role"] not in ("Categorical", "Identifier"):
        raise EffectError(f"「{factor}」的角色是 {schema[factor]['role']}，分組欄位只能使用 Categorical 或 Identifier。連續數值請用相關係數或迴歸。")
    if y == factor:
        raise EffectError("要比較的數值欄位與分組欄位不能是同一欄。")


def _welch_p(groups: list[np.ndarray]) -> float:
    try:
        from statsmodels.stats.oneway import anova_oneway

        return float(anova_oneway(groups, use_var="unequal", welch_correction=True).pvalue)
    except Exception:  # 例如某組變異為 0 時 Welch 無法計算
        return float("nan")


def _kruskal_p(groups: list[np.ndarray]) -> float:
    try:
        return float(stats.kruskal(*groups).pvalue)
    except ValueError:  # 全部數值相同
        return float("nan")


def _levene_p(groups: list[np.ndarray]) -> float:
    try:
        return float(stats.levene(*groups, center="median").pvalue)
    except ValueError:
        return float("nan")


def analyze_factor(df: pd.DataFrame, schema: dict, y: str, factor: str, max_levels: int = MAX_LEVELS) -> GroupEffect:
    """單因子分析：數值欄位 y 是否隨類別欄位 factor 的組別而不同。"""
    _validate(df, schema, y, factor)
    values = numeric_array(df[y])
    keep_y = np.isfinite(values)
    keep_f = df[factor].notna().to_numpy()
    levels_all = level_order(df[factor])
    if len(levels_all) > max_levels:
        raise EffectError(f"「{factor}」有 {len(levels_all)} 種值，超過上限 {max_levels} 種。請改用種類較少的欄位，或先在「資料前處理」篩選。")
    text = df[factor].astype(object).where(df[factor].notna(), None)
    label_arr = np.array([None if v is None else str(v) for v in text], dtype=object)
    ok = keep_y & keep_f
    notes: list[str] = []
    groups: dict[str, np.ndarray] = {}
    excluded: dict[str, int] = {}
    for level in levels_all:
        part = values[ok & (label_arr == level)]
        if len(part) >= MIN_GROUP_N:
            groups[level] = part
        elif len(part) > 0:
            excluded[level] = len(part)
    n_missing_factor = int((~keep_f & keep_y).sum())
    n_missing_y = int((~keep_y).sum())
    if len(groups) < 2:
        raise EffectError(f"「{factor}」中每組至少要有 {MIN_GROUP_N} 筆有效資料，且至少要有 2 組才能比較；目前可用的組別只有 {len(groups)} 組。")
    if n_missing_factor:
        notes.append(f"「{factor}」有 {n_missing_factor} 筆缺失，這些列不納入比較。")
    if excluded:
        listed = "、".join(f"{k}（{v} 筆）" for k, v in excluded.items())
        notes.append(f"樣本不足 {MIN_GROUP_N} 筆而排除的組別：{listed}。")
    arrays = [groups[k] for k in groups]
    n = sum(len(a) for a in arrays)
    k = len(arrays)
    grand = float(np.concatenate(arrays).mean())
    ssb = float(sum(len(a) * (a.mean() - grand) ** 2 for a in arrays))
    ssw = float(sum(((a - a.mean()) ** 2).sum() for a in arrays))
    sst = ssb + ssw
    dfb, dfw = k - 1, n - k
    msw = ssw / dfw
    if msw > 0:
        f = (ssb / dfb) / msw
        p = float(stats.f.sf(f, dfb, dfw))
    else:  # 每一組內部完全沒有變異
        f, p = (float("inf"), 0.0) if ssb > 0 else (float("nan"), float("nan"))
        notes.append("各組內部的數值完全相同（組內沒有變異），F 檢定的結果僅供參考。")
    eta2 = ssb / sst if sst > 0 else float("nan")
    omega2 = max(0.0, (ssb - dfb * msw) / (sst + msw)) if sst + msw > 0 else float("nan")
    small = [lv for lv, a in groups.items() if len(a) < 5]
    if small:
        notes.append(f"樣本數少於 5 筆的組別：{'、'.join(small)}。這些組別的平均值很不穩定，結論要保守。")
    return GroupEffect(
        y=y, factor=factor, levels=list(groups), groups=groups, n=n, k=k, grand_mean=grand, ss_between=ssb, ss_within=ssw,
        f=float(f), p=p, eta2=float(eta2), omega2=float(omega2), welch_p=_welch_p(arrays), kruskal_p=_kruskal_p(arrays), levene_p=_levene_p(arrays),
        excluded=excluded, n_missing_factor=n_missing_factor, n_missing_y=n_missing_y, notes=notes,
    )


def group_table(effect: GroupEffect) -> pd.DataFrame:
    """各組統計：n、平均、標準差、中位數、平均值的 95% 信賴區間、與整體平均的差。"""
    rows = []
    for level, a in effect.groups.items():
        n = len(a)
        mean = float(a.mean())
        sd = float(a.std(ddof=1))
        half = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n))
        rows.append({"組別": level, "n": n, "平均": mean, "標準差": sd, "中位數": float(np.median(a)), "平均 95% CI 下限": mean - half, "平均 95% CI 上限": mean + half, "與整體平均的差": mean - effect.grand_mean})
    return pd.DataFrame(rows)


def pairwise_tukey(effect: GroupEffect, alpha: float = 0.05) -> pd.DataFrame:
    """Tukey HSD 兩兩比較（A − B 的平均差、95% 信賴區間、校正後 P 值）。"""
    if effect.k > MAX_TUKEY_LEVELS:
        raise EffectError(f"組別超過 {MAX_TUKEY_LEVELS} 組，不列出兩兩比較（會有 {effect.k * (effect.k - 1) // 2} 對）。請改看「各組 vs 其餘組」。")
    arrays = [effect.groups[k] for k in effect.levels]
    result = stats.tukey_hsd(*arrays)
    ci = result.confidence_interval(confidence_level=0.95)
    rows = []
    for i in range(effect.k):
        for j in range(i + 1, effect.k):
            p = float(result.pvalue[i, j])
            rows.append({"組別 A": effect.levels[i], "組別 B": effect.levels[j], "平均差（A−B）": float(result.statistic[i, j]),
                         "95% CI 下限": float(ci.low[i, j]), "95% CI 上限": float(ci.high[i, j]), "P 值（Tukey）": p, f"顯著（α={alpha:g}）": "是" if p < alpha else "否"})
    return pd.DataFrame(rows).sort_values("P 值（Tukey）", kind="stable").reset_index(drop=True)


def level_vs_rest(effect: GroupEffect, alpha: float = 0.05) -> pd.DataFrame:
    """每一組 vs 其餘所有資料：Welch t 檢定，P 值以 Bonferroni（乘以組數）校正。"""
    rows = []
    for level, a in effect.groups.items():
        rest = np.concatenate([b for k, b in effect.groups.items() if k != level])
        if len(a) < 2 or len(rest) < 2:
            p = float("nan")
        else:
            try:
                p = float(stats.ttest_ind(a, rest, equal_var=False).pvalue)
            except Exception:
                p = float("nan")
        rows.append({"組別": level, "n": len(a), "該組平均": float(a.mean()), "其餘平均": float(rest.mean()), "差（該組−其餘）": float(a.mean() - rest.mean()), "P 值（Welch t）": p})
    table = pd.DataFrame(rows)
    table["校正 P 值（Bonferroni）"] = np.minimum(1.0, table["P 值（Welch t）"] * effect.k)
    table[f"顯著（α={alpha:g}）"] = np.where(table["校正 P 值（Bonferroni）"] < alpha, "是", "否")
    return table.sort_values("校正 P 值（Bonferroni）", kind="stable").reset_index(drop=True)


@dataclass
class ScreenResult:
    table: pd.DataFrame
    effects: dict[str, GroupEffect]
    skipped: list[tuple[str, str]]
    notes: list[str]


def screen_factors(df: pd.DataFrame, schema: dict, y: str, factors: list[str] | None = None, alpha: float = 0.05) -> ScreenResult:
    """對一個數值欄位 y，逐一檢查每個類別／識別碼欄位的影響，依 ω²（較不偏誤的效果大小）由大到小排序。"""
    if y not in df.columns:
        raise EffectError(f"找不到欄位：{y}")
    if schema[y]["role"] != "Numeric":
        raise EffectError(f"「{y}」的角色是 {schema[y]['role']}，必須是 Numeric。")
    candidates = factors if factors is not None else [c for c in df.columns if c != y and schema[c]["role"] in ("Categorical", "Identifier")]
    effects: dict[str, GroupEffect] = {}
    skipped: list[tuple[str, str]] = []
    for name in candidates:
        try:
            effects[name] = analyze_factor(df, schema, y, name)
        except EffectError as exc:
            skipped.append((name, str(exc)))
    m = len(effects)
    rows = []
    for name, e in effects.items():
        rows.append({
            "類別欄位": name, "角色": schema[name]["role"], "組數": e.k, "n": e.n, "η²": e.eta2, "ω²": e.omega2, "效果大小（依 ω²）": effect_size_label(e.omega2),
            "F": e.f, "ANOVA P": e.p, "Welch P": e.welch_p, "Kruskal-Wallis P": e.kruskal_p, "Levene P（變異是否不同）": e.levene_p,
        })
    table = pd.DataFrame(rows)
    notes: list[str] = []
    if table.empty:
        return ScreenResult(table, effects, skipped, notes)
    table["校正 P（Bonferroni）"] = np.minimum(1.0, table["ANOVA P"] * m)
    table[f"顯著（α={alpha:g}）"] = np.where(table["校正 P（Bonferroni）"] < alpha, "是", "否")
    table = table.sort_values("ω²", ascending=False, kind="stable", na_position="last").reset_index(drop=True)
    if m > 1:
        notes.append(f"共檢查 {m} 個類別欄位，「校正 P」是 ANOVA P 乘以 {m}（Bonferroni，上限 1），用來控制同時檢查多個欄位的假陽性。")
    inflated = table[(table["η²"] - table["ω²"]) >= 0.03]["類別欄位"].tolist()
    if inflated:
        notes.append(f"{'、'.join(inflated)} 的 η² 明顯大於 ω²：組數多、每組樣本少時，η² 會被高估（即使完全沒有組間差異也會偏大），請以 ω² 與 P 值為準。")
    unequal = table[table["Levene P（變異是否不同）"] < alpha]["類別欄位"].tolist()
    if unequal:
        notes.append(f"{'、'.join(unequal)} 的各組變異不同（Levene P < {alpha:g}），這時請以 Welch P 或 Kruskal-Wallis P 為準，而不是 ANOVA P。")
    return ScreenResult(table, effects, skipped, notes)


def interpret_factor(effect: GroupEffect, alpha: float = 0.05) -> list[str]:
    """用白話描述單一因子的結果；只描述各組平均的差異，不下原因結論。"""
    table = group_table(effect).sort_values("平均")
    low, high = table.iloc[0], table.iloc[-1]
    lines = [
        f"{effect.factor} 共 {effect.k} 組、{effect.n} 筆；各組平均最低是「{low['組別']}」（{low['平均']:.6g}），最高是「{high['組別']}」（{high['平均']:.6g}），相差 {high['平均'] - low['平均']:.6g}。",
        f"η² = {effect.eta2:.3f}、ω² = {effect.omega2:.3f}（效果大小：{effect_size_label(effect.omega2)}）：{effect.y} 的總變異中，約有 {effect.omega2 * 100:.1f}%（ω² 校正後；未校正的 η² 為 {effect.eta2 * 100:.1f}%）與「{effect.factor} 分在哪一組」有關；其餘是組內的變異。",
    ]
    p_text = "< 0.0001" if effect.p < 1e-4 else f"{effect.p:.4f}"
    if np.isfinite(effect.p) and effect.p < alpha:
        lines.append(f"ANOVA P {p_text}：在 α = {alpha:g} 下，有足夠證據認為各組平均不全相同。")
    else:
        lines.append(f"ANOVA P {p_text}：在 α = {alpha:g} 下，沒有足夠證據認為各組平均不同（不等於證明各組相同）。")
    if np.isfinite(effect.levene_p) and effect.levene_p < alpha:
        lines.append(f"各組的變異不同（Levene P {effect.levene_p:.3g}）：比較平均時請看 Welch P（{effect.welch_p:.3g}）或 Kruskal-Wallis P（{effect.kruskal_p:.3g}）；變異差異本身也可能就是製程異常的線索。")
    if effect.p < alpha and effect.omega2 < 0.01:
        lines.append("差異雖然統計上顯著，但解釋的變異比例很小；樣本數很大時，很小的差異也會顯著，是否有工程意義要另外判斷。")
    lines.append("這是觀察到的資料：組別不同只表示平均有差異，不代表該組別「造成」差異；也可能是跑在該組別的其他條件（Recipe、Lot、時間、機台維護）不同。")
    if effect.k > 12:
        lines.append(f"{effect.factor} 組數很多，每組樣本相對少，個別組別的差異請先看「各組 vs 其餘組」的校正 P 值。")
    return lines


# ------------------------------------------------------------------ 兩因子
@dataclass
class TwoWayResult:
    y: str
    a: str
    b: str
    anova: pd.DataFrame
    means: pd.DataFrame  # 列 = a 的水準、欄 = b 的水準
    counts: pd.DataFrame
    interaction: bool  # 是否估計了交互作用
    cramers_v: float
    n: int
    notes: list[str] = field(default_factory=list)


def two_way(df: pd.DataFrame, schema: dict, y: str, a: str, b: str, alpha: float = 0.05) -> TwoWayResult:
    """兩因子 ANOVA（Type II 平方和）。有空白組合（某個 a×b 沒有資料）時只估計主效應。"""
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm

    _validate(df, schema, y, a)
    _validate(df, schema, y, b)
    if a == b:
        raise EffectError("兩個類別欄位不能是同一欄。")
    values = numeric_array(df[y])
    data = pd.DataFrame({"y": values, "A": df[a].astype(object).where(df[a].notna(), None), "B": df[b].astype(object).where(df[b].notna(), None)})
    data = data[np.isfinite(data["y"]) & data["A"].notna() & data["B"].notna()].copy()
    data["A"] = data["A"].astype(str)
    data["B"] = data["B"].astype(str)
    notes: list[str] = []
    for col, name in (("A", a), ("B", b)):
        too_few = data.groupby(col)["y"].size()
        drop = too_few[too_few < MIN_GROUP_N].index.tolist()
        if drop:
            data = data[~data[col].isin(drop)]
            notes.append(f"「{name}」中樣本不足 {MIN_GROUP_N} 筆的組別已排除：{'、'.join(drop)}。")
    order_a = [lv for lv in level_order(df[a]) if lv in set(data["A"])]
    order_b = [lv for lv in level_order(df[b]) if lv in set(data["B"])]
    if len(order_a) > MAX_LEVELS or len(order_b) > MAX_LEVELS:
        raise EffectError(f"每個類別欄位最多 {MAX_LEVELS} 組。")
    if len(order_a) < 2 or len(order_b) < 2:
        raise EffectError("兩個類別欄位都至少要有 2 組（且每組至少 2 筆）才能做兩因子分析。")
    counts = pd.crosstab(data["A"], data["B"]).reindex(index=order_a, columns=order_b, fill_value=0)
    means = data.groupby(["A", "B"])["y"].mean().unstack().reindex(index=order_a, columns=order_b)
    empty = int((counts == 0).sum().sum())
    interaction = empty == 0
    formula = "y ~ C(A) * C(B)" if interaction else "y ~ C(A) + C(B)"
    if not interaction:
        notes.append(f"有 {empty} 個組合（{a} × {b}）完全沒有資料，無法估計交互作用，只列出各自的主效應。這也表示兩個欄位並非完整交叉（例如某些 Chamber 只跑特定 Recipe）。")
    fit = smf.ols(formula, data).fit()
    if fit.df_resid <= 0:
        raise EffectError("資料筆數太少（殘差自由度為 0），無法做兩因子分析。")
    table = anova_lm(fit, typ=2)
    sse = float(table.loc["Residual", "sum_sq"])
    names = {"C(A)": a, "C(B)": b, "C(A):C(B)": f"{a} × {b}", "Residual": "殘差"}
    out = pd.DataFrame({
        "來源": [names[i] for i in table.index], "平方和 SS": table["sum_sq"].to_numpy(), "自由度": table["df"].to_numpy().astype(int),
        "F": table["F"].to_numpy(), "P 值": table["PR(>F)"].to_numpy(),
        "偏 η²": [float(s / (s + sse)) if i != "Residual" else float("nan") for i, s in zip(table.index, table["sum_sq"])],
    })
    try:
        v = float(association(counts.to_numpy(), method="cramer")) if counts.shape[0] > 1 and counts.shape[1] > 1 else float("nan")
    except ValueError:
        v = float("nan")
    if np.isfinite(v) and v >= 0.5:
        notes.append(f"「{a}」與「{b}」高度交織（Cramér's V = {v:.2f}）：例如某些 {a} 幾乎只跑特定 {b}。這時兩者的影響很難分開，主效應與交互作用都要保守解讀。")
    if len(data) < 5 * len(counts.index) * len(counts.columns) / 2:
        notes.append("各組合的樣本偏少，交互作用的檢定力有限。")
    notes.append("各組合樣本數不同（不平衡設計）時，使用 Type II 平方和，主效應是在「已考慮另一個欄位」之後的貢獻。")
    return TwoWayResult(y=y, a=a, b=b, anova=out, means=means, counts=counts, interaction=interaction, cramers_v=v, n=len(data), notes=notes)


def interpret_two_way(result: TwoWayResult, alpha: float = 0.05) -> list[str]:
    lines = []
    table = result.anova.set_index("來源")
    for name in (result.a, result.b):
        p = float(table.loc[name, "P 值"])
        lines.append(f"{name}：P {'< 0.0001' if p < 1e-4 else f'{p:.4f}'}（偏 η² = {table.loc[name, '偏 η²']:.3f}）——" + ("在考慮另一個欄位後，各組平均仍有差異的證據。" if p < alpha else "在考慮另一個欄位後，沒有足夠證據顯示各組平均不同。"))
    key = f"{result.a} × {result.b}"
    if result.interaction and key in table.index:
        p = float(table.loc[key, "P 值"])
        lines.append(f"{key} 交互作用：P {'< 0.0001' if p < 1e-4 else f'{p:.4f}'}——" + ("兩個欄位的影響會互相牽動，例如某個 Chamber 只在特定 Recipe 才偏高；請看下方的各組合平均值。" if p < alpha else "沒有足夠證據顯示有交互作用，可先分開看各自的影響。"))
    else:
        lines.append("沒有估計交互作用（有空白組合）。")
    lines.append("這是觀察性資料的分析，顯著只代表各組平均有差，不代表該組別造成差異。")
    return lines
