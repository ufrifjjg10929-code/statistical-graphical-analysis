"""類別欄位對數值的影響（單因子／多欄位篩選／兩因子 ANOVA）：手算已知答案 ＋ scipy / statsmodels 獨立交叉驗證。"""
import math

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.oneway import anova_oneway

from core import group_effects as ge


def frame(y, factor, role="Categorical", name="G"):
    """y 為數值、factor 為類別欄位的 (df, schema)。"""
    df = pd.DataFrame({"Y": np.asarray(y, dtype=float), name: factor})
    return df, {"Y": {"dtype": "Float", "role": "Numeric"}, name: {"dtype": "String", "role": role}}


def three_groups():
    # 組 a = 1,2,3、b = 4,5,6、c = 7,8,9
    return frame(np.arange(1.0, 10.0), list("aaabbbccc"))


# ------------------------------------------------------------------ 已知答案
def test_hand_calculated_one_way():
    """平均 2/5/8、整體平均 5：SSB = 3·(9+0+9) = 54、SSW = 6、F = (54/2)/(6/6) = 27、η² = 0.9、ω² = (54−2·1)/(60+1)。"""
    df, schema = three_groups()
    e = ge.analyze_factor(df, schema, "Y", "G")
    assert (e.k, e.n, e.df_between, e.df_within) == (3, 9, 2, 6)
    assert e.grand_mean == pytest.approx(5.0)
    assert e.ss_between == pytest.approx(54.0) and e.ss_within == pytest.approx(6.0)
    assert e.f == pytest.approx(27.0)
    assert e.p == pytest.approx(stats.f.sf(27.0, 2, 6)) == pytest.approx(0.00100, abs=2e-5)
    assert e.eta2 == pytest.approx(0.9)
    assert e.omega2 == pytest.approx(52 / 61)
    assert e.levels == ["a", "b", "c"]


def test_f_and_p_match_scipy_f_oneway():
    rng = np.random.default_rng(1)
    y = np.concatenate([rng.normal(10, 2, 12), rng.normal(11, 2, 15), rng.normal(13, 2, 9), rng.normal(10.5, 2, 20)])
    g = np.repeat(list("ABCD"), [12, 15, 9, 20])
    df, schema = frame(y, g)
    e = ge.analyze_factor(df, schema, "Y", "G")
    ref = stats.f_oneway(*[y[g == k] for k in "ABCD"])
    assert e.f == pytest.approx(ref.statistic, rel=1e-10)
    assert e.p == pytest.approx(ref.pvalue, rel=1e-8)


def test_welch_kruskal_levene_match_independent_implementations():
    rng = np.random.default_rng(2)
    a, b, c = rng.normal(0, 1, 14), rng.normal(1, 3, 18), rng.normal(0.5, 0.5, 11)
    df, schema = frame(np.concatenate([a, b, c]), np.repeat(list("abc"), [14, 18, 11]))
    e = ge.analyze_factor(df, schema, "Y", "G")
    assert e.welch_p == pytest.approx(anova_oneway([a, b, c], use_var="unequal", welch_correction=True).pvalue, rel=1e-9)
    assert e.kruskal_p == pytest.approx(stats.kruskal(a, b, c).pvalue, rel=1e-9)
    assert e.levene_p == pytest.approx(stats.levene(a, b, c, center="median").pvalue, rel=1e-9)


def test_welch_anova_formula_by_hand():
    """Welch ANOVA 的定義式：w=n/s²，加權平均，F = [Σw(x̄−x̄w)²/(k−1)] / [1 + 2(k−2)/(k²−1)·Σ(1−w/Σw)²/(n−1)]。"""
    rng = np.random.default_rng(3)
    groups = [rng.normal(m, s, n) for m, s, n in [(5, 1, 10), (6, 2, 14), (5.5, 3, 9)]]
    k = len(groups)
    n_i = np.array([len(g) for g in groups], float)
    m_i = np.array([g.mean() for g in groups])
    v_i = np.array([g.var(ddof=1) for g in groups])
    w = n_i / v_i
    mw = (w * m_i).sum() / w.sum()
    lam = ((1 - w / w.sum()) ** 2 / (n_i - 1)).sum()
    f = ((w * (m_i - mw) ** 2).sum() / (k - 1)) / (1 + 2 * (k - 2) / (k**2 - 1) * lam)
    df2 = (k**2 - 1) / (3 * lam)
    expected = stats.f.sf(f, k - 1, df2)
    df, schema = frame(np.concatenate(groups), np.repeat(list("abc"), n_i.astype(int)))
    assert ge.analyze_factor(df, schema, "Y", "G").welch_p == pytest.approx(expected, rel=1e-9)


def test_group_table_values_and_ci():
    df, schema = three_groups()
    e = ge.analyze_factor(df, schema, "Y", "G")
    t = ge.group_table(e).set_index("組別")
    assert list(t["n"]) == [3, 3, 3]
    assert list(t["平均"]) == pytest.approx([2.0, 5.0, 8.0])
    assert list(t["標準差"]) == pytest.approx([1.0, 1.0, 1.0])
    assert list(t["中位數"]) == pytest.approx([2.0, 5.0, 8.0])
    assert list(t["與整體平均的差"]) == pytest.approx([-3.0, 0.0, 3.0])
    half = stats.t.ppf(0.975, 2) * 1.0 / math.sqrt(3)  # t(0.975, 2) · s/√n
    assert t.loc["a", "平均 95% CI 下限"] == pytest.approx(2.0 - half)
    assert t.loc["a", "平均 95% CI 上限"] == pytest.approx(2.0 + half)


def test_ci_matches_scipy_interval():
    rng = np.random.default_rng(4)
    a = rng.normal(50, 4, 17)
    df, schema = frame(np.concatenate([a, rng.normal(52, 4, 13)]), np.repeat(["x", "y"], [17, 13]))
    t = ge.group_table(ge.analyze_factor(df, schema, "Y", "G")).set_index("組別")
    lo, hi = stats.t.interval(0.95, len(a) - 1, loc=a.mean(), scale=stats.sem(a))
    assert t.loc["x", "平均 95% CI 下限"] == pytest.approx(lo) and t.loc["x", "平均 95% CI 上限"] == pytest.approx(hi)


def test_tukey_matches_statsmodels():
    rng = np.random.default_rng(5)
    y = np.concatenate([rng.normal(10, 1.5, 10), rng.normal(12, 1.5, 12), rng.normal(10.5, 1.5, 9)])
    g = np.repeat(list("abc"), [10, 12, 9])
    df, schema = frame(y, g)
    e = ge.analyze_factor(df, schema, "Y", "G")
    mine = ge.pairwise_tukey(e).set_index(["組別 A", "組別 B"])
    ref = pairwise_tukeyhsd(y, g, alpha=0.05)
    pairs = list(zip(*ref._multicomp.pairindices))  # 組別索引對，與 meandiffs / pvalues / confint 同順序
    names = list(ref.groupsunique)
    for idx, (i, j) in enumerate(pairs):
        got = mine.loc[(names[i], names[j])]
        # statsmodels 的 meandiff 是 B − A；本工具是 A − B
        assert got["平均差（A−B）"] == pytest.approx(-ref.meandiffs[idx], abs=1e-9)
        assert got["P 值（Tukey）"] == pytest.approx(ref.pvalues[idx], abs=2e-3)  # statsmodels 的 p 值由 studentized range 近似
        assert got["95% CI 下限"] == pytest.approx(-ref.confint[idx, 1], abs=2e-3)
        assert got["95% CI 上限"] == pytest.approx(-ref.confint[idx, 0], abs=2e-3)
    assert len(pairs) == len(mine) == 3


def test_tukey_refuses_too_many_levels():
    rng = np.random.default_rng(6)
    n_levels = ge.MAX_TUKEY_LEVELS + 1
    df, schema = frame(rng.normal(size=n_levels * 4), np.repeat([f"L{i:02d}" for i in range(n_levels)], 4))
    e = ge.analyze_factor(df, schema, "Y", "G")
    with pytest.raises(ge.EffectError, match="兩兩比較"):
        ge.pairwise_tukey(e)


def test_level_vs_rest_matches_welch_t_and_bonferroni():
    rng = np.random.default_rng(7)
    a, b, c = rng.normal(10, 1, 20), rng.normal(13, 1, 20), rng.normal(10, 1, 20)
    df, schema = frame(np.concatenate([a, b, c]), np.repeat(list("abc"), 20))
    e = ge.analyze_factor(df, schema, "Y", "G")
    t = ge.level_vs_rest(e).set_index("組別")
    rest_b = np.concatenate([a, c])
    ref = stats.ttest_ind(b, rest_b, equal_var=False)
    assert t.loc["b", "差（該組−其餘）"] == pytest.approx(b.mean() - rest_b.mean())
    assert t.loc["b", "P 值（Welch t）"] == pytest.approx(ref.pvalue)
    assert t.loc["b", "校正 P 值（Bonferroni）"] == pytest.approx(min(1.0, ref.pvalue * 3))
    assert ge.level_vs_rest(e).iloc[0]["組別"] == "b"  # 依校正 P 由小到大
    assert t.loc["b", "顯著（α=0.05）"] == "是"


def test_bonferroni_is_capped_at_one():
    df, schema = frame([1, 2, 3, 4, 1.1, 2.1, 3.1, 4.1], list("aaaabbbb"))
    t = ge.level_vs_rest(ge.analyze_factor(df, schema, "Y", "G"))
    assert (t["校正 P 值（Bonferroni）"] <= 1.0).all()


# ------------------------------------------------------------------ 排除與缺失
def test_groups_with_one_row_are_excluded_and_noted():
    df, schema = frame([1, 2, 3, 4, 5, 6, 99], list("aaabbbc"))
    e = ge.analyze_factor(df, schema, "Y", "G")
    assert e.levels == ["a", "b"] and e.excluded == {"c": 1} and e.n == 6
    assert any("樣本不足" in n and "c" in n for n in e.notes)


def test_missing_factor_and_missing_y_are_dropped_not_counted():
    df, schema = frame([1, 2, 3, 4, 5, 6, 7, 8, np.nan, 10], ["a", "a", "a", "b", "b", "b", None, None, "b", "a"])
    e = ge.analyze_factor(df, schema, "Y", "G")
    assert e.n == 7  # a: 1,2,3,10；b: 4,5,6
    assert e.n_missing_factor == 2 and e.n_missing_y == 1
    assert list(e.groups["a"]) == [1, 2, 3, 10]
    assert any("缺失" in n for n in e.notes)


def test_small_groups_get_warning():
    df, schema = frame([1, 2, 3, 4, 5, 6, 7, 8], list("aaaabbbb"))
    assert any("少於 5 筆" in n for n in ge.analyze_factor(df, schema, "Y", "G").notes)


def test_zero_within_variance_does_not_crash():
    df, schema = frame([1, 1, 1, 2, 2, 2], list("aaabbb"))
    e = ge.analyze_factor(df, schema, "Y", "G")
    assert e.eta2 == pytest.approx(1.0) and e.p == 0.0
    assert any("沒有變異" in n for n in e.notes)


def test_all_identical_values_gives_nan_not_error():
    df, schema = frame([5, 5, 5, 5, 5, 5], list("aaabbb"))
    e = ge.analyze_factor(df, schema, "Y", "G")
    assert math.isnan(e.eta2) and math.isnan(e.p)


def test_category_dtype_keeps_declared_order():
    df, schema = three_groups()
    df["G"] = pd.Categorical(df["G"], categories=["c", "b", "a"], ordered=True)
    assert ge.analyze_factor(df, schema, "Y", "G").levels == ["c", "b", "a"]


def test_numeric_looking_identifier_levels_are_text():
    df, schema = frame(np.arange(1.0, 10.0), [1, 1, 1, 2, 2, 2, 3, 3, 3], role="Identifier", name="Wafer ID")
    e = ge.analyze_factor(df, schema, "Y", "Wafer ID")
    assert e.levels == ["1", "2", "3"] and e.f == pytest.approx(27.0)


# ------------------------------------------------------------------ 錯誤
def test_error_cases():
    df, schema = three_groups()
    with pytest.raises(ge.EffectError, match="必須是 Numeric"):
        ge.analyze_factor(df, schema, "G", "G")
    df2, schema2 = frame(np.arange(1.0, 10.0), list("aaabbbccc"))
    schema2["G"]["role"] = "Numeric"
    with pytest.raises(ge.EffectError, match="只能使用 Categorical 或 Identifier"):
        ge.analyze_factor(df2, schema2, "Y", "G")
    with pytest.raises(ge.EffectError, match="找不到欄位"):
        ge.analyze_factor(df, schema, "Y", "Nope")
    with pytest.raises(ge.EffectError):  # 同一欄同時當 Y 與分組：角色不可能同時是 Numeric 與 Categorical
        ge.analyze_factor(df, schema, "Y", "Y")


def test_too_many_levels_and_too_few_groups():
    df, schema = frame(np.arange(40.0), [f"L{i}" for i in range(40)])
    with pytest.raises(ge.EffectError, match="超過上限"):
        ge.analyze_factor(df, schema, "Y", "G")
    df, schema = frame([1, 2, 3, 4], list("aaaa"))
    with pytest.raises(ge.EffectError, match="至少要有 2 組"):
        ge.analyze_factor(df, schema, "Y", "G")
    df, schema = frame([1, 2, 3], list("abc"))  # 每組只有 1 筆
    with pytest.raises(ge.EffectError, match="至少要有 2 組"):
        ge.analyze_factor(df, schema, "Y", "G")


# ------------------------------------------------------------------ 效果大小分級
@pytest.mark.parametrize("value,label", [(0.0, "極小"), (0.009, "極小"), (0.01, "小"), (0.059, "小"), (0.06, "中"), (0.139, "中"), (0.14, "大"), (0.9, "大")])
def test_effect_size_labels(value, label):
    assert ge.effect_size_label(value) == label


def test_effect_size_label_nan():
    assert ge.effect_size_label(float("nan")) == "—" and ge.effect_size_label(None) == "—"


# ------------------------------------------------------------------ 多欄位篩選
def test_screen_sorts_by_omega2_and_applies_bonferroni():
    rng = np.random.default_rng(8)
    n = 120
    strong = np.repeat(list("ab"), n // 2)
    y = rng.normal(0, 1, n) + np.where(strong == "b", 2.0, 0.0)
    df = pd.DataFrame({"Y": y, "Strong": strong, "Noise": rng.choice(list("xyz"), n)})
    schema = {"Y": {"dtype": "Float", "role": "Numeric"}, "Strong": {"dtype": "String", "role": "Categorical"}, "Noise": {"dtype": "String", "role": "Categorical"}}
    s = ge.screen_factors(df, schema, "Y")
    assert list(s.table["類別欄位"]) == ["Strong", "Noise"]
    assert s.table["ω²"].is_monotonic_decreasing
    for _, r in s.table.iterrows():
        assert r["校正 P（Bonferroni）"] == pytest.approx(min(1.0, r["ANOVA P"] * 2))
    assert s.table.iloc[0]["顯著（α=0.05）"] == "是"
    assert any("Bonferroni" in n for n in s.notes)


def test_screen_flags_inflated_eta_squared():
    """每組只有 2 筆、組數很多：η² 很大，但 ω² 應該被修正到很小，並附上提醒。"""
    rng = np.random.default_rng(9)
    ids = np.repeat([f"W{i:02d}" for i in range(25)], 2)
    df = pd.DataFrame({"Y": rng.normal(0, 1, 50), "Wafer": ids})
    schema = {"Y": {"dtype": "Float", "role": "Numeric"}, "Wafer": {"dtype": "String", "role": "Identifier"}}
    s = ge.screen_factors(df, schema, "Y")
    row = s.table.iloc[0]
    assert row["η²"] > 0.2 and row["ω²"] < 0.05 and row["η²"] - row["ω²"] >= 0.03
    assert row["效果大小（依 ω²）"] in ("極小", "小")
    assert any("η² 明顯大於 ω²" in n for n in s.notes)


def test_screen_reports_skipped_factors_and_selected_subset():
    df = pd.DataFrame({"Y": np.arange(10.0), "Ok": list("aaaaabbbbb"), "Const": ["z"] * 10})
    schema = {"Y": {"dtype": "Float", "role": "Numeric"}, "Ok": {"dtype": "String", "role": "Categorical"}, "Const": {"dtype": "String", "role": "Categorical"}}
    s = ge.screen_factors(df, schema, "Y")
    assert list(s.table["類別欄位"]) == ["Ok"] and [name for name, _ in s.skipped] == ["Const"]
    only = ge.screen_factors(df, schema, "Y", factors=["Ok"])
    assert list(only.table["類別欄位"]) == ["Ok"] and not only.skipped


def test_screen_with_no_categorical_columns_is_empty_not_error():
    df = pd.DataFrame({"Y": np.arange(5.0), "X": np.arange(5.0)})
    schema = {c: {"dtype": "Float", "role": "Numeric"} for c in df.columns}
    s = ge.screen_factors(df, schema, "Y")
    assert s.table.empty and not s.effects


def test_screen_rejects_non_numeric_y():
    df, schema = three_groups()
    with pytest.raises(ge.EffectError, match="必須是 Numeric"):
        ge.screen_factors(df, schema, "G")


def test_levene_note_when_variances_differ():
    rng = np.random.default_rng(10)
    y = np.concatenate([rng.normal(0, 0.2, 40), rng.normal(0, 5.0, 40)])
    df, schema = frame(y, np.repeat(["tight", "wide"], 40))
    s = ge.screen_factors(df, schema, "Y")
    assert any("各組變異不同" in n for n in s.notes)
    assert s.table.iloc[0]["Levene P（變異是否不同）"] < 0.001


# ------------------------------------------------------------------ 兩因子
def balanced_2x2():
    # 格內平均：a1b1=10、a1b2=20、a2b1=30、a2b2=60（每格 3 筆，格內 ±1 / 0）
    cells = {("a1", "b1"): 10, ("a1", "b2"): 20, ("a2", "b1"): 30, ("a2", "b2"): 60}
    rows = []
    for (a, b), m in cells.items():
        for d in (-1.0, 0.0, 1.0):
            rows.append((a, b, m + d))
    df = pd.DataFrame(rows, columns=["A", "B", "Y"])
    schema = {"Y": {"dtype": "Float", "role": "Numeric"}, "A": {"dtype": "String", "role": "Categorical"}, "B": {"dtype": "String", "role": "Categorical"}}
    return df, schema


def test_two_way_balanced_known_sums_of_squares():
    """平衡 2×2 的平方和可手算：總平均 30；A 的邊際平均 15/45、B 的邊際平均 20/40。
    SS_A = 12·(15)²·… 即 N·Σ(邊際平均−總平均)²/水準數：SS_A = 6·(15−30)²+6·(45−30)² = 2700；SS_B = 6·(20−30)²+6·(40−30)² = 1200；
    SS_AB = 3·Σ(格平均 − A邊際 − B邊際 + 總平均)² = 3·4·(5)² = 300（交互作用殘差每格 ±5）；SS_E = 4 格 × 2 = 8。"""
    df, schema = balanced_2x2()
    r = ge.two_way(df, schema, "Y", "A", "B")
    t = r.anova.set_index("來源")
    assert t.loc["A", "平方和 SS"] == pytest.approx(2700.0)
    assert t.loc["B", "平方和 SS"] == pytest.approx(1200.0)
    assert t.loc["A × B", "平方和 SS"] == pytest.approx(300.0)
    assert t.loc["殘差", "平方和 SS"] == pytest.approx(8.0)
    assert (t.loc["A", "自由度"], t.loc["B", "自由度"], t.loc["A × B", "自由度"], t.loc["殘差", "自由度"]) == (1, 1, 1, 8)
    assert t.loc["A × B", "F"] == pytest.approx(300.0 / (8.0 / 8))
    assert t.loc["A", "偏 η²"] == pytest.approx(2700 / (2700 + 8))
    assert r.interaction and r.n == 12
    assert r.means.loc["a2", "b2"] == pytest.approx(60.0)
    assert r.counts.to_numpy().tolist() == [[3, 3], [3, 3]]


def test_two_way_matches_statsmodels_unbalanced():
    rng = np.random.default_rng(11)
    n = 150
    a = rng.choice(["p", "q", "r"], n, p=[0.5, 0.3, 0.2])
    b = rng.choice(["u", "v"], n, p=[0.65, 0.35])
    y = 10 + (a == "q") * 2.0 + (b == "v") * 3.0 + ((a == "r") & (b == "v")) * 4.0 + rng.normal(0, 2, n)
    df = pd.DataFrame({"Y": y, "A": a, "B": b})
    schema = {"Y": {"dtype": "Float", "role": "Numeric"}, "A": {"dtype": "String", "role": "Categorical"}, "B": {"dtype": "String", "role": "Categorical"}}
    r = ge.two_way(df, schema, "Y", "A", "B")
    ref = anova_lm(smf.ols("Y ~ C(A) * C(B)", df).fit(), typ=2)
    got = r.anova.set_index("來源")
    for mine, theirs in (("A", "C(A)"), ("B", "C(B)"), ("A × B", "C(A):C(B)")):
        assert got.loc[mine, "F"] == pytest.approx(ref.loc[theirs, "F"], rel=1e-8)
        assert got.loc[mine, "P 值"] == pytest.approx(ref.loc[theirs, "PR(>F)"], rel=1e-6)
        assert got.loc[mine, "平方和 SS"] == pytest.approx(ref.loc[theirs, "sum_sq"], rel=1e-8)
    assert any("Type II" in note for note in r.notes)


def test_two_way_empty_cell_drops_interaction():
    rows = [("a1", "b1", v) for v in (1.0, 2.0, 3.0)] + [("a1", "b2", v) for v in (4.0, 5.0, 6.0)] + [("a2", "b1", v) for v in (7.0, 8.0, 9.5)]
    df = pd.DataFrame(rows, columns=["A", "B", "Y"])
    schema = {"Y": {"dtype": "Float", "role": "Numeric"}, "A": {"dtype": "String", "role": "Categorical"}, "B": {"dtype": "String", "role": "Categorical"}}
    r = ge.two_way(df, schema, "Y", "A", "B")
    assert not r.interaction
    assert "A × B" not in set(r.anova["來源"])
    assert any("沒有資料" in n for n in r.notes)
    assert "沒有估計交互作用" in " ".join(ge.interpret_two_way(r))
    assert math.isnan(r.means.loc["a2", "b2"])


def test_two_way_cramers_v_warning_for_confounded_columns():
    rng = np.random.default_rng(12)
    a = np.array(["A"] * 40 + ["B"] * 40)
    b = np.where(rng.random(80) < 0.95, np.where(a == "A", "x", "y"), np.where(a == "A", "y", "x"))
    df = pd.DataFrame({"Y": rng.normal(0, 1, 80), "A": a, "B": b})
    schema = {"Y": {"dtype": "Float", "role": "Numeric"}, "A": {"dtype": "String", "role": "Categorical"}, "B": {"dtype": "String", "role": "Categorical"}}
    r = ge.two_way(df, schema, "Y", "A", "B")
    assert r.cramers_v >= 0.5
    assert any("高度交織" in n for n in r.notes)


def test_two_way_errors():
    df, schema = balanced_2x2()
    with pytest.raises(ge.EffectError, match="不能是同一欄"):
        ge.two_way(df, schema, "Y", "A", "A")
    one_level = df[df["B"] == "b1"]
    with pytest.raises(ge.EffectError, match="至少要有 2 組"):
        ge.two_way(one_level, schema, "Y", "A", "B")
    with pytest.raises(ge.EffectError, match="Numeric"):
        ge.two_way(df, schema, "A", "A", "B")


# ------------------------------------------------------------------ 文字解釋
def test_interpretation_never_claims_causation():
    df, schema = three_groups()
    e = ge.analyze_factor(df, schema, "Y", "G")
    text = " ".join(ge.interpret_factor(e))
    assert "不代表" in text and "造成" in text  # 以否定形式出現：「不代表該組別『造成』差異」
    assert "導致" not in text and "證明" not in text.replace("不等於證明", "")
    assert "相差 6" in text and "「a」" in text and "「c」" in text
    df2, schema2 = balanced_2x2()
    two = " ".join(ge.interpret_two_way(ge.two_way(df2, schema2, "Y", "A", "B")))
    assert "不代表該組別造成差異" in two and "交互作用" in two


def test_interpretation_warns_small_effect_and_unequal_variance():
    rng = np.random.default_rng(13)
    y = np.concatenate([rng.normal(100.0, 1, 3000), rng.normal(100.15, 1, 3000)])
    df, schema = frame(y, np.repeat(["a", "b"], 3000))
    text = " ".join(ge.interpret_factor(ge.analyze_factor(df, schema, "Y", "G")))
    assert "統計上顯著" in text and "工程意義" in text
    y2 = np.concatenate([rng.normal(0, 0.1, 50), rng.normal(0, 4, 50)])
    df2, schema2 = frame(y2, np.repeat(["a", "b"], 50))
    assert "各組的變異不同" in " ".join(ge.interpret_factor(ge.analyze_factor(df2, schema2, "Y", "G")))


# ------------------------------------------------------------------ 樣本資料已知值
def test_sample_data_known_values(sample_frame):
    """模擬資料（simulated_process_data.csv）的 Chamber 對 Avg Thickness：用 statsmodels 獨立計算同一組數字。"""
    df, schema = sample_frame
    e = ge.analyze_factor(df, schema, "Avg Thickness", "Chamber")
    sub = df[["Avg Thickness", "Chamber"]].dropna()
    ref = anova_lm(smf.ols("Q('Avg Thickness') ~ C(Chamber)", sub).fit(), typ=1)
    assert e.f == pytest.approx(ref.loc["C(Chamber)", "F"], rel=1e-9)
    assert e.p == pytest.approx(ref.loc["C(Chamber)", "PR(>F)"], rel=1e-7)
    assert e.p == pytest.approx(0.0041, abs=2e-4)
    assert e.omega2 == pytest.approx(0.035, abs=0.003)
    t = ge.level_vs_rest(e).set_index("組別")
    assert t.loc["B", "差（該組−其餘）"] == pytest.approx(9.088, abs=0.01)
    assert t.loc["B", "校正 P 值（Bonferroni）"] == pytest.approx(0.0016, abs=3e-4)


def test_sample_data_two_way_chamber_recipe(sample_frame):
    df, schema = sample_frame
    r = ge.two_way(df, schema, "Avg Thickness", "Chamber", "Recipe")
    t = r.anova.set_index("來源")
    assert t.loc["Chamber", "P 值"] == pytest.approx(0.0044, abs=3e-4)
    assert t.loc["Chamber × Recipe", "P 值"] == pytest.approx(0.5721, abs=5e-3)
