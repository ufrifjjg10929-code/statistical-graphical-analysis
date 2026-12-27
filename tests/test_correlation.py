"""相關性分析：已知答案 ＋ 與 scipy / statsmodels / 手寫暴力演算法獨立交叉驗證。"""
import itertools
import math
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from openpyxl import load_workbook
from scipy import stats

from core import correlation as co
from core import graph_engine as ge
from tests.conftest import numeric_frame
from utils import export_manager


def brute_force_tau_b(x, y):
    """依定義逐對計算 Kendall tau-b，不使用 scipy。"""
    concordant = discordant = tie_x = tie_y = 0
    for (x1, y1), (x2, y2) in itertools.combinations(zip(x, y), 2):
        dx, dy = x1 - x2, y1 - y2
        if dx == 0 and dy == 0:
            continue
        if dx == 0:
            tie_x += 1
        elif dy == 0:
            tie_y += 1
        elif dx * dy > 0:
            concordant += 1
        else:
            discordant += 1
    return (concordant - discordant) / math.sqrt((concordant + discordant + tie_x) * (concordant + discordant + tie_y))


def pearson_by_definition(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    dx, dy = x - x.mean(), y - y.mean()
    return float((dx * dy).sum() / math.sqrt((dx**2).sum() * (dy**2).sum()))


# ------------------------------------------------------------------ 已知答案
def test_perfect_lines():
    x = np.arange(1.0, 11.0)
    assert co.pair_stat(x, 3 * x + 2)[0] == pytest.approx(1.0)
    assert co.pair_stat(x, -0.5 * x + 7)[0] == pytest.approx(-1.0)
    for method in co.METHODS:
        r, p, n = co.pair_stat(x, 2 * x, method)
        assert r == pytest.approx(1.0) and p < 1e-4 and n == 10


def test_hand_calculated_pearson():
    # x = 1..5、y = 2,1,4,3,5：Sxy = 8、Sxx = 10、Syy = 10 → r = 0.8
    x, y = [1, 2, 3, 4, 5], [2, 1, 4, 3, 5]
    r, p, n = co.pair_stat(x, y)
    assert r == pytest.approx(0.8) and n == 5
    t = 0.8 * math.sqrt(3) / math.sqrt(1 - 0.64)  # t = r√(n−2)/√(1−r²) = 2.3094
    assert p == pytest.approx(2 * stats.t.sf(t, 3)) == pytest.approx(0.1041, abs=5e-4)
    assert r == pytest.approx(pearson_by_definition(x, y))


def test_symmetric_nonlinear_relation_has_zero_pearson_but_full_spearman_on_monotone():
    x = np.linspace(-5, 5, 41)
    assert co.pair_stat(x, x**2)[0] == pytest.approx(0.0, abs=1e-12)  # U 形：Pearson 看不到
    pos = np.linspace(1, 10, 30)
    assert co.pair_stat(pos, np.exp(pos), "spearman")[0] == pytest.approx(1.0)  # 單調：Spearman = 1
    assert co.pair_stat(pos, np.exp(pos), "pearson")[0] < 0.9


def test_kendall_known_value_with_ties():
    x, y = [1, 2, 2, 3, 4, 4, 5], [1, 3, 2, 2, 5, 6, 4]
    r, _, _ = co.pair_stat(x, y, "kendall")
    assert r == pytest.approx(brute_force_tau_b(x, y)) == pytest.approx(stats.kendalltau(x, y)[0])


def test_kendall_without_ties_hand_value():
    # 1..5 對 2,1,4,3,5：10 對中一致 8、不一致 2 → τ = (8−2)/10 = 0.6
    assert co.pair_stat([1, 2, 3, 4, 5], [2, 1, 4, 3, 5], "kendall")[0] == pytest.approx(0.6)


def test_spearman_equals_pearson_of_average_ranks_with_ties():
    x, y = [1, 2, 2, 3, 4, 4, 5, 9], [2, 1, 3, 3, 5, 4, 4, 8]
    expected = pearson_by_definition(stats.rankdata(x), stats.rankdata(y))
    assert co.pair_stat(x, y, "spearman")[0] == pytest.approx(expected)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_all_methods_match_scipy_and_brute_force_on_random_data(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=60)
    y = 0.5 * x + rng.normal(size=60)
    y = np.round(y, 1)  # 製造同值
    funcs = {"pearson": stats.pearsonr, "spearman": stats.spearmanr, "kendall": stats.kendalltau}
    for method, func in funcs.items():
        r, p, n = co.pair_stat(x, y, method)
        ref = func(x, y)
        assert r == pytest.approx(ref[0]) and p == pytest.approx(ref[1]) and n == 60
    assert co.pair_stat(x, y, "kendall")[0] == pytest.approx(brute_force_tau_b(x, y))
    assert co.pair_stat(x, y, "pearson")[0] == pytest.approx(pearson_by_definition(x, y))


def test_pearson_p_value_equals_ols_slope_p_value():
    rng = np.random.default_rng(8)
    x = rng.normal(size=45)
    y = 1.5 * x + rng.normal(size=45)
    r, p, _ = co.pair_stat(x, y)
    fit = sm.OLS(y, sm.add_constant(x)).fit()
    assert p == pytest.approx(fit.pvalues[1]) and r**2 == pytest.approx(fit.rsquared)  # 簡單迴歸 R² = r²


def test_p_value_is_larger_for_weaker_or_smaller_samples():
    rng = np.random.default_rng(4)
    x = rng.normal(size=200)
    y = 0.3 * x + rng.normal(size=200)
    assert co.pair_stat(x[:20], y[:20])[1] > co.pair_stat(x, y)[1]


# ------------------------------------------------------------------ 矩陣
def test_matrix_symmetry_diagonal_and_pairwise_deletion():
    rng = np.random.default_rng(7)
    a = rng.normal(size=80)
    df = pd.DataFrame({"a": a, "b": 0.6 * a + rng.normal(size=80), "c": rng.normal(size=80)})
    df.loc[[3, 9, 20], "b"] = np.nan
    df.loc[[9, 50], "c"] = np.nan
    for method in co.METHODS:
        res = co.correlation_analysis(df, ["a", "b", "c"], method)
        assert np.allclose(res.r.to_numpy(), res.r.to_numpy().T) and np.allclose(np.diag(res.r), 1.0)
        assert np.allclose(res.p.to_numpy(), res.p.to_numpy().T, equal_nan=True) and np.isnan(np.diag(res.p)).all()
        assert res.n.loc["a", "b"] == 77 and res.n.loc["a", "c"] == 78 and res.n.loc["b", "c"] == 76  # b 缺 {3,9,20}、c 缺 {9,50}，聯集 4 列
        ok = df[["b", "c"]].dropna()
        func = {"pearson": stats.pearsonr, "spearman": stats.spearmanr, "kendall": stats.kendalltau}[method]
        assert res.r.loc["b", "c"] == pytest.approx(func(ok["b"], ok["c"])[0]) and len(ok) == 76
        assert list(res.r.index) == list(res.r.columns) == ["a", "b", "c"]


def test_matrix_values_match_pandas_corr(sample_frame):
    data, schema = sample_frame
    cols = ["HF Power", "LF Power", "Gas Flow", "Avg Thickness", "Vth"]
    for method in co.METHODS:
        mine = co.correlation_analysis(data, cols, method, schema).r
        ref = data[cols].corr(method=method)  # pandas 同樣是成對刪除
        assert mine.to_numpy() == pytest.approx(ref.to_numpy(), abs=1e-9)


def test_constant_and_sparse_columns_are_nan_with_notes():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0], "flat": [7.0] * 5, "empty": [np.nan] * 5, "ok": [2.0, 1.0, 4.0, 3.0, 5.0]})
    res = co.correlation_analysis(df, ["a", "flat", "empty", "ok"])
    assert res.r.loc["a", "ok"] == pytest.approx(0.8)
    assert res.r.loc["flat", ["a", "ok", "flat", "empty"]].isna().all() and res.r.loc["empty"].isna().all()
    assert np.isnan(res.r.loc["a", "flat"]) and np.isnan(res.r.loc["a", "empty"]) and np.isnan(res.r.loc["flat", "flat"])
    notes = "\n".join(res.notes)
    assert "flat" in notes and "全部相同" in notes and "empty" in notes and "不足 2 筆" in notes


def test_pair_needs_three_common_rows():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan, np.nan], "b": [np.nan, np.nan, 3.0, 4.0, 5.0]})
    res = co.correlation_analysis(df, ["a", "b"])
    assert res.n.loc["a", "b"] == 1 and np.isnan(res.r.loc["a", "b"]) and any("共同有效筆數不足" in n for n in res.notes)
    assert co.pair_stat([1, 2], [2, 4])[0] != co.pair_stat([1, 2], [2, 4])[0]  # n = 2 → NaN


def test_constant_in_common_rows_only_is_skipped():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "b": [5.0, 5.0, 5.0, 1.0, 2.0, np.nan]})
    assert np.isnan(co.pair_stat(df["a"].to_numpy()[:3], df["b"].to_numpy()[:3])[0])  # 前三列 b 全相同
    assert co.pair_stat(df["a"], df["b"])[2] == 5 and np.isfinite(co.pair_stat(df["a"], df["b"])[0])


def test_infinite_values_are_ignored_pairwise():
    r, _, n = co.pair_stat([1.0, 2.0, 3.0, np.inf, 5.0], [2.0, 4.0, 6.0, 8.0, 10.0])
    assert n == 4 and r == pytest.approx(1.0)


def test_small_sample_note():
    df, schema = numeric_frame(a=np.arange(10.0), b=np.arange(10.0) ** 1.5)
    assert any("少於 30" in n for n in co.correlation_analysis(df, ["a", "b"], schema=schema).notes)
    big, schema2 = numeric_frame(a=np.arange(50.0), b=np.arange(50.0) ** 1.5)
    assert not any("少於 30" in n for n in co.correlation_analysis(big, ["a", "b"], schema=schema2).notes)


@pytest.mark.parametrize(
    "columns, method, message",
    [(["a"], "pearson", "至少需要"), (["a", "a"], "pearson", "重複"), (["a", "zz"], "pearson", "找不到欄位"),
     (["a", "b"], "bogus", "未知的相關係數"), ([f"c{i}" for i in range(31)], "pearson", "最多")],
)
def test_invalid_requests(columns, method, message):
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [3.0, 1.0, 2.0], **{f"c{i}": [1.0, 2.0, 3.0] for i in range(31)}})
    with pytest.raises(co.CorrelationError, match=message):
        co.correlation_analysis(df, columns, method)


def test_identifier_and_categorical_are_rejected_when_schema_given(sample_frame):
    data, schema = sample_frame
    with pytest.raises(co.CorrelationError, match="Identifier"):
        co.correlation_analysis(data, ["HF Power", "Lot ID"], schema=schema)
    with pytest.raises(co.CorrelationError, match="Categorical"):
        co.correlation_analysis(data, ["HF Power", "Chamber"], schema=schema)


# ------------------------------------------------------------------ 配對表、排序、校正
@pytest.fixture()
def four_columns():
    rng = np.random.default_rng(21)
    a = rng.normal(size=120)
    df = pd.DataFrame({"a": a, "pos": 0.9 * a + 0.3 * rng.normal(size=120), "neg": -0.5 * a + rng.normal(size=120), "noise": rng.normal(size=120)})
    return co.correlation_analysis(df, list(df.columns))


def test_pairs_table_columns_and_count(four_columns):
    table = co.pairs_table(four_columns, alpha=0.01)
    assert len(table) == 6  # C(4,2)
    assert list(table.columns) == ["變數 1", "變數 2", "相關係數", "P 值", "校正 P 值（Bonferroni）", "n", "方向", "強度", "顯著（α=0.01）"]
    assert set(map(frozenset, zip(table["變數 1"], table["變數 2"]))) == {frozenset(p) for p in itertools.combinations(four_columns.columns, 2)}


def test_bonferroni_is_p_times_m_capped_at_one(four_columns):
    table = co.pairs_table(four_columns)
    expected = np.minimum(1.0, table["P 值"] * 6)
    assert table["校正 P 值（Bonferroni）"].to_numpy() == pytest.approx(expected.to_numpy())
    assert table["校正 P 值（Bonferroni）"].max() <= 1.0


def test_bonferroni_counts_only_tested_pairs():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "b": [2.0, 1.0, 4.0, 3.0, 6.0, 5.0], "flat": [1.0] * 6})
    table = co.pairs_table(co.correlation_analysis(df, ["a", "b", "flat"]))
    row = table[(table["變數 1"] == "a") & (table["變數 2"] == "b")].iloc[0]
    assert row["校正 P 值（Bonferroni）"] == pytest.approx(min(1.0, row["P 值"] * 1))  # 只有 1 對可檢定，m = 1
    untested = table[table["變數 2"] == "flat"]
    assert untested["相關係數"].isna().all() and (untested["顯著（α=0.05）"] == "—").all()


def test_significance_column_follows_alpha(four_columns):
    for alpha in (0.10, 0.05, 0.01):
        table = co.pairs_table(four_columns, alpha=alpha)
        flags = table[f"顯著（α={alpha:g}）"]
        assert ((table["P 值"] < alpha) == (flags == "是")).all()


@pytest.mark.parametrize("sort", list(co.SORT_OPTIONS))
def test_every_sort_mode_orders_correctly(four_columns, sort):
    table = co.pairs_table(four_columns, sort=sort)
    r, p = table["相關係數"].to_numpy(), table["P 值"].to_numpy()
    if sort == "abs_r":
        assert (np.diff(np.abs(r)) <= 1e-12).all()
    elif sort == "r_desc":
        assert (np.diff(r) <= 1e-12).all()
    elif sort == "r_asc":
        assert (np.diff(r) >= -1e-12).all()
    else:
        assert (np.diff(p) >= -1e-300).all()


def test_sort_puts_nan_last_and_rejects_unknown():
    table = pd.DataFrame({"相關係數": [np.nan, -0.9, 0.3], "P 值": [np.nan, 0.01, 0.5]})
    assert co.sort_table(table, "abs_r")["相關係數"].tolist()[:2] == [-0.9, 0.3]
    assert np.isnan(co.sort_table(table, "p_asc")["P 值"].iloc[-1])
    with pytest.raises(co.CorrelationError, match="未知的排序"):
        co.sort_table(table, "nope")


# ------------------------------------------------------------------ 目標欄位
def test_target_table_sorted_by_abs_r_and_numeric_only(sample_frame):
    data, schema = sample_frame
    candidates = [c for c in data.columns if c != "Avg Thickness"]  # 含 Lot ID、Chamber 等非 Numeric
    table = co.target_table(data, schema, "Avg Thickness", candidates)
    numeric_names = {c for c in candidates if schema[c]["role"] == "Numeric"}
    assert set(table["變數"]) == numeric_names and "Lot ID" not in set(table["變數"])
    assert (np.diff(table["相關係數"].abs().to_numpy()) <= 1e-12).all()
    row = table[table["變數"] == "HF Power"].iloc[0]
    ok = data[["Avg Thickness", "HF Power"]].dropna()
    assert row["相關係數"] == pytest.approx(stats.pearsonr(ok["Avg Thickness"], ok["HF Power"])[0]) and row["n"] == len(ok)
    assert table.iloc[0]["變數"] == "HF Power"  # 樣本資料中與膜厚相關最強者


def test_target_table_errors(sample_frame):
    data, schema = sample_frame
    with pytest.raises(co.CorrelationError, match="找不到目標"):
        co.target_table(data, schema, "nope", ["Vth"])
    with pytest.raises(co.CorrelationError, match="只能使用 Numeric"):
        co.target_table(data, schema, "Lot ID", ["Vth"])
    with pytest.raises(co.CorrelationError, match="沒有其他數值欄位"):
        co.target_table(data, schema, "Vth", ["Vth", "Chamber"])


# ------------------------------------------------------------------ 標籤與解讀
@pytest.mark.parametrize(
    "r, label",
    [(0.0, "極弱或幾乎無"), (0.199, "極弱或幾乎無"), (0.2, "弱"), (-0.39, "弱"), (0.4, "中等"), (-0.599, "中等"), (0.6, "強"), (0.79, "強"), (0.8, "很強"), (-1.0, "很強")],
)
def test_strength_thresholds(r, label):
    assert co.strength_label(r) == label


def test_direction_and_stars():
    assert (co.direction_label(0.3), co.direction_label(-0.3), co.direction_label(0.0), co.direction_label(float("nan"))) == ("正相關", "負相關", "無相關", "—")
    assert [co.significance_stars(p) for p in (0.0005, 0.005, 0.03, 0.05, 0.5, float("nan"))] == ["***", "**", "*", "", "", ""]
    assert co.strength_label(float("nan")) == "—"


def test_interpretation_branches():
    strong = "\n".join(co.interpret_pair("X", "Y", 0.79, 1e-55, 255, "pearson"))
    assert "正相關" in strong and "< 0.0001" in strong and "r² = 0.624" in strong and "不表示改變 X 就會改變 Y" in strong and "有足夠證據" in strong
    negative = "\n".join(co.interpret_pair("X", "Y", -0.35, 0.0004, 200, "spearman"))
    assert "較小" in negative and "ρ = -0.3500" in negative and "r²" not in negative  # r² 只對 Pearson 有意義
    none = "\n".join(co.interpret_pair("X", "Y", -0.0845, 0.1785, 255, "pearson"))
    assert "接近 0" in none and "較大" not in none and "沒有足夠證據" in none
    tiny = "\n".join(co.interpret_pair("X", "Y", 0.05, 0.03, 5000, "pearson"))
    assert "工程上是否真的有意義" in tiny
    small = "\n".join(co.interpret_pair("X", "Y", 0.5, 0.3, 8, "pearson"))
    assert "樣本數只有 8 筆" in small and "檢定力不足" in small
    undefined = co.interpret_pair("X", "Y", float("nan"), float("nan"), 2, "pearson")
    assert len(undefined) == 1 and "無法計算" in undefined[0]


def test_interpretation_never_claims_causation():
    for r, p, n in [(0.9, 1e-9, 300), (-0.7, 1e-5, 100), (0.1, 0.4, 50)]:
        text = "\n".join(co.interpret_pair("甲", "乙", r, p, n, "pearson"))
        assert "導致" not in text and "造成" not in text and "影響了" not in text


def test_limitations_text_covers_the_required_cautions():
    text = "\n".join(co.LIMITATIONS)
    for keyword in ("因果", "直線", "P 值", "樣本數", "Bonferroni", "參考", "Simpson"):
        assert keyword in text


def test_compare_methods_and_disagreement():
    x = np.arange(1.0, 31.0)
    y = x.copy()
    y[-1] = -200.0  # 一個離群值：Pearson 大幅下降，Spearman 幾乎不變
    table = co.compare_methods(x, y)
    assert table["方法"].tolist() == list(co.METHOD_NAMES.values()) and (table["n"] == 30).all()
    r = dict(zip(table["方法"], table["相關係數"]))
    assert r["Pearson 相關"] < r["Spearman 等級相關"] - 0.2
    assert "差距較大" in co.method_disagreement(table)
    agree = co.compare_methods(x, 2 * x + 1)
    assert co.method_disagreement(agree) is None


# ------------------------------------------------------------------ Graph Builder 熱圖整合
def test_heatmap_hover_has_p_value_and_n(sample_frame):
    data, schema = sample_frame
    cols = ["HF Power", "Avg Thickness", "Vth"]
    fig = ge.build_figure(data, schema, dict(chart="heatmap", cols=cols, method="pearson")).fig
    custom = np.array(fig.data[0].customdata)
    analysis = co.correlation_analysis(data, cols, "pearson")
    assert custom.shape == (3, 3, 2)
    assert custom[..., 0] == pytest.approx(analysis.n.to_numpy())
    assert np.allclose(custom[..., 1], analysis.p.to_numpy(), equal_nan=True)
    assert "P 值" in fig.data[0].hovertemplate and "有效筆數" in fig.data[0].hovertemplate


def test_heatmap_stars_only_when_requested(sample_frame):
    data, schema = sample_frame
    cols = ["HF Power", "Avg Thickness", "Vth"]
    plain = ge.build_figure(data, schema, dict(chart="heatmap", cols=cols, show_sig=False)).fig
    starred = ge.build_figure(data, schema, dict(chart="heatmap", cols=cols, show_sig=True)).fig
    assert not any("*" in a.text for a in plain.layout.annotations)
    stars = [a.text for a in starred.layout.annotations if "*" in a.text]
    assert stars and all("*" not in a.text for a in starred.layout.annotations if a.text.startswith("1.00"))  # 對角線不加星號
    p = co.correlation_analysis(data, cols).p
    assert len(stars) == int((np.triu(p.to_numpy(), 1)[np.triu_indices(3, 1)] < 0.05).sum()) * 2


def test_target_bar_figure_builds_in_both_themes(sample_frame):
    data, schema = sample_frame
    table = co.target_table(data, schema, "Avg Thickness", [c for c in data.columns if c != "Avg Thickness"])
    for mode in ("light", "dark"):
        fig = ge.target_bar_figure(table, "Avg Thickness", "pearson", threshold=0.5, mode=mode)
        bar = fig.data[0]
        finite = table[np.isfinite(table["相關係數"])]
        assert list(bar.x) == pytest.approx(list(finite["相關係數"])) and list(bar.y) == list(finite["變數"])
        assert tuple(fig.layout.xaxis.range) == (-1.15, 1.15) and fig.layout.yaxis.autorange == "reversed"


def test_target_bar_figure_renders_to_png(sample_frame):
    data, schema = sample_frame
    table = co.target_table(data, schema, "Vth", [c for c in data.columns if c != "Vth"])
    png = export_manager.figure_to_png_bytes(ge.target_bar_figure(table, "Vth", "spearman", mode="light", transparent=False))
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 5000


def test_spec_json_rejects_non_boolean_option():
    good = export_manager.spec_to_json_bytes(dict(chart="heatmap", cols=["a", "b"], show_sig=True))
    assert export_manager.spec_from_json_bytes(good)[1]["show_sig"] is True
    bad = good.replace(b'"show_sig": true', b'"show_sig": "yes"')
    with pytest.raises(export_manager.ExportError, match="true／false"):
        export_manager.spec_from_json_bytes(bad)


def test_excel_export_round_trip(four_columns):
    sheets = {"相關係數": four_columns.r.reset_index(), "P 值": four_columns.p.reset_index(), "配對排序": co.pairs_table(four_columns)}
    book = load_workbook(BytesIO(export_manager.to_excel_bytes(sheets)))
    assert book.sheetnames == ["相關係數", "P 值", "配對排序"]
    sheet = book["相關係數"]
    assert sheet.max_row == 5 and sheet.max_column == 5
    assert sheet.cell(2, 2).value == pytest.approx(1.0) and sheet.cell(2, 3).value == pytest.approx(four_columns.r.iloc[0, 1])
