"""Graph Builder 圖表引擎測試。

數值驗證一律用獨立方式算出答案：手算、numpy、scipy、statsmodels 或 pandas，
再與圖上實際畫出的資料比對（不是只確認「不報錯」）。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from core import data_loader as loader
from core import data_validator as validator
from core import graph_engine as ge
from core import graph_spec as gs
from core.stat_utils import jmp_quantile, mean_sd_ci
from utils import export_manager

SAMPLE = Path(__file__).parent.parent / "sample_data" / "simulated_process_data.csv"


@pytest.fixture(scope="module")
def sample():
    raw = loader.load_file(SAMPLE.read_bytes(), SAMPLE.name).data
    schema, _ = validator.infer_schema(raw)
    data, _ = validator.apply_schema(raw, schema)
    return data, schema


def make(data: dict):
    df = pd.DataFrame(data)
    schema = {}
    for name in df.columns:
        dtype, role, _ = validator.infer_column(df[name], name)
        schema[name] = {"dtype": dtype, "role": role}
    typed, _ = validator.apply_schema(df, schema)
    return typed, schema


def build(df, schema, **spec):
    return ge.build_figure(df, schema, spec)


def by_name(fig, name):
    return [t for t in fig.data if t.name == name]


# ------------------------------------------------------------------ 統計工具
def test_mean_sd_ci_matches_scipy():
    values = np.array([4.1, 5.3, 6.2, 5.8, 4.9, 7.1, 5.5])
    s = mean_sd_ci(values)
    low, high = stats.t.interval(0.95, len(values) - 1, loc=values.mean(), scale=stats.sem(values))
    assert s["n"] == 7 and s["mean"] == pytest.approx(values.mean())
    assert s["sd"] == pytest.approx(values.std(ddof=1)) and (s["low"], s["high"]) == pytest.approx((low, high))


def test_mean_sd_ci_edge_cases():
    assert mean_sd_ci([])["n"] == 0
    one = mean_sd_ci([3.0, np.nan])
    assert one["n"] == 1 and one["mean"] == 3.0 and np.isnan(one["sd"]) and np.isnan(one["low"])


def test_histogram_counts_known_answer():
    values = np.arange(1, 11, dtype=float)  # 1..10
    edges = np.array([0.0, 5.0, 10.0])
    # 區間左閉右開、最後一個含右端：[0,5) 有 1~4 共 4 筆；[5,10] 有 5~10 共 6 筆
    assert ge.histogram_counts(values, edges, "count").tolist() == [4, 6]
    assert ge.histogram_counts(values, edges, "count").tolist() == np.histogram(values, bins=edges)[0].tolist()
    assert ge.histogram_counts(values, edges, "percent").tolist() == [40, 60]
    density = ge.histogram_counts(values, edges, "density")
    assert (density * np.diff(edges)).sum() == pytest.approx(1.0)
    assert ge._bin_edges(values, 3).tolist() == pytest.approx([1, 4, 7, 10])
    assert ge._bin_edges(np.array([2.0, 2.0]), 0).tolist() == [1.5, 2.5]  # 全部相同也能畫


def test_box_stats_known_answer():
    values = np.array(list(range(1, 11)) + [100], dtype=float)  # 與 Phase 2 離群值測試同一組答案
    st = ge.box_stats(values)
    assert (st["q1"], st["median"], st["q3"]) == (3.0, 6.0, 9.0)
    assert (st["low"], st["high"]) == (1.0, 10.0)  # 100 超出 Q3+1.5×IQR=18，是離群點
    assert st["mean"] == pytest.approx(values.mean()) and st["sd"] == pytest.approx(values.std(ddof=1))


# ------------------------------------------------------------------ 迴歸擬合
def noisy_line(n=60, seed=3):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 10, n)
    return x, 3.0 + 2.0 * x + rng.normal(0, 1.5, n)


def test_fit_linear_matches_scipy_linregress():
    x, y = noisy_line()
    fit = ge.fit_poly(x, y, 1)
    ref = stats.linregress(x, y)
    assert fit["slope_raw"] == pytest.approx(ref.slope) and fit["intercept_raw"] == pytest.approx(ref.intercept)
    assert fit["r2"] == pytest.approx(ref.rvalue**2)
    assert fit["p_values"][1] == pytest.approx(ref.pvalue)
    resid = y - (ref.intercept + ref.slope * x)
    assert fit["residuals"] == pytest.approx(resid)
    assert fit["rmse"] == pytest.approx(np.sqrt((resid**2).sum() / (len(x) - 2)))  # 分母 n−p
    assert fit["adj_r2"] == pytest.approx(1 - (1 - ref.rvalue**2) * (len(x) - 1) / (len(x) - 2))


@pytest.mark.parametrize("degree", [2, 3])
def test_fit_polynomial_matches_numpy_polyfit(degree):
    x, y = noisy_line()
    y = y + 0.15 * (x - 5) ** 2 - 0.02 * (x - 5) ** 3
    fit = ge.fit_poly(x, y, degree)
    coef = np.polyfit(x, y, degree)
    grid = np.linspace(x.min(), x.max(), 25)
    assert fit["predict"](grid)[0] == pytest.approx(np.polyval(coef, grid), rel=1e-8)
    assert fit["fitted"] == pytest.approx(np.polyval(coef, x), rel=1e-8)
    centered = np.polyfit(x - x.mean(), y, degree)[::-1]  # 以 (x−x̄) 為變數的係數
    assert fit["coef_centered"] == pytest.approx(centered, rel=1e-6)


def test_fit_confidence_band_matches_hand_formula():
    x, y = noisy_line()
    fit = ge.fit_poly(x, y, 1)
    grid = np.array([1.0, 4.5, 9.0])
    mean, lo, hi, plo, phi = fit["predict"](grid)
    n = len(x)
    sxx = ((x - x.mean()) ** 2).sum()
    t = stats.t.ppf(0.975, n - 2)
    se_mean = fit["rmse"] * np.sqrt(1 / n + (grid - x.mean()) ** 2 / sxx)
    se_pred = fit["rmse"] * np.sqrt(1 + 1 / n + (grid - x.mean()) ** 2 / sxx)
    assert (hi - mean) == pytest.approx(t * se_mean) and (mean - lo) == pytest.approx(t * se_mean)
    assert (phi - mean) == pytest.approx(t * se_pred)


def test_fit_rejects_bad_input():
    with pytest.raises(ge.GraphError, match="不足"):
        ge.fit_poly(np.array([1.0, 2.0]), np.array([1.0, 2.0]), 1)
    with pytest.raises(ge.GraphError, match="全部相同"):
        ge.fit_poly(np.array([2.0, 2.0, 2.0, 2.0]), np.array([1.0, 2.0, 3.0, 4.0]), 1)
    with pytest.raises(ge.GraphError, match="至少需要 5"):
        ge.fit_poly(np.arange(4.0), np.arange(4.0), 3)


def test_p_value_and_zero_formatting():
    from core.stat_utils import clean_zero, format_p

    assert format_p(1.1e-55) == "<0.0001" and format_p(0.0123456) == "0.0123" and format_p(float("nan")) == "—"
    assert format_p(0.0001) == "0.0001"  # 剛好 0.0001 不算小於
    assert str(clean_zero(-3e-14)) == "0.0" and clean_zero(-0.5) == -0.5


def test_equation_text():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    assert ge.equation_text(ge.fit_poly(x, 2 * x + 1, 1), "x", "y") == "y = 1 + 2·x"
    assert ge.equation_text(ge.fit_poly(x, 5 - 0.5 * x, 1), "x", "y") == "y = 5 − 0.5·x"
    assert "(x−" in ge.equation_text(ge.fit_poly(x, x**2, 2), "x", "y")


# ------------------------------------------------------------------ 相關性
def test_correlation_matrix_matches_scipy_with_pairwise_deletion():
    rng = np.random.default_rng(7)
    a = rng.normal(size=80)
    b = 0.6 * a + rng.normal(size=80)
    c = rng.normal(size=80)
    df = pd.DataFrame({"a": a, "b": b, "c": c})
    df.loc[[3, 9, 20], "b"] = np.nan
    ok = df[["a", "b"]].dropna()
    for method, func in [("pearson", stats.pearsonr), ("spearman", stats.spearmanr), ("kendall", stats.kendalltau)]:
        corr, counts = ge.correlation_matrix(df, ["a", "b", "c"], method)
        assert corr.loc["a", "b"] == pytest.approx(func(ok["a"], ok["b"])[0])
        assert counts.loc["a", "b"] == 77 and counts.loc["a", "c"] == 80
        assert np.allclose(np.diag(corr), 1.0) and corr.loc["a", "b"] == corr.loc["b", "a"]


def test_heatmap_figure_uses_the_computed_matrix(sample):
    data, schema = sample
    cols = ["HF Power", "Avg Thickness", "Vth"]
    fig = build(data, schema, chart="heatmap", cols=cols, method="spearman").fig
    corr, _ = ge.correlation_matrix(data, cols, "spearman")
    assert np.array(fig.data[0].z) == pytest.approx(corr.to_numpy())
    assert (fig.data[0].zmin, fig.data[0].zmax) == (-1, 1)
    assert len(fig.layout.annotations) == 9  # 每格一個數值


# ------------------------------------------------------------------ 圖上的數值對照 pandas
def test_scatter_points_are_the_data(sample):
    data, schema = sample
    fig = build(data, schema, chart="scatter", x="HF Power", y="Avg Thickness", color="Chamber").fig
    drawn = sum(len(t.x) for t in fig.data)
    complete = data[["HF Power", "Avg Thickness"]].dropna()
    assert drawn == len(complete)
    group_a = by_name(fig, "A")[0]
    expected = data[(data["Chamber"].astype(str) == "A")][["HF Power", "Avg Thickness"]].dropna()
    assert sorted(group_a.y) == pytest.approx(sorted(expected["Avg Thickness"]))


def test_scatter_mean_and_sd_markers(sample):
    data, schema = sample
    result = build(data, schema, chart="scatter", x="HF Power", y="Avg Thickness", color="Chamber", show_mean=True, show_sd=True)
    sub = data[data["Chamber"].astype(str) == "B"][["HF Power", "Avg Thickness"]].dropna()
    marker = [t for t in result.fig.data if t.name == "B 平均值"][0]
    assert marker.x[0] == pytest.approx(sub["HF Power"].mean()) and marker.y[0] == pytest.approx(sub["Avg Thickness"].mean())
    assert marker.error_y.array[0] == pytest.approx(sub["Avg Thickness"].std(ddof=1))
    row = result.table[(result.table["分組"] == "B") & (result.table["變數"] == "Avg Thickness")].iloc[0]
    assert row["n"] == len(sub) and row["標準差"] == pytest.approx(sub["Avg Thickness"].std(ddof=1))


def test_histogram_bars_equal_numpy_histogram(sample):
    data, schema = sample
    result = build(data, schema, chart="histogram", x="Avg Thickness", bins=8)
    values = data["Avg Thickness"].dropna().to_numpy()
    counts, edges = np.histogram(values, bins=np.linspace(values.min(), values.max(), 9))
    bar = result.fig.data[0]
    assert list(bar.y) == counts.tolist() and np.array(bar.x) == pytest.approx((edges[:-1] + edges[1:]) / 2)


def test_histogram_groups_share_the_same_bins(sample):
    data, schema = sample
    fig = build(data, schema, chart="histogram", x="Avg Thickness", color="Chamber", histnorm="percent").fig
    first = np.array(fig.data[0].x)
    assert all(np.array(t.x) == pytest.approx(first) for t in fig.data)
    assert all(sum(t.y) == pytest.approx(100.0) for t in fig.data)  # 各組各自加總為 100%


def test_bar_means_and_error_bars_equal_pandas(sample):
    data, schema = sample
    result = build(data, schema, chart="bar", x="Chamber", y="Avg Thickness", agg="mean", show_ci=True)
    bar = result.fig.data[0]
    grouped = data.dropna(subset=["Avg Thickness"]).assign(c=lambda d: d["Chamber"].astype(object).fillna("(缺失)").astype(str)).groupby("c")["Avg Thickness"]
    assert list(bar.y) == pytest.approx(grouped.mean().reindex(["A", "B", "C", "(缺失)"]).tolist())
    expected_half = [mean_sd_ci(grouped.get_group(k).to_numpy())["half"] for k in ["A", "B", "C"]]
    assert list(bar.error_y.array[:3]) == pytest.approx(expected_half)
    sd = build(data, schema, chart="bar", x="Chamber", y="Avg Thickness", show_sd=True).fig.data[0]
    assert list(sd.error_y.array[:3]) == pytest.approx([grouped.get_group(k).std(ddof=1) for k in "ABC"])


def test_bar_count_and_median_and_sum():
    df, schema = make({"g": list("aabbbc"), "v": [1.0, 3.0, 2.0, 4.0, 9.0, 5.0]})
    assert list(build(df, schema, chart="bar", x="g").fig.data[0].y) == [2, 3, 1]  # 沒選 Y：筆數
    assert list(build(df, schema, chart="bar", x="g", y="v", agg="median").fig.data[0].y) == [2.0, 4.0, 5.0]
    assert list(build(df, schema, chart="bar", x="g", y="v", agg="sum").fig.data[0].y) == [4.0, 15.0, 5.0]


def test_bar_without_zero_baseline_sets_range_and_warns():
    df, schema = make({"g": list("aabb"), "v": [1000.0, 1002.0, 1010.0, 1012.0]})
    result = build(df, schema, chart="bar", x="g", y="v", y_from_zero=False)
    low, high = result.fig.layout.yaxis.range
    assert 990 < low < 1001 and 1011 < high < 1025 and any("沒有從 0" in n for n in result.notes)  # 平均 1001 與 1011，上下留白
    assert build(df, schema, chart="bar", x="g", y="v").fig.layout.yaxis.range is None  # 預設從 0


def test_box_traces_use_jmp_quartiles(sample):
    data, schema = sample
    fig = build(data, schema, chart="box", x="Chamber", y="Avg Thickness").fig
    box = [t for t in fig.data if t.type == "box"][0]
    values = data[data["Chamber"].astype(str) == "A"]["Avg Thickness"].dropna().to_numpy()
    q1, med, q3 = jmp_quantile(values, [0.25, 0.5, 0.75])
    assert (box.q1[0], box.median[0], box.q3[0]) == pytest.approx((q1, med, q3))
    outliers = [t for t in fig.data if t.type == "scatter" and t.mode == "markers"]
    iqr = q3 - q1
    expected_out = ((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum()
    assert sum(len(t.y) for t in outliers) >= expected_out  # 各類別合併的離群點數量不少於 A 組


def test_box_all_points_option_draws_every_point():
    df, schema = make({"g": list("aaabbb"), "v": [1.0, 2.0, 3.0, 10.0, 11.0, 12.0]})
    fig = build(df, schema, chart="box", x="g", y="v", points="all").fig
    dots = lambda f: [t for t in f.data if t.type == "scatter" and t.mode == "markers"]  # noqa: E731
    assert sum(len(t.y) for t in dots(fig)) == 6
    assert not dots(build(df, schema, chart="box", x="g", y="v", points="none").fig)


def test_box_without_x_uses_color_as_category(sample):
    data, schema = sample
    fig = build(data, schema, chart="box", y="Avg Thickness", color="Recipe").fig
    boxes = [t for t in fig.data if t.type == "box"]
    assert len(boxes) == 2 and fig.layout.xaxis.ticktext == ("RCP_HT", "RCP_STD") or list(fig.layout.xaxis.ticktext)[:2] == ["RCP_HT", "RCP_STD"]


def test_violin_skips_singletons_and_keeps_raw_values():
    df, schema = make({"g": ["a"] * 5 + ["b"], "v": [1.0, 2.0, 3.0, 4.0, 5.0, 9.0]})
    result = build(df, schema, chart="violin", x="g", y="v")
    assert sorted(result.fig.data[0].y) == [1, 2, 3, 4, 5] and any("只有 1 筆" in n for n in result.notes)


def test_line_aggregation_and_ci_band():
    df, schema = make({"x": [1.0, 1.0, 1.0, 2.0, 2.0, 2.0], "y": [1.0, 2.0, 3.0, 10.0, 12.0, 14.0]})
    result = build(df, schema, chart="line", x="x", y="y", agg="mean", show_ci=True)
    line, band = result.fig.data[0], result.fig.data[1]
    assert list(line.y) == [2.0, 12.0] and list(line.x) == [1.0, 2.0]
    half1, half2 = mean_sd_ci([1, 2, 3])["half"], mean_sd_ci([10, 12, 14])["half"]
    assert list(band.y) == pytest.approx([2 + half1, 12 + half2, 12 - half2, 2 - half1])
    raw = build(df, schema, chart="line", x="x", y="y", agg="none").fig.data[0]
    assert list(raw.y) == [1, 2, 3, 10, 12, 14]
    sd = build(df, schema, chart="line", x="x", y="y", agg="mean", show_sd=True).fig.data[1]
    assert sd.y[0] == pytest.approx(2 + 1.0)  # [1,2,3] 的樣本標準差 = 1


def test_line_with_categorical_x_keeps_category_order():
    df, schema = make({"c": ["Q1", "Q2", "Q3", "Q1", "Q2", "Q3"], "y": [1.0, 2.0, 3.0, 3.0, 4.0, 5.0]})
    fig = build(df, schema, chart="line", x="c", y="y").fig
    assert list(fig.layout.xaxis.ticktext) == ["Q1", "Q2", "Q3"] and list(fig.data[0].y) == [2.0, 3.0, 4.0]


def test_regression_figure_matches_fit_and_reports_table(sample):
    data, schema = sample
    result = build(data, schema, chart="regression", x="HF Power", y="Avg Thickness", show_ci=True)
    clean = data[["HF Power", "Avg Thickness"]].dropna()
    ref = stats.linregress(clean["HF Power"], clean["Avg Thickness"])
    row = result.table.iloc[0]
    assert row["R²"] == pytest.approx(ref.rvalue**2) and row["n"] == len(clean) and row["斜率 P 值"] == "<0.0001"  # 實際 P ≈ 1e-55
    line = [t for t in result.fig.data if t.mode == "lines"][0]
    assert line.y[0] == pytest.approx(ref.intercept + ref.slope * line.x[0])
    assert any(t.fill == "toself" for t in result.fig.data)  # 信賴區間帶
    assert any("R²" in (a.text or "") for a in result.fig.layout.annotations)


def test_regression_by_group_fits_each_group(sample):
    data, schema = sample
    result = build(data, schema, chart="regression", x="HF Power", y="Avg Thickness", color="Chamber")
    sub = data[data["Chamber"].astype(str) == "A"][["HF Power", "Avg Thickness"]].dropna()
    ref = stats.linregress(sub["HF Power"], sub["Avg Thickness"])
    assert result.table[result.table["分組"] == "A"]["R²"].iloc[0] == pytest.approx(ref.rvalue**2)
    assert any("(缺失)" in n and "不足" in n for n in result.notes)  # 只有 2 筆的組別被略過並說明


def test_residual_plot_residuals_sum_to_zero_and_match_fit(sample):
    data, schema = sample
    result = build(data, schema, chart="residual", x="HF Power", y="Avg Thickness")
    trace = result.fig.data[0]
    clean = data[["HF Power", "Avg Thickness"]].dropna()
    ref = stats.linregress(clean["HF Power"], clean["Avg Thickness"])
    expected = clean["Avg Thickness"] - (ref.intercept + ref.slope * clean["HF Power"])
    assert sorted(trace.y) == pytest.approx(sorted(expected))
    assert sum(trace.y) == pytest.approx(0, abs=1e-6)
    assert result.table.iloc[0]["殘差平均"] == 0.0 and str(result.table.iloc[0]["殘差平均"])[0] != "-"
    by_x = build(data, schema, chart="residual", x="HF Power", y="Avg Thickness", resid_axis="x").fig.data[0]
    assert sorted(by_x.x) == pytest.approx(sorted(clean["HF Power"]))


# ------------------------------------------------------------------ 分組、Facet、顏色
def test_facet_creates_one_panel_per_level_with_linked_axes(sample):
    data, schema = sample
    fig = build(data, schema, chart="scatter", x="HF Power", y="Avg Thickness", facet="Chamber").fig
    titles = [a.text for a in fig.layout.annotations]
    assert titles == ["A", "B", "C", "(缺失)"]
    assert fig.layout.xaxis2.matches == "x" and fig.layout.yaxis3.matches == "y"
    assert sum(len(t.x) for t in fig.data) == len(data[["HF Power", "Avg Thickness"]].dropna())


def test_facet_layout_shapes():
    for n, expected in [(1, (1, 1)), (2, (1, 2)), (3, (1, 3)), (4, (2, 2)), (5, (2, 3)), (12, (4, 3))]:
        df, schema = make({"g": [f"g{i:02d}" for i in range(n)] * 3, "x": np.arange(3 * n, dtype=float), "y": np.arange(3 * n, dtype=float) ** 0.5})
        ctx = ge._Ctx(df, schema, {**gs.DEFAULT_SPEC, "chart": "scatter", "x": "x", "y": "y", "facet": "g"}, "light", True)
        ctx.prepare(["x", "y"])
        assert (ctx.rows, ctx.ncols) == expected, n


def test_colors_follow_the_group_not_its_position(sample):
    data, schema = sample
    full = build(data, schema, chart="scatter", x="HF Power", y="Avg Thickness", color="Chamber").fig
    no_a = data[data["Chamber"].astype(str) != "A"]
    filtered = build(no_a, schema, chart="scatter", x="HF Power", y="Avg Thickness", color="Chamber").fig
    colors = lambda f, g: by_name(f, g)[0].marker.color  # noqa: E731
    assert colors(full, "B") == colors(filtered, "B") == ge.CATEGORICAL["light"][1]  # 第 2 色，不因 A 被濾掉而改變
    assert colors(full, "(缺失)") == ge.MISSING_COLOR


def test_groups_also_use_a_second_encoding_symbol(sample):
    data, schema = sample
    fig = build(data, schema, chart="scatter", x="HF Power", y="Avg Thickness", color="Chamber").fig
    assert [by_name(fig, g)[0].marker.symbol for g in "ABC"] == ["circle", "square", "diamond"]


def test_dark_mode_uses_dark_palette(sample):
    data, schema = sample
    light = ge.build_figure(data, schema, dict(chart="scatter", x="HF Power", y="Avg Thickness", color="Chamber"), mode="light").fig
    dark = ge.build_figure(data, schema, dict(chart="scatter", x="HF Power", y="Avg Thickness", color="Chamber"), mode="dark").fig
    assert by_name(light, "A")[0].marker.color == ge.CATEGORICAL["light"][0]
    assert by_name(dark, "A")[0].marker.color == ge.CATEGORICAL["dark"][0]
    assert dark.layout.font.color == ge.THEMES["dark"]["text"]
    solid = ge.build_figure(data, schema, dict(chart="scatter", x="HF Power", y="Avg Thickness"), transparent=False).fig
    assert solid.layout.paper_bgcolor == "#ffffff"


def test_numeric_color_is_continuous_when_many_levels_else_groups(sample):
    data, schema = sample
    cont = build(data, schema, chart="scatter", x="HF Power", y="Avg Thickness", color="Idsat").fig
    assert len(cont.data) == 1 and hasattr(cont.data[0].marker.color, "__len__") and cont.data[0].marker.showscale
    df, sch = make({"x": np.arange(12.0), "y": np.arange(12.0) ** 2, "level": [450.0, 500.0, 550.0] * 4})
    groups = build(df, sch, chart="scatter", x="x", y="y", color="level").fig
    assert sorted(t.name for t in groups.data) == ["450", "500", "550"]


def test_size_encoding_maps_larger_values_to_larger_markers():
    df, sch = make({"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0], "s": [10.0, 20.0, 40.0]})
    sizes = build(df, sch, chart="scatter", x="x", y="y", size="s", point_size=6).fig.data[0].marker.size
    assert list(sizes) == sorted(sizes) and sizes[0] == pytest.approx(6.0)


def test_legend_rules(sample):
    data, schema = sample
    one = build(data, schema, chart="scatter", x="HF Power", y="Avg Thickness").fig
    assert one.layout.showlegend is False  # 單一系列不需要圖例
    many = build(data, schema, chart="scatter", x="HF Power", y="Avg Thickness", color="Chamber").fig
    assert many.layout.showlegend is True
    hidden = build(data, schema, chart="scatter", x="HF Power", y="Avg Thickness", color="Chamber", show_legend=False).fig
    assert hidden.layout.showlegend is False


def test_titles_and_axis_titles_can_be_overridden(sample):
    data, schema = sample
    fig = build(data, schema, chart="scatter", x="HF Power", y="Avg Thickness", title="我的標題", x_title="功率", y_title="膜厚").fig
    assert fig.layout.title.text == "我的標題" and fig.layout.xaxis.title.text == "功率" and fig.layout.yaxis.title.text == "膜厚"
    auto = build(data, schema, chart="scatter", x="HF Power", y="Avg Thickness").fig
    assert auto.layout.title.text == "Avg Thickness vs HF Power" and auto.layout.xaxis.title.text == "HF Power"


def test_missing_values_are_excluded_and_reported():
    df, sch = make({"x": [1.0, 2.0, np.nan, 4.0, 5.0], "y": [1.0, np.nan, 3.0, 4.0, 5.0]})
    result = build(df, sch, chart="scatter", x="x", y="y")
    assert len(result.fig.data[0].x) == 3 and any("2 筆" in n for n in result.notes)


def test_large_data_is_thinned_for_drawing_but_stats_use_all():
    rng = np.random.default_rng(0)
    n = gs.MAX_POINTS + 5000
    df, sch = make({"x": rng.normal(size=n), "y": rng.normal(size=n)})
    result = build(df, sch, chart="scatter", x="x", y="y", show_mean=True)
    assert len(result.fig.data[0].x) == gs.MAX_POINTS and any("隨機取樣" in note for note in result.notes)
    assert result.table[result.table["變數"] == "y"]["n"].iloc[0] == n
    assert isinstance(result.fig.data[0], __import__("plotly").graph_objects.Scattergl)


# ------------------------------------------------------------------ 錯誤與邊界
def test_incomplete_selection_is_not_an_error(sample):
    data, schema = sample
    for spec in [dict(chart="scatter", x="HF Power"), dict(chart="heatmap", cols=["HF Power"]), dict(chart="histogram"), dict(chart="splom", cols=[])]:
        with pytest.raises(ge.GraphIncomplete):
            build(data, schema, **spec)


@pytest.mark.parametrize(
    "spec, pattern",
    [
        (dict(chart="scatter", x="HF Power", y="Chamber"), "不能放在"),
        (dict(chart="scatter", x="Lot ID", y="Vth"), "不能放在"),
        (dict(chart="scatter", x="HF Power", y="Vth", color="Lot ID"), "上限"),
        (dict(chart="scatter", x="HF Power", y="Vth", facet="Wafer ID"), "上限"),  # Wafer ID 有 25 種 > Facet 上限 12
        (dict(chart="box", x="Lot ID", y="Vth", color="Wafer ID"), "上限"),
        (dict(chart="scatter", x="不存在", y="Vth"), "找不到欄位"),
        (dict(chart="heatmap", cols=["HF Power", "Chamber"]), "不能放在"),
        (dict(chart="splom", cols=[f"c{i}" for i in range(9)]), "最多"),
        (dict(chart="nope"), "未知"),
    ],
)
def test_invalid_configurations_give_clear_errors(sample, spec, pattern):
    data, schema = sample
    wide = data.copy()
    if spec.get("chart") == "splom":
        for i in range(9):
            wide[f"c{i}"] = float(i)
            schema = {**schema, f"c{i}": {"dtype": "Float", "role": "Numeric"}}
        data = wide
    with pytest.raises(ge.GraphError, match=pattern):
        build(data, schema, **spec)


def test_identifier_columns_can_group_when_few_levels(sample):
    data, schema = sample
    assert schema["Wafer ID"]["role"] == "Identifier"
    fig = build(data, schema, chart="box", x="Wafer ID", y="Vth").fig  # Wafer ID 只有 25 種，可當 X 軸類別
    assert len([t for t in fig.data if t.type == "box"]) == 1
    assert len(list(fig.layout.xaxis.ticktext)) == data["Wafer ID"].nunique()


def test_all_missing_columns_and_constant_columns():
    df, sch = make({"x": [np.nan] * 4, "y": [1.0, 2.0, 3.0, 4.0], "k": [5.0] * 4})
    sch["x"] = {"dtype": "Float", "role": "Numeric"}  # 全空欄位無法自動辨識，這裡模擬使用者手動指定為數值
    df["x"] = df["x"].astype(float)
    with pytest.raises(ge.GraphError, match="有效資料為 0"):
        build(df, sch, chart="scatter", x="x", y="y")
    with pytest.raises(ge.GraphError, match="不足以擬合"):
        build(df, sch, chart="regression", x="k", y="y")
    heat = build(df, sch, chart="heatmap", cols=["y", "k"])
    assert any("無法計算" in n for n in heat.notes)


def test_single_row_and_tiny_data_do_not_crash():
    df, sch = make({"x": [1.0], "y": [2.0]})
    assert len(build(df, sch, chart="scatter", x="x", y="y", show_mean=True, show_sd=True).fig.data) == 2
    assert build(df, sch, chart="histogram", x="x").fig.data
    with pytest.raises(ge.GraphError):
        build(df, sch, chart="regression", x="x", y="y")


@pytest.mark.parametrize("chart", gs.CHART_ORDER)
@pytest.mark.parametrize("mode", ["light", "dark"])
def test_every_chart_builds_in_both_modes(sample, chart, mode):
    data, schema = sample
    specs = {
        "scatter": dict(x="HF Power", y="Avg Thickness", color="Chamber", facet="Recipe", size="Pressure", show_mean=True, show_sd=True),
        "histogram": dict(x="Avg Thickness", color="Chamber", facet="Recipe", show_mean=True, show_sd=True),
        "box": dict(x="Chamber", y="Avg Thickness", color="Recipe", facet="Recipe", points="all", show_mean=True, show_sd=True),
        "line": dict(x="Measure Date", y="Avg Thickness", color="Chamber", agg="mean", show_ci=True, show_mean=True),
        "bar": dict(x="Chamber", y="Avg Thickness", color="Recipe", show_sd=True),
        "violin": dict(x="Chamber", y="Vth", color="Recipe", points="all", show_mean=True),
        "heatmap": dict(cols=["HF Power", "LF Power", "Gas Flow", "Avg Thickness", "Vth", "Idsat"], method="kendall"),
        "regression": dict(x="HF Power", y="Avg Thickness", color="Chamber", facet="Recipe", degree=2, show_ci=True),
        "residual": dict(x="HF Power", y="Avg Thickness", color="Recipe", degree=3, show_sd=True),
        "splom": dict(cols=["HF Power", "Gas Flow", "Avg Thickness", "Vth"], color="Recipe", show_upper=True),
    }
    result = ge.build_figure(data, schema, {"chart": chart, **specs[chart]}, mode=mode)
    assert len(result.fig.data) > 0
    result.fig.to_json()  # 可序列化給瀏覽器


def test_spec_round_trips_through_json(sample):
    spec = {**gs.DEFAULT_SPEC, "chart": "regression", "x": "HF Power", "y": "Vth", "degree": 2, "title": "中文標題", "cols": ["a", "b"]}
    name, loaded = export_manager.spec_from_json_bytes(export_manager.spec_to_json_bytes(spec, "我的設定"))
    assert name == "我的設定" and loaded == {k: spec[k] for k in gs.SPEC_FIELDS}


@pytest.mark.parametrize(
    "content, pattern",
    [(b"not json", "JSON"), (b"[]", "不是 Statistical Graphical Analysis"), (b'{"type": "other", "spec": {}}', "不是 Statistical Graphical Analysis"),
     (json.dumps({"type": export_manager.CONFIG_TYPE, "spec": {"chart": "pie"}}).encode(), "無法辨識"),
     (json.dumps({"type": export_manager.CONFIG_TYPE, "spec": {"chart": "scatter", "point_size": "big"}}).encode(), "數值格式")],
)
def test_bad_config_files_are_rejected(content, pattern):
    with pytest.raises(export_manager.ExportError, match=pattern):
        export_manager.spec_from_json_bytes(content)


def test_config_loader_clamps_and_drops_unknown_fields():
    payload = {"type": export_manager.CONFIG_TYPE, "spec": {"chart": "scatter", "point_size": 999, "opacity": -4, "degree": 9, "evil": "x"}}
    _, spec = export_manager.spec_from_json_bytes(json.dumps(payload).encode())
    assert spec == {"chart": "scatter", "point_size": 30, "opacity": 0.05, "degree": 1}


def test_html_export_is_self_contained(sample):
    data, schema = sample
    fig = ge.build_figure(data, schema, dict(chart="scatter", x="HF Power", y="Avg Thickness"), transparent=False).fig
    html = export_manager.figure_to_html_bytes(fig, "測試").decode("utf-8")
    assert html.startswith("<html") or "<html" in html[:200]
    assert "Plotly.newPlot" in html and "https://cdn" not in html.split("<script", 2)[1][:200] and "測試" in html


def test_png_export_works_or_explains(sample):
    data, schema = sample
    fig = ge.build_figure(data, schema, dict(chart="scatter", x="HF Power", y="Avg Thickness"), transparent=False).fig
    try:
        png = export_manager.figure_to_png_bytes(fig, 600, 400, 1)
    except export_manager.ExportError as exc:
        assert "相機圖示" in str(exc)  # 沒有 Chrome 時，訊息要告訴使用者替代方式
    else:
        assert png[:8] == b"\x89PNG\r\n\x1a\n"


# ------------------------------------------------------------------ 類別 X 軸 + Facet 的 Y 軸範圍（使用者回報的缺陷）
@pytest.mark.parametrize("chart", ["line", "bar", "box", "violin"])
@pytest.mark.parametrize("x", ["Lot ID", "Chamber", "Wafer ID"])
def test_categorical_x_with_facet_keeps_y_autorange(sample, chart, x):
    """類別／識別碼 X 軸＋Facet 時，每個 Y 軸都必須是自動範圍（否則 Plotly 退回 −1～4，資料畫在視窗外）。"""
    data, schema = sample
    spec = dict(chart=chart, x=x, y="HF Power", facet="Recipe")
    if chart == "box":
        spec["y"] = "Avg Thickness"
    fig = ge.build_figure(data, schema, spec).fig
    yaxes = list(fig.select_yaxes())
    assert len(yaxes) == 2
    assert all(ax.autorange is True and ax.range is None for ax in yaxes)


def test_manual_y_range_is_not_overridden_by_autorange():
    df, sch = make({"g": list("aabb"), "v": [1000.0, 1002.0, 1010.0, 1012.0], "f": list("xyxy")})
    fig = build(df, sch, chart="bar", x="g", y="v", facet="f", y_from_zero=False).fig
    for ax in fig.select_yaxes():
        assert ax.range is not None and ax.autorange is not True  # 手動範圍優先，不被 autorange 蓋掉


def test_facet_categorical_x_renders_data_inside_the_view(sample):
    """真的用 Plotly.js 畫出來（kaleido），確認畫面不是空白：折線圖的資料像素必須存在。"""
    data, schema = sample
    fig = ge.build_figure(data, schema, dict(chart="line", x="Lot ID", y="HF Power", facet="Recipe"), transparent=False).fig
    try:
        png = fig.to_image(format="png", width=700, height=450)
    except Exception:  # 沒有 Chrome 時略過，結構測試已涵蓋
        pytest.skip("kaleido 無法使用")
    from io import BytesIO
    from PIL import Image

    image = np.asarray(Image.open(BytesIO(png)).convert("RGB")).astype(int)
    line_color = np.array([0x25, 0x7D, 0xE0])  # 第 1 個分組色（淺色）
    close = (np.abs(image - line_color).sum(axis=2) < 60).sum()
    assert close > 300  # 空白圖幾乎沒有這個顏色的像素
