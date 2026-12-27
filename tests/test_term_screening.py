"""二次項／交互作用篩選：與 statsmodels 在原始單位下的完整二次模型獨立交叉驗證，並用「已知答案」資料確認能還原埋入的效應。"""
import math
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from core import data_loader as loader
from core import data_validator as validator
from core import effect_figures as fig_lib
from core import group_effects as ge
from core import term_screening as ts

DEMO_FILE = Path(__file__).parent.parent / "sample_data" / "simulated_effects_demo.csv"


def make(n=120, seed=0, noise=0.5):
    """Y = 5 + 2A − B + 0.8A² + 0.6AB + 常態雜訊；C 是與 Y 無關的對照欄位。"""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"A": rng.uniform(0, 10, n), "B": rng.uniform(20, 40, n), "C": rng.normal(100, 5, n)})
    df["Y"] = 5 + 2 * df["A"] - df["B"] + 0.8 * df["A"] ** 2 + 0.6 * df["A"] * df["B"] + rng.normal(0, noise, n)
    schema = {c: {"dtype": "Float", "role": "Numeric"} for c in df.columns}
    return df, schema


@pytest.fixture(scope="module")
def demo():
    raw = loader.load_file(DEMO_FILE.read_bytes(), DEMO_FILE.name).data
    schema, _ = validator.infer_schema(raw)
    data, _ = validator.apply_schema(raw, schema)
    return data, schema


# ------------------------------------------------------------------ 與 statsmodels 交叉驗證
def test_second_order_t_and_p_equal_statsmodels_on_raw_units():
    """完整二次模型（所有平方項與交互作用都在）對 X 做線性轉換後，二次項與交互作用的 t、P 不變。"""
    df, schema = make(seed=1, noise=40.0)
    r = ts.screen(df, schema, "Y", ["A", "B", "C"])
    ref = smf.ols("Y ~ A + B + C + I(A**2) + I(B**2) + I(C**2) + A:B + A:C + B:C", df).fit()
    mapping = {"A²": "I(A ** 2)", "B²": "I(B ** 2)", "C²": "I(C ** 2)", "A × B": "A:B", "A × C": "A:C", "B × C": "B:C"}
    got = r.terms.set_index("項目")
    for label, name in mapping.items():
        assert got.loc[label, "t"] == pytest.approx(ref.tvalues[name], rel=1e-6, abs=1e-9)
        assert got.loc[label, "P 值"] == pytest.approx(ref.pvalues[name], rel=1e-5, abs=1e-12)
    assert r.r2 == pytest.approx(ref.rsquared) and r.adj_r2 == pytest.approx(ref.rsquared_adj)
    assert r.n == len(df) and r.df_resid == int(ref.df_resid)


def test_terms_sorted_by_abs_t_and_labels():
    df, schema = make(seed=2)
    r = ts.screen(df, schema, "Y", ["A", "B", "C"])
    assert r.terms["t"].abs().is_monotonic_decreasing
    assert set(r.terms["項目"]) == {"A", "B", "C", "A²", "B²", "C²", "A × B", "A × C", "B × C"}
    assert set(r.terms["類型"]) == {"主效應", "二次項", "交互作用"}


def test_delta_r2_equals_refit_without_the_term():
    """ΔR²（獨有貢獻）＝ 完整模型 R² − 拿掉該項後的 R²（用 statsmodels 對同一組標準化欄位重新擬合）。"""
    df, schema = make(seed=3, noise=30.0)
    r = ts.screen(df, schema, "Y", ["A", "B"])
    z = {c: (df[c] - df[c].mean()) / df[c].std(ddof=1) for c in ["A", "B"]}
    cols = {"A": z["A"], "B": z["B"], "A²": z["A"] ** 2 - (z["A"] ** 2).mean(), "B²": z["B"] ** 2 - (z["B"] ** 2).mean(), "A × B": z["A"] * z["B"]}
    full = sm.OLS(df["Y"], sm.add_constant(pd.DataFrame(cols))).fit()
    assert r.r2 == pytest.approx(full.rsquared)
    got = r.terms.set_index("項目")
    for term in cols:
        reduced = sm.OLS(df["Y"], sm.add_constant(pd.DataFrame({k: v for k, v in cols.items() if k != term}))).fit()
        assert got.loc[term, "ΔR²（獨有貢獻）"] == pytest.approx(full.rsquared - reduced.rsquared, rel=1e-8, abs=1e-12)
        assert got.loc[term, "估計值（Y 單位／1 SD）"] == pytest.approx(full.params[term], rel=1e-8, abs=1e-10)
        assert got.loc[term, "標準誤"] == pytest.approx(full.bse[term], rel=1e-8)


def test_nested_model_f_change_matches_statsmodels():
    df, schema = make(seed=4, noise=60.0)
    r = ts.screen(df, schema, "Y", ["A", "B", "C"])
    m0 = smf.ols("Y ~ A + B + C", df).fit()
    m1 = smf.ols("Y ~ A + B + C + I(A**2) + I(B**2) + I(C**2)", df).fit()
    m2 = smf.ols("Y ~ A + B + C + I(A**2) + I(B**2) + I(C**2) + A:B + A:C + B:C", df).fit()
    f1, p1, _ = m1.compare_f_test(m0)
    f2, p2, _ = m2.compare_f_test(m1)
    rows = r.models
    assert list(rows["模型"]) == ["線性（只有主效應）", "＋二次項", "＋二次項＋交互作用"]
    assert list(rows["項數"]) == [3, 6, 9]
    assert rows.loc[1, "新增項的 F"] == pytest.approx(f1, rel=1e-8) and rows.loc[1, "新增項的 P 值"] == pytest.approx(p1, rel=1e-6)
    assert rows.loc[2, "新增項的 F"] == pytest.approx(f2, rel=1e-8) and rows.loc[2, "新增項的 P 值"] == pytest.approx(p2, rel=1e-6)
    for i, m in enumerate((m0, m1, m2)):
        assert rows.loc[i, "R²"] == pytest.approx(m.rsquared) and rows.loc[i, "Adjusted R²"] == pytest.approx(m.rsquared_adj)
        assert rows.loc[i, "RMSE"] == pytest.approx(math.sqrt(m.mse_resid))
    assert math.isnan(rows.loc[0, "新增項的 F"])


def test_only_squares_or_only_interactions_stage_names():
    df, schema = make(seed=5)
    only_sq = ts.screen(df, schema, "Y", ["A", "B"], squares=True, interactions=False)
    assert list(only_sq.models["模型"]) == ["線性（只有主效應）", "＋二次項"]
    only_int = ts.screen(df, schema, "Y", ["A", "B"], squares=False, interactions=True)
    assert list(only_int.models["模型"]) == ["線性（只有主效應）", "＋交互作用"]
    main_only = ts.screen(df, schema, "Y", ["A", "B"], squares=False, interactions=False)
    assert len(main_only.models) == 1 and set(main_only.terms["類型"]) == {"主效應"}


def test_main_effects_only_model_equals_plain_ols():
    """沒有二次項與交互作用時，標準化後的主效應 t、P 與一般線性迴歸相同。"""
    df, schema = make(seed=6, noise=50.0)
    r = ts.screen(df, schema, "Y", ["A", "B"], squares=False, interactions=False)
    ref = smf.ols("Y ~ A + B", df).fit()
    got = r.terms.set_index("項目")
    for name in ("A", "B"):
        assert got.loc[name, "t"] == pytest.approx(ref.tvalues[name]) and got.loc[name, "P 值"] == pytest.approx(ref.pvalues[name])
        assert got.loc[name, "估計值（Y 單位／1 SD）"] == pytest.approx(ref.params[name] * df[name].std(ddof=1))


# ------------------------------------------------------------------ 已知答案：精確還原
def test_noiseless_exact_recovery_of_coefficients():
    rng = np.random.default_rng(7)
    n = 80
    df = pd.DataFrame({"X": rng.uniform(-5, 5, n), "W": rng.uniform(1, 9, n)})
    df["Y"] = 4 - 3 * df["X"] + 0.75 * df["X"] ** 2 + 2 * df["W"] + 0.4 * df["X"] * df["W"] + rng.normal(0, 1e-7, n)
    schema = {c: {"dtype": "Float", "role": "Numeric"} for c in df.columns}
    df2 = pd.DataFrame({"X": df["X"]})
    df2["Y"] = 4 - 3 * df2["X"] + 0.75 * df2["X"] ** 2
    q = ts.quadratic_detail(df2, schema, "Y", "X")
    assert q.coef_quad == pytest.approx(0.75, rel=1e-9)
    assert q.r2_quad == pytest.approx(1.0)
    assert q.vertex == pytest.approx(3 / (2 * 0.75), abs=1e-9)  # 極值 x* = −b/(2c) = 2
    assert q.shape.startswith("開口向上")
    df3 = df[["X", "W"]].copy()
    df3["Y"] = 1 + 2 * df3["X"] - 1 * df3["W"] + 0.4 * df3["X"] * df3["W"]
    i = ts.interaction_detail(df3, schema, "Y", "X", "W")
    assert i.coef_interaction == pytest.approx(0.4, rel=1e-9)
    # Xi 的斜率 = 2 + 0.4·W，在 W = 平均 − 1 SD、平均、平均 + 1 SD 三個水準
    w, sd = df3["W"].mean(), df3["W"].std(ddof=1)
    assert list(i.slopes.iloc[:, 2]) == pytest.approx([2 + 0.4 * (w - sd), 2 + 0.4 * w, 2 + 0.4 * (w + sd)], rel=1e-9)


def test_pure_noise_has_nominal_false_positive_rate():
    """Y 與 X 完全無關：二次項／交互作用的 P 值應近似均勻，α = 0.05 的誤報率約 5%。"""
    rng = np.random.default_rng(8)
    hits = total = 0
    for _ in range(300):
        df = pd.DataFrame(rng.normal(size=(60, 4)), columns=["A", "B", "C", "Y"])
        schema = {c: {"dtype": "Float", "role": "Numeric"} for c in df.columns}
        t = ts.screen(df, schema, "Y", ["A", "B", "C"]).terms
        second = t[t["類型"] != "主效應"]
        hits += int((second["P 值"] < 0.05).sum())
        total += len(second)
    assert 0.03 < hits / total < 0.075  # 期望 0.05，標準誤約 0.005


def test_unrelated_column_is_not_significant_in_planted_data():
    df, schema = make(seed=9, noise=2.0)
    got = ts.screen(df, schema, "Y", ["A", "B", "C"]).terms.set_index("項目")
    assert got.loc["A²", "P 值"] < 1e-10 and got.loc["A × B", "P 值"] < 1e-10
    for name in ("C", "C²", "B²", "A × C", "B × C"):
        assert got.loc[name, "P 值"] > 0.01, name


# ------------------------------------------------------------------ 單項詳細檢視 vs statsmodels
def test_quadratic_detail_matches_statsmodels():
    rng = np.random.default_rng(10)
    x = rng.uniform(100, 300, 90)
    df = pd.DataFrame({"X": x, "Y": 50 + 0.8 * x - 0.0025 * x**2 + rng.normal(0, 3, 90)})
    schema = {c: {"dtype": "Float", "role": "Numeric"} for c in df.columns}
    q = ts.quadratic_detail(df, schema, "Y", "X")
    lin = smf.ols("Y ~ X", df).fit()
    quad = smf.ols("Y ~ X + I(X**2)", df).fit()
    assert q.p_quad == pytest.approx(quad.pvalues["I(X ** 2)"], rel=1e-6)
    assert q.coef_quad == pytest.approx(quad.params["I(X ** 2)"], rel=1e-8)
    assert q.r2_linear == pytest.approx(lin.rsquared) and q.r2_quad == pytest.approx(quad.rsquared)
    assert q.delta_r2 == pytest.approx(quad.rsquared - lin.rsquared)
    vertex = -quad.params["X"] / (2 * quad.params["I(X ** 2)"])
    assert 100 <= vertex <= 300 and q.vertex == pytest.approx(vertex, rel=1e-8)
    assert q.shape.startswith("開口向下")
    # 曲線與直線在格點上的數值也要與 statsmodels 的預測一致
    assert np.allclose(q.quad_fit, quad.predict(pd.DataFrame({"X": q.grid})))
    assert np.allclose(q.linear_fit, lin.predict(pd.DataFrame({"X": q.grid})))


def test_quadratic_vertex_is_omitted_outside_data_range():
    x = np.linspace(0, 10, 40)
    df = pd.DataFrame({"X": x, "Y": (x - 50) ** 2 / 10})  # 極值在 x=50，資料範圍外
    schema = {c: {"dtype": "Float", "role": "Numeric"} for c in df.columns}
    assert ts.quadratic_detail(df, schema, "Y", "X").vertex is None


def test_interaction_detail_slopes_match_statsmodels():
    df, schema = make(seed=11, noise=25.0)
    d = ts.interaction_detail(df, schema, "Y", "A", "B")
    fit = smf.ols("Y ~ A * B", df).fit()
    assert d.p_interaction == pytest.approx(fit.pvalues["A:B"], rel=1e-6)
    assert d.coef_interaction == pytest.approx(fit.params["A:B"], rel=1e-8)
    mb, sb = df["B"].mean(), df["B"].std(ddof=1)
    for row, level in zip(d.slopes.itertuples(index=False), (mb - sb, mb, mb + sb)):
        slope = fit.params["A"] + fit.params["A:B"] * level  # Xi 在該 Xj 水準的斜率
        contrast = np.zeros(len(fit.params))
        contrast[list(fit.params.index).index("A")] = 1
        contrast[list(fit.params.index).index("A:B")] = level
        test = fit.t_test(contrast)
        assert row[1] == pytest.approx(level)
        assert row[2] == pytest.approx(slope, rel=1e-8)
        assert row[3] == pytest.approx(float(test.sd[0, 0]), rel=1e-6)
        assert row[4] == pytest.approx(float(test.pvalue), rel=1e-5, abs=1e-12)
    nested = smf.ols("Y ~ A + B", df).fit()
    assert d.delta_r2 == pytest.approx(fit.rsquared - nested.rsquared)


# ------------------------------------------------------------------ 缺失值與錯誤
def test_rows_with_missing_values_are_dropped_with_note():
    df, schema = make(n=100, seed=12)
    df.loc[[3, 7, 11], "A"] = np.nan
    df.loc[20, "Y"] = np.nan
    r = ts.screen(df, schema, "Y", ["A", "B"])
    assert r.n == 96 and any("4 列" in n for n in r.notes)
    ref = smf.ols("Y ~ A + B + I(A**2) + I(B**2) + A:B", df.dropna(subset=["A", "B", "Y"])).fit()
    assert r.terms.set_index("項目").loc["A × B", "P 值"] == pytest.approx(ref.pvalues["A:B"], rel=1e-5, abs=1e-12)


def test_error_cases():
    df, schema = make(seed=13)
    with pytest.raises(ts.ScreenError, match="至少選擇 1 個"):
        ts.screen(df, schema, "Y", [])
    with pytest.raises(ts.ScreenError, match="重複選取"):
        ts.screen(df, schema, "Y", ["A", "A"])
    with pytest.raises(ts.ScreenError, match="不能同時是 X"):
        ts.screen(df, schema, "Y", ["A", "Y"])
    with pytest.raises(ts.ScreenError, match="找不到欄位"):
        ts.screen(df, schema, "Y", ["Nope"])
    with pytest.raises(ts.ScreenError, match="Y 必須是 Numeric"):
        schema2 = {**schema, "Y": {"dtype": "String", "role": "Categorical"}}
        ts.screen(df, schema2, "Y", ["A"])
    with pytest.raises(ts.ScreenError, match="X 必須是 Numeric"):
        schema3 = {**schema, "A": {"dtype": "String", "role": "Identifier"}}
        ts.screen(df, schema3, "Y", ["A"])


def test_too_many_x_too_few_rows_and_constant_x():
    rng = np.random.default_rng(14)
    wide = pd.DataFrame(rng.normal(size=(200, 10)), columns=[f"X{i}" for i in range(9)] + ["Y"])
    schema = {c: {"dtype": "Float", "role": "Numeric"} for c in wide.columns}
    with pytest.raises(ts.ScreenError, match=f"最多 {ts.MAX_X} 個"):
        ts.screen(wide, schema, "Y", [f"X{i}" for i in range(9)])
    ts.screen(wide, schema, "Y", [f"X{i}" for i in range(8)])  # 剛好 8 個可以
    small = wide.head(14)  # 3 個 X → 9 項，至少需要 9 + 5 + 1 = 15 筆
    with pytest.raises(ts.ScreenError, match="至少需要"):
        ts.screen(small, schema, "Y", ["X0", "X1", "X2"])
    const = wide.copy()
    const["X0"] = 3.0
    with pytest.raises(ts.ScreenError, match="全部相同"):
        ts.screen(const, schema, "Y", ["X0", "X1"])


def test_perfectly_collinear_x_is_reported():
    df, schema = make(seed=15)
    df["D"] = 2 * df["A"] + 1  # 與 A 完全共線
    schema["D"] = {"dtype": "Float", "role": "Numeric"}
    with pytest.raises(ts.ScreenError, match="共線"):
        ts.screen(df, schema, "Y", ["A", "D"])


def test_constant_y_and_detail_error_cases():
    df, schema = make(seed=16)
    df["Y"] = 5.0
    with pytest.raises(ts.ScreenError, match="全部相同"):
        ts.screen(df, schema, "Y", ["A", "B"])
    with pytest.raises(ts.ScreenError, match="不能是同一欄"):
        ts.interaction_detail(df, schema, "Y", "A", "A")
    with pytest.raises(ts.ScreenError, match="太少"):
        ts.quadratic_detail(df.head(5), schema, "Y", "A")
    with pytest.raises(ts.ScreenError, match="太少"):
        ts.interaction_detail(df.head(8), schema, "Y", "A", "B")


def test_high_vif_note_appears_for_nearly_collinear_inputs():
    rng = np.random.default_rng(17)
    a = rng.normal(size=100)
    df = pd.DataFrame({"A": a, "B": a + rng.normal(0, 0.02, 100), "Y": rng.normal(size=100)})
    schema = {c: {"dtype": "Float", "role": "Numeric"} for c in df.columns}
    assert any("VIF" in n for n in ts.screen(df, schema, "Y", ["A", "B"]).notes)


# ------------------------------------------------------------------ 白話解釋
def test_interpretation_flags_second_order_terms_and_denies_causation():
    df, schema = make(seed=18, noise=2.0)
    text = " ".join(ts.interpret_terms(ts.screen(df, schema, "Y", ["A", "B"])))
    assert "A²" in text and "A × B" in text and "值得放進正式模型" in text
    assert "不代表因果" in text and "殘差診斷" in text


def test_interpretation_when_nothing_is_significant():
    rng = np.random.default_rng(19)
    df = pd.DataFrame(rng.normal(size=(80, 3)), columns=["A", "B", "Y"])
    schema = {c: {"dtype": "Float", "role": "Numeric"} for c in df.columns}
    r = ts.screen(df, schema, "Y", ["A", "B"])
    if (r.terms[r.terms["類型"] != "主效應"]["P 值"] >= 0.05).all():
        assert "沒有二次項或交互作用顯著" in " ".join(ts.interpret_terms(r))


# ------------------------------------------------------------------ 示範資料（埋入已知效應）
def test_demo_data_recovers_planted_effects(demo):
    """simulated_effects_demo.csv 的真值：Gas Flow² 係數 −0.12、HF×LF 係數 0.006、C 腔體×RCP_HT +15、Pressure 無影響。"""
    df, schema = demo
    r = ts.screen(df, schema, "Avg Thickness", ["HF Power", "LF Power", "Gas Flow", "Pressure"])
    got = r.terms.set_index("項目")
    assert got.loc["Gas Flow²", "t"] == pytest.approx(-16.80, abs=0.05) and got.loc["Gas Flow²", "P 值"] < 1e-10
    assert got.loc["HF Power × LF Power", "t"] == pytest.approx(3.61, abs=0.05) and got.loc["HF Power × LF Power", "P 值"] < 0.001
    assert got.loc["Pressure", "P 值"] > 0.1
    # 與 statsmodels 在原始單位的完整二次模型比對
    ref = smf.ols("Q('Avg Thickness') ~ Q('HF Power') + Q('LF Power') + Q('Gas Flow') + Q('Pressure')"
                  " + I(Q('Gas Flow')**2) + I(Q('HF Power')**2) + I(Q('LF Power')**2) + I(Q('Pressure')**2)"
                  " + Q('HF Power'):Q('LF Power') + Q('HF Power'):Q('Gas Flow') + Q('HF Power'):Q('Pressure')"
                  " + Q('LF Power'):Q('Gas Flow') + Q('LF Power'):Q('Pressure') + Q('Gas Flow'):Q('Pressure')", df).fit()
    assert got.loc["Gas Flow²", "t"] == pytest.approx(ref.tvalues["I(Q('Gas Flow') ** 2)"], rel=1e-6)
    assert got.loc["HF Power × LF Power", "t"] == pytest.approx(ref.tvalues["Q('HF Power'):Q('LF Power')"], rel=1e-6)
    # 還原程度以標準誤衡量：完整模型的估計值與埋入的真值相差不超過 3 個標準誤
    gas_sq, hf_lf = "I(Q('Gas Flow') ** 2)", "Q('HF Power'):Q('LF Power')"
    assert abs(ref.params[gas_sq] - (-0.12)) < 3 * ref.bse[gas_sq]
    assert abs(ref.params[hf_lf] - 0.006) < 3 * ref.bse[hf_lf]
    q = ts.quadratic_detail(df, schema, "Avg Thickness", "Gas Flow")  # 只放 Gas Flow 的簡化模型，雜訊較大，但方向與位置要對
    assert -0.16 < q.coef_quad < -0.07 and q.shape.startswith("開口向下")
    assert q.vertex == pytest.approx(200, abs=4)  # 真值：Gas Flow = 200 時最高
    i = ts.interaction_detail(df, schema, "Avg Thickness", "HF Power", "LF Power")
    assert i.coef_interaction == pytest.approx(0.006, abs=0.0035)
    assert list(i.slopes.iloc[:, 2]) == sorted(i.slopes.iloc[:, 2])  # HF 的斜率隨 LF 變大而增加


def test_demo_data_chamber_recipe_interaction(demo):
    df, schema = demo
    r = ge.two_way(df, schema, "Avg Thickness", "Chamber", "Recipe")
    t = r.anova.set_index("來源")
    assert t.loc["Chamber × Recipe", "P 值"] < 5e-4
    assert r.means.loc["C", "RCP_HT"] == pytest.approx(1007.20, abs=0.01)
    assert r.means.loc["C", "RCP_STD"] == pytest.approx(986.34, abs=0.01)
    ref = sm.stats.anova_lm(smf.ols("Q('Avg Thickness') ~ C(Chamber) * C(Recipe)", df).fit(), typ=2)
    assert t.loc["Chamber × Recipe", "P 值"] == pytest.approx(ref.loc["C(Chamber):C(Recipe)", "PR(>F)"], rel=1e-6)
    # 單看 Chamber 的一因子結果不顯著——這正是要看兩因子結果的原因
    assert ge.analyze_factor(df, schema, "Avg Thickness", "Chamber").p > 0.05


def test_demo_data_lot_and_wafer_ids_do_not_look_important(demo):
    df, schema = demo
    s = ge.screen_factors(df, schema, "Avg Thickness", factors=["Lot ID", "Wafer ID"])
    assert (s.table["ω²"] < 0.02).all()
    assert (s.table["校正 P（Bonferroni）"] > 0.05).all()


# ------------------------------------------------------------------ 圖表
def render(fig, width=800, height=520):
    try:
        png = fig.to_image(format="png", width=width, height=height)
    except Exception:  # 沒有 Chrome 時略過，結構測試已涵蓋
        pytest.skip("kaleido 無法使用")
    from PIL import Image

    return np.asarray(Image.open(BytesIO(png)).convert("RGB")).astype(int)


def all_figures(demo, mode, transparent):
    df, schema = demo
    s = ge.screen_factors(df, schema, "Avg Thickness")
    two = ge.two_way(df, schema, "Avg Thickness", "Chamber", "Recipe")
    terms = ts.screen(df, schema, "Avg Thickness", ["HF Power", "LF Power", "Gas Flow"])
    return {
        "effect_size": fig_lib.effect_size_figure(s.table, "Avg Thickness", mode, transparent),
        "group": fig_lib.group_figure(s.effects["Chamber"], mode, transparent),
        "cell_mean": fig_lib.cell_mean_figure(two, mode, transparent),
        "pareto": fig_lib.term_pareto_figure(terms, 0.05, mode, transparent),
        "quadratic": fig_lib.quadratic_figure(ts.quadratic_detail(df, schema, "Avg Thickness", "Gas Flow"), mode, transparent),
        "interaction": fig_lib.interaction_figure(ts.interaction_detail(df, schema, "Avg Thickness", "HF Power", "LF Power"), mode, transparent),
    }


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_all_six_figures_build_and_have_data(demo, mode):
    figs = all_figures(demo, mode, True)
    assert len(figs) == 6
    for name, fig in figs.items():
        assert len(fig.data) >= 1, name
        assert fig.layout.title.text, name
        assert fig.layout.paper_bgcolor == "rgba(0,0,0,0)", name


def test_quadratic_and_interaction_figure_contents(demo):
    figs = all_figures(demo, "light", False)
    q = figs["quadratic"]
    names = [t.name for t in q.data]
    assert "資料" in names and any(n and n.startswith("直線") for n in names) and any(n and n.startswith("二次曲線") for n in names)
    inter = figs["interaction"]
    assert sum(1 for t in inter.data if t.mode == "lines") == 3 and sum(1 for t in inter.data if t.mode == "markers") == 3
    pareto = figs["pareto"]
    assert list(pareto.data[0].y)[0] == "HF Power"  # |t| 最大的項目排在最上面


@pytest.mark.parametrize("mode,transparent", [("light", False), ("dark", False), ("light", True)])
def test_all_six_figures_render_non_blank(demo, mode, transparent):
    """真的用 Plotly.js 畫成 PNG（kaleido）：畫面不能是空白，且不透明主題的背景色要符合主題。"""
    for name, fig in all_figures(demo, mode, transparent).items():
        image = render(fig)
        assert image.shape[0] == 520 and image.shape[1] == 800, name
        distinct = len({tuple(p) for p in image.reshape(-1, 3)[::37]})
        assert distinct > 8, f"{name} 畫面幾乎沒有內容"
        if not transparent:
            corner = image[5, 5]
            expected = 0x1B if mode == "dark" else 0xFF
            assert abs(int(corner[0]) - expected) < 40, (name, corner)  # 深色背景暗、淺色背景亮


def test_effect_size_figure_marks_significant_bars_differently(demo):
    df, schema = demo
    s = ge.screen_factors(df, schema, "Avg Thickness")
    fig = fig_lib.effect_size_figure(s.table, "Avg Thickness", "light", False)
    colors = list(fig.data[0].marker.color)
    flags = list(s.table.filter(like="顯著").iloc[:, 0] == "是")
    assert len(set(colors)) == (2 if any(flags) and not all(flags) else 1)
    assert [c == colors[flags.index(True)] for c in colors] == flags if any(flags) else True


def test_cell_mean_annotations_sit_on_the_right_cells_even_for_numeric_looking_levels(demo):
    """Wafer ID 的水準是 "01"、"02"…：標註若用名稱定位，Plotly 會把它當數字而整排位移一列（曾經發生）。"""
    df, schema = demo
    for a in ("Wafer ID", "Chamber"):
        result = ge.two_way(df, schema, "Avg Thickness", a, "Recipe")
        fig = fig_lib.cell_mean_figure(result, "light", False)
        means = result.means.to_numpy(float)
        counts = result.counts.to_numpy()
        seen = set()
        for note in fig.layout.annotations:
            i, j = note.y, note.x
            assert isinstance(i, (int, np.integer)) and isinstance(j, (int, np.integer))
            assert note.text.startswith(f"{means[i, j]:.6g}") and f"n={counts[i, j]}" in note.text
            seen.add((i, j))
        assert len(seen) == int(np.isfinite(means).sum())  # 每個有資料的格子恰好一個標註


def test_cell_mean_figure_is_tall_enough_for_many_levels(demo):
    df, schema = demo
    many = fig_lib.cell_mean_figure(ge.two_way(df, schema, "Avg Thickness", "Wafer ID", "Recipe"), "light", False)
    assert many.layout.height >= 110 + 25 * 25  # 25 列、每列至少 25px
    assert "<br>" not in many.layout.annotations[0].text  # 列數多時改單行
    few = fig_lib.cell_mean_figure(ge.two_way(df, schema, "Avg Thickness", "Chamber", "Recipe"), "light", False)
    assert "<br>" in few.layout.annotations[0].text
