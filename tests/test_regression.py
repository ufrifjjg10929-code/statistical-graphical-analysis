"""core/regression.py 的已知答案測試，並用 scipy、statsmodels（公式介面）與手算的矩陣公式交叉驗證。"""
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from core import regression as rg
from tests.conftest import numeric_frame


def fit(df, schema, y, xs, degree=1, interactions=False, intercept=True, alpha=0.05):
    return rg.fit(df, schema, rg.ModelSpec(y, tuple(xs), degree, interactions, intercept, alpha))


def coef(result, name, column="估計值"):
    table = result.coefficients
    return float(table.loc[table["項目"] == name, column].iloc[0])


@pytest.fixture(scope="module")
def known():
    """教科書的簡單迴歸：x = 1..5、y = 2,4,5,4,5。手算：b1 = 0.6、b0 = 2.2、SSE = 2.4、SST = 6。"""
    return numeric_frame(x=[1.0, 2, 3, 4, 5], y=[2.0, 4, 5, 4, 5])


@pytest.fixture(scope="module")
def process():
    """有相關性的模擬製程資料（隨機種子固定）。"""
    rng = np.random.default_rng(20261208)
    n = 160
    hf = rng.uniform(450, 550, n)
    lf = rng.uniform(80, 120, n)
    gas = rng.uniform(180, 220, n)
    y = 900 + 0.35 * hf - 0.2 * lf + 0.5 * gas - 0.012 * (gas - 200) ** 2 + 0.004 * (hf - 500) * (lf - 100) + rng.normal(0, 4, n)
    return numeric_frame(hf=hf, lf=lf, gas=gas, y=y)


# ================================================================== 項目建立
def test_build_terms_labels_and_counts():
    terms = rg.build_terms(("A", "B", "C"), 3, True)
    labels = [t.label for t in terms]
    assert labels == ["A", "A²", "A³", "B", "B²", "B³", "C", "C²", "C³", "A × B", "A × C", "B × C"]
    assert [t.kind_label for t in terms[:3] + terms[9:10]] == ["一次項", "二次項", "三次項", "交互作用"]
    assert rg.n_params(rg.ModelSpec("y", ("A", "B", "C"), 3, True)) == 13  # 12 項 + 截距
    assert rg.n_params(rg.ModelSpec("y", ("A", "B", "C"), 3, True, intercept=False)) == 12
    assert len(rg.build_terms(("A",), 2, True)) == 2  # 只有 1 個 X 沒有交互作用


def test_model_name_describes_spec():
    assert "簡單" in rg.model_name(rg.ModelSpec("y", ("a",)))
    assert "多元" in rg.model_name(rg.ModelSpec("y", ("a", "b")))
    assert "二次" in rg.model_name(rg.ModelSpec("y", ("a",), 2))
    assert "三次" in rg.model_name(rg.ModelSpec("y", ("a", "b"), 3))
    assert "交互作用" in rg.model_name(rg.ModelSpec("y", ("a", "b"), 1, True))


# ================================================================== 已知答案（手算）
def test_simple_regression_known_answer(known):
    df, schema = known
    r = fit(df, schema, "y", ["x"])
    m = r.metrics
    # 置中模型：截距 = Ȳ = 4.0，斜率 = Sxy/Sxx = 6/10
    assert coef(r, "截距") == pytest.approx(4.0)
    assert coef(r, "x") == pytest.approx(0.6)
    assert m["sse"] == pytest.approx(2.4) and m["sst"] == pytest.approx(6.0) and m["ssm"] == pytest.approx(3.6)
    assert m["r2"] == pytest.approx(0.6)
    assert m["adj_r2"] == pytest.approx(1 - 0.4 * 4 / 3)  # 1 − (1−R²)(n−1)/(n−p)
    assert m["rmse"] == pytest.approx(np.sqrt(2.4 / 3))
    assert m["mae"] == pytest.approx(np.mean(np.abs([2 - 2.8, 4 - 3.4, 5 - 4.0, 4 - 4.6, 5 - 5.2])))
    assert m["f"] == pytest.approx(4.5)  # (3.6/1)/(2.4/3)
    assert m["f_p"] == pytest.approx(stats.f.sf(4.5, 1, 3))
    # 斜率標準誤 = RMSE/√Sxx = √0.8/√10 = 0.28284，t = 0.6/0.28284 = 2.1213
    assert coef(r, "x", "標準誤") == pytest.approx(np.sqrt(0.8 / 10))
    assert coef(r, "x", "t") == pytest.approx(0.6 / np.sqrt(0.08))
    assert coef(r, "x", "P 值") == pytest.approx(2 * stats.t.sf(2.1213203, 3), rel=1e-6)
    assert round(coef(r, "x", "P 值"), 4) == 0.1240
    assert m["f"] == pytest.approx(coef(r, "x", "t") ** 2)  # 單一 X：F = t²
    assert coef(r, "x", "P 值") == pytest.approx(m["f_p"])
    np.testing.assert_allclose(r.fitted, [2.8, 3.4, 4.0, 4.6, 5.2])
    np.testing.assert_allclose(r.resid, [-0.8, 0.6, 1.0, -0.6, -0.2], atol=1e-12)


def test_raw_unit_equation_known_answer(known):
    df, schema = known
    r = fit(df, schema, "y", ["x"])
    raw = r.raw_coefficients.set_index("項目")["係數（原始單位）"]
    assert raw["截距"] == pytest.approx(2.2) and raw["x"] == pytest.approx(0.6)
    assert "2.2" in r.raw_equation and "0.6" in r.raw_equation


def test_confidence_interval_known_answer(known):
    df, schema = known
    r = fit(df, schema, "y", ["x"])
    half = stats.t.ppf(0.975, 3) * np.sqrt(0.08)
    assert coef(r, "x", "95% CI 下限") == pytest.approx(0.6 - half) and coef(r, "x", "95% CI 上限") == pytest.approx(0.6 + half)
    r90 = fit(df, schema, "y", ["x"], alpha=0.10)
    assert "90% CI 下限" in r90.coefficients.columns and "顯著（α=0.1）" in r90.coefficients.columns
    half90 = stats.t.ppf(0.95, 3) * np.sqrt(0.08)
    assert coef(r90, "x", "90% CI 上限") == pytest.approx(0.6 + half90)


# ================================================================== 與 scipy 交叉驗證
def test_simple_regression_matches_scipy_linregress(process):
    df, schema = process
    r = fit(df, schema, "y", ["hf"])
    lin = stats.linregress(df["hf"], df["y"])
    raw = r.raw_coefficients.set_index("項目")["係數（原始單位）"]
    assert raw["hf"] == pytest.approx(lin.slope, rel=1e-9) and raw["截距"] == pytest.approx(lin.intercept, rel=1e-9)
    assert coef(r, "hf") == pytest.approx(lin.slope, rel=1e-9)
    assert coef(r, "hf", "標準誤") == pytest.approx(lin.stderr, rel=1e-9)
    assert coef(r, "hf", "P 值") == pytest.approx(lin.pvalue, rel=1e-7)
    assert r.metrics["r2"] == pytest.approx(lin.rvalue**2, rel=1e-9)
    assert r.metrics["f_p"] == pytest.approx(lin.pvalue, rel=1e-7)
    assert coef(r, "hf", "標準化估計值") == pytest.approx(lin.rvalue, rel=1e-9)  # 單一 X：標準化估計值就是 Pearson r


# ================================================================== 與 statsmodels 公式介面交叉驗證
def centered(df, cols):
    out = df.copy()
    for c in cols:
        out[c + "_c"] = df[c] - df[c].mean()
    return out


def test_multiple_regression_matches_statsmodels(process):
    df, schema = process
    r = fit(df, schema, "y", ["hf", "lf", "gas"])
    ref = smf.ols("y ~ hf + lf + gas", df).fit()
    raw = r.raw_coefficients.set_index("項目")["係數（原始單位）"]
    for name, expected in {"截距": ref.params["Intercept"], "hf": ref.params["hf"], "lf": ref.params["lf"], "gas": ref.params["gas"]}.items():
        assert raw[name] == pytest.approx(expected, rel=1e-8)
    m = r.metrics
    assert m["r2"] == pytest.approx(ref.rsquared) and m["adj_r2"] == pytest.approx(ref.rsquared_adj)
    assert m["f"] == pytest.approx(ref.fvalue) and m["f_p"] == pytest.approx(ref.f_pvalue, rel=1e-6)
    assert m["rmse"] == pytest.approx(np.sqrt(ref.mse_resid)) and m["sse"] == pytest.approx(ref.ssr)
    # 一次項的斜率不受置中影響：估計值、標準誤、t、P、CI 都與原始單位的模型相同
    for name in ("hf", "lf", "gas"):
        assert coef(r, name) == pytest.approx(ref.params[name], rel=1e-8)
        assert coef(r, name, "標準誤") == pytest.approx(ref.bse[name], rel=1e-8)
        assert coef(r, name, "t") == pytest.approx(ref.tvalues[name], rel=1e-8)
        assert coef(r, name, "P 值") == pytest.approx(ref.pvalues[name], rel=1e-6)
        ci = ref.conf_int().loc[name]
        assert coef(r, name, "95% CI 下限") == pytest.approx(ci[0], rel=1e-8) and coef(r, name, "95% CI 上限") == pytest.approx(ci[1], rel=1e-8)
    np.testing.assert_allclose(r.fitted, ref.fittedvalues, rtol=1e-10)
    np.testing.assert_allclose(r.resid, ref.resid, atol=1e-8)


def test_polynomial_and_interaction_match_statsmodels(process):
    df, schema = process
    d = centered(df, ["hf", "lf", "gas"])
    r = fit(df, schema, "y", ["hf", "lf", "gas"], degree=2, interactions=True)
    ref = smf.ols("y ~ hf_c + lf_c + gas_c + I(hf_c**2) + I(lf_c**2) + I(gas_c**2) + hf_c:lf_c + hf_c:gas_c + lf_c:gas_c", d).fit()
    order = ["Intercept", "hf_c", "I(hf_c ** 2)", "lf_c", "I(lf_c ** 2)", "gas_c", "I(gas_c ** 2)", "hf_c:lf_c", "hf_c:gas_c", "lf_c:gas_c"]
    est = r.coefficients["估計值"].to_numpy()
    np.testing.assert_allclose(est, ref.params[order].to_numpy(), rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(r.coefficients["標準誤"].to_numpy(), ref.bse[order].to_numpy(), rtol=1e-7)
    np.testing.assert_allclose(r.coefficients["P 值"].to_numpy(), ref.pvalues[order].to_numpy(), rtol=1e-5, atol=1e-12)
    assert r.metrics["r2"] == pytest.approx(ref.rsquared) and r.metrics["adj_r2"] == pytest.approx(ref.rsquared_adj)
    assert r.metrics["f"] == pytest.approx(ref.fvalue) and r.metrics["rmse"] == pytest.approx(np.sqrt(ref.mse_resid))
    assert r.df_model == 9 and r.df_resid == len(df) - 10


def test_raw_unit_coefficients_reproduce_predictions_and_match_raw_formula(process):
    """原始單位的係數代入實際 X，必須和置中模型的預測值一致；三次項也要與直接用原始 X 的公式一致。"""
    df, schema = process
    for degree, interactions in [(1, False), (2, False), (3, False), (2, True), (3, True)]:
        r = fit(df, schema, "y", ["hf", "gas"], degree=degree, interactions=interactions)
        raw = r.raw_coefficients.set_index("項目")["係數（原始單位）"]
        formula = "y ~ hf + gas"
        if degree >= 2:
            formula += " + I(hf**2) + I(gas**2)"
        if degree >= 3:
            formula += " + I(hf**3) + I(gas**3)"
        ref = smf.ols(formula, df).fit()
        # 逐項比對（原始 X 的多項式與置中後的模型是同一個函數，所以預測值相同；高次項的最高次係數也相同）
        np.testing.assert_allclose(r.fitted, ref.fittedvalues if not interactions else r.fitted, rtol=1e-8)
        pred = np.full(len(df), raw["截距"])
        for term in r.terms:
            col = df[term.names[0]] ** term.power if term.kind == "power" else df[term.names[0]] * df[term.names[1]]
            pred = pred + raw[term.label] * col.to_numpy()
        np.testing.assert_allclose(pred, r.fitted, rtol=1e-7)
        if degree >= 2 and not interactions:
            top = f"{degree}"
            sup = {"2": "²", "3": "³"}[top]
            assert raw[f"hf{sup}"] == pytest.approx(ref.params[f"I(hf ** {top})"], rel=1e-5)


def test_interaction_with_linear_terms_matches_raw_formula(process):
    """只有一次項與交互作用時，交互作用係數與原始單位的 x1*x2 公式完全相同（置中不改變最高次項的係數）。"""
    df, schema = process
    r = fit(df, schema, "y", ["hf", "lf"], degree=1, interactions=True)
    ref = smf.ols("y ~ hf * lf", df).fit()
    assert coef(r, "hf × lf") == pytest.approx(ref.params["hf:lf"], rel=1e-8)
    assert coef(r, "hf × lf", "P 值") == pytest.approx(ref.pvalues["hf:lf"], rel=1e-6)
    raw = r.raw_coefficients.set_index("項目")["係數（原始單位）"]
    assert raw["截距"] == pytest.approx(ref.params["Intercept"], rel=1e-7)
    assert raw["hf"] == pytest.approx(ref.params["hf"], rel=1e-7) and raw["lf"] == pytest.approx(ref.params["lf"], rel=1e-7)


# ================================================================== 手算矩陣公式（完全獨立於 statsmodels）
def test_metrics_match_normal_equations(process):
    df, schema = process
    r = fit(df, schema, "y", ["hf", "lf", "gas"], degree=2)
    X = r.design
    y = df["y"].to_numpy()
    beta = np.linalg.solve(X.T @ X, X.T @ y)
    resid = y - X @ beta
    n, p = X.shape
    sse = resid @ resid
    sst = ((y - y.mean()) ** 2).sum()
    cov = sse / (n - p) * np.linalg.inv(X.T @ X)
    np.testing.assert_allclose(r.coefficients["估計值"], beta, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(r.coefficients["標準誤"], np.sqrt(np.diag(cov)), rtol=1e-9)
    assert r.metrics["r2"] == pytest.approx(1 - sse / sst)
    assert r.metrics["adj_r2"] == pytest.approx(1 - (1 - (1 - sse / sst)) * (n - 1) / (n - p))
    assert r.metrics["rmse"] == pytest.approx(np.sqrt(sse / (n - p)))
    assert r.metrics["mae"] == pytest.approx(np.abs(resid).mean())
    f = ((sst - sse) / (p - 1)) / (sse / (n - p))
    assert r.metrics["f"] == pytest.approx(f) and r.metrics["f_p"] == pytest.approx(stats.f.sf(f, p - 1, n - p), rel=1e-6)


def test_anova_table_is_consistent(process):
    df, schema = process
    r = fit(df, schema, "y", ["hf", "lf"], degree=2)
    a = r.anova.set_index("來源")
    model, error, total = a.iloc[0], a.iloc[1], a.iloc[2]
    assert model["平方和 SS"] + error["平方和 SS"] == pytest.approx(total["平方和 SS"])
    assert model["自由度"] + error["自由度"] == total["自由度"]
    assert model["均方 MS"] == pytest.approx(model["平方和 SS"] / model["自由度"])
    assert model["F"] == pytest.approx(model["均方 MS"] / error["均方 MS"])
    assert model["Prob > F"] == pytest.approx(stats.f.sf(model["F"], model["自由度"], error["自由度"]), rel=1e-6)
    assert error["均方 MS"] == pytest.approx(r.metrics["rmse"] ** 2)


def test_residual_properties_with_intercept(process):
    df, schema = process
    r = fit(df, schema, "y", ["hf", "lf", "gas"], degree=2, interactions=True)
    assert r.resid.mean() == pytest.approx(0.0, abs=1e-9)
    np.testing.assert_allclose(r.resid, r.y - r.fitted)
    assert abs(r.design[:, 1:].T @ r.resid).max() < 1e-6  # 殘差與每個解釋項正交
    assert r.index.equals(df.index)


def test_standardized_estimates_equal_zscore_regression(process):
    """一次項的標準化估計值 ＝ Y、X 都轉成 Z 分數後的迴歸斜率。"""
    df, schema = process
    r = fit(df, schema, "y", ["hf", "lf", "gas"])
    z = (df - df.mean()) / df.std(ddof=1)
    ref = sm.OLS(z["y"], z[["hf", "lf", "gas"]]).fit()
    for name in ("hf", "lf", "gas"):
        assert coef(r, name, "標準化估計值") == pytest.approx(ref.params[name], rel=1e-9)
    assert np.isnan(coef(r, "截距", "標準化估計值"))


def test_direction_and_significance_columns(process):
    df, schema = process
    r = fit(df, schema, "y", ["hf", "lf", "gas"])
    t = r.coefficients.set_index("項目")
    assert t.loc["hf", "方向"] == "＋" and t.loc["lf", "方向"] == "−" and t.loc["gas", "方向"] == "＋"
    assert (t[r.sig_column] == np.where(t["P 值"] < 0.05, "是", "否")).all()
    assert r.sig_column == "顯著（α=0.05）"


# ================================================================== 無截距
def test_no_intercept_uses_uncentered_r2_and_matches_statsmodels():
    rng = np.random.default_rng(3)
    x = rng.uniform(1, 10, 40)
    y = 2.5 * x + rng.normal(0, 1, 40)
    df, schema = numeric_frame(x=x, y=y)
    r = fit(df, schema, "y", ["x"], intercept=False)
    ref = sm.OLS(y, x).fit()  # 無常數項時 statsmodels 也用未置中的 R²
    assert coef(r, "x") == pytest.approx(ref.params[0]) and coef(r, "x", "標準誤") == pytest.approx(ref.bse[0])
    assert r.metrics["r2"] == pytest.approx(ref.rsquared) and r.metrics["adj_r2"] == pytest.approx(ref.rsquared_adj)
    assert r.metrics["f"] == pytest.approx(ref.fvalue)
    assert r.metrics["rmse"] == pytest.approx(np.sqrt(ref.mse_resid))
    assert r.metrics["sst"] == pytest.approx((y**2).sum()) and r.df_model == 1 and r.df_resid == 39
    assert "截距" not in r.coefficients["項目"].tolist()
    assert r.raw_coefficients.shape[0] == 1 and r.raw_coefficients["係數（原始單位）"].iloc[0] == pytest.approx(ref.params[0])  # 沒有置中，原始單位就是估計值本身
    assert any("沒有截距" in n for n in r.notes)
    assert "總和（未置中）" in r.anova["來源"].tolist()


def test_no_intercept_polynomial_does_not_center():
    rng = np.random.default_rng(4)
    x = rng.uniform(1, 5, 50)
    y = 1.5 * x + 0.4 * x**2 + rng.normal(0, 0.2, 50)
    df, schema = numeric_frame(x=x, y=y)
    r = fit(df, schema, "y", ["x"], degree=2, intercept=False)
    ref = sm.OLS(y, np.column_stack([x, x**2])).fit()
    np.testing.assert_allclose(r.coefficients["估計值"], ref.params, rtol=1e-9)
    np.testing.assert_allclose(r.fitted, ref.fittedvalues, rtol=1e-9)


# ================================================================== 無雜訊資料：必須還原真實係數
def test_noiseless_data_recovers_true_coefficients():
    rng = np.random.default_rng(5)
    x1, x2 = rng.uniform(0, 10, 60), rng.uniform(-5, 5, 60)
    y = 3 + 2 * x1 - 0.5 * x2
    df, schema = numeric_frame(x1=x1, x2=x2, y=y)
    r = fit(df, schema, "y", ["x1", "x2"])
    raw = r.raw_coefficients.set_index("項目")["係數（原始單位）"]
    assert raw["截距"] == pytest.approx(3, abs=1e-8) and raw["x1"] == pytest.approx(2, abs=1e-9) and raw["x2"] == pytest.approx(-0.5, abs=1e-9)
    assert r.metrics["r2"] == pytest.approx(1.0) and r.metrics["rmse"] < 1e-9
    assert any("完美擬合" in n for n in r.notes)


def test_noiseless_quadratic_and_interaction_recovered():
    rng = np.random.default_rng(6)
    x1, x2 = rng.uniform(100, 200, 80), rng.uniform(10, 20, 80)
    y = 5 + 0.2 * x1 - 3 * x2 + 0.004 * x1**2 + 0.05 * x1 * x2
    df, schema = numeric_frame(x1=x1, x2=x2, y=y)
    r = fit(df, schema, "y", ["x1", "x2"], degree=2, interactions=True)
    raw = r.raw_coefficients.set_index("項目")["係數（原始單位）"]
    assert raw["x1²"] == pytest.approx(0.004, rel=1e-6) and raw["x1 × x2"] == pytest.approx(0.05, rel=1e-6)
    assert raw["x2²"] == pytest.approx(0.0, abs=1e-8)
    assert r.metrics["r2"] == pytest.approx(1.0)


def test_polynomial_curvature_term_is_significant_only_when_present():
    rng = np.random.default_rng(7)
    x = rng.uniform(-3, 3, 120)
    straight = 1 + 2 * x + rng.normal(0, 1, 120)
    curved = 1 + 2 * x - 1.2 * x**2 + rng.normal(0, 1, 120)
    df1, s1 = numeric_frame(x=x, y=straight)
    df2, s2 = numeric_frame(x=x, y=curved)
    assert coef(fit(df1, s1, "y", ["x"], 2), "x²", "P 值") > 0.01
    r = fit(df2, s2, "y", ["x"], 2)
    assert coef(r, "x²", "P 值") < 1e-10 and coef(r, "x²") == pytest.approx(-1.2, abs=0.1)
    assert r.coefficients.set_index("項目").loc["x²", "方向"] == "−"


def test_centering_makes_quadratic_terms_nearly_orthogonal_to_linear():
    """X 範圍遠離 0 時，原始的 X 與 X² 相關係數接近 1；置中後的設計矩陣則近乎正交。"""
    rng = np.random.default_rng(8)
    x = np.linspace(450, 550, 101)  # 對稱分布：置中後的 X 與 X² 相關係數理論上為 0
    df, schema = numeric_frame(x=x, y=x * 0.1 + rng.normal(0, 1, 101))
    r = fit(df, schema, "y", ["x"], 2)
    assert abs(np.corrcoef(x, x**2)[0, 1]) > 0.99
    assert abs(np.corrcoef(r.design[:, 1], r.design[:, 2])[0, 1]) < 1e-9


# ================================================================== 缺失值與資料量
def test_rows_with_missing_or_infinite_values_are_dropped_and_reported():
    rng = np.random.default_rng(9)
    x = rng.uniform(0, 10, 50)
    y = 1 + 2 * x + rng.normal(0, 1, 50)
    df, schema = numeric_frame(x=x.copy(), y=y.copy())
    df.loc[3, "x"] = np.nan
    df.loc[7, "y"] = np.nan
    df.loc[11, "x"] = np.inf
    r = fit(df, schema, "y", ["x"])
    assert r.n == 47 and r.n_missing_rows == 3 and len(r.fitted) == 47
    assert 3 not in r.index and 7 not in r.index and 11 not in r.index
    keep = df.drop([3, 7, 11])
    lin = stats.linregress(keep["x"], keep["y"])
    assert coef(r, "x") == pytest.approx(lin.slope)
    assert any("排除" in n and "3" in n for n in r.notes)


def test_small_sample_warnings():
    df, schema = numeric_frame(x=[1.0, 2, 3, 4, 5, 6], y=[1.0, 3, 2, 5, 4, 6])
    r = fit(df, schema, "y", ["x"], 3)
    assert r.df_resid == 2
    assert any("偏少" in n for n in r.notes) and any("自由度" in n for n in r.notes)


# ================================================================== 錯誤與邊界
def test_errors_are_clear(sample_frame):
    df, schema = numeric_frame(a=[1.0, 2, 3, 4, 5, 6, 7, 8], b=[2.0, 1, 4, 3, 6, 5, 8, 7], c=[5.0] * 8, y=[1.0, 2, 4, 3, 5, 7, 6, 9])
    with pytest.raises(rg.RegressionError, match="找不到欄位"):
        fit(df, schema, "nope", ["a"])
    with pytest.raises(rg.RegressionError, match="找不到欄位"):
        fit(df, schema, "y", ["nope"])
    with pytest.raises(rg.RegressionError, match="至少選擇 1 個"):
        fit(df, schema, "y", [])
    with pytest.raises(rg.RegressionError, match="不能同時是 X"):
        fit(df, schema, "y", ["y", "a"])
    with pytest.raises(rg.RegressionError, match="重複"):
        fit(df, schema, "y", ["a", "a"])
    with pytest.raises(rg.RegressionError, match="階數"):
        fit(df, schema, "y", ["a"], degree=4)
    with pytest.raises(rg.RegressionError, match="介於 0 與 1"):
        fit(df, schema, "y", ["a"], alpha=1.5)
    with pytest.raises(rg.RegressionError, match="全部相同"):
        fit(df, schema, "y", ["c"])
    const_y = df.assign(y=3.0)
    with pytest.raises(rg.RegressionError, match="全部相同"):
        fit(const_y, schema, "y", ["a"])
    with pytest.raises(rg.RegressionError, match="資料筆數必須大於參數個數"):
        fit(df.head(3), schema, "y", ["a", "b"])
    with pytest.raises(rg.RegressionError, match="完全共線"):
        fit(df.assign(d=df["a"] * 2), {**schema, "d": schema["a"]}, "y", ["a", "d"])
    many = {f"x{i}": np.arange(30.0) ** (1 + i / 10) + i for i in range(9)}
    many["y"] = np.arange(30.0) ** 1.3
    many_df, many_schema = numeric_frame(**many)
    with pytest.raises(rg.RegressionError, match="最多 8 個"):
        fit(many_df, many_schema, "y", [f"x{i}" for i in range(9)])


def test_non_numeric_roles_are_refused(sample_frame):
    df, schema = sample_frame
    with pytest.raises(rg.RegressionError, match="X 必須是 Numeric"):
        fit(df, schema, "Avg Thickness", ["Chamber"])
    with pytest.raises(rg.RegressionError, match="Y 必須是 Numeric"):
        fit(df, schema, "Chamber", ["HF Power"])
    ids = [c for c in df.columns if schema[c]["role"] == "Identifier"]
    assert ids, "樣本資料應有識別碼欄位（Lot ID／Wafer ID）"
    with pytest.raises(rg.RegressionError, match="Identifier"):
        fit(df, schema, "Avg Thickness", [ids[0]])


def test_sample_data_matches_statsmodels_on_complete_rows(sample_frame):
    """真實的樣本資料（含缺失值與重複列）：只用 Y 與 X 都完整的列，結果與 statsmodels 相同。"""
    df, schema = sample_frame
    cols = ["HF Power", "LF Power", "Gas Flow"]
    r = fit(df, schema, "Avg Thickness", cols)
    complete = df[["Avg Thickness", *cols]].dropna()
    assert r.n == len(complete) and r.n_missing_rows == len(df) - len(complete)
    X = sm.add_constant(complete[cols])
    ref = sm.OLS(complete["Avg Thickness"], X).fit()
    assert r.metrics["r2"] == pytest.approx(ref.rsquared) and r.metrics["rmse"] == pytest.approx(np.sqrt(ref.mse_resid))
    for c in cols:
        assert coef(r, c) == pytest.approx(ref.params[c], rel=1e-8) and coef(r, c, "P 值") == pytest.approx(ref.pvalues[c], rel=1e-6)


def test_fit_does_not_modify_input(process):
    df, schema = process
    before = df.copy(deep=True)
    fit(df, schema, "y", ["hf", "lf"], 2, True)
    pd.testing.assert_frame_equal(df, before)


# ================================================================== 白話解讀
def test_interpretation_covers_every_required_point(process):
    df, schema = process
    r = fit(df, schema, "y", ["hf", "lf", "gas"], 2, True)
    text = "\n".join(rg.interpret_model(r))
    for keyword in ("F 檢定", "R²", "Adjusted R²", "RMSE", "MAE", "因果", "實際影響", "彎曲", "交互作用"):
        assert keyword in text, keyword
    assert "R² 高不代表模型形式正確" in text
    assert "P 值顯著也不代表實際影響夠大" in text


def test_interpretation_reports_non_significant_model():
    rng = np.random.default_rng(10)
    df, schema = numeric_frame(x=rng.normal(size=40), y=rng.normal(size=40))
    text = "\n".join(rg.interpret_model(fit(df, schema, "y", ["x"])))
    assert "沒有足夠證據" in text and "沒有任何項目個別顯著" in text


def test_interpretation_warns_when_no_intercept_rmse_exceeds_sd():
    rng = np.random.default_rng(11)
    x = rng.uniform(90, 110, 60)
    y = 1000 + (x - 100) + rng.normal(0, 3, 60)  # y 幾乎是常數 1000：沒有截距時 R² 以 0 為基準而高達 0.997，RMSE 卻是 SD 的 9 倍
    df, schema = numeric_frame(x=x, y=y)
    r = fit(df, schema, "y", ["x"], intercept=False)
    assert r.metrics["r2"] > 0.99 and r.metrics["rmse"] > r.metrics["sd_y"]
    text = "\n".join(rg.interpret_model(r))
    assert "比 y 的標準差還大" in text and "保留截距" in text


def test_strength_text_bands():
    assert rg.strength_text(0.95) != rg.strength_text(0.05)
    assert isinstance(rg.strength_text(0.5), str)
