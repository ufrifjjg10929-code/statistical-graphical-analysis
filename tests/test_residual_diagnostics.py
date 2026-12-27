"""core/residual_diagnostics.py 的測試：影響值、檢定、VIF 都用獨立的手算公式或 scipy／statsmodels 交叉驗證，
並用「刻意植入問題」的資料確認各項診斷真的能抓到（也確認正常資料不會亂報）。"""
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor

from core import regression as rg
from core import residual_diagnostics as rd
from tests.conftest import numeric_frame


def run(df, schema, y, xs, degree=1, interactions=False, intercept=True, alpha=0.05, with_groups=False):
    result = rg.fit(df, schema, rg.ModelSpec(y, tuple(xs), degree, interactions, intercept, alpha))
    return result, rd.diagnose(result, df if with_groups else None, schema if with_groups else None)


def row_of(d, name):
    return d.tests.set_index("檢查項目").loc[name]


@pytest.fixture(scope="module")
def clean():
    rng = np.random.default_rng(101)
    n = 300
    x1, x2 = rng.uniform(100, 200, n), rng.uniform(0, 10, n)
    y = 5 + 0.3 * x1 + 2 * x2 + rng.normal(0, 3, n)
    return numeric_frame(x1=x1, x2=x2, y=y)


# ================================================================== 逐筆影響值（獨立手算）
def test_leverage_studentized_residuals_and_cooks_distance_match_manual_formulas(clean):
    df, schema = clean
    r, d = run(df, schema, "y", ["x1", "x2"], 2)
    X, y = r.design, df["y"].to_numpy()
    n, p = X.shape
    hat = X @ np.linalg.inv(X.T @ X) @ X.T
    h = np.diag(hat)
    e = y - hat @ y
    s2 = e @ e / (n - p)
    internal = e / np.sqrt(s2 * (1 - h))
    s2_i = (e @ e - e**2 / (1 - h)) / (n - p - 1)  # 刪去第 i 筆後的殘差變異
    external = e / np.sqrt(s2_i * (1 - h))
    cooks = internal**2 / p * h / (1 - h)
    t = d.table
    np.testing.assert_allclose(t["槓桿值"], h, rtol=1e-9)
    np.testing.assert_allclose(t["標準化殘差"], internal, rtol=1e-9)
    np.testing.assert_allclose(t["外部學生化殘差"], external, rtol=1e-8)
    np.testing.assert_allclose(t["Cook's D"], cooks, rtol=1e-8)
    assert h.sum() == pytest.approx(p)  # 槓桿值總和等於參數個數
    assert d.thresholds["leverage"] == pytest.approx(2 * p / n) and d.thresholds["cooks"] == pytest.approx(4 / n)
    assert t["列索引"].tolist() == list(df.index) and len(t) == r.n


def test_cooks_distance_equals_actual_change_when_row_deleted(clean):
    """Cook's D 的定義：刪掉第 i 筆後，所有預測值的總變化 ÷ (p·MSE)。直接刪資料重估來驗證。"""
    df, schema = clean
    r, d = run(df, schema, "y", ["x1"], 1)
    X, y = r.design, df["y"].to_numpy()
    full = X @ np.linalg.lstsq(X, y, rcond=None)[0]
    mse = r.metrics["mse"]
    for i in (0, 17, 150, 299):
        keep = np.arange(len(y)) != i
        beta_i = np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]
        change = ((X @ beta_i - full) ** 2).sum() / (r.p * mse)
        assert d.table.loc[i, "Cook's D"] == pytest.approx(change, rel=1e-8)


def test_planted_outlier_and_high_leverage_point_are_flagged():
    rng = np.random.default_rng(102)
    x = rng.uniform(0, 10, 100)
    y = 2 + 1.5 * x + rng.normal(0, 1, 100)
    x[10], y[10] = 5.0, y[10] + 15       # 殘差極大（離群）
    x[20], y[20] = 40.0, 2 + 1.5 * 40 - 6  # X 遠離其他資料（高槓桿）且略偏離
    df, schema = numeric_frame(x=x, y=y)
    r, d = run(df, schema, "y", ["x"])
    t = d.table.set_index("列索引")
    assert "離群" in t.loc[10, "標記"]
    assert "高槓桿" in t.loc[20, "標記"]
    assert d.flagged.iloc[0]["列索引"] in (10, 20)  # 依 Cook's D 由大到小
    assert d.flagged["Cook's D"].is_monotonic_decreasing
    assert d.values["n_outlier"] >= 1 and d.values["n_lever"] >= 1
    assert abs(t.loc[10, "外部學生化殘差"]) > 3 and t.loc[20, "槓桿值"] > d.thresholds["leverage"]


def test_clean_data_has_few_flags(clean):
    df, schema = clean
    _, d = run(df, schema, "y", ["x1", "x2"])
    assert d.values["n_outlier"] <= 3  # 常態資料 n=300，|t|>3 的預期約 0.8 筆
    assert len(d.flagged) <= 0.15 * 300


# ================================================================== 檢定（與 scipy／statsmodels／手算比對）
def test_normality_uses_shapiro_wilk(clean):
    df, schema = clean
    r, d = run(df, schema, "y", ["x1", "x2"])
    w, p = stats.shapiro(r.resid)
    row = row_of(d, "殘差常態性")
    assert row["統計量"] == pytest.approx(w) and row["P 值"] == pytest.approx(p) and "Shapiro" in row["方法"]
    assert d.values["p_norm"] == pytest.approx(p)


def test_normality_switches_to_dagostino_for_very_large_n():
    rng = np.random.default_rng(103)
    n = 6000
    x = rng.normal(size=n)
    df, schema = numeric_frame(x=x, y=1 + x + rng.normal(size=n))
    r, d = run(df, schema, "y", ["x"])
    k2, p = stats.normaltest(r.resid)
    row = row_of(d, "殘差常態性")
    assert "D'Agostino" in row["方法"] and row["P 值"] == pytest.approx(p)
    assert any("5000" in note for note in d.notes) and any("偏大" in note for note in d.notes)


def test_breusch_pagan_koenker_matches_manual_lm(clean):
    df, schema = clean
    r, d = run(df, schema, "y", ["x1", "x2"], 2)
    e2 = r.resid**2
    aux = sm.OLS(e2, r.design).fit()
    lm = r.n * aux.rsquared
    row = row_of(d, "異質變異（變異是否固定）")
    assert row["統計量"] == pytest.approx(lm, rel=1e-8)
    assert row["P 值"] == pytest.approx(stats.chi2.sf(lm, r.design.shape[1] - 1), rel=1e-6)


def test_reset_matches_manual_f_test(clean):
    df, schema = clean
    r, d = run(df, schema, "y", ["x1", "x2"])
    yhat = r.fitted
    aug = np.column_stack([r.design, yhat**2, yhat**3])
    sse0, sse1 = r.metrics["sse"], ((df["y"].to_numpy() - aug @ np.linalg.lstsq(aug, df["y"].to_numpy(), rcond=None)[0]) ** 2).sum()
    f = ((sse0 - sse1) / 2) / (sse1 / (r.n - aug.shape[1]))
    row = row_of(d, "模型形式")
    assert row["統計量"] == pytest.approx(f, rel=1e-6)
    assert row["P 值"] == pytest.approx(stats.f.sf(f, 2, r.n - aug.shape[1]), rel=1e-5)


def test_spearman_trend_matches_scipy(clean):
    df, schema = clean
    r, d = run(df, schema, "y", ["x1"])
    rho, p = stats.spearmanr(r.fitted, np.abs(r.resid))
    row = row_of(d, "異質變異（趨勢）")
    assert row["統計量"] == pytest.approx(rho) and row["P 值"] == pytest.approx(p)


def test_summary_table_values(clean):
    df, schema = clean
    r, d = run(df, schema, "y", ["x1", "x2"])
    s = d.summary.set_index("項目")["數值"]
    assert s["殘差平均"] == pytest.approx(0, abs=1e-9)
    assert s["殘差標準差（n−1）"] == pytest.approx(r.resid.std(ddof=1))
    assert s["RMSE（√(SSE ÷ (n−p))）"] == pytest.approx(r.metrics["rmse"])
    assert s["MAE"] == pytest.approx(np.abs(r.resid).mean())
    assert s["最大絕對殘差"] == pytest.approx(np.abs(r.resid).max())
    assert s["殘差偏態 G1"] == pytest.approx(stats.skew(r.resid, bias=False))
    assert s["殘差超額峰度 G2"] == pytest.approx(stats.kurtosis(r.resid, bias=False))
    # 殘差標準差（n−1）與 RMSE（n−p）不同：小樣本時兩者的差別要被清楚區分
    assert s["殘差標準差（n−1）"] != pytest.approx(s["RMSE（√(SSE ÷ (n−p))）"], rel=1e-6)


def test_conclusion_text_follows_alpha(clean):
    df, schema = clean
    _, d = run(df, schema, "y", ["x1", "x2"])
    assert (d.tests["結論"] != "").all()
    for _, row in d.tests.iterrows():
        if row["P 值"] >= d.alpha:
            assert row["結論"].startswith("沒有"), row["結論"]
        else:
            assert "可能" in row["結論"], row["結論"]
    _, strict = run(df, schema, "y", ["x1", "x2"], alpha=0.9999999)  # α 極大時，每一項都會判為「可能有問題」
    assert all("可能" in c for c in strict.tests["結論"])


# ================================================================== 植入問題：必須抓得到
def test_heteroscedasticity_is_detected_and_clean_data_is_not():
    rng = np.random.default_rng(104)
    n = 300
    x = rng.uniform(100, 200, n)
    funnel = 5 + 0.3 * x + rng.normal(0, 1, n) * (x - 90) / 10  # 殘差標準差隨 x 增大
    okay = 5 + 0.3 * x + rng.normal(0, 3, n)
    r1, d1 = run(*numeric_frame(x=x, y=funnel), "y", ["x"])
    r2, d2 = run(*numeric_frame(x=x, y=okay), "y", ["x"])
    assert row_of(d1, "異質變異（變異是否固定）")["P 值"] < 1e-6
    assert d1.values["rho"] > 0.3 and d1.values["p_rho"] < 1e-6
    assert d1.per_x.loc[0, "變異趨勢 P"] < 1e-6
    assert row_of(d2, "異質變異（變異是否固定）")["P 值"] > 0.01
    assert any("漏斗" in line for line in rd.interpret_residual_vs_predicted(d1, r1))
    assert not any("漏斗" in line and "變異可能不固定" in line for line in rd.interpret_residual_vs_predicted(d2, r2))


def test_missing_curvature_is_detected_by_reset_and_per_predictor():
    rng = np.random.default_rng(105)
    n = 300
    x = rng.uniform(100, 200, n)
    y = 5 + 0.3 * x - 0.004 * (x - 150) ** 2 + rng.normal(0, 1.5, n)
    df, schema = numeric_frame(x=x, y=y)
    r, d = run(df, schema, "y", ["x"], 1)
    assert row_of(d, "模型形式")["P 值"] < 1e-6
    row = d.per_x.iloc[0]
    assert row["高一階項 P"] < 1e-6 and row["曲度方向"] == "開口向下" and row["檢查的高一階項"] == "x²"
    assert any("曲線關係" in line for line in rd.interpret_residual_vs_predicted(d, r))
    assert any("x²" in line and "更彎" in line for line in rd.interpret_per_predictor(d, r))
    # 改用二次模型後，曲度消失，RESET 不再顯著；此時 per_x 檢查的是三次項
    r2, d2 = run(df, schema, "y", ["x"], 2)
    assert row_of(d2, "模型形式")["P 值"] > 0.01
    assert d2.per_x.iloc[0]["檢查的高一階項"] == "x³" and d2.per_x.iloc[0]["高一階項 P"] > 0.01


def test_per_predictor_curvature_matches_manual_auxiliary_regression():
    rng = np.random.default_rng(106)
    x = rng.uniform(0, 10, 120)
    y = 1 + x + 0.1 * (x - 5) ** 2 + rng.normal(0, 0.5, 120)
    df, schema = numeric_frame(x=x, y=y)
    r, d = run(df, schema, "y", ["x"])
    c = (x - x.mean()) / x.std(ddof=1)  # 診斷用標準化後的 X；P 值與用原始單位的 X 算出來相同
    aux = sm.OLS(r.resid, np.column_stack([np.ones(120), c, c**2])).fit()
    c_raw = x - x.mean()
    aux_raw = sm.OLS(r.resid, np.column_stack([np.ones(120), c_raw, c_raw**2])).fit()
    assert aux.pvalues[2] == pytest.approx(aux_raw.pvalues[2], rel=1e-6)
    assert d.per_x.loc[0, "高一階項 P"] == pytest.approx(aux.pvalues[2], rel=1e-8)


def test_skewed_residuals_fail_normality_and_are_described():
    rng = np.random.default_rng(107)
    n = 300
    x = rng.uniform(100, 200, n)
    df, schema = numeric_frame(x=x, y=5 + 0.3 * x + rng.exponential(5, n))
    r, d = run(df, schema, "y", ["x"])
    assert d.values["p_norm"] < 1e-6 and d.values["skew"] > 1
    assert any("右尾" in line for line in rd.interpret_histogram(d, r))
    assert any("向上彎" in line for line in rd.interpret_qq(d, r))


def test_normal_residuals_are_described_as_normal(clean):
    df, schema = clean
    r, d = run(df, schema, "y", ["x1", "x2"])
    assert d.values["p_norm"] > 0.01
    assert any("沒有足夠證據" in line for line in rd.interpret_qq(d, r))
    assert any("對稱" in line for line in rd.interpret_histogram(d, r))


def test_missing_group_effect_shows_up_in_residuals_by_category():
    rng = np.random.default_rng(108)
    n = 240
    chamber = rng.choice(["A", "B", "C"], n)
    shift = pd.Series(chamber).map({"A": 0.0, "B": 8.0, "C": -8.0}).to_numpy()
    x = rng.uniform(0, 10, n)
    y = 3 + 2 * x + shift + rng.normal(0, 2, n)
    df = pd.DataFrame({"x": x, "y": y, "Chamber": pd.Categorical(chamber), "Recipe": pd.Categorical(rng.choice(["R1", "R2"], n))})
    schema = {"x": {"dtype": "Float", "role": "Numeric"}, "y": {"dtype": "Float", "role": "Numeric"},
              "Chamber": {"dtype": "Category", "role": "Categorical"}, "Recipe": {"dtype": "Category", "role": "Categorical"}}
    r, d = run(df, schema, "y", ["x"], with_groups=True)
    table = d.factor_screen.table.set_index("類別欄位")
    sig = [c for c in table.columns if c.startswith("顯著")][0]
    assert table.loc["Chamber", sig] == "是" and table.loc["Chamber", "ω²"] > 0.5
    assert table.loc["Recipe", sig] == "否"  # 與 y 無關的欄位不會被誤報
    assert table.index[0] == "Chamber"
    lines = rd.interpret_factor_check(d, r)
    assert any("Chamber" in line and "沒有解釋掉" in line for line in lines) and not any("Recipe" in line for line in lines)


def test_factor_check_is_none_without_categorical_columns_and_without_df(clean):
    df, schema = clean
    _, d = run(df, schema, "y", ["x1"], with_groups=True)
    assert d.factor_screen is None and rd.interpret_factor_check(d, rg.fit(df, schema, rg.ModelSpec("y", ("x1",)))) == []
    _, d2 = run(df, schema, "y", ["x1"])
    assert d2.factor_screen is None


# ================================================================== VIF
def test_vif_matches_statsmodels_and_manual_definition():
    rng = np.random.default_rng(109)
    n = 200
    a = rng.normal(size=n)
    b = 0.8 * a + 0.6 * rng.normal(size=n)  # 與 a 相關約 0.8
    c = rng.normal(size=n)
    df, schema = numeric_frame(a=a, b=b, c=c, y=a + b + c + rng.normal(size=n))
    r, d = run(df, schema, "y", ["a", "b", "c"])
    X = r.design  # 第一欄是截距
    expected = [variance_inflation_factor(X, j) for j in range(1, X.shape[1])]
    np.testing.assert_allclose(d.vif["VIF"], expected, rtol=1e-7)
    # 手算定義：VIF_j = 1/(1 − R²_j)，R²_j 是第 j 欄對其餘各欄（含截距）迴歸的 R²
    for j, name in enumerate(["a", "b", "c"], start=1):
        others = np.delete(X, j, axis=1)
        r2 = sm.OLS(X[:, j], others).fit().rsquared
        assert d.vif.loc[d.vif["項目"] == name, "VIF"].iloc[0] == pytest.approx(1 / (1 - r2), rel=1e-7)
    assert d.vif["項目"].tolist() == ["a", "b", "c"]


def test_collinear_predictors_are_flagged():
    rng = np.random.default_rng(110)
    n = 150
    a = rng.normal(size=n)
    b = a + 0.05 * rng.normal(size=n)  # 幾乎等於 a
    df, schema = numeric_frame(a=a, b=b, y=a + rng.normal(size=n))
    _, d = run(df, schema, "y", ["a", "b"])
    assert (d.vif["VIF"] > rd.VIF_SEVERE).all() and (d.vif["判讀"].str.contains("嚴重")).all()


def test_independent_predictors_have_vif_near_one(clean):
    df, schema = clean
    _, d = run(df, schema, "y", ["x1", "x2"])
    assert (d.vif["VIF"] < 1.1).all() and (d.vif["判讀"] == "正常（< 5）").all()


def test_centering_keeps_polynomial_vif_low_where_raw_terms_would_be_huge():
    rng = np.random.default_rng(111)
    x = rng.uniform(450, 550, 200)
    df, schema = numeric_frame(x=x, y=0.1 * x + rng.normal(size=200))
    r, d = run(df, schema, "y", ["x"], 3)
    assert d.vif["VIF"].max() < 15
    raw = np.column_stack([x, x**2, x**3])
    raw_vif = np.diag(np.linalg.inv(np.corrcoef(raw, rowvar=False)))
    assert raw_vif.max() > 1000  # 沒置中的話共線性嚴重


def test_vif_single_term_is_not_applicable():
    rng = np.random.default_rng(112)
    x = rng.normal(size=50)
    df, schema = numeric_frame(x=x, y=x + rng.normal(size=50))
    _, d = run(df, schema, "y", ["x"])
    assert d.vif["VIF"].isna().all() and "不適用" in d.vif["判讀"].iloc[0]


# ================================================================== 其他設定與邊界
def test_no_intercept_diagnostics_run_and_use_constant_for_bp():
    rng = np.random.default_rng(113)
    x = rng.uniform(1, 10, 80)
    df, schema = numeric_frame(x=x, y=2 * x + rng.normal(0, 1, 80))
    r, d = run(df, schema, "y", ["x"], intercept=False)
    assert np.isfinite(row_of(d, "異質變異（變異是否固定）")["P 值"])
    assert (d.vif["項目"] == ["x"]).all()
    assert len(d.table) == 80


def test_small_sample_note_and_nan_safe_tests():
    df, schema = numeric_frame(x=[1.0, 2, 3, 4, 5, 6, 7, 8], y=[1.2, 1.9, 3.2, 3.8, 5.1, 6.3, 6.8, 8.1])
    r, d = run(df, schema, "y", ["x"])
    assert any("偏小" in note for note in d.notes)
    assert isinstance(d.tests, pd.DataFrame) and len(d.tests) == 4
    for f in (rd.interpret_residual_vs_predicted, rd.interpret_qq, rd.interpret_histogram, rd.interpret_actual_vs_predicted, rd.interpret_per_predictor):
        assert all(isinstance(line, str) and line for line in f(d, r))


def test_perfect_fit_does_not_crash():
    x = np.arange(1.0, 21)
    df, schema = numeric_frame(x=x, y=3 + 2 * x)
    r, d = run(df, schema, "y", ["x"])
    assert len(d.table) == 20
    for f in (rd.interpret_residual_vs_predicted, rd.interpret_qq, rd.interpret_histogram, rd.interpret_actual_vs_predicted):
        f(d, r)  # 殘差全為 0：不可拋例外


def test_interpretation_always_carries_the_required_reminders(clean):
    df, schema = clean
    r, d = run(df, schema, "y", ["x1", "x2"])
    assert any("樣本內" in line for line in rd.interpret_actual_vs_predicted(d, r))
    assert any("不代表因果" in line for line in rd.interpret_actual_vs_predicted(d, r))
    assert any("不是證明" in line or "不等於證明" in line for line in rd.interpret_residual_vs_predicted(d, r) + rd.interpret_qq(d, r))
    assert any("請以圖形為準" in line for line in rd.interpret_per_predictor(d, r))


def test_diagnose_does_not_modify_inputs(clean):
    df, schema = clean
    before = df.copy(deep=True)
    run(df, schema, "y", ["x1", "x2"], 2, True, with_groups=True)
    pd.testing.assert_frame_equal(df, before)


# ================================================================== 數值穩健性：X、Y 的尺度與位移不可以改變診斷結果
def test_reset_matches_statsmodels_on_standardized_data_when_y_is_large():
    """Y 約 1000（例如厚度 Å）時，直接取預測值的 2、3 次方幾乎與設計矩陣共線；
    核心的 RESET 必須和「資料標準化後（條件良好）用 statsmodels 算的 RESET」一致。"""
    import statsmodels.formula.api as smf
    from statsmodels.stats.diagnostic import linear_reset

    rng = np.random.default_rng(114)
    n = 250
    a, b = rng.uniform(450, 550, n), rng.uniform(80, 120, n)
    y = 1000 + 0.6 * (a - 500) + 0.3 * (b - 100) - 0.004 * (a - 500) ** 2 + rng.normal(0, 4, n)
    df, schema = numeric_frame(a=a, b=b, y=y)
    for degree in (1, 2):
        r, d = run(df, schema, "y", ["a", "b"], degree)
        z = (df - df.mean()) / df.std(ddof=1)
        formula = "y ~ a + b" if degree == 1 else "y ~ a + b + I(a**2) + I(b**2)"
        ref = linear_reset(smf.ols(formula, z).fit(), power=3, test_type="fitted", use_f=True)
        row = row_of(d, "模型形式")
        assert row["統計量"] == pytest.approx(float(ref.statistic), rel=1e-6)
        assert row["P 值"] == pytest.approx(float(ref.pvalue), rel=1e-5)


@pytest.mark.parametrize("scale,shift", [(1e-8, 0.0), (1e-4, 1e-3), (1e5, 0.0), (1e6, 5e6)])
def test_diagnostics_are_invariant_to_units_of_x_and_y(scale, shift):
    rng = np.random.default_rng(115)
    n = 150
    a, b = rng.uniform(1, 2, n), rng.uniform(3, 4, n)
    y = 2 + 1.5 * a - 0.8 * b - 1.2 * (a - 1.5) ** 2 + rng.normal(0, 0.15, n)
    base_df, base_schema = numeric_frame(a=a, b=b, y=y)
    base_r, base_d = run(base_df, base_schema, "y", ["a", "b"], 2, True)
    df, schema = numeric_frame(a=a * scale + shift, b=b * scale + shift, y=y * scale + shift)  # 單位與位移都改變
    r, d = run(df, schema, "y", ["a", "b"], 2, True)
    assert r.metrics["r2"] == pytest.approx(base_r.metrics["r2"], rel=1e-6)
    assert r.metrics["f"] == pytest.approx(base_r.metrics["f"], rel=1e-6)
    # 截距是「各 X 在平均值處的 Y」，Y 位移後截距與它的 t 當然不同；其餘各項（斜率、曲度、交互作用）的 t、P 不受單位與位移影響
    np.testing.assert_allclose(r.coefficients["t"][1:], base_r.coefficients["t"][1:], rtol=1e-5)
    np.testing.assert_allclose(r.coefficients["P 值"][1:], base_r.coefficients["P 值"][1:], rtol=1e-4, atol=1e-12)
    np.testing.assert_allclose(d.tests["P 值"], base_d.tests["P 值"], rtol=1e-4)
    np.testing.assert_allclose(d.per_x["高一階項 P"], base_d.per_x["高一階項 P"], rtol=1e-4)
    np.testing.assert_allclose(d.table["外部學生化殘差"], base_d.table["外部學生化殘差"], rtol=1e-6)
    np.testing.assert_allclose(d.table["Cook's D"], base_d.table["Cook's D"], rtol=1e-5)
    np.testing.assert_allclose(d.vif["VIF"], base_d.vif["VIF"], rtol=1e-6)
