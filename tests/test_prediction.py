"""core/prediction.py：已知答案（手算）、與 statsmodels get_prediction 交叉驗證、涵蓋率模擬、外插判斷、錯誤與邊界。"""
import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from scipy import stats

from core import prediction as pr
from core import regression as rg
from tests.conftest import numeric_frame


def fit(df, schema, y, xs, degree=1, interactions=False, intercept=True, alpha=0.05):
    return rg.fit(df, schema, rg.ModelSpec(y, tuple(xs), degree, interactions, intercept, alpha))


@pytest.fixture(scope="module")
def known():
    """教科書簡單迴歸：x = 1..5、y = 2,4,5,4,5。b0 = 2.2、b1 = 0.6、SSE = 2.4、MSE = 0.8、Sxx = 10。"""
    df, schema = numeric_frame(x=[1.0, 2, 3, 4, 5], y=[2.0, 4, 5, 4, 5])
    return fit(df, schema, "y", ["x"])


@pytest.fixture(scope="module")
def process():
    rng = np.random.default_rng(20261208)
    n = 160
    hf = rng.uniform(450, 550, n)
    lf = rng.uniform(80, 120, n)
    gas = rng.uniform(180, 220, n)
    y = 900 + 0.35 * hf - 0.2 * lf + 0.5 * gas - 0.012 * (gas - 200) ** 2 + 0.004 * (hf - 500) * (lf - 100) + rng.normal(0, 4, n)
    df, schema = numeric_frame(hf=hf, lf=lf, gas=gas, y=y)
    return df, schema


# ================================================================== 手算的已知答案
def test_known_answer_at_center(known):
    p = pr.predict_one(known, {"x": 3.0}).table.iloc[0]
    t = stats.t.ppf(0.975, 3)
    assert p["預測值"] == pytest.approx(4.0)
    assert p["槓桿值 h₀"] == pytest.approx(0.2)  # 1/n + (x0 − 平均)²/Sxx = 1/5
    assert p["平均反應標準誤"] == pytest.approx(np.sqrt(0.8 * 0.2))  # 0.4
    assert p["95% 信賴區間下限"] == pytest.approx(4.0 - t * 0.4)
    assert p["95% 信賴區間上限"] == pytest.approx(4.0 + t * 0.4)
    assert p["95% 預測區間下限"] == pytest.approx(4.0 - t * np.sqrt(0.8 * 1.2))
    assert p["95% 預測區間上限"] == pytest.approx(4.0 + t * np.sqrt(0.8 * 1.2))
    assert p["外插檢查"] == pr.STATUS_OK


def test_known_answer_outside_range(known):
    """x0 = 6：ŷ = 2.2 + 0.6·6 = 5.8；h0 = 1/5 + (6−3)²/10 = 1.1；超出範圍（外插）。"""
    p = pr.predict_one(known, {"x": 6.0}).table.iloc[0]
    assert p["預測值"] == pytest.approx(5.8)
    assert p["槓桿值 h₀"] == pytest.approx(1.1)
    assert p["平均反應標準誤"] == pytest.approx(np.sqrt(0.8 * 1.1))
    assert p["外插檢查"] == pr.STATUS_OUT
    assert "高於最大值" in p["說明"]


def test_prediction_interval_is_wider_than_confidence_interval(known):
    p = pr.predict(known, pd.DataFrame({"x": [1.0, 2.5, 3.0, 5.0]})).table
    ci = p["95% 信賴區間上限"] - p["95% 信賴區間下限"]
    pi = p["95% 預測區間上限"] - p["95% 預測區間下限"]
    assert (pi > ci).all()


def test_alpha_changes_level_and_width(known):
    a = pr.predict_one(known, {"x": 3.0}, alpha=0.10)
    b = pr.predict_one(known, {"x": 3.0}, alpha=0.01)
    assert "90% 信賴區間下限" in a.table.columns and "99% 預測區間上限" in b.table.columns
    width_a = a.table["90% 預測區間上限"].iloc[0] - a.table["90% 預測區間下限"].iloc[0]
    width_b = b.table["99% 預測區間上限"].iloc[0] - b.table["99% 預測區間下限"].iloc[0]
    assert width_b > width_a
    assert width_a == pytest.approx(2 * stats.t.ppf(0.95, 3) * np.sqrt(0.8 * 1.2))


# ================================================================== 對 statsmodels 交叉驗證
@pytest.mark.parametrize("degree,interactions", [(1, False), (2, False), (2, True), (3, True)])
def test_matches_statsmodels_get_prediction(process, degree, interactions):
    df, schema = process
    result = fit(df, schema, "y", ["hf", "lf", "gas"], degree, interactions)
    terms = []
    for x in ["hf", "lf", "gas"]:
        terms += [f"I(({x} - {df[x].mean()!r})**{k})" for k in range(1, degree + 1)]
    if interactions:
        terms += [f"I((hf - {df['hf'].mean()!r})*(lf - {df['lf'].mean()!r}))", f"I((hf - {df['hf'].mean()!r})*(gas - {df['gas'].mean()!r}))",
                  f"I((lf - {df['lf'].mean()!r})*(gas - {df['gas'].mean()!r}))"]
    sm_fit = smf.ols("y ~ " + " + ".join(terms), data=df).fit()
    new = pd.DataFrame({"hf": [450.0, 500, 549, 520, 470], "lf": [81.0, 100, 119, 90, 110], "gas": [181.0, 200, 219, 195, 205]})
    ours = pr.predict(result, new).table
    frame = sm_fit.get_prediction(new).summary_frame(alpha=0.05)
    np.testing.assert_allclose(ours["預測值"], frame["mean"], rtol=1e-9)
    np.testing.assert_allclose(ours["平均反應標準誤"], frame["mean_se"], rtol=1e-8)
    np.testing.assert_allclose(ours["95% 信賴區間下限"], frame["mean_ci_lower"], rtol=1e-9)
    np.testing.assert_allclose(ours["95% 信賴區間上限"], frame["mean_ci_upper"], rtol=1e-9)
    np.testing.assert_allclose(ours["95% 預測區間下限"], frame["obs_ci_lower"], rtol=1e-9)
    np.testing.assert_allclose(ours["95% 預測區間上限"], frame["obs_ci_upper"], rtol=1e-9)


def test_no_intercept_matches_statsmodels(process):
    df, schema = process
    result = fit(df, schema, "y", ["hf", "gas"], intercept=False)
    sm_fit = smf.ols("y ~ 0 + hf + gas", data=df).fit()
    new = pd.DataFrame({"hf": [460.0, 500, 540], "gas": [185.0, 200, 215]})
    ours = pr.predict(result, new).table
    frame = sm_fit.get_prediction(new).summary_frame(alpha=0.05)
    np.testing.assert_allclose(ours["預測值"], frame["mean"], rtol=1e-9)
    np.testing.assert_allclose(ours["95% 信賴區間下限"], frame["mean_ci_lower"], rtol=1e-9)
    np.testing.assert_allclose(ours["95% 預測區間上限"], frame["obs_ci_upper"], rtol=1e-9)


def test_hand_matrix_formula(process):
    """用手算的矩陣公式（正規方程式）獨立驗證，不經過 statsmodels。"""
    df, schema = process
    result = fit(df, schema, "y", ["hf", "lf"])
    X = np.column_stack([np.ones(len(df)), df["hf"], df["lf"]])
    y = df["y"].to_numpy()
    beta = np.linalg.solve(X.T @ X, X.T @ y)
    mse = float(((y - X @ beta) ** 2).sum() / (len(df) - 3))
    z0 = np.array([1.0, 512.0, 93.0])
    h0 = float(z0 @ np.linalg.inv(X.T @ X) @ z0)
    t = stats.t.ppf(0.975, len(df) - 3)
    row = pr.predict_one(result, {"hf": 512.0, "lf": 93.0}).table.iloc[0]
    assert row["預測值"] == pytest.approx(z0 @ beta, rel=1e-10)
    assert row["槓桿值 h₀"] == pytest.approx(h0, rel=1e-9)
    assert row["95% 預測區間上限"] == pytest.approx(z0 @ beta + t * np.sqrt(mse * (1 + h0)), rel=1e-9)


# ================================================================== 與建模結果的一致性
def test_predict_at_training_rows_reproduces_fitted_and_leverage(process):
    df, schema = process
    result = fit(df, schema, "y", ["hf", "lf", "gas"], 2, True)
    out = pr.predict(result, df[["hf", "lf", "gas"]]).table
    np.testing.assert_allclose(out["預測值"], result.fitted, rtol=1e-10)
    np.testing.assert_allclose(out["槓桿值 h₀"], np.asarray(result.model.get_influence().hat_matrix_diag), rtol=1e-8)
    assert (out["外插檢查"] == pr.STATUS_OK).all()  # 建模資料本身不會被判成外插


def test_center_point_equals_intercept(process):
    """有截距時 X 置中：所有 X 在平均值時，預測值 ＝ 截距。"""
    df, schema = process
    result = fit(df, schema, "y", ["hf", "lf", "gas"], 2, True)
    p = pr.predict_one(result, pr.default_inputs(result)).table.iloc[0]
    intercept = float(result.coefficients.loc[result.coefficients["項目"] == "截距", "估計值"].iloc[0])
    assert p["預測值"] == pytest.approx(intercept, rel=1e-10)


def test_raw_unit_equation_gives_same_prediction(process):
    df, schema = process
    result = fit(df, schema, "y", ["hf", "lf", "gas"], 2, True)
    assert result.raw_coefficients is not None
    point = {"hf": 480.0, "lf": 90.0, "gas": 210.0}
    cols = {x: np.array([v]) for x, v in point.items()}
    values = [1.0] + [float(rg._term_column(t, cols)[0]) for t in result.terms]
    manual = float(np.dot(values, result.raw_coefficients["係數（原始單位）"].to_numpy()))
    assert pr.predict_one(result, point).table["預測值"].iloc[0] == pytest.approx(manual, rel=1e-8)


def test_term_contributions_sum_to_prediction(process):
    df, schema = process
    result = fit(df, schema, "y", ["hf", "lf", "gas"], 2, True)
    point = {"hf": 470.0, "lf": 115.0, "gas": 190.0}
    parts = pr.term_contributions(result, point)
    assert parts["貢獻"].sum() == pytest.approx(pr.predict_one(result, point).table["預測值"].iloc[0], rel=1e-10)
    assert list(parts["項目"]) == result.design_names
    assert parts.loc[parts["項目"] == "截距", "項目的值"].iloc[0] == 1.0


def test_term_contributions_no_intercept(process):
    df, schema = process
    result = fit(df, schema, "y", ["hf", "gas"], intercept=False)
    point = {"hf": 500.0, "gas": 200.0}
    parts = pr.term_contributions(result, point)
    assert "截距" not in set(parts["項目"])
    assert parts["貢獻"].sum() == pytest.approx(pr.predict_one(result, point).table["預測值"].iloc[0], rel=1e-10)


def test_invariant_to_units():
    """X 與 Y 換單位、加位移，預測值與區間照著換算（尺度極端時也不能數值失真）。"""
    rng = np.random.default_rng(7)
    n = 80
    a, b = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
    y = 3 + 2 * a - b + 0.5 * a * b + rng.normal(0, 0.1, n)
    df1, s1 = numeric_frame(a=a, b=b, y=y)
    r1 = fit(df1, s1, "y", ["a", "b"], 2, True)
    df2, s2 = numeric_frame(a=a * 1e-8, b=b * 1e6 + 5e6, y=y * 1000 + 1e5)
    r2 = fit(df2, s2, "y", ["a", "b"], 2, True)
    p1 = pr.predict_one(r1, {"a": 0.4, "b": 0.7}).table.iloc[0]
    p2 = pr.predict_one(r2, {"a": 0.4e-8, "b": 0.7e6 + 5e6}).table.iloc[0]
    assert p2["預測值"] == pytest.approx(p1["預測值"] * 1000 + 1e5, rel=1e-9)
    assert p2["95% 預測區間上限"] - p2["95% 預測區間下限"] == pytest.approx((p1["95% 預測區間上限"] - p1["95% 預測區間下限"]) * 1000, rel=1e-8)
    assert p2["槓桿值 h₀"] == pytest.approx(p1["槓桿值 h₀"], rel=1e-8)


# ================================================================== 涵蓋率模擬（區間真的有 95% 的涵蓋率嗎）
def test_interval_coverage_by_simulation():
    """已知真實模型：重複產生資料、建模、對新點預測。
    信賴區間應涵蓋真實平均值約 95%，預測區間應涵蓋新的一筆觀測值約 95%。"""
    rng = np.random.default_rng(2026)
    truth = lambda a, b: 5 + 2 * a - 1.5 * b + 0.8 * (a - 0.5) ** 2  # noqa: E731
    sigma, reps = 0.6, 600
    ci_hit = pi_hit = 0
    for _ in range(reps):
        n = 40
        a, b = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
        y = truth(a, b) + rng.normal(0, sigma, n)
        df, schema = numeric_frame(a=a, b=b, y=y)
        result = fit(df, schema, "y", ["a", "b"], 2)
        a0, b0 = rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9)
        row = pr.predict_one(result, {"a": a0, "b": b0}).table.iloc[0]
        mean0 = truth(a0, b0)
        y_new = mean0 + rng.normal(0, sigma)
        ci_hit += row["95% 信賴區間下限"] <= mean0 <= row["95% 信賴區間上限"]
        pi_hit += row["95% 預測區間下限"] <= y_new <= row["95% 預測區間上限"]
    # 二項分布 600 次、p = 0.95 的標準差約 0.9%；±3.2 個標準差
    assert 0.92 <= ci_hit / reps <= 0.98
    assert 0.92 <= pi_hit / reps <= 0.98


# ================================================================== 外插判斷
@pytest.fixture(scope="module")
def correlated():
    """兩個高度相關的 X：資料雲是一條斜帶，(x1 高, x2 低) 的角落沒有資料。"""
    rng = np.random.default_rng(11)
    n = 200
    x1 = rng.uniform(0, 10, n)
    x2 = x1 + rng.normal(0, 0.5, n)
    y = 1 + x1 + 0.5 * x2 + rng.normal(0, 0.3, n)
    df, schema = numeric_frame(x1=x1, x2=x2, y=y)
    return fit(df, schema, "y", ["x1", "x2"])


def test_hidden_extrapolation_detected(correlated):
    r = correlated
    lo1, hi1 = r.x_raw["x1"].min(), r.x_raw["x1"].max()
    lo2, hi2 = r.x_raw["x2"].min(), r.x_raw["x2"].max()
    table = pr.predict(r, pd.DataFrame({"x1": [5.0, hi1 - 0.5], "x2": [5.0, lo2 + 0.5]})).table
    assert table["外插檢查"].iloc[0] == pr.STATUS_OK
    assert table["外插檢查"].iloc[1] == pr.STATUS_HIDDEN  # 各自都在範圍內，但組合沒出現過
    assert lo1 < hi1 - 0.5 and lo2 + 0.5 < hi2


def test_out_of_range_low_and_high(correlated):
    r = correlated
    lo = r.x_raw["x1"].min()
    hi = r.x_raw["x2"].max()
    table = pr.predict(r, pd.DataFrame({"x1": [lo - 1, 5.0], "x2": [5.0, hi + 1]})).table
    assert (table["外插檢查"] == pr.STATUS_OUT).all()
    assert "x1 低於最小值" in table["說明"].iloc[0]
    assert "x2 高於最大值" in table["說明"].iloc[1]


def test_range_boundaries_are_inside(known):
    lo, hi = float(known.x_raw["x"].min()), float(known.x_raw["x"].max())
    table = pr.predict(known, pd.DataFrame({"x": [lo, hi]})).table
    assert (table["外插檢查"] == pr.STATUS_OK).all()


def test_interval_widens_when_extrapolating(known):
    a = pr.predict_one(known, {"x": 3.0}).table.iloc[0]
    b = pr.predict_one(known, {"x": 10.0}).table.iloc[0]
    assert (b["95% 預測區間上限"] - b["95% 預測區間下限"]) > (a["95% 預測區間上限"] - a["95% 預測區間下限"])


def test_notes_mention_extrapolation(known):
    out = pr.predict(known, pd.DataFrame({"x": [3.0, 10.0]}))
    assert any("外插" in n for n in out.notes)
    assert out.notes and not any("隱性" in n for n in out.notes)


def test_quadratic_extrapolation_note(process):
    df, schema = process
    result = fit(df, schema, "y", ["hf"], 2)
    out = pr.predict_one(result, {"hf": 700.0})
    assert any("二次、三次項" in n for n in out.notes)


# ================================================================== 錯誤與邊界
def test_missing_or_nonnumeric_input_rows(process):
    df, schema = process
    result = fit(df, schema, "y", ["hf", "lf"])
    new = pd.DataFrame({"hf": [500.0, np.nan, "abc", None], "lf": [100.0, 100.0, 100.0, 100.0]})
    out = pr.predict(result, new)
    assert out.table["預測值"].iloc[0] == pytest.approx(pr.predict_one(result, {"hf": 500.0, "lf": 100.0}).table["預測值"].iloc[0])
    assert out.table["預測值"].iloc[1:].isna().all()
    assert (out.table["外插檢查"].iloc[1:] == pr.STATUS_BAD).all()
    assert "hf 未填或不是數值" in out.table["說明"].iloc[1]
    assert any("沒有預測值" in n for n in out.notes)


def test_infinite_input_is_rejected_row(process):
    df, schema = process
    result = fit(df, schema, "y", ["hf", "lf"])
    out = pr.predict(result, pd.DataFrame({"hf": [np.inf, 500.0], "lf": [100.0, -np.inf]})).table
    assert out["預測值"].isna().all()


def test_all_rows_invalid(process):
    df, schema = process
    result = fit(df, schema, "y", ["hf", "lf"])
    out = pr.predict(result, pd.DataFrame({"hf": [np.nan], "lf": [np.nan]}))
    assert out.table["預測值"].isna().all()


def test_errors(process):
    df, schema = process
    result = fit(df, schema, "y", ["hf", "lf"])
    with pytest.raises(pr.PredictionError, match="缺少欄位"):
        pr.predict(result, pd.DataFrame({"hf": [500.0]}))
    with pytest.raises(pr.PredictionError, match="沒有要預測"):
        pr.predict(result, pd.DataFrame({"hf": [], "lf": []}))
    with pytest.raises(pr.PredictionError, match="最多"):
        pr.predict(result, pd.DataFrame({"hf": np.full(pr.MAX_ROWS + 1, 500.0), "lf": np.full(pr.MAX_ROWS + 1, 100.0)}))
    with pytest.raises(pr.PredictionError, match="α"):
        pr.predict(result, pd.DataFrame({"hf": [500.0], "lf": [100.0]}), alpha=1.5)
    with pytest.raises(pr.PredictionError, match="每個 X"):
        pr.term_contributions(result, {"hf": 500.0, "lf": float("nan")})


def test_index_is_preserved(known):
    new = pd.DataFrame({"x": [2.0, 3.0]}, index=["甲", "乙"])
    assert list(pr.predict(known, new).table.index) == ["甲", "乙"]


def test_extra_columns_ignored(known):
    new = pd.DataFrame({"x": [2.0], "備註": ["其他欄位"]})
    assert pr.predict(known, new).table["預測值"].iloc[0] == pytest.approx(2.2 + 0.6 * 2)


def test_does_not_modify_input(known):
    new = pd.DataFrame({"x": [2.0, 4.0]})
    before = new.copy()
    pr.predict(known, new)
    pd.testing.assert_frame_equal(new, before)


def test_ranges_table(process):
    df, schema = process
    result = fit(df, schema, "y", ["hf", "lf"])
    r = pr.x_ranges(result)
    assert list(r["X"]) == ["hf", "lf"]
    assert r["最小值"].iloc[0] == pytest.approx(df["hf"].min()) and r["最大值"].iloc[1] == pytest.approx(df["lf"].max())
    assert r["平均值"].iloc[0] == pytest.approx(df["hf"].mean())


# ================================================================== 單一 X 掃描
def test_sweep_grid_and_fixed_others(process):
    df, schema = process
    result = fit(df, schema, "y", ["hf", "lf", "gas"], 2, True)
    base = {"hf": 500.0, "lf": 100.0, "gas": 200.0}
    out = pr.sweep(result, base, "gas", points=41, extend=0.2)
    t = out.table
    lo, hi = df["gas"].min(), df["gas"].max()
    assert len(t) == 41
    assert t["gas"].min() == pytest.approx(lo - 0.2 * (hi - lo)) and t["gas"].max() == pytest.approx(hi + 0.2 * (hi - lo))
    assert (t["hf"] == 500.0).all() and (t["lf"] == 100.0).all()
    inside = (t["gas"] >= lo) & (t["gas"] <= hi)
    assert (t.loc[~inside, "外插檢查"] == pr.STATUS_OUT).all()
    assert (t.loc[inside, "外插檢查"] != pr.STATUS_OUT).all()
    one = pr.predict_one(result, {**base, "gas": float(t["gas"].iloc[7])}).table["預測值"].iloc[0]
    assert t["預測值"].iloc[7] == pytest.approx(one)


def test_sweep_errors(process):
    df, schema = process
    result = fit(df, schema, "y", ["hf", "lf"])
    with pytest.raises(pr.PredictionError, match="不是模型的 X"):
        pr.sweep(result, {"hf": 500.0, "lf": 100.0}, "gas")
    with pytest.raises(pr.PredictionError, match="至少 3"):
        pr.sweep(result, {"hf": 500.0, "lf": 100.0}, "hf", points=2)
