"""迴歸分析頁：圖表內容（與核心結果逐點一致、真的能渲染成 PNG）、AppTest 實際操作 widget、Excel 匯出內容。"""
import io

import numpy as np
import openpyxl
import pandas as pd
import plotly.graph_objects as go
import pytest
from scipy import stats
from streamlit.testing.v1 import AppTest

from core import graph_engine as ge
from core import regression as rg
from core import regression_figures as rf
from core import residual_diagnostics as rd
from tests.conftest import numeric_frame
from tests.test_effects_pages import DEMO, _load_demo
from tests.test_processing_page import make_app
from tests.test_stats_pages import problems, processed, tables
from utils import regression_panel as panel
from utils import session_manager as session

PAGE = "views/regression.py"
GRAPH_FIGURES = ("actual", "resid", "qq", "hist", "rvx", "influence", "coef")


def open_page(demo: bool = False, with_data: bool = True) -> AppTest:
    app = make_app(with_data and not demo)
    if demo:
        helper = AppTest.from_function(_load_demo, default_timeout=60)
        helper.session_state["_content"] = DEMO.read_bytes()
        helper.run()
        assert not helper.exception
        for name in ("dataset", "pipeline", "dataset_version"):
            app.session_state[name] = helper.session_state[name]
    app.switch_page(PAGE)
    return app.run()


def metrics(app: AppTest) -> dict[str, str]:
    return {m.label: m.value for m in app.metric}


def build(spec_args=("HF Power", "LF Power", "Gas Flow"), degree=1, interactions=False, intercept=True):
    from core import data_loader, data_validator

    raw = data_loader.load_file(DEMO.read_bytes(), "demo.csv").data
    schema, _ = data_validator.infer_schema(raw)
    df, _ = data_validator.apply_schema(raw, schema)
    result = rg.fit(df, schema, rg.ModelSpec("Avg Thickness", tuple(spec_args), degree, interactions, intercept))
    return df, schema, result, rd.diagnose(result, df, schema)


@pytest.fixture(scope="module")
def demo_model():
    return build(degree=2, interactions=True)


# ================================================================== 圖表內容
def figures_for(demo_model, mode="light"):
    df, schema, r, d = demo_model
    groups = rf.group_array(r, df, schema, "Chamber")
    return {
        "actual": rf.actual_vs_predicted_figure(r, d, mode, False, groups, "Chamber"),
        "resid": rf.residual_vs_predicted_figure(r, d, mode, False, groups, "Chamber"),
        "qq": rf.qq_figure(r, d, mode, False),
        "hist": rf.residual_histogram_figure(r, d, mode, False),
        "rvx": rf.residual_vs_x_figure(r, d, mode, False, groups, "Chamber"),
        "influence": rf.influence_figure(r, d, mode, False),
        "coef": rf.coefficient_figure(r, mode, False),
    }


def data_traces(fig, mode="markers"):
    return [t for t in fig.data if getattr(t, "mode", None) == mode]


def test_every_figure_is_a_plotly_figure_in_both_themes(demo_model):
    for mode in ("light", "dark"):
        for name, fig in figures_for(demo_model, mode).items():
            assert isinstance(fig, go.Figure) and len(fig.data) > 0, name
            assert fig.layout.title.text, name
            assert fig.layout.paper_bgcolor == ("#ffffff" if mode == "light" else "#191919"), name


def test_actual_vs_predicted_points_are_the_model_values(demo_model):
    df, schema, r, d = demo_model
    fig = rf.actual_vs_predicted_figure(r, d, "light", False)
    pts = [t for t in data_traces(fig) if t.name == "資料點"][0]
    np.testing.assert_allclose(pts.x, r.fitted)
    np.testing.assert_allclose(pts.y, r.y)
    diag_line = [t for t in fig.data if t.name.startswith("完美預測")][0]
    assert list(diag_line.x) == list(diag_line.y)  # y = x 的對角線
    assert f"R² = {r.metrics['r2']:.4f}" in fig.layout.title.text and f"RMSE = {r.metrics['rmse']:.4g}" in fig.layout.title.text


def test_grouped_figures_split_points_by_category_and_keep_all_rows(demo_model):
    df, schema, r, d = demo_model
    groups = rf.group_array(r, df, schema, "Chamber")
    fig = rf.residual_vs_predicted_figure(r, d, "light", False, groups, "Chamber")
    parts = [t for t in data_traces(fig) if t.name in set(groups[1])]
    assert sorted(t.name for t in parts) == sorted(set(groups[1]))
    assert sum(len(t.x) for t in parts) == r.n
    for t in parts:  # 每一組的殘差與該組列的殘差一致
        mask = groups[0] == t.name
        np.testing.assert_allclose(np.asarray(t.y), r.resid[mask])
    assert len({t.marker.symbol for t in parts}) == len(parts)  # 同時用形狀區分，不只靠顏色


def test_residual_vs_predicted_has_zero_line_and_rmse_bands(demo_model):
    df, schema, r, d = demo_model
    fig = rf.residual_vs_predicted_figure(r, d, "light", False)
    shapes = {round(s.y0, 6) for s in fig.layout.shapes}
    rmse = r.metrics["rmse"]
    assert {0.0, round(2 * rmse, 6), round(-2 * rmse, 6)} <= shapes
    smooth = [t for t in fig.data if t.name.startswith("LOWESS")]
    assert len(smooth) == 1 and np.isfinite(np.asarray(smooth[0].y, dtype=float)).all()


def test_qq_plot_matches_scipy_plotting_positions(demo_model):
    df, schema, r, d = demo_model
    fig = rf.qq_figure(r, d, "light", False)
    pts = [t for t in fig.data if t.name == "標準化殘差"][0]
    z = np.sort(d.table["標準化殘差"].to_numpy())
    n = len(z)
    np.testing.assert_allclose(pts.y, z)
    np.testing.assert_allclose(pts.x, stats.norm.ppf((np.arange(1, n + 1) - 0.5) / n))
    assert np.all(np.diff(pts.x) > 0)
    # 近似 95% 帶：以點為中心、兩側對稱
    band = [t for t in fig.data if t.fill == "toself"][0]
    upper, lower = np.asarray(band.y[:n]), np.asarray(band.y[n:][::-1])
    np.testing.assert_allclose((upper + lower) / 2, pts.x, atol=1e-9)


def test_histogram_counts_all_residuals_and_curve_has_same_total_area(demo_model):
    df, schema, r, d = demo_model
    fig = rf.residual_histogram_figure(r, d, "light", False)
    bars = fig.data[0]
    assert sum(bars.y) == r.n
    assert rf.residual_histogram_figure(r, d, "light", False, bins=12).data[0].y.__len__() == 12
    curve = [t for t in fig.data if getattr(t, "mode", None) == "lines"][0]
    xs, ys = np.asarray(curve.x), np.asarray(curve.y)
    width = float(np.mean(np.diff([bars.x[0], bars.x[1]])))
    assert np.trapezoid(ys, xs) == pytest.approx(r.n * width, rel=0.02)  # 面積 = n × 組距（機率密度曲線換成次數）


def test_residual_vs_x_has_one_panel_per_predictor_with_raw_x_values(demo_model):
    df, schema, r, d = demo_model
    fig = rf.residual_vs_x_figure(r, d, "light", False)
    assert len(fig.layout.annotations) == len(r.spec.xs)
    assert [a.text for a in fig.layout.annotations] == list(r.spec.xs)
    pts = [t for t in data_traces(fig) if t.name == "資料點"]
    assert len(pts) == len(r.spec.xs)
    for trace, x in zip(pts, r.spec.xs):
        np.testing.assert_allclose(trace.x, r.x_raw[x])
        np.testing.assert_allclose(trace.y, r.resid)


@pytest.mark.parametrize("n_x", [1, 2, 4, 7])
def test_residual_vs_x_layout_for_different_predictor_counts(sample_frame, n_x):
    df, schema = sample_frame
    numeric = [c for c in df.columns if schema[c]["role"] == "Numeric" and c != "Avg Thickness"]
    r = rg.fit(df, schema, rg.ModelSpec("Avg Thickness", tuple(numeric[:n_x])))
    fig = rf.residual_vs_x_figure(r, rd.diagnose(r), "light", False)
    assert len(fig.layout.annotations) == n_x and fig.layout.height <= 1100


def test_influence_figure_uses_leverage_and_studentized_residuals(demo_model):
    df, schema, r, d = demo_model
    fig = rf.influence_figure(r, d, "light", False)
    pts = fig.data[0]
    np.testing.assert_allclose(pts.x, d.table["槓桿值"])
    np.testing.assert_allclose(pts.y, d.table["外部學生化殘差"])
    sizes = np.asarray(pts.marker.size, dtype=float)
    assert stats.spearmanr(sizes, d.table["Cook's D"])[0] == pytest.approx(1.0)  # 圓點大小隨 Cook's D 單調增加（以平方根縮放）
    assert sizes.max() > sizes.min()
    flagged = (d.table["標記"] != "").to_numpy()
    assert set(np.asarray(pts.marker.symbol)[flagged]) == {"diamond"} and set(np.asarray(pts.marker.symbol)[~flagged]) == {"circle"}


def test_coefficient_figure_shows_standardized_estimates_and_scaled_intervals(demo_model):
    df, schema, r, d = demo_model
    fig = rf.coefficient_figure(r, "light", False)
    pts = fig.data[0]
    table = r.coefficients[r.coefficients["類型"] != "截距"].reset_index(drop=True)
    assert list(pts.y) == table["項目"].tolist()
    np.testing.assert_allclose(pts.x, table["標準化估計值"])
    for i, name in enumerate(table["項目"]):
        j = r.design_names.index(name)
        factor = r.design[:, j].std(ddof=1) / r.metrics["sd_y"]
        assert pts.x[i] + pts.error_x.array[i] == pytest.approx(table.loc[i, "95% CI 上限"] * factor)
        assert pts.x[i] - pts.error_x.arrayminus[i] == pytest.approx(table.loc[i, "95% CI 下限"] * factor)
    sig = (table[r.sig_column] == "是").to_numpy()
    assert list(np.asarray(pts.marker.symbol)) == ["circle" if s else "circle-open" for s in sig]


def test_group_array_rejects_too_many_levels(sample_frame):
    df, schema = sample_frame
    r = rg.fit(df, schema, rg.ModelSpec("Avg Thickness", ("HF Power",)))
    many = [c for c in df.columns if schema[c]["role"] in ("Categorical", "Identifier") and df[c].nunique() > rf.MAX_GROUP_LEVELS]
    assert many, "樣本資料應有組數超過上限的識別碼欄位"
    with pytest.raises(ge.GraphError, match="超過"):
        rf.group_array(r, df, schema, many[0])
    with pytest.raises(ge.GraphError, match="找不到欄位"):
        rf.group_array(r, df, schema, "nope")


def test_figures_survive_degenerate_data():
    x = np.arange(1.0, 21)
    df, schema = numeric_frame(x=x, y=3 + 2 * x)  # 完美擬合：殘差全為 0
    r = rg.fit(df, schema, rg.ModelSpec("y", ("x",)))
    d = rd.diagnose(r)
    for fig in (rf.actual_vs_predicted_figure(r, d), rf.residual_vs_predicted_figure(r, d), rf.qq_figure(r, d), rf.residual_histogram_figure(r, d),
                rf.residual_vs_x_figure(r, d), rf.influence_figure(r, d), rf.coefficient_figure(r)):
        assert isinstance(fig, go.Figure)
    tiny_df, tiny_schema = numeric_frame(x=[1.0, 2, 3, 4, 5, 6], y=[1.0, 3, 2, 5, 4, 6])  # 少於 10 筆：不畫平滑線但不報錯
    tr = rg.fit(tiny_df, tiny_schema, rg.ModelSpec("y", ("x",)))
    td = rd.diagnose(tr)
    assert not [t for t in rf.residual_vs_predicted_figure(tr, td).data if t.name.startswith("LOWESS")]
    rf.qq_figure(tr, td), rf.residual_histogram_figure(tr, td)


def test_figures_really_render_to_png(demo_model):
    """真的輸出成圖片（kaleido）：確認不是只有資料結構正確、實際畫得出來。"""
    pytest.importorskip("kaleido")
    for name, fig in figures_for(demo_model, "dark").items():
        png = fig.to_image(format="png", width=900, height=int(fig.layout.height or 480))
        assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 8000, name


# ================================================================== 頁面（AppTest）
def test_page_is_registered_and_state_is_kept_across_pages():
    assert "rg_s_" in session.KEEP_PREFIXES
    assert "views/regression.py" in (open("app.py", encoding="utf-8").read())


def test_without_data_shows_guidance():
    app = open_page(with_data=False)
    assert not app.exception and any("尚未匯入資料" in i.value for i in app.info)


def test_default_render_on_sample_matches_core():
    app = open_page()
    assert not problems(app), problems(app)
    y, xs = app.selectbox(key="rg_s_y").value, app.multiselect(key="rg_s_x").value
    assert y not in xs and 1 <= len(xs) <= 3
    df, schema = processed(app)
    expected = rg.fit(df, schema, rg.ModelSpec(y, tuple(xs)))
    shown = metrics(app)
    assert float(shown["R²"]) == pytest.approx(expected.metrics["r2"], abs=5e-5)
    assert float(shown["Adjusted R²"]) == pytest.approx(expected.metrics["adj_r2"], abs=5e-5)
    assert float(shown["RMSE"]) == pytest.approx(expected.metrics["rmse"], rel=1e-4)
    assert int(shown["有效筆數 n"].replace(",", "")) == expected.n
    assert len(app.get("plotly_chart")) >= 7  # 係數圖 + 5 張診斷圖 + 影響點圖
    names = [t.label for t in app.tabs]
    assert names == ["模型結果", "殘差診斷", "共線性與異常點", "預測", "說明與限制"]


def test_coefficient_table_on_page_equals_core_numbers():
    app = open_page(demo=True)
    assert not problems(app), problems(app)
    df, schema = processed(app)
    expected = rg.fit(df, schema, rg.ModelSpec("Avg Thickness", ("HF Power", "LF Power", "Gas Flow")))
    table = next(t for t in tables(app) if "標準化估計值" in t.columns)
    assert table["項目"].tolist() == expected.coefficients["項目"].tolist()
    np.testing.assert_allclose(table["估計值"], expected.coefficients["估計值"], rtol=1e-4)
    np.testing.assert_allclose(table["t"], expected.coefficients["t"], atol=5e-4)
    assert table["方向"].tolist() == expected.coefficients["方向"].tolist()


def test_changing_degree_interaction_and_intercept_updates_result():
    app = open_page(demo=True)
    base = float(metrics(app)["R²"])
    app.selectbox(key="rg_s_degree").set_value(2).run()
    assert not problems(app), problems(app)
    quad = metrics(app)
    assert quad["模型參數個數"] == "7" and float(quad["R²"]) > base
    app.checkbox(key="rg_s_interaction").set_value(True).run()
    assert not problems(app), problems(app)
    full = metrics(app)
    assert full["模型參數個數"] == "10"
    _, _, expected, _ = build(degree=2, interactions=True)
    assert float(full["R²"]) == pytest.approx(expected.metrics["r2"], abs=5e-5) and float(full["RMSE"]) == pytest.approx(expected.metrics["rmse"], rel=1e-4)
    app.selectbox(key="rg_s_degree").set_value(3).run()
    assert not problems(app) and metrics(app)["模型參數個數"] == "13"
    app.checkbox(key="rg_s_intercept").set_value(False).run()
    assert not problems(app), problems(app)
    assert any("沒有截距" in w.value for w in app.warning) and metrics(app)["模型參數個數"] == "12"


def test_interaction_checkbox_is_disabled_with_a_single_predictor():
    app = open_page(demo=True)
    app.multiselect(key="rg_s_x").set_value(["HF Power"]).run()
    assert not problems(app)
    assert app.checkbox(key="rg_s_interaction").disabled
    app.selectbox(key="rg_s_degree").set_value(2).run()
    assert metrics(app)["模型參數個數"] == "3"  # 截距 + X + X²，沒有交互作用


def test_no_predictor_shows_hint_instead_of_error():
    app = open_page(demo=True)
    app.multiselect(key="rg_s_x").set_value([]).run()
    assert not problems(app) and any("至少選擇 1 個 X" in i.value for i in app.info)
    assert not app.get("plotly_chart")


def test_changing_y_removes_it_from_predictors():
    app = open_page(demo=True)
    xs = app.multiselect(key="rg_s_x").value
    assert "HF Power" in xs
    app.selectbox(key="rg_s_y").set_value("HF Power").run()
    assert not problems(app), problems(app)
    assert "HF Power" not in app.multiselect(key="rg_s_x").value and "HF Power" not in app.multiselect(key="rg_s_x").options


def test_only_numeric_columns_can_be_chosen_and_identifiers_are_excluded():
    app = open_page()
    options = set(app.multiselect(key="rg_s_x").options) | set(app.selectbox(key="rg_s_y").options)
    df, schema = processed(app)
    assert options == {c for c in df.columns if schema[c]["role"] == "Numeric"}
    assert "Lot ID" not in options and "Wafer ID" not in options and "Chamber" not in options


def test_color_by_category_and_options_are_limited():
    app = open_page(demo=True)
    colors = app.selectbox(key="rg_s_color").options
    assert colors[0] == panel.NONE_CHOICE and "Chamber" in colors and "Wafer ID" not in colors
    app.selectbox(key="rg_s_color").set_value("Chamber").run()
    assert not problems(app), problems(app)
    assert any("不能用來著色" in c.value for c in app.caption)


def test_source_can_be_switched_to_raw_data():
    app = open_page(demo=True)
    app.radio(key="rg_s_source").set_value("raw").run()
    assert not problems(app), problems(app)
    assert float(metrics(app)["R²"]) > 0


def test_largest_model_runs_and_model_errors_are_warnings_not_exceptions():
    app = open_page()
    candidates = app.multiselect(key="rg_s_x").options
    assert len(candidates) == 7  # 樣本資料有 8 個 Numeric 欄位，扣掉 Y
    app.multiselect(key="rg_s_x").set_value(candidates).run()
    app.selectbox(key="rg_s_degree").set_value(3).run()
    app.checkbox(key="rg_s_interaction").set_value(True).run()
    assert not app.exception, [e.value for e in app.exception]
    assert metrics(app).get("模型參數個數") == str(1 + 7 * 3 + 21)  # 截距 + 21 個多項式項 + 21 個交互作用
    assert not problems(app) or any("筆" in w.value for w in app.warning)
    # 把資料量壓到不夠：以警告說明原因，不是例外
    from core import regression as rgmod

    df, schema = processed(app)
    tiny = df.head(10)
    try:
        rgmod.fit(tiny, schema, rgmod.ModelSpec(app.selectbox(key="rg_s_y").value, tuple(candidates), 3, True))
        raise AssertionError("應該因資料筆數不足而失敗")
    except rgmod.RegressionError as exc:
        assert "資料筆數必須大於參數個數" in str(exc)


def test_each_diagnostic_has_interpretation_text():
    app = open_page(demo=True)
    text = "\n".join([m.value for m in app.markdown] + [i.value for i in app.info])
    for heading in ("殘差 vs 預測值", "Normal Q-Q", "殘差直方圖", "實際值 vs 預測值", "殘差 vs 各個 X"):
        assert heading in text, heading
    for reminder in ("R² 高不代表模型正確", "P 值顯著不代表有實際工程意義", "不等同因果證明"):
        assert reminder in text, reminder
    assert "VIF" in text and "共線性診斷" in text


# ================================================================== Excel 匯出
def test_export_sheets_contain_all_results(demo_model):
    df, schema, r, d = demo_model
    sheets = panel.export_sheets(r, d, "處理後資料（Processed）")
    assert list(sheets)[:3] == ["模型摘要", "係數", "ANOVA"]
    for name in ("原始單位係數", "殘差與影響值", "被標記的資料", "診斷檢定", "殘差摘要", "VIF", "各X殘差檢查", "殘差依類別欄位", "設定與說明"):
        assert name in sheets, name
    summary = sheets["模型摘要"].set_index("項目")["內容"]
    assert summary["R²"] == pytest.approx(r.metrics["r2"]) and summary["RMSE"] == pytest.approx(r.metrics["rmse"]) and summary["有效筆數 n"] == r.n
    assert len(sheets["殘差與影響值"]) == r.n


def test_exported_excel_roundtrips_through_openpyxl(demo_model):
    from utils import export_manager

    df, schema, r, d = demo_model
    data = export_manager.to_excel_bytes(panel.export_sheets(r, d, "處理後資料（Processed）"))
    book = openpyxl.load_workbook(io.BytesIO(data))
    assert "係數" in book.sheetnames and "殘差與影響值" in book.sheetnames
    coef = pd.read_excel(io.BytesIO(data), sheet_name="係數")
    np.testing.assert_allclose(coef["估計值"], r.coefficients["估計值"], rtol=1e-12)
    resid = pd.read_excel(io.BytesIO(data), sheet_name="殘差與影響值")
    np.testing.assert_allclose(resid["殘差"], r.resid, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(resid["Cook's D"], d.table["Cook's D"], rtol=1e-12)
    assert all(len(name) <= 31 for name in book.sheetnames)


def test_export_without_categorical_columns_skips_that_sheet():
    rng = np.random.default_rng(1)
    x = rng.normal(size=40)
    df, schema = numeric_frame(x=x, y=x + rng.normal(size=40))
    r = rg.fit(df, schema, rg.ModelSpec("y", ("x",)))
    sheets = panel.export_sheets(r, rd.diagnose(r, df, schema), "原始資料")
    assert "殘差依類別欄位" not in sheets and "係數" in sheets


# ================================================================== 資料量不足時，頁面以警告說明
def _load_tiny():
    import streamlit as st

    from core import data_loader
    from utils import session_manager

    session_manager.init_state()
    content = st.session_state["_content"]
    session_manager.set_dataset(content, "tiny.csv", data_loader.load_file(content, "tiny.csv"))


def test_too_few_rows_is_a_warning_with_reason():
    rows = ["a,b,c,y"] + [f"{i + 0.5},{(i * 7) % 5 + 0.25},{(i * 3) % 4 + 0.5},{i * 2 + (i % 3) + 0.1}" for i in range(8)]
    app = make_app(False)
    helper = AppTest.from_function(_load_tiny, default_timeout=60)
    helper.session_state["_content"] = "\n".join(rows).encode("utf-8")
    helper.run()
    assert not helper.exception
    for name in ("dataset", "pipeline", "dataset_version"):
        app.session_state[name] = helper.session_state[name]
    app.switch_page(PAGE)
    app.run()
    assert not app.exception, [e.value for e in app.exception]
    assert app.selectbox(key="rg_s_y").value == "y"
    app.multiselect(key="rg_s_x").set_value(["a", "b", "c"]).run()
    app.selectbox(key="rg_s_degree").set_value(3).run()
    app.checkbox(key="rg_s_interaction").set_value(True).run()  # 3 個 X、三次、交互作用：13 個參數，只有 8 筆
    assert not app.exception, [e.value for e in app.exception]
    assert any("資料筆數必須大於參數個數" in w.value for w in app.warning)
    assert not app.get("plotly_chart")


# ================================================================== 深色主題：每一張圖都要用深色主題的文字色（曾經漏傳 mode，係數圖在深色畫面看不到字）
def test_every_chart_on_the_page_follows_the_dark_theme(monkeypatch):
    import json

    from core.graph_engine import THEMES

    monkeypatch.setattr(session, "theme_mode", lambda: "dark")
    app = open_page(demo=True)
    assert not problems(app), problems(app)
    charts = app.get("plotly_chart")
    assert len(charts) >= 7
    for chart in charts:
        spec = json.loads(chart.proto.spec)
        assert spec["layout"]["font"]["color"] == THEMES["dark"]["text"], spec["layout"]["title"]["text"]
    monkeypatch.setattr(session, "theme_mode", lambda: "light")
    app = open_page(demo=True)
    assert {json.loads(c.proto.spec)["layout"]["font"]["color"] for c in app.get("plotly_chart")} == {THEMES["light"]["text"]}


def test_p_value_display_never_shows_a_bare_zero():
    assert panel.format_p(0.0) == "< 1e-300"
    assert panel.format_p(3.4e-54) == "3.4e-54" and panel.format_p(0.0412) == "0.0412"
    assert panel.format_p(float("nan")) == "—" and panel.format_p(None) == "—"
    app = open_page(demo=True)
    coef_table = next(t for t in tables(app) if "標準化估計值" in t.columns)
    assert "0" not in [str(v) for v in coef_table["P 值"]]  # 截距的 P 值極小，顯示為 < 1e-300
