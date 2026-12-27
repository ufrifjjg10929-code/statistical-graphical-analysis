"""迴歸頁「預測」分頁：畫面上的數字與核心計算一致、外插提醒、換模型即時更新、掃描圖內容、批次表與下載。"""
import json

import numpy as np
import pandas as pd
import pytest

from core import prediction as pr
from core import regression as rg
from core import regression_figures as rf
from tests.test_regression_pages import build, metrics, open_page
from tests.test_stats_pages import problems, tables

XS = ("HF Power", "LF Power", "Gas Flow")


def ranges_of(result):
    return {x: (float(result.x_raw[x].min()), float(result.x_raw[x].max()), float(result.x_raw[x].mean())) for x in result.spec.xs}


def decode(array):
    """Plotly 7 會把數值陣列編成 {dtype, bdata}（base64）；解回 numpy 陣列。"""
    if isinstance(array, dict):
        import base64

        return np.frombuffer(base64.b64decode(array["bdata"]), dtype=np.dtype(array["dtype"]))
    return np.asarray(array, dtype=float)


def pred_metrics(app):
    return {k: v for k, v in metrics(app).items() if "預測" in k or "信賴" in k}


def parse_interval(text):
    low, high = text.split("～")
    return float(low), float(high)


def test_default_inputs_are_the_training_means_and_prediction_is_the_intercept():
    app = open_page(demo=True)
    assert not problems(app), problems(app)
    _, _, result, _ = build()
    for x in XS:
        assert app.number_input(key=f"rg_s_pred_{x}").value == pytest.approx(result.means[x])
    shown = metrics(app)
    intercept = float(result.coefficients.loc[result.coefficients["項目"] == "截距", "估計值"].iloc[0])
    assert float(shown["Avg Thickness 預測值"]) == pytest.approx(intercept, rel=1e-5)
    assert any("內插" in s.value for s in app.success)


def test_typed_values_give_the_same_numbers_as_core():
    app = open_page(demo=True)
    point = {"HF Power": 505.0, "LF Power": 95.5, "Gas Flow": 207.0}
    for x, v in point.items():
        app.number_input(key=f"rg_s_pred_{x}").set_value(v)
    app.run()
    assert not problems(app), problems(app)
    _, _, result, _ = build()
    expected = pr.predict_one(result, point).table.iloc[0]
    shown = metrics(app)
    assert float(shown["Avg Thickness 預測值"]) == pytest.approx(expected["預測值"], rel=1e-5)
    ci = parse_interval(shown["95% 信賴區間（平均值）"])
    pi = parse_interval(shown["95% 預測區間（單筆）"])
    assert ci[0] == pytest.approx(expected["95% 信賴區間下限"], rel=1e-4) and ci[1] == pytest.approx(expected["95% 信賴區間上限"], rel=1e-4)
    assert pi[0] == pytest.approx(expected["95% 預測區間下限"], rel=1e-4) and pi[1] == pytest.approx(expected["95% 預測區間上限"], rel=1e-4)


def test_confidence_level_selector_changes_interval_width():
    app = open_page(demo=True)
    narrow = parse_interval(metrics(app)["95% 預測區間（單筆）"])
    app.selectbox(key="rg_s_pred_alpha").set_value(0.01).run()
    assert not problems(app)
    wide = parse_interval(metrics(app)["99% 預測區間（單筆）"])
    assert (wide[1] - wide[0]) > (narrow[1] - narrow[0])


def test_out_of_range_input_shows_an_extrapolation_error():
    app = open_page(demo=True)
    _, _, result, _ = build()
    top = ranges_of(result)["HF Power"][1]
    app.number_input(key="rg_s_pred_HF Power").set_value(top + 50).run()
    assert not problems(app), problems(app)
    assert any("外插" in w.value and "HF Power 高於最大值" in w.value for w in app.warning)


def test_changing_the_model_changes_the_prediction_without_error():
    app = open_page(demo=True)
    _, _, result, _ = build()
    r = ranges_of(result)
    point = {"HF Power": r["HF Power"][2] + 20, "LF Power": r["LF Power"][2] - 10, "Gas Flow": r["Gas Flow"][0] + 1}
    for x, v in point.items():
        app.number_input(key=f"rg_s_pred_{x}").set_value(v)
    app.run()
    linear = float(metrics(app)["Avg Thickness 預測值"])
    app.selectbox(key="rg_s_degree").set_value(2).run()
    app.checkbox(key="rg_s_interaction").set_value(True).run()
    assert not problems(app), problems(app)
    _, _, quad, _ = build(degree=2, interactions=True)
    shown = float(metrics(app)["Avg Thickness 預測值"])
    assert shown == pytest.approx(pr.predict_one(quad, point).table["預測值"].iloc[0], rel=1e-5)
    assert abs(shown - linear) > 1.0  # 二次＋交互作用的預測在偏離中心處與直線不同（Gas Flow 有明顯彎曲）


def test_reset_button_restores_the_means():
    app = open_page(demo=True)
    _, _, result, _ = build()
    app.number_input(key="rg_s_pred_LF Power").set_value(80.0).run()
    assert app.number_input(key="rg_s_pred_LF Power").value == 80.0
    app.button(key="rg_pred_reset").click().run()
    assert not problems(app), problems(app)
    for x in XS:
        assert app.number_input(key=f"rg_s_pred_{x}").value == pytest.approx(result.means[x])


def test_inputs_are_kept_when_leaving_and_returning(monkeypatch):
    app = open_page(demo=True)
    app.number_input(key="rg_s_pred_Gas Flow").set_value(190.0).run()
    app.switch_page("views/home.py").run()
    app.switch_page("views/regression.py").run()
    assert not problems(app), problems(app)
    assert app.number_input(key="rg_s_pred_Gas Flow").value == 190.0


def test_sweep_chart_matches_core_and_marks_the_extrapolation_zone():
    app = open_page(demo=True)
    app.selectbox(key="rg_s_degree").set_value(2).run()
    app.selectbox(key="rg_s_pred_sweep").set_value("Gas Flow").run()
    assert not problems(app), problems(app)
    chart = next(c for c in app.get("plotly_chart") if "隨 Gas Flow 變化" in json.loads(c.proto.spec)["layout"]["title"]["text"])
    spec = json.loads(chart.proto.spec)
    line = next(t for t in spec["data"] if t.get("name") == "預測值")
    _, _, result, _ = build(degree=2)
    base = pr.default_inputs(result)
    expected = pr.sweep(result, base, "Gas Flow").table
    np.testing.assert_allclose(decode(line["x"]), expected["Gas Flow"], rtol=1e-9)
    np.testing.assert_allclose(decode(line["y"]), expected["預測值"], rtol=1e-5)
    assert len(spec["layout"]["shapes"]) == 2  # 左右各一塊外插區


def test_batch_table_has_a_row_with_the_means_and_a_download_button():
    app = open_page(demo=True)
    assert not problems(app), problems(app)
    _, _, result, _ = build()
    batch = next(t for t in tables(app) if "外插檢查" in t.columns)
    assert len(batch) == 1
    assert batch["預測值"].iloc[0] == pytest.approx(pr.predict_one(result, pr.default_inputs(result)).table["預測值"].iloc[0], rel=1e-5)
    assert batch["外插檢查"].iloc[0] == pr.STATUS_OK
    assert any("下載預測結果" in b.proto.label for b in app.get("download_button"))


def test_no_intercept_model_prediction_page_works():
    app = open_page(demo=True)
    app.checkbox(key="rg_s_intercept").set_value(False).run()
    assert not problems(app), problems(app)
    _, _, result, _ = build(intercept=False)
    point = pr.default_inputs(result)
    assert float(metrics(app)["Avg Thickness 預測值"]) == pytest.approx(pr.predict_one(result, point).table["預測值"].iloc[0], rel=1e-5)


def test_single_predictor_model_has_one_input():
    app = open_page(demo=True)
    app.multiselect(key="rg_s_x").set_value(["HF Power"]).run()
    assert not problems(app), problems(app)
    assert not any(k.startswith("rg_s_pred_") and k not in ("rg_s_pred_HF Power", "rg_s_pred_alpha", "rg_s_pred_sweep") for k in [n.key for n in app.number_input])
    assert float(metrics(app)["Avg Thickness 預測值"]) > 0


def test_extrapolation_profile_figure_really_renders():
    from core.graph_engine import THEMES

    _, _, result, _ = build(degree=2, interactions=True)
    swept = pr.sweep(result, pr.default_inputs(result), "Gas Flow")
    point = {"x": pr.default_inputs(result)["Gas Flow"], "y": 100.0}
    for mode in ("light", "dark"):
        fig = rf.prediction_profile_figure(result, swept, "Gas Flow", point, mode)
        assert fig.layout.font.color == THEMES[mode]["text"]
        png = fig.to_image(format="png", width=900, height=430)
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
