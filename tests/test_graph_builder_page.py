"""Graph Builder 頁面：以 AppTest 實際操作 widget，確認各圖表能繪製、設定能保存與載入。"""
import pytest
from streamlit.testing.v1 import AppTest

from tests.test_processing_page import make_app
from core import graph_spec as gs

PAGE = "views/graph_builder.py"


def open_page(with_data: bool = True) -> AppTest:
    app = make_app(with_data)
    app.switch_page(PAGE)
    return app.run()


def widget(app: AppTest, name: str):
    return app.selectbox(key=f"gb_s_{name}")


def problems(app: AppTest) -> list[str]:
    return [e.value for e in app.exception] + [w.value for w in app.warning] + [e.value for e in app.error]


def test_page_without_data_shows_guidance():
    app = open_page(with_data=False)
    assert not app.exception
    assert any("尚未匯入資料" in i.value for i in app.info)


def test_default_page_draws_a_scatter_without_problems():
    app = open_page()
    assert not problems(app), problems(app)
    assert widget(app, "chart").value == "scatter"
    assert widget(app, "x").value == "HF Power" and widget(app, "y").value == "LF Power"
    assert len(app.get("plotly_chart")) == 1


@pytest.mark.parametrize("chart", gs.CHART_ORDER)
def test_every_chart_type_renders(chart):
    app = open_page()
    widget(app, "chart").set_value(chart).run()
    assert not problems(app), (chart, problems(app))
    assert len(app.get("plotly_chart")) == 1, chart


def test_incomplete_selection_shows_info_not_error():
    app = open_page()
    widget(app, "y").set_value(None).run()  # 散佈圖缺 Y
    assert not app.exception and not app.error
    assert any("請選擇" in i.value or "Y" in i.value for i in app.info)
    assert len(app.get("plotly_chart")) == 0


def test_color_and_facet_grouping():
    app = open_page()
    widget(app, "y").set_value("Avg Thickness")
    widget(app, "color").set_value("Chamber")
    widget(app, "facet").set_value("Recipe").run()
    assert not problems(app), problems(app)


def test_identifier_with_too_many_levels_is_not_offered_for_color():
    app = open_page()
    options = [o for o in widget(app, "color").options]
    assert not any("Wafer ID" in str(o) for o in options)  # 25 種 > 8 種上限，選單裡不提供
    assert any("Wafer ID" in c.value for c in app.caption)  # 並說明被隱藏的原因


def test_switch_to_raw_data_source():
    app = open_page()
    app.radio(key="gb_s_source").set_value("raw").run()
    assert not problems(app), problems(app)
    assert any("255 列" in c.value for c in app.caption)


def test_processed_data_source_follows_processing_steps():
    from core.pipeline import make_step

    app = open_page()
    pipeline = app.session_state["pipeline"]
    pipeline.apply(make_step("duplicates", columns=None, keep="first", action="drop"))  # 刪除 5 筆重複
    pipeline.apply(make_step("transform", method="log10", column="Avg Thickness", new_name="log10(Avg Thickness)"))
    app.run()
    assert not problems(app), problems(app)
    assert any("250 列 × 14 欄" in c.value for c in app.caption)  # 處理後：250 列、多一個新欄位
    assert "log10(Avg Thickness)" in [str(o) for o in widget(app, "y").options] or any("log10(Avg Thickness)" in str(o) for o in widget(app, "y").options)
    app.radio(key="gb_s_source").set_value("raw").run()
    assert any("255 列 × 13 欄" in c.value for c in app.caption)  # 原始資料不受處理影響


def test_settings_survive_page_navigation():
    app = open_page()
    widget(app, "chart").set_value("histogram").run()
    widget(app, "x").set_value("Vth").run()
    app.switch_page("views/data_processing.py").run()
    app.switch_page(PAGE).run()
    assert widget(app, "chart").value == "histogram" and widget(app, "x").value == "Vth"


def test_save_then_load_configuration_restores_settings():
    app = open_page()
    widget(app, "x").set_value("Gas Flow")
    widget(app, "y").set_value("Vth").run()
    app.text_input(key="gbbtn_name").set_value("我的設定").run()
    app.button(key="gbbtn_save").click().run()
    assert "我的設定" in app.session_state["gbstore_saved"]
    widget(app, "chart").set_value("box").run()
    widget(app, "chart").set_value("scatter").run()
    widget(app, "x").set_value("Pressure").run()
    app.button(key="gbbtn_load").click().run()
    assert not app.exception
    assert widget(app, "x").value == "Gas Flow" and widget(app, "y").value == "Vth"


def test_loading_a_config_with_missing_columns_clears_them_and_warns():
    app = open_page()
    spec = {**gs.DEFAULT_SPEC, "chart": "scatter", "x": "HF Power", "y": "不存在的欄位"}
    app.session_state["gbstore_saved"] = {"舊設定": spec}
    app.run()
    app.button(key="gbbtn_load").click().run()
    assert not app.exception
    assert widget(app, "y").value is None and widget(app, "x").value == "HF Power"
    assert any("不存在的欄位" in w.value for w in app.warning)


def test_option_widgets_change_the_chart_settings():
    app = open_page()
    widget(app, "chart").set_value("regression").run()
    widget(app, "degree").set_value(2).run()
    assert not problems(app), problems(app)
    assert widget(app, "degree").value == 2
