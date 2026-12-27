"""資料前處理頁面：以 AppTest 實際操作各區塊，確認不報錯、按鈕能寫入並復原處理步驟。"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parent.parent
SAMPLE = ROOT / "sample_data" / "simulated_process_data.csv"
SECTIONS = ["資料結構", "欄位分割", "缺失值", "重複資料", "離群值", "資料篩選", "欄位轉換", "處理紀錄與匯出"]


def _load_into_session():
    import streamlit as st

    from core import data_loader
    from utils import session_manager

    session_manager.init_state()
    content = st.session_state["_content"]
    session_manager.set_dataset(content, "sim.csv", data_loader.load_file(content, "sim.csv"))


def make_app(with_data: bool = True) -> AppTest:
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    app.switch_page("views/data_processing.py")
    if with_data:
        helper = AppTest.from_function(_load_into_session, default_timeout=60)
        helper.session_state["_content"] = SAMPLE.read_bytes()
        helper.run()
        assert not helper.exception
        for name in ("dataset", "pipeline", "dataset_version"):
            app.session_state[name] = helper.session_state[name]
    return app


def widget_key(app: AppTest, name: str) -> str:
    return f"dp_{name}_{app.session_state['dataset_version']}_{app.session_state['pipeline'].version}"


def test_page_without_data_shows_guidance():
    app = make_app(with_data=False).run()
    assert not app.exception
    assert any("尚未匯入資料" in i.value for i in app.info)


@pytest.mark.parametrize("section", SECTIONS)
def test_every_section_renders(section):
    app = make_app()
    app.session_state["dp_section"] = section
    app.run()
    assert not app.exception, [e.value for e in app.exception]
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["原始資料（Raw）"] == "255 列 × 13 欄"
    assert metrics["已套用步驟"] == "0 / 0"


def test_apply_missing_fill_then_undo_redo_restore():
    app = make_app().run()
    app.radio(key=widget_key(app, "miss_method")).set_value("median").run()
    assert not app.exception
    app.button(key=widget_key(app, "miss_apply")).click().run()
    assert not app.exception, [e.value for e in app.exception]

    pipeline = app.session_state["pipeline"]
    assert pipeline.pointer == 1 and pipeline.steps[0]["type"] == "missing"
    assert pipeline.current.df[["Gas Flow", "Pressure", "Vth", "Yield"]].isna().sum().sum() == 0
    assert any("已套用" in s.value for s in app.success)
    assert app.session_state["dataset"].raw.isna().sum().sum() > 0  # Raw 不受影響

    app.button(key="dp_undo").click().run()
    assert app.session_state["pipeline"].pointer == 0 and not app.exception
    app.button(key="dp_redo").click().run()
    assert app.session_state["pipeline"].pointer == 1
    app.button(key="dp_restore").click().run()
    assert app.session_state["pipeline"].pointer == 0 and app.session_state["pipeline"].can_redo


def test_outlier_remove_requires_confirmation():
    app = make_app()
    app.session_state["dp_section"] = "離群值"
    app.run()
    app.multiselect(key=widget_key(app, "out_cols")).set_value(["Avg Thickness"]).run()
    app.radio(key=widget_key(app, "out_action")).set_value("remove").run()
    assert not app.exception
    apply_button = app.button(key=widget_key(app, "out_apply"))
    assert apply_button.disabled  # 未勾選確認前不可執行
    app.checkbox(key=widget_key(app, "out_confirm")).check().run()
    app.button(key=widget_key(app, "out_apply")).click().run()
    assert not app.exception, [e.value for e in app.exception]
    pipeline = app.session_state["pipeline"]
    assert pipeline.pointer == 1 and len(pipeline.current.df) < 255


def test_outlier_default_only_flags():
    app = make_app()
    app.session_state["dp_section"] = "離群值"
    app.run()
    app.button(key=widget_key(app, "out_apply")).click().run()
    pipeline = app.session_state["pipeline"]
    assert len(pipeline.current.df) == 255 and pipeline.steps[0]["params"]["action"] == "flag"


def test_transform_formula_error_is_shown_not_raised():
    app = make_app()
    app.session_state["dp_section"] = "欄位轉換"
    app.run()
    app.radio(key=widget_key(app, "tr_mode")).set_value("formula").run()
    app.text_input(key=widget_key(app, "tr_formula")).set_value("__import__('os').getcwd()").run()
    assert not app.exception
    assert any("公式" in w.value or "不支援" in w.value or "不允許" in w.value for w in app.warning), [w.value for w in app.warning]
    assert app.session_state["pipeline"].pointer == 0


def test_schema_edit_resets_steps():
    from utils import session_manager  # noqa: F401  確認模組可匯入

    app = make_app().run()
    app.radio(key=widget_key(app, "miss_method")).set_value("median").run()
    app.button(key=widget_key(app, "miss_apply")).click().run()
    assert app.session_state["pipeline"].pointer == 1

    app.switch_page("views/data_import.py").run()
    assert not app.exception
    assert any("資料前處理步驟" in w.value for w in app.warning)
