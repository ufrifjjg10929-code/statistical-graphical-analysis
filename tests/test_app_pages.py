"""以 Streamlit 內建 AppTest 確認頁面可執行，且資料狀態能顯示在匯入頁。"""
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parent.parent


def test_home_runs():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert app.title[0].value == "Statistical Graphical Analysis 工程數據分析小工具"


def test_import_page_with_loaded_data():
    from core import data_loader as loader

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    app.switch_page("views/data_import.py").run()
    assert not app.exception

    content = (ROOT / "sample_data" / "simulated_process_data.csv").read_bytes()

    def load():
        from core import data_loader
        from utils import session_manager
        import streamlit as st

        session_manager.init_state()
        session_manager.set_dataset(
            st.session_state["_content"], "sim.csv",
            data_loader.load_file(st.session_state["_content"], "sim.csv"),
        )

    helper = AppTest.from_function(load, default_timeout=60)
    helper.session_state["_content"] = content
    helper.run()
    assert not helper.exception

    app.session_state["dataset"] = helper.session_state["dataset"]
    app.run()
    assert not app.exception
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["資料筆數"] == "255"
    assert metrics["欄位數量"] == "13"
    assert metrics["重複資料（列）"] == "5"
    assert loader.get_extension("sim.CSV") == ".csv"
