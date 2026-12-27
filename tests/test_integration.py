"""跨頁整合：更換資料、復原／重做、完整流程（匯入→前處理→各分析→匯出→儲存→重新載入）。"""
import io
import zipfile

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from core import pipeline as pl
from core import project as pj
from tests.test_effects_pages import DEMO, _load_demo
from tests.test_processing_page import ROOT, SAMPLE, make_app
from tests.test_project_page import button, folder, open_page, pick  # noqa: F401  (folder 是 fixture)
from tests.test_stats_pages import problems

PAGES = ["views/data_processing.py", "views/graph_builder.py", "views/descriptive_statistics.py", "views/correlation.py", "views/regression.py", "views/project_export.py"]
SETTINGS = {
    "gb_s_chart": "scatter", "gb_s_x": "HF Power", "gb_s_y": "Avg Thickness", "gb_s_color": "Chamber",
    "ds_s_vars": ["Avg Thickness", "Vth"], "ds_s_by": "Chamber",
    "co_s_cols": ["HF Power", "LF Power", "Avg Thickness"], "co_s_method": "kendall",
    "rg_s_y": "Avg Thickness", "rg_s_x": ["HF Power", "LF Power", "Gas Flow"], "rg_s_degree": 2, "rg_s_interaction": True,
}


def load_other(app: AppTest, path=DEMO):
    helper = AppTest.from_function(_load_demo, default_timeout=60)
    helper.session_state["_content"] = path.read_bytes()
    helper.run()
    assert not helper.exception
    for name in ("dataset", "pipeline", "dataset_version"):
        app.session_state[name] = helper.session_state[name]


@pytest.mark.parametrize("page", PAGES)
def test_every_page_survives_replacing_the_dataset_with_different_columns(page):
    """設定都指向「Avg Thickness」「Chamber」等欄位，但換成沒有這些欄位的資料後，每一頁都不能出現例外。"""
    app = make_app()
    for key, value in SETTINGS.items():
        app.session_state[key] = value
    app.switch_page("views/graph_builder.py")
    app.run()
    assert not app.exception
    load_other(app)
    app.switch_page(page)
    app.run()
    assert not app.exception, [e.value for e in app.exception]
    assert problems(app) == [], problems(app)


@pytest.mark.parametrize("page", PAGES)
def test_every_page_after_a_second_visit_has_no_exception(page):
    app = make_app()
    for key, value in SETTINGS.items():
        app.session_state[key] = value
    for target in ["views/home.py", page, "views/home.py", page]:
        app.switch_page(target)
        app.run()
        assert not app.exception and problems(app) == []


def test_undo_and_redo_flow_through_to_the_analysis_pages():
    app = make_app()
    for key, value in SETTINGS.items():
        app.session_state[key] = value
    pipeline = app.session_state["pipeline"]
    n_all = len(pipeline.current.df)
    pipeline.apply(pl.make_step("filter", conditions=[{"column": "HF Power", "op": ">", "value": 490}], combine="AND", action="keep"))
    n_filtered = len(pipeline.current.df)
    assert n_filtered < n_all

    import re

    def regression_n():
        """迴歸頁顯示的「有效資料 N 筆」（已排除缺失值）。"""
        app.switch_page("views/regression.py")
        app.run()
        assert not app.exception and problems(app) == []
        found = re.findall(r"有效資料 ([\d,]+) 筆", " ".join(m.value for m in app.markdown))
        assert found
        return int(found[0].replace(",", ""))

    def expected(df):
        return len(df[["Avg Thickness", "HF Power", "LF Power", "Gas Flow"]].dropna())

    with_filter = regression_n()
    assert with_filter == expected(pipeline.current.df)
    pipeline.undo()
    without_filter = regression_n()
    assert without_filter == expected(pipeline.current.df) and without_filter > with_filter
    pipeline.redo()
    assert regression_n() == with_filter and len(pipeline.current.df) == n_filtered


def test_end_to_end_flow_with_save_reload_and_exports(folder):
    """資料→前處理→設定各頁→匯出→存專案→全新工作階段載入→結果與原本逐項一致。"""
    app = make_app()
    for key, value in SETTINGS.items():
        app.session_state[key] = value
    pipeline = app.session_state["pipeline"]
    pipeline.apply(pl.make_step("duplicates", action="drop", keep="first", columns=[]))
    pipeline.apply(pl.make_step("filter", conditions=[{"column": "HF Power", "op": ">", "value": 480}], combine="AND", action="keep"))
    rows = len(pipeline.current.df)
    app.session_state["gbstore_saved"] = {"關係圖": {"chart": "scatter", "x": "HF Power", "y": "Avg Thickness"}}

    for page in PAGES[1:5]:
        app.switch_page(page)
        app.run()
        assert not app.exception and problems(app) == [], page

    app.switch_page("views/project_export.py")
    app.run()
    button(app, "產生分析結果與圖表").click()
    app.run()
    assert not app.exception and problems(app) == []
    made = app.session_state["pj_exports"]
    with zipfile.ZipFile(io.BytesIO(made["zip"])) as archive:
        names = archive.namelist()
        assert "專案檔.sga.json" in names
        processed_csv = [n for n in names if n.startswith("處理後資料/") and n.endswith(".csv")]
        frame = pd.read_csv(io.BytesIO(archive.read(processed_csv[0])), encoding="utf-8-sig")
    assert len(frame) == rows

    app.text_input(key="pj_name").set_value("整合測試")
    button(app, "儲存到 projects").click()
    app.run()
    assert not app.exception
    path = folder / ("整合測試" + pj.FILE_SUFFIX)

    fresh = open_page(with_data=False)
    fresh = pick(fresh, path)
    button(fresh, "載入專案").click()
    fresh.run()
    assert not fresh.exception and problems(fresh) == []
    assert len(fresh.session_state["pipeline"].current.df) == rows and fresh.session_state["pipeline"].pointer == 2
    button(fresh, "重新計算並比對").click()
    fresh.run()
    assert not fresh.exception and not fresh.warning
    assert len([s for s in fresh.success if "完全一致" in s.value]) == 3

    for page in PAGES[1:5]:  # 載入後每個分頁都能開
        fresh.switch_page(page)
        fresh.run()
        assert not fresh.exception and problems(fresh) == [], page
