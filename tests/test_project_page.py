"""專案與匯出頁：以 AppTest 實際操作儲存／載入／驗證／匯出流程。"""
import io
import json
import zipfile

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from core import project as pj
from tests.test_processing_page import ROOT, SAMPLE, make_app
from tests.test_stats_pages import problems

PAGE = "views/project_export.py"


@pytest.fixture()
def folder(tmp_path, monkeypatch):
    from utils import project_session as ps

    monkeypatch.setattr(ps, "PROJECTS_DIR", tmp_path / "projects")
    data = tmp_path / "data"  # 放一份與匯入內容相同、檔名也相同（sim.csv）的資料檔，讓「自動找到資料檔」成立
    data.mkdir()
    (data / "sim.csv").write_bytes(SAMPLE.read_bytes())
    monkeypatch.setattr(ps, "SAMPLE_DIR", data)
    return tmp_path / "projects"


def open_page(with_data=True, settings=None, graphs=None):
    app = make_app(with_data)
    for key, value in (settings or {}).items():
        app.session_state[key] = value
    if graphs is not None:
        app.session_state["gbstore_saved"] = graphs
    app.switch_page(PAGE)
    return app.run()


def button(app, label_part):
    for b in app.button:
        if label_part in b.label:
            return b
    raise AssertionError(f"找不到按鈕：{label_part}（有：{[b.label for b in app.button]}）")


def texts(app):
    out = []
    for group in (app.success, app.info, app.warning, app.error, app.caption, app.markdown, app.code):
        out += [e.value for e in group]
    return "\n".join(out)


SETTINGS = {
    "ds_s_vars": ["Avg Thickness", "Vth"], "co_s_cols": ["HF Power", "LF Power", "Gas Flow", "Avg Thickness"], "co_s_method": "spearman",
    "rg_s_y": "Avg Thickness", "rg_s_x": ["HF Power", "LF Power", "Gas Flow"], "rg_s_degree": 2, "rg_s_interaction": True,
}


def test_page_without_data_has_guidance_and_no_error(folder):
    app = open_page(with_data=False)
    assert not app.exception and not app.error
    assert any("尚未匯入資料" in i.value for i in app.info)


def test_page_with_data_renders(folder):
    app = open_page()
    assert not app.exception and problems(app) == []
    assert [t.label for t in app.tabs] == ["專案：儲存與載入", "匯出結果"]


def test_save_to_folder_writes_a_valid_project(folder):
    app = open_page(settings=SETTINGS, graphs={"我的圖": {"chart": "box", "y": "Vth"}})
    app.text_input(key="pj_name").set_value("膜厚模型 v1")
    app.text_input(key="pj_path").set_value(r"D:\data\sim.csv")
    button(app, "儲存到 projects").click()
    app.run()
    assert not app.exception and problems(app) == []
    saved = folder / ("膜厚模型 v1" + pj.FILE_SUFFIX)
    assert saved.exists()
    project = pj.project_from_bytes(saved.read_bytes())
    assert project["source"]["file_name"] == "sim.csv" and project["source"]["path"] == r"D:\data\sim.csv"
    assert project["source"]["sha256"] and project["settings"]["rg_s_degree"] == 2
    assert project["graph_configs"] == {"我的圖": {"chart": "box", "y": "Vth"}}
    assert set(project["results"]) == {"descriptive", "correlation", "regression"}


def test_save_asks_before_overwriting(folder):
    app = open_page(settings=SETTINGS)
    app.text_input(key="pj_name").set_value("甲")
    button(app, "儲存到 projects").click()
    app.run()
    app = open_page(settings=SETTINGS)
    app.text_input(key="pj_name").set_value("甲")
    app.run()
    assert button(app, "儲存到 projects").disabled
    app.checkbox(key="pj_overwrite").check()
    app.run()
    assert not button(app, "儲存到 projects").disabled


def test_save_without_results_has_empty_results(folder):
    app = open_page(settings=SETTINGS)
    app.text_input(key="pj_name").set_value("無結果")
    app.checkbox(key="pj_results").uncheck()
    button(app, "儲存到 projects").click()
    app.run()
    project = pj.project_from_bytes((folder / ("無結果" + pj.FILE_SUFFIX)).read_bytes())
    assert project["results"] == {}


def test_generate_download_file(folder):
    app = open_page(settings=SETTINGS)
    button(app, "產生專案檔").click()
    app.run()
    assert not app.exception
    built = app.session_state["pj_built"]
    assert built["name"].endswith(pj.FILE_SUFFIX)
    assert pj.project_from_bytes(built["bytes"])["settings"]["rg_s_y"] == "Avg Thickness"


def test_empty_name_disables_saving(folder):
    app = open_page()
    app.text_input(key="pj_name").set_value("   ")
    app.run()
    assert button(app, "儲存到 projects").disabled and button(app, "產生專案檔").disabled


# ------------------------------------------------------------------ 載入
def save_project(folder, **kwargs):
    from utils import project_session as ps

    app = open_page(settings=kwargs.get("settings", SETTINGS), graphs=kwargs.get("graphs"))
    pipeline = app.session_state["pipeline"]
    for step in kwargs.get("steps", []):
        pipeline.apply(step)
    app.text_input(key="pj_name").set_value(kwargs.get("name", "測試"))
    button(app, "儲存到 projects").click()
    app.run()
    assert not app.exception
    return folder / (kwargs.get("name", "測試") + pj.FILE_SUFFIX)


def pick(app, path):
    app.selectbox(key="pj_pick").set_value(str(path))
    return app.run()


def test_load_round_trip_restores_everything_and_results_match(folder):
    from core import pipeline as pl

    steps = [pl.make_step("duplicates", action="drop", keep="first", columns=[]),
             pl.make_step("filter", conditions=[{"column": "HF Power", "op": ">", "value": 480}], combine="AND", action="keep")]
    path = save_project(folder, steps=steps, graphs={"圖": {"chart": "scatter", "x": "HF Power", "y": "Vth"}})

    app = open_page(with_data=False)  # 全新工作階段，沒有資料
    app = pick(app, path)
    assert not app.exception and any("已找到資料檔" in s.value for s in app.success)
    button(app, "載入專案").click()
    app.run()
    assert not app.exception and problems(app) == []

    pipeline = app.session_state["pipeline"]
    assert len(pipeline.steps) == 2 and pipeline.pointer == 2
    assert app.session_state["rg_s_y"] == "Avg Thickness" and app.session_state["rg_s_degree"] == 2
    assert app.session_state["co_s_method"] == "spearman"
    assert app.session_state["gbstore_saved"] == {"圖": {"chart": "scatter", "x": "HF Power", "y": "Vth"}}
    assert app.session_state["dataset"].file_name == "sim.csv"

    button(app, "重新計算並比對").click()
    app.run()
    assert not app.exception
    assert {s.value for s in app.success if "完全一致" in s.value} == {"描述統計：與儲存時完全一致", "相關性分析：與儲存時完全一致", "迴歸分析：與儲存時完全一致"}
    assert not app.warning


def test_load_replaces_existing_data_and_stale_settings(folder):
    path = save_project(folder)
    app = open_page(settings={"rg_s_y": "Vth", "rg_s_x": ["Idsat"], "gb_s_old": 1})
    app = pick(app, path)
    button(app, "載入專案").click()
    app.run()
    assert not app.exception
    assert app.session_state["rg_s_y"] == "Avg Thickness" and "gb_s_old" not in app.session_state


def test_modified_data_file_is_not_found_and_asks_to_respecify(folder, tmp_path, monkeypatch):
    from utils import project_session as ps

    path = save_project(folder)
    # 讓程式找不到原始檔：搜尋目錄全部換成空資料夾
    empty = tmp_path / "空"
    empty.mkdir()
    monkeypatch.setattr(ps, "SAMPLE_DIR", empty)
    monkeypatch.setattr(ps, "ROOT", empty)
    monkeypatch.chdir(empty)
    app = open_page(with_data=False)
    app = pick(app, path)
    assert not app.exception
    assert any("重新指定資料來源" in w.value for w in app.warning)
    assert button(app, "載入專案").disabled


def test_typed_path_to_moved_file_loads(folder, tmp_path, monkeypatch):
    from utils import project_session as ps

    path = save_project(folder)
    moved = tmp_path / "別處" / "新名字.csv"
    moved.parent.mkdir()
    moved.write_bytes(SAMPLE.read_bytes())
    empty = tmp_path / "空"
    empty.mkdir()
    monkeypatch.setattr(ps, "SAMPLE_DIR", empty)
    monkeypatch.setattr(ps, "ROOT", empty)
    monkeypatch.chdir(empty)
    app = open_page(with_data=False)
    app = pick(app, path)
    app.text_input(key="pj_data_path").set_value(str(moved))
    app.run()
    assert any("完全相同" in s.value for s in app.success)
    assert not button(app, "載入專案").disabled
    button(app, "載入專案").click()
    app.run()
    assert not app.exception and app.session_state["dataset"].file_name == "新名字.csv"
    assert app.session_state["rg_s_y"] == "Avg Thickness"


def test_different_data_needs_force_and_warns(folder, tmp_path, monkeypatch):
    from utils import project_session as ps

    path = save_project(folder)
    other = tmp_path / "別處" / "other.csv"
    other.parent.mkdir()
    df = pd.read_csv(SAMPLE).head(120)
    df.to_csv(other, index=False, encoding="utf-8-sig")
    empty = tmp_path / "空"
    empty.mkdir()
    monkeypatch.setattr(ps, "SAMPLE_DIR", empty)
    monkeypatch.setattr(ps, "ROOT", empty)
    monkeypatch.chdir(empty)
    app = open_page(with_data=False)
    app = pick(app, path)
    app.text_input(key="pj_data_path").set_value(str(other))
    app.run()
    assert any("不同" in w.value for w in app.warning) and button(app, "載入專案").disabled
    app.checkbox(key="pj_force").check()
    app.run()
    assert not button(app, "載入專案").disabled
    button(app, "載入專案").click()
    app.run()
    assert not app.exception
    assert len(app.session_state["pipeline"].base.df) == 120 and app.session_state["rg_s_y"] == "Avg Thickness"
    button(app, "重新計算並比對").click()
    app.run()
    assert not app.exception and any("有" in w.value and "處不同" in w.value for w in app.warning)


def test_wrong_extension_path_is_rejected_with_message(folder, tmp_path, monkeypatch):
    from utils import project_session as ps

    path = save_project(folder)
    empty = tmp_path / "空"
    empty.mkdir()
    monkeypatch.setattr(ps, "SAMPLE_DIR", empty)
    monkeypatch.setattr(ps, "ROOT", empty)
    monkeypatch.chdir(empty)
    app = open_page(with_data=False)
    app = pick(app, path)
    app.text_input(key="pj_data_path").set_value(str(tmp_path / "x.txt"))
    app.run()
    assert not app.exception and any("必須指向" in e.value for e in app.error)
    app.text_input(key="pj_data_path").set_value(str(tmp_path / "不存在.csv"))
    app.run()
    assert not app.exception and any("無法讀取這個路徑" in e.value for e in app.error)


def test_corrupt_project_file_shows_error_not_exception(folder):
    folder.mkdir(parents=True)
    bad = folder / ("壞檔" + pj.FILE_SUFFIX)
    bad.write_bytes(b"{ not json")
    app = open_page(with_data=False)
    app = pick(app, bad)
    assert not app.exception and any("JSON" in e.value for e in app.error)


def test_project_without_results_says_cannot_compare(folder):
    from utils import project_session as ps

    app = open_page(settings=SETTINGS)
    app.text_input(key="pj_name").set_value("無摘要")
    app.checkbox(key="pj_results").uncheck()
    button(app, "儲存到 projects").click()
    app.run()
    path = folder / ("無摘要" + pj.FILE_SUFFIX)
    app = open_page(with_data=False)
    app = pick(app, path)
    button(app, "載入專案").click()
    app.run()
    assert not app.exception and any("沒有保存分析結果摘要" in c.value for c in app.caption)


# ------------------------------------------------------------------ 匯出
def test_export_tab_data_downloads_exist(folder):
    app = open_page()
    assert not app.exception and problems(app) == []
    app.radio(key="pj_export_source").set_value("raw")
    app.run()
    assert not app.exception


def test_make_export_bundle_with_default_settings(folder):
    app = open_page()
    button(app, "產生分析結果與圖表").click()
    app.run()
    assert not app.exception and problems(app) == []
    made = app.session_state["pj_exports"]
    assert set(made["entries"]) == {"描述統計.xlsx", "相關矩陣.xlsx", "迴歸結果.xlsx"}
    with zipfile.ZipFile(io.BytesIO(made["zip"])) as archive:
        names = archive.namelist()
    assert any(n.startswith("處理後資料/") for n in names) and "專案檔.sga.json" in names and "說明.txt" in names
    assert made["charts"] == 0 and any("沒有完整的設定" in n for n in made["notes"])  # Graph Builder 尚未設定時不硬湊圖


def test_export_includes_current_and_saved_graphs(folder):
    graphs = {"膜厚對功率": {"chart": "scatter", "x": "HF Power", "y": "Avg Thickness"}}
    app = open_page(settings={"gb_s_chart": "box", "gb_s_y": "Vth"}, graphs=graphs)
    button(app, "產生分析結果與圖表").click()
    app.run()
    assert not app.exception and problems(app) == []
    made = app.session_state["pj_exports"]
    with zipfile.ZipFile(io.BytesIO(made["zip"])) as archive:
        names = [n for n in archive.namelist() if n.startswith("圖表/")]
        html = {n: archive.read(n) for n in names}
    assert sorted(names) == ["圖表/目前的圖.html", "圖表/膜厚對功率.html"]
    assert all(b"plotly" in v.lower() for v in html.values())


def test_export_numbers_match_the_pages(folder):
    app = open_page(settings=SETTINGS)
    button(app, "產生分析結果與圖表").click()
    app.run()
    made = app.session_state["pj_exports"]
    corr = pd.read_excel(io.BytesIO(made["entries"]["相關矩陣.xlsx"]), sheet_name=None)
    assert corr  # 有內容
    from scipy import stats

    df = pd.read_csv(SAMPLE)
    pair = df[["HF Power", "Avg Thickness"]].dropna()
    expected = stats.spearmanr(pair["HF Power"], pair["Avg Thickness"])[0]
    matrix_sheet = next(s for s in corr.values() if "HF Power" in s.columns and "Avg Thickness" in s.columns)
    matrix = matrix_sheet.set_index(matrix_sheet.columns[0])
    assert float(matrix.loc["HF Power", "Avg Thickness"]) == pytest.approx(expected, abs=1e-6)


def test_stale_export_warns_after_settings_change(folder):
    app = open_page(settings=SETTINGS)
    button(app, "產生分析結果與圖表").click()
    app.run()
    assert not any("舊的" in w.value for w in app.warning)
    app.session_state["rg_s_degree"] = 1
    app.run()
    assert any("舊的" in w.value for w in app.warning)


def test_export_without_valid_regression_settings_still_works(folder):
    app = open_page(settings={"rg_s_y": "不存在的欄位", "rg_s_x": ["也不存在"]})
    button(app, "產生分析結果與圖表").click()
    app.run()
    assert not app.exception and problems(app) == []


# ----------------------------------------------------------------- PDF 結論報告
def test_report_section_renders_with_controls(folder):
    app = open_page()
    assert not app.exception and problems(app) == []
    assert any("PDF 結論報告" in m.value for m in app.markdown)
    assert any(b.label == "產生 PDF 報告" for b in app.button)
    assert any("高相關門檻" in s.label for s in app.slider)


def test_report_generate_shows_preview_and_downloads(folder):
    from utils import report_pdf

    app = open_page()
    button(app, "產生 PDF 報告").click()
    app.run()
    assert not app.exception and problems(app) == []
    text = texts(app)
    assert "符合" in text and "不表示其中一個造成另一個" in text
    labels = [b.label for b in app.get("download_button")] if hasattr(app, "get") else []
    if report_pdf.find_browser():
        assert "PDF 已產生，共 2 頁" in text


def test_report_threshold_change_marks_old_report_stale(folder):
    app = open_page()
    button(app, "產生 PDF 報告").click()
    app.run()
    app.slider(key="pj_rp_thr").set_value(0.9)
    app.run()
    assert any("舊的報告" in w.value for w in app.warning)


def test_report_needs_two_columns(folder):
    app = open_page()
    cols = app.multiselect(key="pj_rp_cols_processed")
    cols.set_value([cols.options[0]])
    app.run()
    assert any("至少選 2 個" in w.value for w in app.warning)
    assert not any(b.label == "產生 PDF 報告" for b in app.button)
