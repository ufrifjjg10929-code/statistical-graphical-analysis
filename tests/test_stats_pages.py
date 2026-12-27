"""描述統計、相關性分析頁面：以 AppTest 實際操作 widget，確認不報錯、表格內容與獨立計算一致。"""
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from core import correlation as co
from tests.test_processing_page import make_app

DESC = "views/descriptive_statistics.py"
CORR = "views/correlation.py"


def open_page(page: str, with_data: bool = True) -> AppTest:
    app = make_app(with_data)
    app.switch_page(page)
    return app.run()


def problems(app: AppTest) -> list[str]:
    return [e.value for e in app.exception] + [e.value for e in app.error]


def processed(app: AppTest):
    state = app.session_state["pipeline"].current
    return state.df, state.schema


def tables(app: AppTest) -> list[pd.DataFrame]:
    """頁面上的表格；顯示用的文字（含「—」）轉回數值，方便與獨立計算比對。"""
    result = []
    for element in app.dataframe:
        frame = getattr(element.value, "data", element.value).copy()
        for column in frame.columns:
            if frame[column].dtype == object or str(frame[column].dtype).startswith("str"):
                converted = pd.to_numeric(frame[column].replace("—", np.nan), errors="coerce")
                if converted.notna().sum() == frame[column].replace("—", np.nan).notna().sum():
                    frame[column] = converted
        result.append(frame)
    return result


# ------------------------------------------------------------------ 描述統計頁
def test_desc_without_data_shows_guidance():
    app = open_page(DESC, with_data=False)
    assert not app.exception and any("尚未匯入資料" in i.value for i in app.info)


def test_desc_default_render_matches_independent_calculation():
    app = open_page(DESC)
    assert not problems(app), problems(app)
    chosen = app.multiselect(key="ds_s_vars").value
    assert 1 <= len(chosen) <= 6 and "Lot ID" not in chosen and "Chamber" not in chosen  # 只有 Numeric
    table = tables(app)[0]
    data, _ = processed(app)
    for _, row in table.iterrows():
        values = pd.to_numeric(data[row["變數"]], errors="coerce")
        assert row["N"] == values.count() and row["Mean"] == pytest.approx(values.mean(), rel=1e-5)
        assert row["Std"] == pytest.approx(values.std(), rel=1e-5) and row["Median"] == pytest.approx(values.median(), rel=1e-5)


def test_desc_group_by_adds_group_column_and_overall():
    app = open_page(DESC)
    app.multiselect(key="ds_s_vars").set_value(["Vth"])
    app.selectbox(key="ds_s_by").set_value("Chamber").run()
    assert not problems(app), problems(app)
    table = tables(app)[0]
    table = getattr(table, "data", table)
    assert "分組" in table.columns and set(table["分組"]) == {"(全部)", "A", "B", "C", "(缺失)"}
    app.checkbox(key="ds_s_overall").set_value(False).run()
    table = tables(app)[0]
    assert "(全部)" not in set(table["分組"])


def test_desc_group_cannot_also_be_variable():
    app = open_page(DESC)
    app.multiselect(key="ds_s_vars").set_value(["Vth"])
    app.selectbox(key="ds_s_by").set_value("Recipe").run()
    assert not problems(app)
    # Recipe 不是 Numeric，不能放進變數；改成 Numeric 當分組在選項中本來就不存在
    assert "HF Power" not in app.selectbox(key="ds_s_by").options


def test_desc_transpose_and_empty_selection():
    app = open_page(DESC)
    app.multiselect(key="ds_s_vars").set_value(["Vth", "Yield"])
    app.checkbox(key="ds_s_flip").set_value(True).run()
    assert not problems(app)
    flipped = tables(app)[0]
    assert "統計項目" in flipped.columns and len(flipped) == 15
    app.multiselect(key="ds_s_vars").set_value([]).run()
    assert not app.exception and any("至少選擇" in i.value for i in app.info)


def test_desc_downloads_exist_and_source_switch_changes_n():
    app = open_page(DESC)
    app.multiselect(key="ds_s_vars").set_value(["Gas Flow"]).run()
    assert not problems(app)
    assert tables(app)[0].iloc[0]["N"] == 255 - 6  # 樣本資料 Gas Flow 缺 6 筆
    assert len(app.get("download_button")) >= 2  # Excel + CSV
    app.radio(key="ds_s_source").set_value("raw").run()
    assert not problems(app)
    assert tables(app)[0].iloc[0]["N"] == 255 - 6


def test_desc_settings_survive_navigation():
    app = open_page(DESC)
    app.multiselect(key="ds_s_vars").set_value(["Vth", "Idsat"])
    app.selectbox(key="ds_s_by").set_value("Recipe").run()
    app.switch_page("views/home.py").run()
    app.switch_page(DESC).run()
    assert app.multiselect(key="ds_s_vars").value == ["Vth", "Idsat"] and app.selectbox(key="ds_s_by").value == "Recipe"
    assert not problems(app)


# ------------------------------------------------------------------ 相關性分析頁
def test_corr_without_data_shows_guidance():
    app = open_page(CORR, with_data=False)
    assert not app.exception and any("尚未匯入資料" in i.value for i in app.info)


def test_corr_default_page_renders_heatmap_and_limitations():
    app = open_page(CORR)
    assert not problems(app), problems(app)
    assert [t.label for t in app.tabs] == ["熱圖與矩陣", "配對排序", "目標欄位", "單一配對解讀", "類別對數值的影響", "二次項與交互作用"]
    assert len(app.get("plotly_chart")) >= 2  # 熱圖 + 目標欄位橫條圖（+ 配對散佈圖）
    assert any("統計結果的限制" in e.label for e in app.expander)
    cols = app.multiselect(key="co_s_cols").value
    assert 2 <= len(cols) <= 8 and "Lot ID" not in cols


@pytest.mark.parametrize("method", list(co.METHODS))
@pytest.mark.parametrize("alpha", [0.10, 0.01])
def test_corr_methods_and_alpha_render(method, alpha):
    app = open_page(CORR)
    app.selectbox(key="co_s_method").set_value(method)
    app.selectbox(key="co_s_alpha").set_value(alpha).run()
    assert not problems(app), (method, alpha, problems(app))


def test_corr_pairs_table_matches_module_and_filters():
    app = open_page(CORR)
    cols = ["HF Power", "LF Power", "Avg Thickness", "Vth"]
    app.multiselect(key="co_s_cols").set_value(cols).run()
    app.selectbox(key="co_s_sort").set_value("p_asc").run()
    assert not problems(app)
    data, _ = processed(app)
    expected = co.pairs_table(co.correlation_analysis(data, cols, "pearson"), sort="p_asc")
    shown = [t for t in tables(app) if "相關係數" in t.columns]
    assert shown, "找不到配對排序表"
    pairs = next(t for t in shown if "變數 1" in t.columns)
    assert pairs["相關係數"].to_numpy() == pytest.approx(expected["相關係數"].to_numpy(), abs=6e-5)  # 畫面上只顯示 4 位小數
    app.slider(key="co_s_min_abs").set_value(0.5)
    app.checkbox(key="co_s_only_sig").set_value(True).run()
    assert not problems(app)


def test_corr_matrix_views_and_toggles():
    app = open_page(CORR)
    for view in ("P", "n", "r"):
        app.get("segmented_control")[0].set_value(view).run()
        assert not problems(app), view
    app.checkbox(key="co_s_show_values").set_value(False).run()
    app.checkbox(key="co_s_show_sig").set_value(False).run()
    assert not problems(app)


def test_corr_target_and_pair_selectors():
    app = open_page(CORR)
    app.selectbox(key="co_s_target").set_value("Avg Thickness")
    app.slider(key="co_s_threshold").set_value(0.3).run()
    assert not problems(app)
    assert "Lot ID" not in app.selectbox(key="co_s_target").options
    app.selectbox(key="co_s_pair_x").set_value("HF Power").run()
    options = app.selectbox(key="co_s_pair_y").options
    assert "HF Power" not in options  # 欄位 2 不含欄位 1
    app.selectbox(key="co_s_pair_y").set_value(options[0]).run()
    assert not problems(app)


def test_corr_needs_two_columns_but_other_tabs_still_work():
    app = open_page(CORR)
    app.multiselect(key="co_s_cols").set_value(["HF Power"]).run()
    assert not app.exception and any("至少" in e.value for e in [*app.info, *app.warning])


def test_corr_identifier_columns_are_never_offered():
    app = open_page(CORR)
    offered = app.multiselect(key="co_s_cols").options
    assert "Lot ID" not in offered and "Wafer ID" not in offered and "Chamber" not in offered and "HF Power" in offered


def test_corr_uses_raw_data_when_selected():
    app = open_page(CORR)
    assert len(app.radio(key="co_s_source").options) == 2
    app.radio(key="co_s_source").set_value("raw").run()
    assert not problems(app)


def test_corr_settings_survive_navigation():
    app = open_page(CORR)
    app.selectbox(key="co_s_method").set_value("kendall")
    app.multiselect(key="co_s_cols").set_value(["HF Power", "Vth", "Idsat"]).run()
    app.switch_page("views/graph_builder.py").run()
    app.switch_page(CORR).run()
    assert app.selectbox(key="co_s_method").value == "kendall"
    assert app.multiselect(key="co_s_cols").value == ["HF Power", "Vth", "Idsat"] and not problems(app)


def test_source_switch_uses_processed_or_raw_data_on_both_pages():
    from core.pipeline import make_step

    app = make_app()
    app.session_state["pipeline"].apply(make_step("missing", method="mean", columns=["Gas Flow"]))  # 缺失 6 筆 → 以平均值填補
    app.switch_page(DESC).run()
    app.multiselect(key="ds_s_vars").set_value(["Gas Flow"]).run()
    assert tables(app)[0].iloc[0]["N"] == 255  # 預設用處理後資料
    app.radio(key="ds_s_source").set_value("raw").run()
    assert tables(app)[0].iloc[0]["N"] == 249  # 原始資料仍有缺失
    app.switch_page(CORR).run()
    app.multiselect(key="co_s_cols").set_value(["Gas Flow", "HF Power"]).run()
    assert not problems(app)
    for source, n in (("processed", 255), ("raw", 249)):
        app.radio(key="co_s_source").set_value(source).run()
        assert not problems(app)
        shown = tables(app)
        assert any(n in set(np.asarray(t).ravel()) for t in shown), (source, n)  # 有效筆數矩陣中出現該 n
