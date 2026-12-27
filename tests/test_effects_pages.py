"""相關性分析頁的「類別對數值的影響」「二次項與交互作用」兩個分頁：以 AppTest 實際操作 widget，確認不報錯、畫面數字與獨立計算一致。"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from core import group_effects as gx
from core import term_screening as ts
from tests.test_processing_page import ROOT, make_app
from tests.test_stats_pages import problems, processed, tables

CORR = "views/correlation.py"
DEMO = ROOT / "sample_data" / "simulated_effects_demo.csv"


def _load_demo():
    import streamlit as st

    from core import data_loader
    from utils import session_manager

    session_manager.init_state()
    content = st.session_state["_content"]
    session_manager.set_dataset(content, "demo.csv", data_loader.load_file(content, "demo.csv"))


def open_corr(demo: bool = False, with_data: bool = True) -> AppTest:
    app = make_app(with_data and not demo)
    if demo:
        helper = AppTest.from_function(_load_demo, default_timeout=60)
        helper.session_state["_content"] = DEMO.read_bytes()
        helper.run()
        assert not helper.exception
        for name in ("dataset", "pipeline", "dataset_version"):
            app.session_state[name] = helper.session_state[name]
    app.switch_page(CORR)
    return app.run()


def shown(app: AppTest, column: str) -> pd.DataFrame:
    """畫面上第一個含指定欄位的表格。"""
    for t in tables(app):
        if column in t.columns:
            return t
    raise AssertionError(f"畫面上找不到含「{column}」欄位的表格")


def plotly_count(app: AppTest) -> int:
    return len(app.get("plotly_chart"))


# ------------------------------------------------------------------ 沒有資料／預設畫面
def test_without_data_shows_guidance_not_error():
    app = open_corr(with_data=False)
    assert not app.exception and any("尚未匯入資料" in i.value for i in app.info)


def test_default_render_of_both_new_tabs_on_sample_data():
    app = open_corr()
    assert not problems(app), problems(app)
    assert app.selectbox(key="co_s_eff_y").value in app.selectbox(key="co_s_eff_y").options
    assert app.selectbox(key="co_s_term_y").value in app.selectbox(key="co_s_term_y").options
    # 類別影響表：欄位來自 Categorical / Identifier，Numeric 欄位不會出現
    table = shown(app, "ω²")
    data, schema = processed(app)
    expected = {c for c in data.columns if schema[c]["role"] in ("Categorical", "Identifier")}
    assert set(table["類別欄位"]) <= expected and {"Chamber", "Recipe"} <= set(table["類別欄位"])
    assert not (set(table["類別欄位"]) & {c for c in data.columns if schema[c]["role"] == "Numeric"})
    # 預設 X 最多 4 個，且不含 Y；二次項／交互作用預設開啟
    xs = app.multiselect(key="co_s_term_x").value
    assert 1 <= len(xs) <= 4 and app.selectbox(key="co_s_term_y").value not in xs
    assert app.checkbox(key="co_s_term_sq").value and app.checkbox(key="co_s_term_ix").value
    assert any("這個分析的限制" in e.label for e in app.expander)


# ------------------------------------------------------------------ 類別影響
def test_categorical_table_matches_module_on_sample_data():
    app = open_corr()
    y = app.selectbox(key="co_s_eff_y").value
    data, schema = processed(app)
    expected = gx.screen_factors(data, schema, y).table
    table = shown(app, "ω²")
    assert list(table["類別欄位"]) == list(expected["類別欄位"])
    assert table["ω²"].to_numpy() == pytest.approx(expected["ω²"].to_numpy(), abs=6e-4)  # 畫面顯示 3 位小數
    assert table["組數"].tolist() == expected["組數"].tolist()


def test_choose_y_and_factor_and_second_factor_on_demo_data():
    app = open_corr(demo=True)
    assert not problems(app), problems(app)
    app.selectbox(key="co_s_eff_y").set_value("Avg Thickness").run()
    assert "Chamber" in app.selectbox(key="co_s_eff_factor").options
    app.selectbox(key="co_s_eff_factor").set_value("Chamber").run()
    assert "Chamber" not in app.selectbox(key="co_s_eff_second").options  # 第二個欄位不能與第一個相同
    app.selectbox(key="co_s_eff_second").set_value("Recipe").run()
    assert not problems(app), problems(app)
    anova = shown(app, "偏 η²")
    by_source = anova.set_index("來源")
    assert {"Chamber", "Recipe", "Chamber × Recipe", "殘差"} <= set(by_source.index)
    data, schema = processed(app)
    expected = gx.two_way(data, schema, "Avg Thickness", "Chamber", "Recipe").anova.set_index("來源")
    assert by_source.loc["Chamber × Recipe", "P 值"] == pytest.approx(expected.loc["Chamber × Recipe", "P 值"], rel=5e-3)
    assert by_source.loc["Chamber × Recipe", "P 值"] < 5e-4
    assert by_source.loc["Chamber", "自由度"] == 2 and by_source.loc["殘差", "自由度"] == 294
    assert any("交互作用" in m.value for m in app.markdown)


def test_one_way_factor_changes_group_table():
    app = open_corr(demo=True)
    app.selectbox(key="co_s_eff_y").set_value("Avg Thickness")
    app.selectbox(key="co_s_eff_factor").set_value("Recipe").run()
    assert not problems(app)
    groups = shown(app, "與整體平均的差").set_index("組別")
    data, _ = processed(app)
    for level in ("RCP_HT", "RCP_STD"):
        assert groups.loc[level, "n"] == (data["Recipe"].astype(str) == level).sum()
        assert groups.loc[level, "平均"] == pytest.approx(pd.to_numeric(data.loc[data["Recipe"].astype(str) == level, "Avg Thickness"]).mean(), rel=1e-5)
    first = list(groups.index)
    app.selectbox(key="co_s_eff_factor").set_value("Chamber").run()
    assert list(shown(app, "與整體平均的差")["組別"]) != first


def test_identifier_factor_can_be_analysed_and_warns_about_eta2():
    app = open_corr(demo=True)
    app.selectbox(key="co_s_eff_y").set_value("Avg Thickness")
    app.selectbox(key="co_s_eff_factor").set_value("Wafer ID").run()
    assert not problems(app), problems(app)
    captions = " ".join(c.value for c in app.caption)
    assert "ω²" in captions
    assert shown(app, "與整體平均的差").shape[0] == 25


def test_changing_alpha_updates_significance_text():
    app = open_corr(demo=True)
    app.selectbox(key="co_s_eff_y").set_value("Avg Thickness").run()
    app.selectbox(key="co_s_alpha").set_value(0.01).run()
    assert not problems(app)
    assert any("α = 0.01" in m.value for m in app.markdown)
    assert any(c.startswith("顯著（α=0.01）") for t in tables(app) for c in t.columns)


def test_categorical_download_button_exists():
    app = open_corr(demo=True)
    labels = [b.proto.label for b in app.get("download_button")]
    assert any("類別影響分析" in label for label in labels) and any("二次項與交互作用" in label for label in labels)


# ------------------------------------------------------------------ 二次項與交互作用
def test_term_table_matches_module_on_demo_data():
    app = open_corr(demo=True)
    app.selectbox(key="co_s_term_y").set_value("Avg Thickness")
    app.multiselect(key="co_s_term_x").set_value(["HF Power", "LF Power", "Gas Flow"]).run()
    assert not problems(app), problems(app)
    table = shown(app, "ΔR²（獨有貢獻）").set_index("項目")
    data, schema = processed(app)
    expected = ts.screen(data, schema, "Avg Thickness", ["HF Power", "LF Power", "Gas Flow"]).terms.set_index("項目")
    assert set(table.index) == set(expected.index) and len(table) == 9
    assert table.loc["Gas Flow²", "t"] == pytest.approx(expected.loc["Gas Flow²", "t"], abs=0.006)
    assert table.loc["HF Power × LF Power", "t"] == pytest.approx(expected.loc["HF Power × LF Power", "t"], abs=0.006)
    assert table.index[0] == "HF Power"  # 依 |t| 由大到小
    models = shown(app, "新增項的 F")
    assert len(models) == 3 and models["R²"].iloc[0] < models["R²"].iloc[-1]


def test_picking_quadratic_and_interaction_terms_shows_detail():
    app = open_corr(demo=True)
    app.selectbox(key="co_s_term_y").set_value("Avg Thickness")
    app.multiselect(key="co_s_term_x").set_value(["HF Power", "LF Power", "Gas Flow"]).run()
    before = plotly_count(app)
    options = app.selectbox(key="co_s_term_pick").options
    assert "Gas Flow²" in options and "HF Power × LF Power" in options and "HF Power" not in options  # 只有二次項／交互作用
    app.selectbox(key="co_s_term_pick").set_value("Gas Flow²").run()
    assert not problems(app), problems(app)
    text = " ".join(m.value for m in app.markdown)
    assert "二次項 P" in text and "開口向下" in text and "極值" in text
    app.selectbox(key="co_s_term_pick").set_value("HF Power × LF Power").run()
    assert not problems(app), problems(app)
    text = " ".join(m.value for m in app.markdown)
    assert "交互作用 P" in text and "斜率" in text
    assert plotly_count(app) == before  # 切換項目只換圖，不增加圖數
    assert any("斜率" in c for t in tables(app) for c in t.columns)  # 交互作用才有的「各水準斜率」表


def test_unchecking_squares_and_interactions_changes_terms():
    app = open_corr(demo=True)
    app.selectbox(key="co_s_term_y").set_value("Avg Thickness")
    app.multiselect(key="co_s_term_x").set_value(["HF Power", "LF Power"]).run()
    app.checkbox(key="co_s_term_sq").set_value(False).run()
    assert not problems(app)
    table = shown(app, "ΔR²（獨有貢獻）")
    assert "二次項" not in set(table["類型"]) and "交互作用" in set(table["類型"])
    app.checkbox(key="co_s_term_ix").set_value(False).run()
    assert not problems(app)
    assert set(shown(app, "ΔR²（獨有貢獻）")["類型"]) == {"主效應"}
    assert "co_s_term_pick" not in [box.key for box in app.selectbox]  # 沒有二次項／交互作用就不需要單項檢視


def test_clearing_x_shows_hint_and_does_not_auto_refill():
    app = open_corr(demo=True)
    app.multiselect(key="co_s_term_x").set_value([]).run()
    assert not app.exception
    assert any("至少選擇 1 個 X" in i.value for i in app.info)
    app.run()  # 再跑一次：使用者清空的選擇不能被自動填回
    assert app.multiselect(key="co_s_term_x").value == []


def test_y_cannot_also_be_x_and_selection_is_repaired():
    app = open_corr(demo=True)
    app.multiselect(key="co_s_term_x").set_value(["HF Power", "LF Power"]).run()
    app.selectbox(key="co_s_term_y").set_value("HF Power").run()  # Y 換成原本是 X 的欄位
    assert not problems(app), problems(app)
    assert "HF Power" not in app.multiselect(key="co_s_term_x").options
    assert "HF Power" not in app.multiselect(key="co_s_term_x").value


def test_too_few_rows_for_the_model_shows_warning_not_crash():
    from core.pipeline import make_step

    app = open_corr(demo=True)
    assert app.selectbox(key="co_s_term_y").value == "Avg Thickness" and len(app.multiselect(key="co_s_term_x").value) == 4
    # 只保留 HF Power ≤ 455 的少數列：4 個 X 有 14 項，需要至少 20 筆 → 應提示而不是出錯
    app.session_state["pipeline"].apply(make_step("filter", conditions=[{"column": "HF Power", "op": "<=", "value": 455}], combine="AND", action="keep"))
    app.run()
    assert not app.exception, [e.value for e in app.exception]
    assert any("至少需要" in w.value for w in app.warning)


def test_numeric_looking_ids_never_offered_as_x_or_y():
    app = open_corr(demo=True)
    for key in ("co_s_term_y", "co_s_eff_y"):
        options = app.selectbox(key=key).options
        assert "Lot ID" not in options and "Wafer ID" not in options and "Chamber" not in options
    assert "Wafer ID" not in app.multiselect(key="co_s_term_x").options


# ------------------------------------------------------------------ 其他分頁互不影響、設定保留
def test_new_tabs_work_when_correlation_columns_are_cleared():
    app = open_corr()
    app.multiselect(key="co_s_cols").set_value([]).run()
    assert not problems(app), problems(app)
    assert any("至少選擇" in i.value for i in app.info)  # 前四個分頁顯示提示
    assert len(shown(app, "ω²")) >= 2  # 新分頁照常顯示


def test_settings_survive_navigation():
    app = open_corr(demo=True)
    app.selectbox(key="co_s_eff_y").set_value("Avg Thickness")
    app.selectbox(key="co_s_eff_factor").set_value("Recipe")
    app.multiselect(key="co_s_term_x").set_value(["HF Power", "Gas Flow"]).run()
    app.selectbox(key="co_s_term_pick").set_value("Gas Flow²").run()
    app.switch_page("views/home.py").run()
    app.switch_page(CORR).run()
    assert not problems(app), problems(app)
    assert app.selectbox(key="co_s_eff_y").value == "Avg Thickness" and app.selectbox(key="co_s_eff_factor").value == "Recipe"
    assert app.multiselect(key="co_s_term_x").value == ["HF Power", "Gas Flow"] and app.selectbox(key="co_s_term_pick").value == "Gas Flow²"


def test_raw_vs_processed_source_switch_changes_counts():
    from core.pipeline import make_step

    app = open_corr()
    pipeline = app.session_state["pipeline"]
    pipeline.apply(make_step("duplicates", action="drop", keep="first", columns=None))
    assert len(pipeline.current.df) < len(pipeline.base.df)  # 樣本資料含重複列
    app.run()
    processed_n = int(shown(app, "ω²")["n"].max())
    app.radio(key="co_s_source").set_value("raw").run()
    assert not problems(app), problems(app)
    assert int(shown(app, "ω²")["n"].max()) > processed_n
