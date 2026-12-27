"""資料結構整理（指定標題列、刪列／欄、刪全空、改型態）與欄位分割。"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from core import data_loader as loader
from core import data_restructure as dr
from core import data_validator as validator
from core import pipeline as pl
from core.process_types import ProcessError, ProcessState

ROOT = Path(__file__).parent.parent
DEMO = ROOT / "sample_data" / "messy_sales_demo.xlsx"


def make_state(data: dict) -> ProcessState:
    df = pd.DataFrame(data, dtype=object)
    schema, _ = validator.infer_schema(df)
    typed, _ = validator.apply_schema(df, schema)
    return ProcessState(typed, schema, [])


def messy_state() -> ProcessState:
    """第 1 列是報表標題、第 2 列才是欄位名稱。"""
    return make_state({
        "產品銷售紀錄": ["姓名,性別,年齡", "甲,男,30", "乙,女,25", "丙,女,41"],
        "b": ["數量", "1", "2", "3"],
        "c": ["單價", "100", "200", "150"],
    })


# ------------------------------------------------------------------ 指定標題列
def test_header_row_becomes_columns_and_types_are_reinferred():
    new, detail = dr.apply_structure(messy_state(), {"action": "header", "row": 1})
    assert list(new.df.columns) == ["姓名,性別,年齡", "數量", "單價"]
    assert len(new.df) == 3 and "第 1 列" in detail
    assert new.schema["數量"] == {"dtype": "Integer", "role": "Numeric"}
    assert new.schema["單價"]["role"] == "Numeric"
    assert new.df["數量"].tolist() == [1, 2, 3]
    assert new.df.index.tolist() == [1, 2, 3]  # 保留原始列索引


def test_header_row_deeper_removes_everything_above():
    state = make_state({"x": ["垃圾", "更多垃圾", "名稱", "1", "2"], "y": [None, None, "值", "3", "4"]})
    new, _ = dr.apply_structure(state, {"action": "header", "row": 3})
    assert list(new.df.columns) == ["名稱", "值"] and len(new.df) == 2
    assert new.schema["名稱"]["role"] == "Numeric" and new.schema["值"]["role"] == "Numeric"


def test_header_names_blank_and_duplicate_are_made_unique():
    names, notes = dr.header_names(pd.Series(["A", "A", None, "  ", 5.0]))
    assert names == ["A", "A_1", "未命名欄位_3", "未命名欄位_4", "5"]
    assert notes


@pytest.mark.parametrize("row,msg", [(0, "第幾列"), (-1, "第幾列"), (99, "超出範圍"), (4, "沒有任何資料列")])
def test_header_errors(row, msg):
    with pytest.raises(ProcessError, match=msg):
        dr.apply_structure(messy_state(), {"action": "header", "row": row})


def test_header_resets_derived_and_does_not_mutate_input():
    state = messy_state()
    state.derived.append("b")
    before = state.df.copy()
    new, _ = dr.apply_structure(state, {"action": "header", "row": 1})
    assert new.derived == [] and state.df.equals(before) and list(state.df.columns) == ["產品銷售紀錄", "b", "c"]


# ------------------------------------------------------------------ 刪前 N 列
def test_drop_top_rows_retypes_text_columns():
    state = make_state({"v": ["備註文字", "1", "2", "3"], "w": ["a", "b", "c", "d"]})
    assert state.schema["v"]["role"] == "Categorical"
    new, _ = dr.apply_structure(state, {"action": "drop_top_rows", "n": 1})
    assert new.schema["v"] == {"dtype": "Integer", "role": "Numeric"} and new.df["v"].tolist() == [1, 2, 3]
    assert list(new.df.columns) == ["v", "w"] and new.df.index.tolist() == [1, 2, 3]


def test_drop_top_rows_keeps_manual_numeric_schema_and_errors():
    state = make_state({"v": [1, 2, 3, 4]})
    new, _ = dr.apply_structure(state, {"action": "drop_top_rows", "n": 2})
    assert new.schema["v"]["dtype"] == "Integer" and len(new.df) == 2
    for bad in (0, 4, 10, True, "x"):
        with pytest.raises(ProcessError):
            dr.apply_structure(state, {"action": "drop_top_rows", "n": bad})


# ------------------------------------------------------------------ 刪欄
def test_drop_columns_updates_schema_and_derived():
    state = make_state({"a": [1, 2], "b": ["x", "y"], "c": [3, 4]})
    state.derived.append("c")
    new, detail = dr.apply_structure(state, {"action": "drop_columns", "columns": ["b", "c"]})
    assert list(new.df.columns) == ["a"] and list(new.schema) == ["a"] and new.derived == [] and "2 個欄位" in detail


def test_drop_columns_errors():
    state = make_state({"a": [1, 2], "b": [3, 4]})
    with pytest.raises(ProcessError, match="至少要保留"):
        dr.apply_structure(state, {"action": "drop_columns", "columns": ["a", "b"]})
    with pytest.raises(ProcessError, match="找不到欄位"):
        dr.apply_structure(state, {"action": "drop_columns", "columns": ["zzz"]})
    with pytest.raises(ProcessError):
        dr.apply_structure(state, {"action": "drop_columns", "columns": []})


# ------------------------------------------------------------------ 刪全空
def test_drop_empty_rows_and_columns():
    state = make_state({"a": [1, None, 3, None], "b": [None, None, None, None], "c": ["x", " ", "z", ""]})
    new, detail = dr.apply_structure(state, {"action": "drop_empty", "rows": True, "columns": True})
    assert list(new.df.columns) == ["a", "c"] and new.df.index.tolist() == [0, 2] and "1 欄" in detail and "2 列" in detail
    rows_only, _ = dr.apply_structure(state, {"action": "drop_empty", "rows": True, "columns": False})
    assert list(rows_only.df.columns) == ["a", "b", "c"] and len(rows_only.df) == 2


def test_drop_empty_errors():
    state = make_state({"a": [1, 2]})
    with pytest.raises(ProcessError, match="沒有全空"):
        dr.apply_structure(state, {"action": "drop_empty", "rows": True, "columns": True})
    with pytest.raises(ProcessError, match="至少勾選"):
        dr.apply_structure(state, {"action": "drop_empty", "rows": False, "columns": False})


# ------------------------------------------------------------------ 改型態
def test_set_type_reports_failures():
    state = make_state({"p": ["100", "200", "300NTD", "400"] * 10})
    assert state.schema["p"]["role"] != "Numeric"
    new, detail = dr.apply_structure(state, {"action": "set_type", "column": "p", "dtype": "Float"})
    assert new.schema["p"] == {"dtype": "Float", "role": "Numeric"} and "10 筆無法轉換" in detail
    assert int(new.df["p"].isna().sum()) == 10 and new.df["p"].dropna().tolist()[:3] == [100.0, 200.0, 400.0]
    with pytest.raises(ProcessError, match="已經是"):
        dr.apply_structure(new, {"action": "set_type", "column": "p", "dtype": "Float"})
    with pytest.raises(ProcessError):
        dr.apply_structure(state, {"action": "set_type", "column": "p", "dtype": "Bogus"})


def test_unknown_structure_action():
    with pytest.raises(ProcessError, match="未知"):
        dr.apply_structure(make_state({"a": [1]}), {"action": "x"})


# ------------------------------------------------------------------ 欄位分割
def person_state() -> ProcessState:
    return make_state({
        "資料": ["甲,男,2000-06-28,高雄", "乙,女,2001-04-04,雲林", None, "丙,男,1999-01-01,台中"],
        "id": ["1", "2", "3", "4"],
    })


def test_split_basic_positions_types_and_original_dropped():
    new, detail = dr.apply_split(person_state(), {"column": "資料", "delimiters": [","], "names": ["姓名", "性別", "生日", "居住地"], "keep_original": False})
    assert list(new.df.columns) == ["姓名", "性別", "生日", "居住地", "id"]  # 新欄位取代原欄位的位置
    assert new.df["姓名"].tolist()[:2] == ["甲", "乙"] and pd.isna(new.df["姓名"].iloc[2])
    assert new.schema["生日"] == {"dtype": "DateTime", "role": "DateTime"}
    assert new.schema["性別"]["role"] == "Categorical"
    assert new.df["生日"].iloc[0] == pd.Timestamp("2000-06-28")
    assert new.derived == [] and "切成 4 欄" in detail


def test_split_keep_original_marks_new_columns_derived():
    new, _ = dr.apply_split(person_state(), {"column": "資料", "delimiters": [","], "names": ["a", "b", "c", "d"], "keep_original": True})
    assert list(new.df.columns) == ["資料", "a", "b", "c", "d", "id"] and new.derived == ["a", "b", "c", "d"]


def test_split_numeric_parts_get_numeric_type():
    state = make_state({"v": ["1.5,10", "2.5,20", "3.5,30"]})
    new, _ = dr.apply_split(state, {"column": "v", "delimiters": [","], "names": ["x", "y"], "keep_original": False})
    assert new.schema["x"] == {"dtype": "Float", "role": "Numeric"} and new.schema["y"]["dtype"] == "Integer"
    assert new.df["y"].tolist() == [10, 20, 30]


def test_split_fewer_and_more_parts_than_columns():
    state = make_state({"v": ["a,b,c", "a,b", "a", "a,b,c,d,e"]})
    new, detail = dr.apply_split(state, {"column": "v", "delimiters": [","], "names": ["p1", "p2", "p3"], "keep_original": False})
    assert new.df["p1"].tolist() == ["a", "a", "a", "a"]
    assert new.df["p2"].isna().tolist() == [False, False, True, False]
    assert new.df["p3"].tolist()[0] == "c" and pd.isna(new.df["p3"].iloc[1]) and new.df["p3"].iloc[3] == "c,d,e"  # 多出的內容留在最後一欄
    assert "沒有分隔符號" in detail


def test_split_multiple_delimiters_fullwidth_and_custom_multichar():
    state = make_state({"v": ["甲，乙,丙", "A - B - C", "1;2;3"]})
    new, _ = dr.apply_split(state, {"column": "v", "delimiters": [",", "，"], "names": ["x", "y", "z"], "keep_original": False})
    assert new.df.iloc[0].tolist() == ["甲", "乙", "丙"] and new.df.iloc[1].tolist()[0] == "A - B - C"
    new2, _ = dr.apply_split(state, {"column": "v", "delimiters": [" - "], "names": ["x", "y", "z"], "keep_original": False})
    assert new2.df.iloc[1].tolist() == ["A", "B", "C"]
    new3, _ = dr.apply_split(state, {"column": "v", "delimiters": [";", ",", "，", " - "], "names": ["x", "y", "z"], "keep_original": False})
    assert new3.df["z"].tolist() == ["丙", "C", "3"]


def test_split_strips_spaces_and_empty_pieces_become_missing():
    state = make_state({"v": ["a , b", "c,,d", "e,f "]})
    new, _ = dr.apply_split(state, {"column": "v", "delimiters": [","], "names": ["x", "y", "z"], "keep_original": False})
    assert new.df["x"].tolist() == ["a", "c", "e"] and new.df["y"].tolist()[0] == "b"
    assert pd.isna(new.df["y"].iloc[1]) and new.df["z"].iloc[1] == "d" and pd.isna(new.df["z"].iloc[0])


def test_split_name_validation():
    state = person_state()
    base = {"column": "資料", "delimiters": [","], "keep_original": False}
    with pytest.raises(ProcessError, match="已存在"):
        dr.apply_split(state, {**base, "names": ["id", "b", "c", "d"]})
    with pytest.raises(ProcessError, match="重複"):
        dr.apply_split(state, {**base, "names": ["a", "a", "c", "d"]})
    with pytest.raises(ProcessError, match="空白"):
        dr.apply_split(state, {**base, "names": ["a", " ", "c", "d"]})
    with pytest.raises(ProcessError, match="至少要切成 2 欄"):
        dr.apply_split(state, {**base, "names": ["a"]})
    # 刪除原欄位時，可以沿用原欄位名稱；保留原欄位時不行
    new, _ = dr.apply_split(state, {**base, "names": ["資料", "b", "c", "d"]})
    assert "資料" in new.df.columns
    with pytest.raises(ProcessError, match="已存在"):
        dr.apply_split(state, {**base, "keep_original": True, "names": ["資料", "b", "c", "d"]})


def test_split_input_validation_and_errors():
    state = person_state()
    with pytest.raises(ProcessError, match="分隔符號"):
        dr.apply_split(state, {"column": "資料", "delimiters": [], "names": ["a", "b"], "keep_original": False})
    with pytest.raises(ProcessError, match="切不出第 2 份"):
        dr.apply_split(state, {"column": "資料", "delimiters": ["#"], "names": ["a", "b"], "keep_original": False})
    with pytest.raises(ProcessError, match="只能用於"):
        numeric = make_state({"n": [1, 2, 3], "t": ["a,b", "c,d", "e,f"]})
        dr.apply_split(numeric, {"column": "n", "delimiters": [","], "names": ["a", "b"], "keep_original": False})
    with pytest.raises(ProcessError):
        dr.apply_split(state, {"column": "不存在", "delimiters": [","], "names": ["a", "b"], "keep_original": False})


def test_split_does_not_mutate_input_and_keeps_index():
    state = person_state()
    before = state.df.copy()
    new, _ = dr.apply_split(state, {"column": "資料", "delimiters": [","], "names": ["a", "b", "c", "d"], "keep_original": False})
    assert state.df.equals(before) and list(state.schema) == ["資料", "id"]
    assert new.df.index.equals(state.df.index)


def test_count_parts_and_default_names():
    counts = dr.count_parts(pd.Series(["a,b,c", "a,b", None, "x,y,z", ""]), [","])
    assert counts.to_dict() == {2: 1, 3: 2}
    assert dr.default_names("姓名,性別,生日", [","], 3, []) == ["姓名", "性別", "生日"]
    assert dr.default_names("姓名,性別,生日", [","], 3, ["性別"]) == ["姓名", "性別_2", "生日"]
    assert dr.default_names("地址", [","], 2, []) == ["地址_1", "地址_2"]
    assert dr.default_names("a,b", [","], 3, []) == ["a,b_1", "a,b_2", "a,b_3"]


# ------------------------------------------------------------------ Pipeline（Undo／Redo／專案檔）
def test_pipeline_header_then_split_undo_redo_and_json():
    import json

    state = messy_state()
    pipe = pl.Pipeline(state.df, state.schema)
    pipe.apply(pl.make_step("structure", action="header", row=1))
    pipe.apply(pl.make_step("split", column="姓名,性別,年齡", delimiters=[","], names=["姓名", "性別", "年齡"], keep_original=False))
    assert list(pipe.current.df.columns) == ["姓名", "性別", "年齡", "數量", "單價"]
    assert pipe.current.schema["年齡"]["role"] == "Numeric"
    labels = [h["步驟"] for h in pipe.history()]
    assert labels[0].startswith("結構整理：以第 1 列為欄位名稱") and labels[1].startswith("欄位分割：")
    saved = json.loads(json.dumps([{"type": s["type"], "params": s["params"]} for s in pipe.steps]))
    pipe.undo()
    assert list(pipe.current.df.columns) == ["姓名,性別,年齡", "數量", "單價"]
    pipe.undo()
    assert list(pipe.current.df.columns) == ["產品銷售紀錄", "b", "c"] and len(pipe.current.df) == 4
    pipe.redo(), pipe.redo()
    assert list(pipe.current.df.columns) == ["姓名", "性別", "年齡", "數量", "單價"]
    fresh = pl.Pipeline(state.df, state.schema)  # 專案檔重播
    for step in saved:
        fresh.apply(step)
    assert fresh.current.df.equals(pipe.current.df)


def test_pipeline_rejects_step_that_would_delete_everything():
    state = make_state({"a": [1, 2]})
    pipe = pl.Pipeline(state.df, state.schema)
    with pytest.raises(ProcessError):
        pipe.apply(pl.make_step("structure", action="drop_top_rows", n=2))


# ------------------------------------------------------------------ 模擬範例檔
def load_demo():
    result = loader.load_file(DEMO.read_bytes(), DEMO.name)
    schema, _ = validator.infer_schema(result.data)
    data, _ = validator.apply_schema(result.data, schema)
    return result, data, schema


def test_demo_file_full_workflow():
    result, data, schema = load_demo()
    assert list(data.columns)[0] == "產品銷售紀錄" and data.shape == (299, 7)
    pipe = pl.Pipeline(data, schema)
    pipe.apply(pl.make_step("structure", action="header", row=1))
    cols = list(pipe.current.df.columns)
    assert cols == ["姓名,性別,生日,居住地", "生日", "性別", "產品", "單價", "銷售日期", "數量"]
    assert pipe.current.schema["生日"]["role"] == "DateTime" and pipe.current.schema["數量"]["role"] == "Numeric"
    names = dr.default_names(cols[0], [","], 4, cols)
    assert names == ["姓名", "性別_2", "生日_2", "居住地"]
    pipe.apply(pl.make_step("split", column=cols[0], delimiters=[","], names=names, keep_original=False))
    out = pipe.current.df
    assert list(out.columns)[:4] == names and len(out) == 298
    # 分割出的欄位應和檔案中原本獨立的「性別」「生日」欄一致
    same_gender = (out["性別_2"].astype(object).fillna("") == out["性別"].astype(object).fillna("")).mean()
    assert same_gender == 1.0
    assert (out["生日_2"].dropna() == out.loc[out["生日_2"].notna(), "生日"]).all()
    assert out["居住地"].dropna().str.startswith("臺灣").all()


# ------------------------------------------------------------------ 頁面（AppTest）
MESSY_CSV = ("產品銷售紀錄,,,\n姓名-性別,數量,單價,備註\n"
             + "\n".join(f"{n},{q},{p},ok" for n, q, p in [("甲,男", 1, 100), ("乙,女", 2, 200), ("丙,女", 3, 150), ("丁,男", 4, 90)])
             ).replace("甲,男", "甲|男").replace("乙,女", "乙|女").replace("丙,女", "丙|女").replace("丁,男", "丁|男").replace("姓名-性別", "姓名|性別")


def _load_messy():
    import streamlit as st

    from core import data_loader
    from utils import session_manager

    session_manager.init_state()
    content = st.session_state["_content"]
    session_manager.set_dataset(content, "messy.csv", data_loader.load_file(content, "messy.csv"))


def make_page() -> AppTest:
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    app.switch_page("views/data_processing.py")
    helper = AppTest.from_function(_load_messy, default_timeout=60)
    helper.session_state["_content"] = MESSY_CSV.encode("utf-8")
    helper.run()
    assert not helper.exception
    for name in ("dataset", "pipeline", "dataset_version"):
        app.session_state[name] = helper.session_state[name]
    return app


def wkey(app: AppTest, name: str) -> str:
    return f"dp_{name}_{app.session_state['dataset_version']}_{app.session_state['pipeline'].version}"


def test_page_header_then_split_flow():
    app = make_page()
    app.session_state["dp_section"] = "資料結構"
    app.run()
    assert not app.exception, [e.value for e in app.exception]
    assert any("尚未套用" in i.value for i in app.info)
    app.button(key=wkey(app, "struct_apply")).click().run()
    assert not app.exception
    pipeline = app.session_state["pipeline"]
    assert pipeline.pointer == 1 and list(pipeline.current.df.columns) == ["姓名|性別", "數量", "單價", "備註"]
    assert pipeline.current.schema["數量"]["role"] == "Numeric"

    app.session_state["dp_section"] = "欄位分割"
    app.run()
    assert not app.exception
    app.multiselect(key=wkey(app, "sp_presets")).set_value([]).run()
    assert any("請選擇或輸入分隔符號" in i.value for i in app.info)
    app.text_input(key=wkey(app, "sp_custom")).set_value("|").run()
    assert not app.exception and not [e for e in app.error]
    app.button(key=wkey(app, "split_apply")).click().run()
    assert not app.exception
    pipeline = app.session_state["pipeline"]
    assert pipeline.pointer == 2 and list(pipeline.current.df.columns) == ["姓名", "性別", "數量", "單價", "備註"]
    assert pipeline.current.df["姓名"].tolist() == ["甲", "乙", "丙", "丁"]


def test_page_split_without_delimiter_in_data_shows_warning():
    app = make_page()
    app.session_state["dp_section"] = "欄位分割"
    app.run()  # 預設分隔符號是逗號，資料裡用的是 |
    assert not app.exception
    assert any("都找不到" in w.value for w in app.warning)
    assert not [b for b in app.button if b.label == "套用欄位分割"]


def test_page_structure_actions_render():
    app = make_page()
    app.session_state["dp_section"] = "資料結構"
    app.run()
    for action in ("drop_top_rows", "drop_columns", "drop_empty", "set_type", "header"):
        app.radio(key=wkey(app, "st_action")).set_value(action).run()
        assert not app.exception, (action, [e.value for e in app.exception])
