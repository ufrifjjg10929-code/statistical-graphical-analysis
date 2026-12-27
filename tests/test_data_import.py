"""資料匯入與型態辨識測試。預期值皆為人工可核對的已知答案。"""
import datetime as dt
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core import data_loader as loader
from core import data_validator as validator
from sample_data.generate_sample_data import build_dataset

FIXTURES = Path(__file__).parent / "fixtures"


def excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name, index=False)
    return buffer.getvalue()


# ---------------------------------------------------------------- CSV
@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp950", "utf-16"])
def test_csv_encodings_auto_detected(encoding):
    content = "批號,腔體,膜厚\nA1,甲,100\nA2,乙,101\n".encode(encoding)
    result = loader.load_file(content, "x.csv")
    assert list(result.data.columns) == ["批號", "腔體", "膜厚"]
    assert result.data["腔體"].tolist() == ["甲", "乙"]


def test_csv_wrong_manual_encoding_gives_readable_error():
    content = "批號\n甲\n".encode("cp950")
    with pytest.raises(loader.DataLoadError, match="utf-8-sig"):
        loader.load_file(content, "x.csv", encoding="utf-8-sig")


@pytest.mark.parametrize("delimiter", [",", "\t", ";", "|"])
def test_csv_delimiter_auto_detected(delimiter):
    content = delimiter.join(["a", "b", "c"]) + "\n" + delimiter.join(["1", "2", "3"]) + "\n"
    result = loader.load_file(content.encode(), "x.csv")
    assert result.delimiter == delimiter
    assert result.data.shape == (1, 3)


def test_csv_custom_delimiter():
    result = loader.load_file(b"a^b\n1^2\n", "x.csv", delimiter="^")
    assert result.data.shape == (1, 2)


def test_csv_leading_zero_preserved():
    result = loader.load_file(b"Wafer ID,v\n01,1.5\n02,2.5\n", "x.csv")
    schema, _ = validator.infer_schema(result.data)
    data, _ = validator.apply_schema(result.data, schema)
    assert data["Wafer ID"].tolist() == ["01", "02"]
    assert schema["Wafer ID"] == {"dtype": "String", "role": "Identifier"}


def test_csv_duplicate_header_reported():
    result = loader.load_file(b"a,a\n1,2\n", "x.csv")
    assert result.data.columns.is_unique
    assert any("出現多次" in note for note in result.notes)


@pytest.mark.parametrize(
    "content", [b"", b"   \n", b"a,b\n", b"a,b\n1,2,3\n", b"a,b\n1,2\n3,4,5\n"]
)
def test_csv_bad_input_raises(content):
    with pytest.raises(loader.DataLoadError):
        loader.load_file(content, "x.csv", delimiter=",")


def test_unsupported_extension():
    with pytest.raises(loader.DataLoadError, match="不支援"):
        loader.load_file(b"abc", "x.txt")


# ---------------------------------------------------------------- Excel
def test_excel_sheet_selection():
    content = excel_bytes({"first": pd.DataFrame({"a": [1]}), "second": pd.DataFrame({"b": [2, 3]})})
    assert loader.list_sheets(content, "x.xlsx") == ["first", "second"]
    result = loader.load_file(content, "x.xlsx", sheet="second")
    assert result.data["b"].tolist() == [2, 3]


def test_excel_empty_sheet_and_corrupted_file():
    content = excel_bytes({"empty": pd.DataFrame()})
    with pytest.raises(loader.DataLoadError):
        loader.load_file(content, "x.xlsx")
    with pytest.raises(loader.DataLoadError):
        loader.load_file(b"not an excel file", "x.xlsx")


def test_legacy_xls():
    content = (FIXTURES / "legacy.xls").read_bytes()
    result = loader.load_file(content, "legacy.xls")
    assert result.data.shape == (2, 3)
    assert result.data["Thickness"].tolist() == [100.5, 101.5]


def test_excel_native_dates_and_numbers():
    df = pd.DataFrame({"when": [dt.datetime(2026, 1, 5), dt.datetime(2026, 1, 6)], "v": [1.25, 2.5]})
    result = loader.load_file(excel_bytes({"s": df}), "x.xlsx")
    schema, _ = validator.infer_schema(result.data)
    assert schema["when"]["dtype"] == "DateTime"
    assert schema["v"] == {"dtype": "Float", "role": "Numeric"}


# ---------------------------------------------------------------- 型態辨識
@pytest.mark.parametrize(
    "name",
    ["Lot ID", "Wafer ID", "Die ID", "LotID", "lot_id", "waferid", "DieID", "Lot", "Wafer",
     "Lot No", "Tool ID", "批號", "晶圓編號", "SN"],
)
def test_identifier_names(name):
    assert validator.is_identifier_name(name)


@pytest.mark.parametrize(
    "name",
    ["Wafer Thickness", "Die Size", "Lot Yield", "Void", "Humid", "Acid", "Idsat", "Gas Flow",
     "Die Count", "Yield"],
)
def test_non_identifier_names(name):
    assert not validator.is_identifier_name(name)


def test_numeric_identifier_not_treated_as_numeric():
    dtype, role, _ = validator.infer_column(pd.Series([1001, 1002, 1003]), "Lot ID")
    assert (dtype, role) == ("String", "Identifier")


@pytest.mark.parametrize(
    "values, expected",
    [
        (["1", "2", "3"], ("Integer", "Numeric")),
        (["1.0", "2.0"], ("Float", "Numeric")),
        (["1.5", None, "-2e3"], ("Float", "Numeric")),
        (["1,200", "3,400"], ("Integer", "Numeric")),
        (["2026-01-05", "2026/02/28"], ("DateTime", "DateTime")),
        (["2026-01-05 08:30:00", None], ("DateTime", "DateTime")),
        (["A", "B"] * 10, ("Category", "Categorical")),
        ([f"note {i}" for i in range(30)], ("String", "Categorical")),
        ([None, "", "  "], ("String", "Categorical")),
    ],
)
def test_infer_types(values, expected):
    dtype, role, _ = validator.infer_column(pd.Series(values, dtype=object), "col")
    assert (dtype, role) == expected


def test_sequential_integer_flagged_as_identifier():
    _, role, notes = validator.infer_column(pd.Series(range(1, 31)), "row")
    assert role == "Identifier" and notes


def test_unique_but_not_sequential_integer_stays_numeric_with_warning():
    _, role, notes = validator.infer_column(pd.Series(range(0, 60, 2)), "power")
    assert role == "Numeric" and notes


def test_mixed_and_blank_columns_warn():
    mixed = pd.Series(["1", "2", "3", "4", "5", "6", "7", "8", "9", "N.D."])
    dtype, role, notes = validator.infer_column(mixed, "v")
    assert role == "Categorical" and "混合型態" in notes[0] and "N.D." in notes[0]
    _, _, blank_notes = validator.infer_column(pd.Series([None, None]), "empty")
    assert "空白" in blank_notes[0]


def test_ambiguous_or_invalid_dates_stay_text():
    dtype, _, notes = validator.infer_column(pd.Series(["05/01/2026", "06/01/2026"]), "d")
    assert dtype != "DateTime" and "疑似日期" in notes[0]
    dtype, _, notes = validator.infer_column(pd.Series(["2026-02-30", "2026-03-01"]), "d")
    assert dtype != "DateTime" and "不存在" in notes[0]


# ---------------------------------------------------------------- 轉換與摘要
def test_conversion_failures_counted():
    result, failed = validator.convert_column(pd.Series(["1", "2.5", "abc", None]), "Integer")
    assert failed == 2  # "2.5" 與 "abc"；原本就缺失的不算
    assert result.iloc[0] == 1 and result.isna().sum() == 3
    _, failed = validator.convert_column(pd.Series(["20260105", "2026-01-05"]), "DateTime")
    assert failed == 1


def test_datetime_with_timezones_keeps_local_time():
    values = pd.Series(["2026-01-05T08:00:00+08:00", "2026-01-05T08:00:00+09:00", None])
    result, failed = validator.convert_column(values, "DateTime")
    assert failed == 0
    assert result.iloc[0] == result.iloc[1] == pd.Timestamp("2026-01-05 08:00:00")


def test_apply_schema_does_not_modify_raw_and_is_reversible():
    raw = pd.DataFrame({"v": ["1.5", "x"]})
    before = raw.copy()
    first, failures = validator.apply_schema(raw, {"v": {"dtype": "Float", "role": "Numeric"}})
    assert failures == {"v": 1} and np.isnan(first["v"].iloc[1])
    pd.testing.assert_frame_equal(raw, before)
    again, _ = validator.apply_schema(raw, {"v": {"dtype": "String", "role": "Categorical"}})
    assert again["v"].tolist() == ["1.5", "x"]


def test_schema_rules():
    assert validator.validate_schema({"a": {"dtype": "String", "role": "Numeric"}})
    assert validator.validate_schema({"a": {"dtype": "Float", "role": "DateTime"}})
    old = {"dtype": "Integer", "role": "Numeric"}
    assert validator.resolve_schema_edit(old, {"dtype": "Category", "role": "Numeric"})["role"] == "Categorical"
    old_id = {"dtype": "String", "role": "Identifier"}
    assert validator.resolve_schema_edit(old_id, {"dtype": "Integer", "role": "Identifier"})["role"] == "Identifier"


def test_summary_known_answer():
    df = pd.DataFrame({"a": [1.0, 1.0, np.nan, 3.0], "b": ["x", "x", "y", None]})
    assert validator.summarize_dataset(df) == {"rows": 4, "columns": 2, "missing_cells": 2, "duplicate_rows": 1}
    schema, _ = validator.infer_schema(df)
    table = validator.summarize_columns(df, schema)
    assert table["有效筆數"].tolist() == [3, 3]
    assert table["缺失值"].tolist() == [1, 1]


# ---------------------------------------------------------------- 模擬資料端對端
@pytest.mark.parametrize(
    "file_name",
    ["simulated_process_data.xlsx", "simulated_process_data.csv", "simulated_process_data_big5.csv"],
)
def test_sample_files(file_name):
    content = (Path(__file__).parent.parent / "sample_data" / file_name).read_bytes()
    result = loader.load_file(content, file_name)
    schema, warnings = validator.infer_schema(result.data)
    data, failures = validator.apply_schema(result.data, schema)
    assert failures == {} and warnings == []
    summary = validator.summarize_dataset(data)
    assert (summary["rows"], summary["columns"], summary["duplicate_rows"]) == (255, 13, 5)
    assert summary["missing_cells"] == int(build_dataset().isna().sum().sum())
    roles = [spec["role"] for spec in schema.values()]
    assert roles == ["Identifier", "Identifier", "DateTime", "Categorical", "Categorical"] + ["Numeric"] * 8
