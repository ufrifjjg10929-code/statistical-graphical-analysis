"""資料前處理測試。預期值皆為可手算或可由 scipy / numpy 獨立算出的已知答案。"""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from core import data_loader as loader
from core import data_processor as dp
from core import data_transformer as dtf
from core import data_validator as validator
from core.pipeline import Pipeline, make_step
from core.process_types import ProcessError, ProcessState
from core.stat_utils import jmp_quantile
from utils import export_manager

SAMPLE = Path(__file__).parent.parent / "sample_data" / "simulated_process_data.xlsx"


def make_state(data: dict, schema: dict | None = None) -> ProcessState:
    df = pd.DataFrame(data)
    inferred = {}
    for name in df.columns:
        dtype, role, _ = validator.infer_column(df[name], name)
        inferred[name] = {"dtype": dtype, "role": role}
    schema = {**inferred, **(schema or {})}
    typed, _ = validator.apply_schema(df, schema)
    return ProcessState(typed, schema, [])


def numeric_state(**columns) -> ProcessState:
    return make_state({k: np.asarray(v, dtype=float) for k, v in columns.items()})


# ------------------------------------------------------------------ 分位數
def test_jmp_quantile_known_answer():
    assert jmp_quantile(np.arange(1, 11), [0.25, 0.75]).tolist() == [2.75, 8.25]  # (n+1)p 位置
    assert jmp_quantile([5], 0.5) == 5
    assert jmp_quantile([1, np.nan, 3], 0.5) == 2


# ------------------------------------------------------------------ 缺失值
def test_missing_drop_rows():
    state = make_state({"a": [1.0, np.nan, 3.0, 4.0], "b": ["x", "y", None, "z"]})
    new, detail = dp.apply_missing(state, {"method": "drop", "columns": ["a", "b"]})
    assert new.df.index.tolist() == [0, 3]  # 保留原始列索引
    assert "2 列" in detail
    new, _ = dp.apply_missing(state, {"method": "drop", "columns": ["a"]})
    assert new.df.index.tolist() == [0, 2, 3]


def test_missing_mean_and_median_known_answer():
    state = make_state({"a": [1.0, 2.0, np.nan, 10.0]})
    mean, _ = dp.apply_missing(state, {"method": "mean", "columns": ["a"]})
    assert mean.df["a"].tolist() == [1.0, 2.0, 13 / 3, 10.0]
    median, _ = dp.apply_missing(state, {"method": "median", "columns": ["a"]})
    assert median.df["a"].iloc[2] == 2.0
    assert state.df["a"].isna().sum() == 1  # 輸入不被修改


def test_missing_integer_fill_dtype_follows_result():
    state = make_state({"n": pd.array([1, 2, None, 3], dtype="Int64")}, {"n": {"dtype": "Integer", "role": "Numeric"}})
    new, _ = dp.apply_missing(state, {"method": "median", "columns": ["n"]})
    assert new.schema["n"]["dtype"] == "Integer" and new.df["n"].tolist() == [1, 2, 2, 3]
    state2 = make_state({"n": pd.array([1, 2, None, 4], dtype="Int64")}, {"n": {"dtype": "Integer", "role": "Numeric"}})
    new2, _ = dp.apply_missing(state2, {"method": "mean", "columns": ["n"]})
    assert new2.schema["n"]["dtype"] == "Float"
    assert new2.df["n"].iloc[2] == pytest.approx(7 / 3)


def test_missing_mode_and_custom_for_text_and_category():
    state = make_state({"c": ["A", "A", "B", None, None] * 5})
    new, _ = dp.apply_missing(state, {"method": "mode", "columns": ["c"]})
    assert new.df["c"].isna().sum() == 0 and set(new.df["c"].astype(str)) == {"A", "B"}
    assert (new.df["c"].astype(str) == "A").sum() == 20  # 原有 10 筆 + 填補 10 筆
    custom, _ = dp.apply_missing(state, {"method": "custom", "columns": ["c"], "value": "NEW"})
    assert (custom.df["c"].astype(str) == "NEW").sum() == 10  # 自訂值不在原類別中也能填


def test_missing_mode_tie_takes_smallest():
    state = make_state({"a": [1.0, 1.0, 2.0, 2.0, np.nan]})
    new, _ = dp.apply_missing(state, {"method": "mode", "columns": ["a"]})
    assert new.df["a"].iloc[4] == 1.0


def test_missing_custom_value_validation():
    state = make_state({"a": [1.0, np.nan]})
    new, _ = dp.apply_missing(state, {"method": "custom", "columns": ["a"], "value": "-3.5"})
    assert new.df["a"].iloc[1] == -3.5
    for bad in ["abc", "", "nan", "inf"]:
        with pytest.raises(ProcessError):
            dp.apply_missing(state, {"method": "custom", "columns": ["a"], "value": bad})


def test_missing_rejects_inappropriate_columns():
    state = make_state({"Lot ID": ["L1", None, "L3"], "txt": ["a", None, "c"], "v": [1.0, np.nan, 3.0]})
    with pytest.raises(ProcessError, match="識別碼"):
        dp.apply_missing(state, {"method": "mode", "columns": ["Lot ID"]})
    with pytest.raises(ProcessError, match="不適用"):
        dp.apply_missing(state, {"method": "mean", "columns": ["txt"]})
    new, _ = dp.apply_missing(state, {"method": "drop", "columns": ["Lot ID"]})  # 識別碼可以刪列
    assert len(new.df) == 2


def test_missing_edge_cases():
    state = make_state({"a": [1.0, 2.0], "b": [np.nan, np.nan]}, {"b": {"dtype": "Float", "role": "Numeric"}})
    with pytest.raises(ProcessError, match="沒有缺失值"):
        dp.apply_missing(state, {"method": "mean", "columns": ["a"]})
    with pytest.raises(ProcessError, match="整欄"):
        dp.apply_missing(state, {"method": "mean", "columns": ["b"]})
    with pytest.raises(ProcessError):
        dp.apply_missing(state, {"method": "mean", "columns": []})
    with pytest.raises(ProcessError):
        dp.apply_missing(state, {"method": "nope", "columns": ["a"]})


def test_missing_datetime_fill():
    state = make_state({"d": pd.to_datetime(["2026-01-01", None, "2026-01-03"])})
    new, _ = dp.apply_missing(state, {"method": "custom", "columns": ["d"], "value": "2026-02-02"})
    assert new.df["d"].iloc[1] == pd.Timestamp("2026-02-02")
    with pytest.raises(ProcessError, match="日期"):
        dp.apply_missing(state, {"method": "custom", "columns": ["d"], "value": "不是日期"})
    with pytest.raises(ProcessError):
        dp.apply_missing(state, {"method": "mean", "columns": ["d"]})


# ------------------------------------------------------------------ 重複資料
def dup_state() -> ProcessState:
    return make_state({"Lot ID": ["L1", "L1", "L2", "L1", "L2"], "Wafer ID": ["01", "01", "01", "02", "01"], "v": [1.0, 1.0, 2.0, 3.0, 9.0]})


def test_duplicates_full_row_keep_first_last_none():
    state = dup_state()
    assert dp.duplicate_mask(state, None, "first").tolist() == [False, True, False, False, False]
    assert dp.duplicate_mask(state, None, "last").tolist() == [True, False, False, False, False]
    assert dp.duplicate_mask(state, None, "none").tolist() == [True, True, False, False, False]


def test_duplicates_by_subset_columns():
    state = dup_state()
    mask = dp.duplicate_mask(state, ["Lot ID", "Wafer ID"], "first")
    assert mask.tolist() == [False, True, False, False, True]
    new, detail = dp.apply_duplicates(state, {"columns": ["Lot ID", "Wafer ID"], "keep": "first", "action": "drop"})
    assert new.df.index.tolist() == [0, 2, 3] and "2 列" in detail


def test_duplicates_mark_adds_flag_and_keeps_rows():
    state = dup_state()
    new, _ = dp.apply_duplicates(state, {"columns": None, "keep": "first", "action": "mark"})
    assert len(new.df) == 5 and new.derived == ["重複標記"]
    assert new.df["重複標記"].astype(str).tolist() == ["否", "是", "否", "否", "否"]
    assert new.schema["重複標記"] == {"dtype": "Category", "role": "Categorical"}
    again, _ = dp.apply_duplicates(new, {"columns": None, "keep": "first", "action": "mark"})
    assert again.derived == ["重複標記", "重複標記_2"]
    # 全欄位比對時不把自己新增的標記欄位算進去，所以標記後仍能找到同樣的重複
    assert dp.duplicate_mask(new, None, "first").sum() == 1


def test_duplicates_none_found_and_bad_input():
    state = make_state({"a": [1.0, 2.0, 3.0]})
    with pytest.raises(ProcessError, match="沒有重複"):
        dp.apply_duplicates(state, {"columns": None, "keep": "first", "action": "drop"})
    with pytest.raises(ProcessError):
        dp.apply_duplicates(state, {"columns": ["zzz"], "keep": "first", "action": "drop"})
    with pytest.raises(ProcessError):
        dp.apply_duplicates(state, {"columns": None, "keep": "bad", "action": "drop"})


def test_duplicates_treat_missing_as_equal():
    state = make_state({"a": [1.0, np.nan, np.nan], "b": ["x", "y", "y"]})
    assert dp.duplicate_mask(state, None, "first").tolist() == [False, False, True]


# ------------------------------------------------------------------ 離群值
def test_outlier_iqr_known_answer():
    values = np.array(list(range(1, 11)) + [100], dtype=float)  # n=11, Q1=3, Q3=9, IQR=6, 上限=18
    result = dp.detect_outliers(values, "iqr", {"threshold": 1.5})
    assert (result["lower"], result["upper"]) == (-6.0, 18.0)
    assert result["mask"].tolist() == [False] * 10 + [True]
    tight = dp.detect_outliers(values, "iqr", {"threshold": 0.5})  # 上限 12
    assert tight["upper"] == 12.0


def test_outlier_zscore_matches_scipy():
    rng = np.random.default_rng(1)
    values = np.append(rng.normal(50, 5, 200), [90.0, 5.0])
    result = dp.detect_outliers(values, "zscore", {"threshold": 3})
    expected = np.abs(stats.zscore(values, ddof=1)) > 3
    assert result["mask"].tolist() == expected.tolist() and result["mask"].sum() >= 2


def test_outlier_mad_known_answer():
    values = np.array([1.0, 2.0, 3.0, 4.0, 100.0])  # 中位數 3，MAD = 1
    result = dp.detect_outliers(values, "mad", {"threshold": 3.5})
    assert result["mask"].tolist() == [False, False, False, False, True]
    assert result["upper"] == pytest.approx(3 + 3.5 / 0.6745)
    modified_z = 0.6745 * (values - 3) / 1
    assert (np.abs(modified_z) > 3.5).tolist() == result["mask"].tolist()


def test_outlier_custom_bounds_and_missing_values_ignored():
    values = np.array([1.0, np.nan, 5.0, 10.0])
    assert dp.detect_outliers(values, "custom", {"lower": 2})["mask"].tolist() == [True, False, False, False]
    assert dp.detect_outliers(values, "custom", {"upper": 6})["mask"].tolist() == [False, False, False, True]
    both = dp.detect_outliers(values, "custom", {"lower": 2, "upper": 6})
    assert both["mask"].tolist() == [True, False, False, True] and both["n_valid"] == 3


def test_outlier_degenerate_inputs_are_rejected():
    with pytest.raises(ProcessError, match="MAD 為 0"):
        dp.detect_outliers(np.array([1.0, 1.0, 1.0, 1.0, 5.0]), "mad")
    with pytest.raises(ProcessError, match="標準差為 0"):
        dp.detect_outliers(np.array([2.0, 2.0, 2.0, 2.0]), "zscore")
    with pytest.raises(ProcessError, match="少於"):
        dp.detect_outliers(np.array([1.0, 2.0, 3.0]), "iqr")
    with pytest.raises(ProcessError):
        dp.detect_outliers(np.arange(10.0), "iqr", {"threshold": 0})
    with pytest.raises(ProcessError):
        dp.detect_outliers(np.arange(10.0), "custom", {})
    with pytest.raises(ProcessError):
        dp.detect_outliers(np.arange(10.0), "custom", {"lower": 5, "upper": 1})
    constant = dp.detect_outliers(np.array([1, 2, 3, 3, 3, 3, 4, 5, 6], dtype=float), "iqr")  # IQR 很小仍可運作
    assert constant["mask"].sum() >= 0


def outlier_state() -> ProcessState:
    return numeric_state(v=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 100], w=[5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10])


def test_outlier_default_flag_does_not_remove_rows():
    state = outlier_state()
    new, detail = dp.apply_outliers(state, {"columns": ["v", "w"], "method": "iqr", "threshold": 1.5, "action": "flag"})
    assert len(new.df) == 11 and new.derived == ["v_離群標記", "w_離群標記"]
    assert new.df["v_離群標記"].astype(str).tolist() == ["否"] * 10 + ["是"]
    assert (new.df["w_離群標記"].astype(str) == "是").sum() == 0
    assert "1 筆" in detail


def test_outlier_remove_and_set_missing():
    state = outlier_state()
    removed, _ = dp.apply_outliers(state, {"columns": ["v"], "method": "iqr", "threshold": 1.5, "action": "remove"})
    assert len(removed.df) == 10 and 10 not in removed.df.index
    blanked, _ = dp.apply_outliers(state, {"columns": ["v"], "method": "iqr", "threshold": 1.5, "action": "set_missing"})
    assert len(blanked.df) == 11 and blanked.df["v"].isna().sum() == 1 and pd.isna(blanked.df["v"].iloc[10])
    with pytest.raises(ProcessError, match="沒有找到離群值"):
        dp.apply_outliers(state, {"columns": ["w"], "method": "iqr", "action": "remove"})


def test_outlier_only_numeric_columns():
    state = make_state({"c": ["A", "B", "A", "B"], "v": [1.0, 2.0, 3.0, 4.0]})
    with pytest.raises(ProcessError, match="只能用於"):
        dp.apply_outliers(state, {"columns": ["c"], "method": "iqr", "action": "flag"})


# ------------------------------------------------------------------ 篩選
def filter_state() -> ProcessState:
    return make_state(
        {
            "v": [1.0, 2.0, 3.0, 4.0, np.nan, 6.0],
            "Chamber": ["A", "B", "A", "C", "A", None],
            "d": pd.to_datetime(["2026-01-01", "2026-01-02 15:00", "2026-01-03", "2026-01-04", None, "2026-01-06"], format="mixed"),
        }
    )


@pytest.mark.parametrize(
    "op, value, expected",
    [
        (">", 3, [3, 5]), (">=", 3, [2, 3, 5]), ("<", 3, [0, 1]), ("<=", 3, [0, 1, 2]),
        ("==", 4, [3]), ("!=", 4, [0, 1, 2, 5]), ("between", [2, 4], [1, 2, 3]),
    ],
)
def test_filter_numeric_ops_missing_never_matches(op, value, expected):
    mask = dp.condition_mask(filter_state(), {"column": "v", "op": op, "value": value})
    assert np.flatnonzero(mask).tolist() == expected


def test_filter_missing_ops_category_and_date():
    state = filter_state()
    assert np.flatnonzero(dp.condition_mask(state, {"column": "v", "op": "isna"})).tolist() == [4]
    assert np.flatnonzero(dp.condition_mask(state, {"column": "Chamber", "op": "notna"})).tolist() == [0, 1, 2, 3, 4]
    assert np.flatnonzero(dp.condition_mask(state, {"column": "Chamber", "op": "isin", "value": ["A", "C"]})).tolist() == [0, 2, 3, 4]
    assert np.flatnonzero(dp.condition_mask(state, {"column": "Chamber", "op": "notin", "value": ["A"]})).tolist() == [1, 3]
    between = {"column": "d", "op": "between", "value": ["2026-01-02", "2026-01-03"]}
    assert np.flatnonzero(dp.condition_mask(state, between)).tolist() == [1, 2]  # 迄日整天都算（含 15:00 的那筆）
    assert np.flatnonzero(dp.condition_mask(state, {"column": "d", "op": ">=", "value": "2026-01-04"})).tolist() == [3, 5]
    assert np.flatnonzero(dp.condition_mask(state, {"column": "d", "op": "<=", "value": "2026-01-02"})).tolist() == [0, 1]


def test_filter_and_or_keep_drop():
    state = filter_state()
    conds = [{"column": "v", "op": ">", "value": 1}, {"column": "Chamber", "op": "isin", "value": ["A"]}]
    and_new, _ = dp.apply_filter(state, {"conditions": conds, "combine": "AND", "action": "keep"})
    assert and_new.df.index.tolist() == [2]
    or_conds = [{"column": "v", "op": ">", "value": 3}, {"column": "Chamber", "op": "isin", "value": ["A"]}]
    or_new, _ = dp.apply_filter(state, {"conditions": or_conds, "combine": "OR", "action": "keep"})
    assert or_new.df.index.tolist() == [0, 2, 3, 4, 5]  # 只有第 1 列（v=2、Chamber=B）兩個條件都不符合
    dropped, _ = dp.apply_filter(state, {"conditions": conds[:1], "combine": "AND", "action": "drop"})
    assert dropped.df.index.tolist() == [0, 4]  # 缺失值不符合條件，所以不會被刪除


def test_filter_guards():
    state = filter_state()
    with pytest.raises(ProcessError, match="全部資料"):
        dp.apply_filter(state, {"conditions": [{"column": "v", "op": ">", "value": 100}], "combine": "AND", "action": "keep"})
    with pytest.raises(ProcessError, match="沒有任何資料會被刪除"):
        dp.apply_filter(state, {"conditions": [{"column": "v", "op": ">", "value": 100}], "combine": "AND", "action": "drop"})
    with pytest.raises(ProcessError, match="至少"):
        dp.apply_filter(state, {"conditions": [], "combine": "AND", "action": "keep"})
    with pytest.raises(ProcessError, match="不能使用"):
        dp.condition_mask(state, {"column": "Chamber", "op": ">", "value": 1})
    with pytest.raises(ProcessError):
        dp.condition_mask(state, {"column": "v", "op": ">", "value": "abc"})
    with pytest.raises(ProcessError):
        dp.condition_mask(state, {"column": "v", "op": "between", "value": [5, 1]})
    with pytest.raises(ProcessError):
        dp.condition_mask(state, {"column": "d", "op": "between", "value": ["2026-02-01", "2026-01-01"]})


# ------------------------------------------------------------------ 欄位轉換
def tstate() -> ProcessState:
    return numeric_state(a=[1, 10, 100, np.nan], b=[2, 4, 8, 16], neg=[-1, 0, 1, 2])


def transform(state, method, column="a", new="new", **extra):
    return dtf.apply_transform(state, {"method": method, "column": column, "new_name": new, **extra})[0]


def test_transform_known_answers():
    state = tstate()
    assert transform(state, "log10").df["new"].iloc[:3].tolist() == [0.0, 1.0, 2.0]
    assert transform(state, "ln", "b").df["new"].tolist() == pytest.approx(np.log([2, 4, 8, 16]))
    assert transform(state, "square", "b").df["new"].tolist() == [4, 16, 64, 256]
    assert transform(state, "sqrt", "b").df["new"].tolist() == pytest.approx(np.sqrt([2, 4, 8, 16]))
    assert transform(state, "reciprocal", "b").df["new"].tolist() == [0.5, 0.25, 0.125, 0.0625]


def test_transform_zscore_and_minmax_match_scipy():
    state = tstate()
    z = transform(state, "zscore", "b").df["new"].to_numpy()
    assert z == pytest.approx(stats.zscore([2, 4, 8, 16], ddof=1))
    assert z.mean() == pytest.approx(0, abs=1e-12) and z.std(ddof=1) == pytest.approx(1)
    mm = transform(state, "minmax", "b").df["new"].to_numpy()
    assert mm[0] == 0 and mm[-1] == 1 and mm[1] == pytest.approx(2 / 14)
    with_missing = transform(state, "zscore", "a").df["new"].to_numpy()  # 缺失值保持缺失，統計量只用有效值
    assert np.isnan(with_missing[3]) and with_missing[:3] == pytest.approx(stats.zscore([1, 10, 100], ddof=1))


def test_transform_adds_new_column_without_touching_original():
    state = tstate()
    new = transform(state, "log10")
    assert "new" in new.df.columns and new.derived == ["new"]
    assert new.schema["new"] == {"dtype": "Float", "role": "Numeric"}
    assert new.df["a"].equals(state.df["a"]) and "new" not in state.df.columns


@pytest.mark.parametrize(
    "method, column, pattern",
    [("log10", "neg", "不是正數"), ("ln", "neg", "不是正數"), ("sqrt", "neg", "負數"), ("reciprocal", "neg", "等於 0")],
)
def test_transform_domain_checks(method, column, pattern):
    with pytest.raises(ProcessError, match=pattern):
        transform(tstate(), method, column)


def test_transform_degenerate_and_naming_errors():
    flat = numeric_state(c=[3, 3, 3])
    with pytest.raises(ProcessError, match="標準差為 0"):
        transform(flat, "zscore", "c")
    with pytest.raises(ProcessError, match="所有值都相同"):
        transform(flat, "minmax", "c")
    with pytest.raises(ProcessError, match="已存在"):
        transform(tstate(), "log10", new="b")
    with pytest.raises(ProcessError, match="新欄位名稱"):
        transform(tstate(), "log10", new="  ")
    text = make_state({"t": ["x", "y"]})
    with pytest.raises(ProcessError, match="只能用於"):
        transform(text, "log10", "t")
    with pytest.raises(ProcessError):
        transform(numeric_state(h=[1e200, 1.0]), "square", "h")


def test_formula_known_answers():
    state = tstate()
    result = lambda f: dtf.apply_transform(state, {"method": "formula", "formula": f, "new_name": "r"})[0].df["r"].to_numpy()
    assert result("[b] * 2 + 1").tolist() == [5, 9, 17, 33]
    assert result("[b] / [b]").tolist() == [1, 1, 1, 1]
    assert result("([a] + [b]) ** 2")[:3].tolist() == [9, 196, 11664]
    assert result("log10([b] * 5) - sqrt(4)")[0] == pytest.approx(np.log10(10) - 2)
    assert result("-[b] + abs(-3)").tolist() == [1, -1, -5, -13]
    assert result("[b] * pi")[0] == pytest.approx(2 * np.pi)
    assert np.isnan(result("[a] + 1")[3])  # 任一欄位缺失，結果為缺失


def test_formula_with_spaces_and_chinese_column_names():
    state = make_state({"HF Power": [1.0, 2.0], "膜厚": [10.0, 20.0]})
    new, _ = dtf.apply_transform(state, {"method": "formula", "formula": "[膜厚] / [HF Power]", "new_name": "ratio"})
    assert new.df["ratio"].tolist() == [10.0, 10.0]


@pytest.mark.parametrize(
    "formula",
    [
        "__import__('os').system('echo hacked')", "().__class__.__bases__", "[b].__class__", "open('x')", "eval('1')",
        "lambda: 1", "[b] if 1 else 2", "[b] > 1", "[b] and 1", "[b][0]", "[b] % 2", "[b] // 2", "'text'", "True",
        "[b] + c", "sum([b])", "log10([b], 2)", "exp(x=1)", "[b] + __col0", "[[b]]", "[zzz] * 2", "[b] *", "((((", "",
        "1 + 2", "[b]; 1", "[b] @ [b]", "[b] << 2", "print([b])", "(lambda x: x)(1)", "f'{1}'", "[b] ** 'a'", "1" * 400,
    ],
)
def test_formula_rejects_unsafe_or_invalid_input(formula):
    with pytest.raises(ProcessError):
        dtf.apply_transform(tstate(), {"method": "formula", "formula": formula, "new_name": "r"})


def test_formula_rejects_invalid_math_results():
    for formula in ["[neg] / 0", "1 / [neg]", "log10([neg])", "sqrt([neg] - 5)", "[b] ** 1000000", "10 ** 10 ** 10 + [b]"]:
        with pytest.raises(ProcessError):
            dtf.apply_transform(tstate(), {"method": "formula", "formula": formula, "new_name": "r"})


def test_formula_cannot_reference_non_numeric_columns():
    state = make_state({"t": ["x", "y"], "v": [1.0, 2.0]})
    with pytest.raises(ProcessError, match="只能用於"):
        dtf.apply_transform(state, {"method": "formula", "formula": "[t] + 1", "new_name": "r"})


# ------------------------------------------------------------------ 管線（Undo / Redo）
def small_pipeline() -> Pipeline:
    state = make_state({"Lot ID": ["L1", "L1", "L2", "L3", "L4"], "v": [1.0, 1.0, np.nan, 40.0, 5.0], "w": [2.0, 2.0, 3.0, 4.0, 5.0]})
    return Pipeline(state.df, state.schema)


def test_pipeline_apply_undo_redo_restore():
    pipe = small_pipeline()
    raw = pipe.base.df.copy()
    pipe.apply(make_step("duplicates", columns=[], keep="first", action="drop"))
    pipe.apply(make_step("missing", method="mean", columns=["v"]))
    pipe.apply(make_step("transform", method="square", column="w", new_name="w2"))
    assert [len(pipe.current.df), pipe.current.df.shape[1]] == [4, 4] and pipe.pointer == 3
    after_three = pipe.current.df.copy()

    pipe.undo()
    assert pipe.pointer == 2 and "w2" not in pipe.current.df.columns and pipe.can_redo
    pipe.undo()
    assert pipe.current.df["v"].isna().sum() == 1 and len(pipe.current.df) == 4
    pipe.redo()
    pipe.redo()
    pd.testing.assert_frame_equal(pipe.current.df, after_three)

    pipe.restore_raw()
    assert pipe.pointer == 0 and len(pipe.current.df) == 5 and pipe.can_redo
    pipe.redo()
    assert pipe.pointer == 1 and len(pipe.current.df) == 4
    pd.testing.assert_frame_equal(pipe.base.df, raw)  # Raw Data 從頭到尾沒被改


def test_pipeline_new_step_discards_redo_stack():
    pipe = small_pipeline()
    pipe.apply(make_step("duplicates", columns=[], keep="first", action="drop"))
    pipe.apply(make_step("missing", method="drop", columns=["v"]))
    pipe.undo()
    assert pipe.can_redo
    pipe.apply(make_step("filter", conditions=[{"column": "w", "op": ">", "value": 3}], combine="AND", action="keep"))
    assert not pipe.can_redo and [s["type"] for s in pipe.steps] == ["duplicates", "filter"]


def test_pipeline_history_records_before_after_counts_and_is_json_safe():
    pipe = small_pipeline()
    pipe.apply(make_step("duplicates", columns=[], keep="first", action="drop"))
    pipe.apply(make_step("missing", method="mean", columns=["v"]))
    pipe.undo()
    history = pipe.history()
    assert [(h["處理前列數"], h["處理後列數"]) for h in history] == [(5, 4), (4, 4)]
    assert [h["狀態"] for h in history] == ["已套用", "已復原（可 Redo）"]
    json.dumps(pipe.steps)  # 步驟可存成 JSON（Phase 6 專案保存會用到）


def test_pipeline_replay_is_deterministic_from_json():
    pipe = small_pipeline()
    pipe.apply(make_step("duplicates", columns=[], keep="first", action="drop"))
    pipe.apply(make_step("outlier", columns=["w"], method="iqr", threshold=1.5, action="flag"))
    pipe.apply(make_step("transform", method="formula", formula="[w] * 2", new_name="w_x2"))
    saved = json.loads(json.dumps([{"type": s["type"], "params": s["params"]} for s in pipe.steps]))
    other = small_pipeline()
    for step in saved:
        other.apply(step)
    pd.testing.assert_frame_equal(pipe.current.df, other.current.df)


def test_pipeline_rejects_failing_or_emptying_steps_without_changing_state():
    pipe = small_pipeline()
    before = pipe.current.df.copy()
    with pytest.raises(ProcessError):
        pipe.apply(make_step("transform", method="log10", column="v", new_name="x") | {"params": {"method": "log10", "column": "Lot ID", "new_name": "x"}})
    with pytest.raises(ProcessError):
        pipe.apply(make_step("missing", method="drop", columns=["Lot ID"]))
    with pytest.raises(ProcessError, match="未知"):
        pipe.apply({"type": "nope", "params": {}})
    pipe.apply(make_step("duplicates", columns=[], keep="first", action="drop"))
    with pytest.raises(ProcessError, match="全部資料"):
        pipe.apply(make_step("filter", conditions=[{"column": "w", "op": ">", "value": 1000}], combine="AND", action="keep"))
    assert pipe.pointer == 1 and len(pipe.current.df) == 4
    assert len(before) == 5


def test_pipeline_preview_changes_nothing():
    pipe = small_pipeline()
    new_state, detail = pipe.preview(make_step("duplicates", columns=[], keep="first", action="drop"))
    assert len(new_state.df) == 4 and pipe.pointer == 0 and len(pipe.current.df) == 5 and pipe.version == 0


# ------------------------------------------------------------------ 匯出
def test_export_csv_and_excel_roundtrip():
    df = pd.DataFrame({"批號": ["甲", "乙"], "值": [1.5, np.nan], "d": pd.to_datetime(["2026-01-01", None])})
    csv_bytes = export_manager.to_csv_bytes(df)
    assert csv_bytes.startswith(b"\xef\xbb\xbf")
    back = loader.load_file(csv_bytes, "x.csv").data
    assert back["批號"].tolist() == ["甲", "乙"] and back["值"].tolist()[0] == "1.5"
    xlsx = export_manager.to_excel_bytes({"資料": df, "步驟": pd.DataFrame({"#": [1]})})
    assert loader.list_sheets(xlsx, "x.xlsx") == ["資料", "步驟"]
    assert loader.load_file(xlsx, "x.xlsx", "資料").data["批號"].tolist() == ["甲", "乙"]


def test_export_excel_does_not_create_formulas():
    from openpyxl import load_workbook

    xlsx = export_manager.to_excel_bytes({"s": pd.DataFrame({"t": ["=1+1", "ok"]})})
    cell = load_workbook(io.BytesIO(xlsx))["s"]["A2"]
    assert cell.value == "=1+1" and cell.data_type == "s"


def test_export_category_flag_columns_to_excel():
    pipe = small_pipeline()
    pipe.apply(make_step("duplicates", columns=[], keep="first", action="mark"))
    xlsx = export_manager.to_excel_bytes({"d": pipe.current.df})
    assert loader.load_file(xlsx, "x.xlsx", "d").data["重複標記"].tolist() == ["否", "是", "否", "否", "否"]


# ------------------------------------------------------------------ 模擬資料端對端
def load_sample() -> Pipeline:
    result = loader.load_file(SAMPLE.read_bytes(), SAMPLE.name)
    schema, _ = validator.infer_schema(result.data)
    data, _ = validator.apply_schema(result.data, schema)
    return Pipeline(data, schema)


def test_sample_data_end_to_end():
    pipe = load_sample()
    assert len(pipe.current.df) == 255
    pipe.apply(make_step("duplicates", columns=[], keep="first", action="drop"))
    assert len(pipe.current.df) == 250
    pipe.apply(make_step("outlier", columns=["Avg Thickness"], method="iqr", threshold=1.5, action="flag"))
    flags = pipe.current.df["Avg Thickness_離群標記"].astype(str)
    assert {12, 77} <= set(flags[flags == "是"].index)  # 模擬資料中刻意加入的兩個膜厚離群值
    pipe.apply(make_step("outlier", columns=["Avg Thickness"], method="iqr", threshold=1.5, action="remove"))
    assert 12 not in pipe.current.df.index and 77 not in pipe.current.df.index
    pipe.apply(make_step("missing", method="median", columns=["Gas Flow", "Pressure", "Vth", "Yield"]))
    pipe.apply(make_step("missing", method="mode", columns=["Chamber"]))
    assert pipe.current.df[["Gas Flow", "Pressure", "Vth", "Yield", "Chamber"]].isna().sum().sum() == 0
    pipe.apply(make_step("filter", conditions=[{"column": "Chamber", "op": "isin", "value": ["A", "B"]}], combine="AND", action="keep"))
    assert set(pipe.current.df["Chamber"].astype(str)) <= {"A", "B"}
    pipe.apply(make_step("transform", method="zscore", column="Idsat", new_name="Idsat_z"))
    assert pipe.current.df["Idsat_z"].mean() == pytest.approx(0, abs=1e-9)
    while pipe.can_undo:
        pipe.undo()
    assert len(pipe.current.df) == 255 and pipe.current.df.shape[1] == 13
