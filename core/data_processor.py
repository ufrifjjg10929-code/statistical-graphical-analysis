"""資料前處理：缺失值、重複資料、離群值、資料篩選。每個函式都不修改輸入，回傳新的狀態。"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from core.process_types import (
    FLAG_NO,
    FLAG_YES,
    ProcessError,
    ProcessState,
    flag_series,
    numeric_array,
    require_columns,
    unique_name,
)
from core.stat_utils import jmp_quantile

# ================================================================== 缺失值
MISSING_METHODS = ["drop", "mean", "median", "mode", "custom"]
MISSING_METHOD_NAMES = {
    "drop": "刪除含缺失值的資料列", "mean": "以平均值填補", "median": "以中位數填補",
    "mode": "以眾數填補", "custom": "以自訂值填補",
}


def _custom_value(raw: object, dtype: str, column: str):
    text = "" if raw is None else str(raw).strip()
    if text == "":
        raise ProcessError("請輸入自訂填補值。")
    if dtype in ("Integer", "Float"):
        try:
            number = float(text)
        except ValueError as exc:
            raise ProcessError(f"「{column}」是數值欄位，自訂值「{text}」不是數字。") from exc
        if not np.isfinite(number):
            raise ProcessError("自訂值必須是有限的數字。")
        return number
    if dtype == "DateTime":
        stamp = pd.to_datetime(text, errors="coerce")
        if pd.isna(stamp):
            raise ProcessError(f"「{column}」是日期欄位，自訂值「{text}」無法辨識為日期（請用 2026-01-05 格式）。")
        return stamp
    return text


def _fill_column(series: pd.Series, dtype: str, method: str, custom: object, column: str) -> tuple[pd.Series, str, str]:
    """回傳 (填補後的欄位, 新資料型態, 說明)。"""
    if method in ("mean", "median"):
        values = numeric_array(series)
        values = values[~np.isnan(values)]
        if values.size == 0:
            raise ProcessError(f"「{column}」整欄都是缺失值，無法計算{'平均值' if method == 'mean' else '中位數'}。")
        fill = float(values.mean() if method == "mean" else np.median(values))
    elif method == "mode":
        modes = series.dropna().mode()
        if modes.empty:
            raise ProcessError(f"「{column}」整欄都是缺失值，無法計算眾數。")
        fill = modes.iloc[0]  # 有多個眾數時取最小者（文字依排序）
    else:
        fill = _custom_value(custom, dtype, column)

    if dtype in ("Integer", "Float"):
        numbers = pd.Series(numeric_array(series), index=series.index).fillna(float(fill))
        if dtype == "Integer" and float(fill).is_integer():
            return numbers.astype("Int64"), "Integer", f"填入 {float(fill):g}"
        return numbers.astype("float64"), "Float", f"填入 {float(fill):g}"
    if dtype == "DateTime":
        return series.fillna(pd.Timestamp(fill)), dtype, f"填入 {pd.Timestamp(fill)}"
    text = series.astype(object)
    text = text.where(text.notna(), str(fill)).astype("str")
    if dtype == "Category":
        text = text.astype("category")
    return text, dtype, f"填入「{fill}」"


def apply_missing(state: ProcessState, params: dict) -> tuple[ProcessState, str]:
    """params: method、columns、value（自訂值）。"""
    method = params.get("method")
    if method not in MISSING_METHODS:
        raise ProcessError(f"未知的缺失值處理方式：{method}")
    columns = list(params.get("columns") or [])
    require_columns(state, columns)
    df = state.df

    if method == "drop":
        mask = df[columns].isna().any(axis=1).to_numpy()
        if not mask.any():
            raise ProcessError("所選欄位沒有缺失值，不需要刪除任何資料列。")
        return state.clone(df[~mask]), f"刪除 {int(mask.sum()):,} 列"

    roles = ("Numeric",) if method in ("mean", "median") else ("Numeric", "Categorical", "DateTime")
    purpose = "平均值／中位數填補" if method in ("mean", "median") else "此填補方式"
    if method in ("mean", "median") or method in ("mode", "custom"):
        bad = [c for c in columns if state.schema[c]["role"] not in roles]
        if bad:
            extra = "（識別碼不可用統計值或固定值填補，會產生不存在的編號，請改用刪除資料列）" if any(
                state.schema[c]["role"] == "Identifier" for c in bad
            ) else ""
            raise ProcessError(f"{purpose}不適用於：{'、'.join(f'{c}（{state.schema[c]['role']}）' for c in bad)}。{extra}")

    new_df = df.copy()
    new = state.clone(new_df)
    notes, total = [], 0
    for column in columns:
        n_missing = int(df[column].isna().sum())
        if n_missing == 0:
            continue
        filled, dtype, note = _fill_column(df[column], state.schema[column]["dtype"], method, params.get("value"), column)
        new_df[column] = filled
        new.schema[column]["dtype"] = dtype
        total += n_missing
        notes.append(f"{column}：{n_missing:,} 筆（{note}）")
    if total == 0:
        raise ProcessError("所選欄位沒有缺失值，不需要填補。")
    return new, "；".join(notes)


# ================================================================== 重複資料
KEEP_OPTIONS = {"first": "保留第一筆", "last": "保留最後一筆", "none": "全部視為重複（不保留任何一筆）"}


def duplicate_mask(state: ProcessState, columns: list[str] | None, keep: str) -> np.ndarray:
    if keep not in KEEP_OPTIONS:
        raise ProcessError(f"未知的保留方式：{keep}")
    subset = list(columns) if columns else [c for c in state.df.columns if c not in state.derived]
    require_columns(state, subset)
    return state.df.duplicated(subset=subset, keep=False if keep == "none" else keep).to_numpy()


def apply_duplicates(state: ProcessState, params: dict) -> tuple[ProcessState, str]:
    """params: columns（空＝所有原始欄位）、keep、action（drop / mark）。"""
    action = params.get("action")
    mask = duplicate_mask(state, params.get("columns"), params.get("keep", "first"))
    n = int(mask.sum())
    if action == "drop":
        if n == 0:
            raise ProcessError("沒有重複資料，不需要刪除。")
        return state.clone(state.df[~mask]), f"刪除 {n:,} 列重複資料"
    if action == "mark":
        name = unique_name(state.df, "重複標記")
        df = state.df.copy()
        df[name] = flag_series(mask, df.index)
        new = state.clone(df)
        new.schema[name] = {"dtype": "Category", "role": "Categorical"}
        new.derived.append(name)
        return new, f"新增欄位「{name}」，標記 {n:,} 列為重複（{FLAG_YES}）"
    raise ProcessError(f"未知的重複資料處理方式：{action}")


# ================================================================== 離群值
OUTLIER_METHODS = ["iqr", "zscore", "mad", "custom"]
OUTLIER_METHOD_NAMES = {"iqr": "IQR 法", "zscore": "Z-Score 法", "mad": "MAD 法（修正 Z 分數）", "custom": "自訂上下限"}
OUTLIER_DEFAULTS = {"iqr": 1.5, "zscore": 3.0, "mad": 3.5}
MIN_VALID_FOR_AUTO = 4
_MAD_CONSTANT = 0.6745  # Iglewicz & Hoaglin 修正 Z 分數


def _positive(value, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ProcessError(f"{name}必須是數字。") from exc
    if not np.isfinite(number) or number <= 0:
        raise ProcessError(f"{name}必須是大於 0 的有限數字。")
    return number


def detect_outliers(values: np.ndarray, method: str, params: dict | None = None) -> dict:
    """回傳 {mask, lower, upper, n_valid}。缺失值不會被標為離群。"""
    params = params or {}
    array = np.asarray(values, dtype="float64")
    valid = np.isfinite(array)
    data = array[valid]

    if method == "custom":
        lower, upper = params.get("lower"), params.get("upper")
        lower = None if lower is None else float(lower)
        upper = None if upper is None else float(upper)
        if lower is None and upper is None:
            raise ProcessError("請至少輸入下限或上限其中一個。")
        if lower is not None and upper is not None and lower > upper:
            raise ProcessError("下限不可大於上限。")
    elif method in ("iqr", "zscore", "mad"):
        if data.size < MIN_VALID_FOR_AUTO:
            raise ProcessError(f"有效資料只有 {data.size} 筆，少於 {MIN_VALID_FOR_AUTO} 筆，無法用 {OUTLIER_METHOD_NAMES[method]} 判斷。")
        threshold = _positive(params.get("threshold", OUTLIER_DEFAULTS[method]), "判定門檻")
        if method == "iqr":
            q1, q3 = jmp_quantile(data, [0.25, 0.75])
            lower, upper = q1 - threshold * (q3 - q1), q3 + threshold * (q3 - q1)
        elif method == "zscore":
            std = data.std(ddof=1)
            if std == 0:
                raise ProcessError("標準差為 0（所有值相同），無法用 Z-Score 法。")
            lower, upper = data.mean() - threshold * std, data.mean() + threshold * std
        else:
            median = float(np.median(data))
            mad = float(np.median(np.abs(data - median)))
            if mad == 0:
                raise ProcessError("MAD 為 0（超過一半的值相同），無法用 MAD 法，請改用 IQR 或自訂上下限。")
            spread = threshold * mad / _MAD_CONSTANT
            lower, upper = median - spread, median + spread
    else:
        raise ProcessError(f"未知的離群值方法：{method}")

    mask = np.zeros(array.shape, dtype=bool)
    with np.errstate(invalid="ignore"):
        if lower is not None:
            mask |= valid & (array < lower)
        if upper is not None:
            mask |= valid & (array > upper)
    return {"mask": mask, "lower": lower, "upper": upper, "n_valid": int(valid.sum())}


def _range_text(result: dict) -> str:
    low = "—" if result["lower"] is None else f"{result['lower']:.6g}"
    high = "—" if result["upper"] is None else f"{result['upper']:.6g}"
    return f"可接受範圍 {low} ～ {high}"


def apply_outliers(state: ProcessState, params: dict) -> tuple[ProcessState, str]:
    """params: columns、method、threshold / lower / upper、action（flag / remove / set_missing）。"""
    columns = list(params.get("columns") or [])
    require_columns(state, columns, ("Numeric",), "離群值判定")
    action = params.get("action")
    if action not in ("flag", "remove", "set_missing"):
        raise ProcessError(f"未知的離群值處理方式：{action}")

    df = state.df
    results = {c: detect_outliers(numeric_array(df[c]), params.get("method"), params) for c in columns}
    notes = [f"{c}：{int(r['mask'].sum()):,} 筆（{_range_text(r)}）" for c, r in results.items()]

    if action == "flag":
        new_df = df.copy()
        new = state.clone(new_df)
        for column, result in results.items():
            name = unique_name(new_df, f"{column}_離群標記")
            new_df[name] = flag_series(result["mask"], df.index)
            new.schema[name] = {"dtype": "Category", "role": "Categorical"}
            new.derived.append(name)
        return new, "新增標記欄位；" + "；".join(notes)

    total = int(sum(r["mask"].sum() for r in results.values()))
    if total == 0:
        raise ProcessError("沒有找到離群值，不需要處理。")
    if action == "remove":
        any_mask = np.logical_or.reduce([r["mask"] for r in results.values()])
        return state.clone(df[~any_mask]), f"刪除 {int(any_mask.sum()):,} 列；" + "；".join(notes)
    new_df = df.copy()
    for column, result in results.items():
        if result["mask"].any():
            new_df[column] = df[column].mask(result["mask"])
    return state.clone(new_df), "離群值改為缺失值；" + "；".join(notes)


# ================================================================== 資料篩選
NUMERIC_OPS = {">": "大於", ">=": "大於等於", "<": "小於", "<=": "小於等於", "==": "等於", "!=": "不等於", "between": "介於（含端點）"}
CATEGORY_OPS = {"isin": "屬於", "notin": "不屬於"}
DATE_OPS = {"between": "日期介於（含端點）", ">=": "不早於", "<=": "不晚於"}
MISSING_OPS = {"isna": "是缺失值", "notna": "不是缺失值"}
OPS_BY_ROLE = {
    "Numeric": {**NUMERIC_OPS, **MISSING_OPS},
    "DateTime": {**DATE_OPS, **MISSING_OPS},
    "Categorical": {**CATEGORY_OPS, **MISSING_OPS},
    "Identifier": {**CATEGORY_OPS, **MISSING_OPS},
}
_ALL_OP_NAMES = {**NUMERIC_OPS, **CATEGORY_OPS, **DATE_OPS, **MISSING_OPS}


def _to_number(value, what: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ProcessError(f"{what}必須是數字。") from exc
    if not np.isfinite(number):
        raise ProcessError(f"{what}必須是有限的數字。")
    return number


def _to_date(value, what: str) -> pd.Timestamp:
    stamp = pd.to_datetime(value, errors="coerce")
    if pd.isna(stamp):
        raise ProcessError(f"{what}不是有效的日期。")
    return stamp.normalize()


def condition_mask(state: ProcessState, condition: dict) -> np.ndarray:
    """單一條件的布林遮罩。缺失值不符合任何條件（除非條件本身是「是缺失值」）。"""
    column, op = condition.get("column"), condition.get("op")
    require_columns(state, [column])
    role = state.schema[column]["role"]
    if op not in OPS_BY_ROLE[role]:
        raise ProcessError(f"「{column}」（{role}）不能使用條件「{_ALL_OP_NAMES.get(op, op)}」。")
    series = state.df[column]
    present = series.notna().to_numpy()
    if op == "isna":
        return ~present
    if op == "notna":
        return present
    value = condition.get("value")

    if role == "Numeric":
        array = numeric_array(series)
        with np.errstate(invalid="ignore"):
            if op == "between":
                if not isinstance(value, (list, tuple)) or len(value) != 2:
                    raise ProcessError("「介於」需要輸入最小值與最大值。")
                low, high = _to_number(value[0], "最小值"), _to_number(value[1], "最大值")
                if low > high:
                    raise ProcessError("最小值不可大於最大值。")
                result = (array >= low) & (array <= high)
            else:
                number = _to_number(value, "比較值")
                result = {">": array > number, ">=": array >= number, "<": array < number,
                          "<=": array <= number, "==": array == number, "!=": array != number}[op]
        return result & present

    if role == "DateTime":
        day = pd.Timedelta(days=1)
        if op == "between":
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ProcessError("日期區間需要起訖兩個日期。")
            start, end = _to_date(value[0], "起日"), _to_date(value[1], "迄日")
            if start > end:
                raise ProcessError("起日不可晚於迄日。")
            result = (series >= start) & (series < end + day)
        elif op == ">=":
            result = series >= _to_date(value, "日期")
        else:
            result = series < _to_date(value, "日期") + day
        return result.to_numpy(dtype=bool, na_value=False)

    values = [str(v) for v in (value or [])]
    if not values:
        raise ProcessError("請至少選擇一個值。")
    inside = series.astype(object).isin(values).to_numpy()
    return (inside if op == "isin" else ~inside) & present


def describe_condition(condition: dict) -> str:
    op, value, column = condition["op"], condition.get("value"), condition["column"]
    if op in MISSING_OPS:
        return f"{column} {MISSING_OPS[op]}"
    if op in ("isin", "notin"):
        shown = "、".join(map(str, value[:3])) + (f" 等 {len(value)} 項" if len(value) > 3 else "")
        return f"{column} {CATEGORY_OPS[op]} {shown}"
    if op == "between":
        return f"{column} 介於 {value[0]} ～ {value[1]}"
    return f"{column} {op} {value}"


def apply_filter(state: ProcessState, params: dict) -> tuple[ProcessState, str]:
    """params: conditions、combine（AND / OR）、action（keep 保留符合者 / drop 刪除符合者）。"""
    conditions = list(params.get("conditions") or [])
    if not conditions:
        raise ProcessError("請至少設定一個篩選條件。")
    combine, action = params.get("combine", "AND"), params.get("action", "keep")
    if combine not in ("AND", "OR") or action not in ("keep", "drop"):
        raise ProcessError("篩選設定不正確。")
    masks = [condition_mask(state, c) for c in conditions]
    matched = np.logical_and.reduce(masks) if combine == "AND" else np.logical_or.reduce(masks)
    n_match = int(matched.sum())
    if action == "keep":
        n_removed = len(matched) - n_match
        keep = matched
    else:
        n_removed = n_match
        keep = ~matched
    if n_removed == 0:
        raise ProcessError("沒有任何資料會被刪除（所有資料都會保留），不需要執行這個篩選。")
    if not keep.any():
        raise ProcessError("這個條件會刪除全部資料，已阻止。請放寬條件。")
    verb = "保留符合者" if action == "keep" else "刪除符合者"
    return state.clone(state.df[keep]), f"{combine} 連接 {len(conditions)} 個條件，{n_match:,} 列符合，{verb}，刪除 {n_removed:,} 列"


def describe_filter(params: dict) -> str:
    joiner = " 且 " if params.get("combine", "AND") == "AND" else " 或 "
    verb = "保留" if params.get("action", "keep") == "keep" else "刪除"
    return f"{verb}：" + joiner.join(describe_condition(c) for c in params["conditions"])
