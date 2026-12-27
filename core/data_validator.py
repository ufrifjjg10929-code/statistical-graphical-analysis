"""欄位型態辨識、型態轉換與資料摘要。

兩層欄位資訊：
- 資料型態（dtype）：Integer / Float / String / Category / DateTime
- 分析角色（role）：Numeric / Categorical / DateTime / Identifier
只有角色為 Numeric 的欄位可進入平均、相關性與迴歸分析。
"""
from __future__ import annotations

import datetime as dt
import re

import numpy as np
import pandas as pd

DATA_TYPES = ["Integer", "Float", "String", "Category", "DateTime"]
ROLES = ["Numeric", "Categorical", "DateTime", "Identifier"]
NUMERIC_TYPES = ("Integer", "Float")

CATEGORY_MAX_UNIQUE = 20
CATEGORY_MAX_RATIO = 0.5
MIXED_NUMERIC_RATIO = 0.8

_THOUSANDS = re.compile(r"^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$")
_LEADING_ZERO = re.compile(r"^0\d+$")
_ISO_DATE = re.compile(
    r"^\d{4}([-/.])\d{1,2}\1\d{1,2}([ T]\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?)?$"
)
_OTHER_DATE = re.compile(r"^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}")
_ID_COMPACT = re.compile(r"(lot|wafer|die|slot|batch|chip|sample|run|tool|part)?(id|no|sn)")
_ID_WHOLE = {"lot", "wafer", "die", "slot", "batch", "lotnumber", "waferno", "serial", "serialnumber"}
_ID_CHINESE = ("批號", "片號", "編號", "序號", "代碼")


# ---------------------------------------------------------------- 基本工具
def _to_missing(series: pd.Series) -> pd.Series:
    """把空白字串視為缺失值，回傳 object Series。"""
    values = series.astype(object)
    blank = values.map(lambda v: isinstance(v, str) and v.strip() == "")
    return values.mask(blank | values.isna(), np.nan)


def _to_text(value: object) -> str:
    """轉文字；Excel 讀到的 1.0 顯示為 1。"""
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value).strip()


def _parse_number(value: object) -> float:
    if isinstance(value, (bool, np.bool_, dt.date, dt.time)):
        return np.nan
    if isinstance(value, str):
        text = value.strip()
        if _THOUSANDS.match(text):
            text = text.replace(",", "")
        value = text
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return np.nan
    return number if np.isfinite(number) else np.nan


def is_identifier_name(name: str) -> bool:
    """依欄名判斷是否為識別碼。刻意不把 Wafer Thickness、Die Size 當識別碼。"""
    if any(word in name for word in _ID_CHINESE):
        return True
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    tokens = [t for t in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if t]
    if not tokens:
        return False
    compact = "".join(tokens)
    if compact in _ID_WHOLE or _ID_COMPACT.fullmatch(compact):
        return True
    return tokens[-1] in {"id", "sn"} or (len(tokens) > 1 and tokens[-1] == "no")


def default_role(dtype: str) -> str:
    if dtype in NUMERIC_TYPES:
        return "Numeric"
    if dtype == "DateTime":
        return "DateTime"
    return "Categorical"


# ---------------------------------------------------------------- 型態辨識
def infer_column(series: pd.Series, name: str) -> tuple[str, str, list[str]]:
    """回傳 (資料型態, 分析角色, 提醒訊息)。"""
    values = _to_missing(series).dropna()
    warnings: list[str] = []

    if values.empty:
        return "String", "Categorical", [f"「{name}」整欄都是空白。"]

    if is_identifier_name(name):
        return "String", "Identifier", []

    if values.map(lambda v: isinstance(v, (bool, np.bool_))).all():
        return "Category", "Categorical", []

    if values.map(lambda v: isinstance(v, (dt.datetime, dt.date, np.datetime64))).all():
        return "DateTime", "DateTime", []

    texts = values.map(_to_text)

    if values.map(lambda v: isinstance(v, str)).any() and texts.map(lambda t: bool(_LEADING_ZERO.match(t))).any():
        return "String", "Identifier", [f"「{name}」含前導零（例如 007），視為識別碼。"]

    numbers = values.map(_parse_number)
    numeric_ratio = float(numbers.notna().mean())

    if numeric_ratio == 1.0:
        integral = bool((numbers % 1 == 0).all()) and not texts.map(
            lambda t: "." in t or "e" in t.lower()
        ).any()
        if integral and numbers.abs().max() < 2**53:
            if len(numbers) >= 20 and numbers.is_unique:
                steps = np.diff(numbers.to_numpy(dtype=float))
                if np.all(steps == 1):
                    return "Integer", "Identifier", [f"「{name}」是連續流水號，視為識別欄位。"]
                warnings.append(f"「{name}」每列數值都不同，若是識別碼請把角色改為 Identifier。")
            return "Integer", "Numeric", warnings
        if integral:
            return "String", "Identifier", [f"「{name}」數字過長，保留為文字識別碼。"]
        return "Float", "Numeric", warnings

    date_like = texts.map(lambda t: bool(_ISO_DATE.match(t)))
    if date_like.all():
        parsed = pd.to_datetime(texts, format="mixed", errors="coerce")
        if parsed.notna().all():
            return "DateTime", "DateTime", []
        warnings.append(f"「{name}」格式像日期，但含不存在的日期，保留為文字。")
    elif date_like.mean() >= MIXED_NUMERIC_RATIO:
        warnings.append(f"「{name}」多數是日期但混有其他內容，保留為文字。")
    elif texts.map(lambda t: bool(_OTHER_DATE.match(t))).mean() >= MIXED_NUMERIC_RATIO:
        warnings.append(f"「{name}」疑似日期，但日/月順序無法確定，請確認後手動改為 DateTime。")

    if numeric_ratio >= MIXED_NUMERIC_RATIO:
        bad = texts[numbers.isna()]
        examples = "、".join(bad.drop_duplicates().head(3))
        warnings.append(f"「{name}」是混合型態：有 {len(bad)} 筆非數值（例如 {examples}）。")

    n_unique = int(texts.nunique())
    if n_unique <= CATEGORY_MAX_UNIQUE and n_unique / len(texts) <= CATEGORY_MAX_RATIO:
        return "Category", "Categorical", warnings
    return "String", "Categorical", warnings


def infer_schema(df: pd.DataFrame) -> tuple[dict[str, dict[str, str]], list[str]]:
    schema: dict[str, dict[str, str]] = {}
    warnings: list[str] = []
    for name in df.columns:
        dtype, role, notes = infer_column(df[name], name)
        schema[name] = {"dtype": dtype, "role": role}
        warnings.extend(notes)
    blank_rows = int(df.apply(_to_missing).isna().all(axis=1).sum())
    if blank_rows:
        warnings.append(f"有 {blank_rows} 列完全空白（原始資料予以保留）。")
    return schema, warnings


# ---------------------------------------------------------------- 型態轉換
def _parse_datetimes(values: pd.Series) -> pd.Series:
    """整欄一次解析（快）；含不同時區而失敗時才逐筆處理。時區一律移除、保留當地時間。"""
    try:
        parsed = pd.to_datetime(values, format="mixed", errors="coerce")
        if parsed.dt.tz is not None:
            parsed = parsed.dt.tz_localize(None)
        return parsed
    except (ValueError, TypeError):
        stamps = []
        for value in values:
            stamp = pd.NaT if pd.isna(value) else pd.to_datetime(value, errors="coerce")
            if stamp is not pd.NaT and stamp.tzinfo is not None:
                stamp = stamp.tz_localize(None)
            stamps.append(stamp)
        return pd.Series(pd.to_datetime(stamps), index=values.index, name=values.name)


def convert_column(series: pd.Series, dtype: str) -> tuple[pd.Series, int]:
    """轉成指定型態。回傳 (結果, 因無法轉換而變成缺失的筆數)。"""
    if dtype not in DATA_TYPES:
        raise ValueError(f"未知的資料型態：{dtype}")
    values = _to_missing(series)
    present = values.notna()

    if dtype in NUMERIC_TYPES:
        numbers = values.map(_parse_number, na_action="ignore").astype("float64")
        if dtype == "Integer":
            numbers = numbers.where((numbers % 1 == 0) & (numbers.abs() < 2**53))
            result = numbers.astype("Int64")
        else:
            result = numbers
    elif dtype == "DateTime":
        def prepare(value: object) -> object:
            # 純數字不當日期解析，避免 20260105 或流水號被誤解為時間戳記
            if isinstance(value, (dt.datetime, dt.date, np.datetime64)):
                return value
            if isinstance(value, str) and not value.strip().isdigit():
                return value.strip()
            return np.nan

        prepared = values.map(prepare, na_action="ignore")
        result = _parse_datetimes(prepared)
    else:
        text = values.map(_to_text, na_action="ignore")
        result = text.astype("str")
        if dtype == "Category":
            result = result.astype("category")

    n_failed = int((present & result.isna()).sum())
    return result, n_failed


def apply_schema(raw: pd.DataFrame, schema: dict[str, dict[str, str]]) -> tuple[pd.DataFrame, dict[str, int]]:
    """依 schema 產生新的 DataFrame；絕不修改 raw。"""
    columns = {}
    failures: dict[str, int] = {}
    for name in raw.columns:
        columns[name], failed = convert_column(raw[name], schema[name]["dtype"])
        if failed:
            failures[name] = failed
    return pd.DataFrame(columns, index=raw.index), failures


def validate_schema(schema: dict[str, dict[str, str]]) -> list[str]:
    errors = []
    for name, spec in schema.items():
        dtype, role = spec["dtype"], spec["role"]
        if role == "Numeric" and dtype not in NUMERIC_TYPES:
            errors.append(f"「{name}」角色為 Numeric 時，型態必須是 Integer 或 Float。")
        if role == "DateTime" and dtype != "DateTime":
            errors.append(f"「{name}」角色為 DateTime 時，型態必須是 DateTime。")
    return errors


def resolve_schema_edit(old: dict[str, str], new: dict[str, str]) -> dict[str, str]:
    """只改型態、沒改角色時，角色自動跟著型態調整；Identifier 必須由使用者明確改掉。"""
    result = dict(new)
    if new["dtype"] != old["dtype"] and new["role"] == old["role"] and old["role"] != "Identifier":
        result["role"] = default_role(new["dtype"])
    return result


# ---------------------------------------------------------------- 摘要
def summarize_dataset(df: pd.DataFrame) -> dict[str, int]:
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def summarize_columns(df: pd.DataFrame, schema: dict[str, dict[str, str]]) -> pd.DataFrame:
    rows = []
    for name in df.columns:
        series = df[name]
        examples = series.dropna().drop_duplicates().head(3)
        rows.append(
            {
                "欄位名稱": name,
                "資料型態": schema[name]["dtype"],
                "分析角色": schema[name]["role"],
                "有效筆數": int(series.notna().sum()),
                "缺失值": int(series.isna().sum()),
                "缺失比例 (%)": round(float(series.isna().mean()) * 100, 2),
                "唯一值數": int(series.nunique()),
                "範例": ", ".join(str(v) for v in examples),
            }
        )
    return pd.DataFrame(rows)
