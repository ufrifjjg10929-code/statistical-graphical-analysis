"""資料結構整理與欄位分割。

- 結構整理（structure）：指定某一列當欄位名稱（其上方的列一併移除）、刪除最前面 N 列、刪除指定欄位、刪除全空的列／欄、變更欄位型態。
- 欄位分割（split）：把「姓名,性別,生日,居住地」這類一格裡塞多筆資料的欄位，依分隔符號切成多個新欄位。

與其他前處理一樣：不修改輸入、回傳新的狀態；可存成 JSON 步驟、可 Undo / Redo。不依賴 Streamlit。
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from core import data_loader as loader
from core import data_validator as validator
from core.process_types import ProcessError, ProcessState, require_columns, unique_name

STRUCTURE_ACTIONS = ["header", "drop_top_rows", "drop_columns", "drop_empty", "set_type"]
STRUCTURE_ACTION_NAMES = {
    "header": "指定某一列為欄位名稱",
    "drop_top_rows": "刪除最前面的列",
    "drop_columns": "刪除欄位",
    "drop_empty": "刪除全空的列／欄",
    "set_type": "變更欄位型態",
}

# 常見分隔符號：顯示名稱 → 實際字串
DELIMITER_PRESETS = {
    "逗號 ,": ",",
    "全形逗號 ，": "，",
    "頓號 、": "、",
    "分號 ;": ";",
    "直線 |": "|",
    "斜線 /": "/",
    "Tab": "\t",
    "空白": " ",
    "減號 -": "-",
}
MAX_SPLIT_PARTS = 30
MAX_HEADER_ROW = 1000  # 「第幾列是欄位名稱」的上限（避免誤選到資料深處）


# ------------------------------------------------------------------ 共用
def _is_blank(df: pd.DataFrame) -> pd.DataFrame:
    """儲存格是否為空（缺失值或只有空白的文字）。"""
    values = df.astype(object)
    return values.isna() | values.map(lambda v: isinstance(v, str) and v.strip() == "")


def retype(df: pd.DataFrame, only: list[str] | None = None, schema: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """依目前的內容重新判斷欄位型態並轉換。only 指定時，只重判這些欄位，其餘沿用 schema。"""
    columns = {}
    new_schema: dict[str, dict[str, str]] = {}
    for name in df.columns:
        if only is not None and name not in only and schema is not None and name in schema:
            columns[name], _ = validator.convert_column(df[name], schema[name]["dtype"])
            new_schema[name] = dict(schema[name])
            continue
        dtype, role, _notes = validator.infer_column(df[name], name)
        columns[name], _ = validator.convert_column(df[name], dtype)
        new_schema[name] = {"dtype": dtype, "role": role}
    return pd.DataFrame(columns, index=df.index), new_schema


def header_names(row: pd.Series) -> tuple[list[str], list[str]]:
    """把某一列的內容轉成欄位名稱：空白 → 未命名欄位_N、重複 → 加上編號。回傳 (名稱, 提醒)。"""
    texts = []
    for value in row:
        blank = value is None or (not isinstance(value, str) and pd.isna(value)) or (isinstance(value, str) and not value.strip())
        texts.append("" if blank else validator._to_text(value))
    frame = pd.DataFrame(columns=texts)
    notes: list[str] = []
    frame = loader._clean_column_names(frame, notes)
    return [str(c) for c in frame.columns], notes


# ------------------------------------------------------------------ 結構整理
def _header(state: ProcessState, params: dict) -> tuple[ProcessState, str]:
    row = params.get("row")
    if not isinstance(row, int) or isinstance(row, bool) or row < 1:
        raise ProcessError("請指定欄位名稱在第幾列（從 1 開始）。")
    if row > min(len(state.df), MAX_HEADER_ROW):
        raise ProcessError(f"第 {row} 列超出範圍：目前資料只有 {len(state.df):,} 列（最多可指定前 {MAX_HEADER_ROW} 列）。")
    if row == len(state.df):
        raise ProcessError("以最後一列當欄位名稱，會沒有任何資料列剩下。")
    names, notes = header_names(state.df.iloc[row - 1])
    body = state.df.iloc[row:].copy()
    body.columns = names
    typed, schema = retype(body)
    new = ProcessState(typed, schema, [])
    detail = f"以第 {row} 列為欄位名稱（{'、'.join(names[:6])}{'…' if len(names) > 6 else ''}），移除其上方與該列共 {row} 列；剩 {len(typed):,} 列。欄位型態已重新判斷"
    if notes:
        detail += "；" + "；".join(notes[:3])
    return new, detail


def _drop_top_rows(state: ProcessState, params: dict) -> tuple[ProcessState, str]:
    n = params.get("n")
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ProcessError("請輸入要刪除的列數（至少 1）。")
    if n >= len(state.df):
        raise ProcessError(f"要刪除 {n} 列，但資料只有 {len(state.df):,} 列，會刪光所有資料。")
    body = state.df.iloc[n:].copy()
    text_like = [c for c in body.columns if state.schema[c]["dtype"] in ("String", "Category")]
    typed, schema = retype(body, only=text_like, schema=state.schema)
    new = ProcessState(typed, schema, list(state.derived))
    return new, f"刪除最前面 {n} 列；剩 {len(typed):,} 列。文字欄位的型態已依剩餘資料重新判斷"


def _drop_columns(state: ProcessState, params: dict) -> tuple[ProcessState, str]:
    columns = list(params.get("columns") or [])
    require_columns(state, columns)
    if len(set(columns)) >= state.df.shape[1]:
        raise ProcessError("不能刪除全部欄位，至少要保留一欄。")
    df = state.df.drop(columns=columns)
    new = ProcessState(df, {c: dict(state.schema[c]) for c in df.columns}, [c for c in state.derived if c in df.columns])
    return new, f"刪除 {len(set(columns))} 個欄位：{'、'.join(columns[:6])}{'…' if len(columns) > 6 else ''}"


def _drop_empty(state: ProcessState, params: dict) -> tuple[ProcessState, str]:
    rows, cols = bool(params.get("rows", True)), bool(params.get("columns", False))
    if not rows and not cols:
        raise ProcessError("請至少勾選「刪除全空的列」或「刪除全空的欄」其中一項。")
    blank = _is_blank(state.df)
    df, parts = state.df, []
    if rows:
        empty_rows = blank.all(axis=1).to_numpy()
        if empty_rows.any():
            df = df[~empty_rows]
            parts.append(f"{int(empty_rows.sum()):,} 列")
    if cols:
        keep_cols = [c for c in df.columns if not blank.loc[df.index, c].all()]
        dropped = [c for c in df.columns if c not in keep_cols]
        if dropped:
            df = df[keep_cols]
            parts.append(f"{len(dropped)} 欄（{'、'.join(dropped[:5])}{'…' if len(dropped) > 5 else ''}）")
    if not parts:
        raise ProcessError("沒有全空的列或欄，不需要處理。")
    new = ProcessState(df, {c: dict(state.schema[c]) for c in df.columns}, [c for c in state.derived if c in df.columns])
    return new, "刪除全空的 " + "、".join(parts)


def _set_type(state: ProcessState, params: dict) -> tuple[ProcessState, str]:
    column, dtype = params.get("column"), params.get("dtype")
    require_columns(state, [column] if column else [])
    if dtype not in validator.DATA_TYPES:
        raise ProcessError(f"未知的資料型態：{dtype}")
    old = state.schema[column]
    if old["dtype"] == dtype:
        raise ProcessError(f"「{column}」已經是 {dtype}，不需要變更。")
    converted, failed = validator.convert_column(state.df[column], dtype)
    df = state.df.copy()
    df[column] = converted
    new = state.clone(df)
    new.schema[column] = {"dtype": dtype, "role": validator.default_role(dtype)}
    detail = f"把「{column}」從 {old['dtype']} 改為 {dtype}（分析角色：{new.schema[column]['role']}）"
    if failed:
        detail += f"；有 {failed:,} 筆無法轉換，已變成缺失值"
    return new, detail


def apply_structure(state: ProcessState, params: dict) -> tuple[ProcessState, str]:
    """params: action（header / drop_top_rows / drop_columns / drop_empty）與各動作的參數。"""
    action = params.get("action")
    handlers = {"header": _header, "drop_top_rows": _drop_top_rows, "drop_columns": _drop_columns, "drop_empty": _drop_empty, "set_type": _set_type}
    if action not in handlers:
        raise ProcessError(f"未知的結構整理動作：{action}")
    return handlers[action](state, params)


def describe_structure(p: dict) -> str:
    action = p.get("action")
    if action == "header":
        return f"結構整理：以第 {p['row']} 列為欄位名稱（其上方的列移除）"
    if action == "drop_top_rows":
        return f"結構整理：刪除最前面 {p['n']} 列"
    if action == "drop_columns":
        return f"結構整理：刪除欄位（{'、'.join(p['columns'])}）"
    if action == "drop_empty":
        what = [t for t, on in (("列", p.get("rows", True)), ("欄", p.get("columns", False))) if on]
        return "結構整理：刪除全空的" + "、".join(what)
    if action == "set_type":
        return f"結構整理：變更欄位型態（{p['column']} → {p['dtype']}）"
    return "結構整理"


# ------------------------------------------------------------------ 欄位分割
def delimiter_pattern(delimiters: list[str]) -> str:
    cleaned = [d for d in delimiters if isinstance(d, str) and d != ""]
    if not cleaned:
        raise ProcessError("請至少選擇或輸入一種分隔符號。")
    # 較長的分隔符號優先（例如「 - 」要比「-」先比對）
    return "|".join(re.escape(d) for d in sorted(set(cleaned), key=len, reverse=True))


def split_values(series: pd.Series, delimiters: list[str], parts: int) -> pd.DataFrame:
    """把一欄文字切成 parts 欄（最多切 parts−1 次，多的內容留在最後一欄；不足的補缺失值）。"""
    if parts < 2 or parts > MAX_SPLIT_PARTS:
        raise ProcessError(f"分割份數必須介於 2 與 {MAX_SPLIT_PARTS} 之間。")
    pattern = delimiter_pattern(delimiters)
    text = series.astype(object).map(lambda v: np.nan if v is None or (not isinstance(v, str) and pd.isna(v)) else validator._to_text(v))
    pieces = text.astype("string").str.split(pattern, n=parts - 1, regex=True, expand=True)
    pieces = pieces.reindex(columns=range(parts))
    out = pieces.astype(object)
    out = out.map(lambda v: v.strip() if isinstance(v, str) else v)  # 欄位型態轉換本來就會去除前後空白
    out = out.mask(out.map(lambda v: isinstance(v, str) and v == ""), np.nan)
    out = out.where(out.notna(), np.nan)
    out.index = series.index
    return out


def count_parts(series: pd.Series, delimiters: list[str], limit: int = MAX_SPLIT_PARTS) -> pd.Series:
    """每個儲存格會切出幾份（只算有內容的儲存格），回傳「份數 → 筆數」。"""
    pattern = delimiter_pattern(delimiters)
    values = series.dropna().astype(object).map(validator._to_text)
    values = values[values != ""]
    if values.empty:
        return pd.Series(dtype="int64")
    counts = values.astype("string").str.count(pattern) + 1
    return counts.clip(upper=limit).value_counts().sort_index()


def default_names(column: str, delimiters: list[str], parts: int, existing: list[str]) -> list[str]:
    """預設的新欄位名稱：欄名本身用同樣分隔符號能切出相同份數時沿用（例如標題「姓名,性別,生日,居住地」），否則「欄名_1…」。"""
    try:
        pattern = delimiter_pattern(delimiters)
        pieces = [p.strip() for p in re.split(pattern, column)]
    except ProcessError:
        pieces = []
    if len(pieces) == parts and all(pieces) and len(set(pieces)) == parts:
        base = pieces
    else:
        base = [f"{column}_{i}" for i in range(1, parts + 1)]
    taken = set(existing)
    names = []
    for name in base:
        candidate, counter = name, 2
        while candidate in taken:
            candidate = f"{name}_{counter}"
            counter += 1
        taken.add(candidate)
        names.append(candidate)
    return names


def apply_split(state: ProcessState, params: dict) -> tuple[ProcessState, str]:
    """params: column、delimiters（清單）、names（新欄位名稱，長度＝份數）、keep_original。切出的內容一律去除前後空白，空字串視為缺失值。"""
    column = params.get("column")
    require_columns(state, [column] if column else [], ("Categorical", "Identifier"), "欄位分割")
    delimiters = list(params.get("delimiters") or [])
    names = [str(n).strip() for n in (params.get("names") or [])]
    keep_original = bool(params.get("keep_original", True))
    if len(names) < 2:
        raise ProcessError("至少要切成 2 欄，請提供 2 個以上的新欄位名稱。")
    if any(not n for n in names):
        raise ProcessError("新欄位名稱不可空白。")
    if len(set(names)) != len(names):
        raise ProcessError("新欄位名稱彼此重複，請修改。")
    occupied = set(state.df.columns) - ({column} if not keep_original else set())
    clash = [n for n in names if n in occupied]
    if clash:
        raise ProcessError(f"欄位名稱「{'、'.join(clash)}」已存在，請換一個名稱（不會覆蓋原有欄位）。")

    pieces = split_values(state.df[column], delimiters, len(names))
    if pieces.notna().sum().sum() == 0:
        raise ProcessError("沒有任何儲存格能被切開，請確認欄位與分隔符號。")
    if int(pieces.iloc[:, 1:].notna().any(axis=1).sum()) == 0:
        raise ProcessError(f"「{column}」的內容都不含所選的分隔符號，切不出第 2 份，請確認分隔符號。")

    new_cols: dict[str, pd.Series] = {}
    new_schema: dict[str, dict[str, str]] = {}
    for i, name in enumerate(names):
        series = pieces.iloc[:, i]
        dtype, role, _ = validator.infer_column(series, name)
        new_cols[name], _ = validator.convert_column(series, dtype)
        new_schema[name] = {"dtype": dtype, "role": role}

    order, schema = [], {}
    for c in state.df.columns:
        if c == column:
            if keep_original:
                order.append(c)
            order.extend(names)
        else:
            order.append(c)
    df = pd.DataFrame({c: (new_cols[c] if c in new_cols else state.df[c]) for c in order}, index=state.df.index)
    for c in order:
        schema[c] = dict(new_schema[c]) if c in new_schema else dict(state.schema[c])
    derived = [c for c in state.derived if c in df.columns]
    if keep_original or column in state.derived:
        derived += names
    new = ProcessState(df, schema, derived)

    n_with = int(pieces.iloc[:, -1].notna().sum())
    short = int((pieces.iloc[:, 1:].isna().all(axis=1) & pieces.iloc[:, 0].notna()).sum())
    detail = (f"把「{column}」依 {'、'.join(repr(d) for d in delimiters)} 切成 {len(names)} 欄（{'、'.join(names)}），"
              f"{'保留' if keep_original else '刪除'}原欄位；{n_with:,} 列切出完整 {len(names)} 份")
    if short:
        detail += f"，{short:,} 列沒有分隔符號（只有第 1 欄有值）"
    return new, detail


def describe_split(p: dict) -> str:
    delims = "、".join(repr(d) for d in p.get("delimiters", []))
    return f"欄位分割：{p['column']} 依 {delims} → {'、'.join(p['names'])}"
