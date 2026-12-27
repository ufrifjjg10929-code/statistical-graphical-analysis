"""欄位轉換與自訂公式。公式以自製的 AST 解譯器計算，不使用 eval / exec。"""
from __future__ import annotations

import ast
import re

import numpy as np
import pandas as pd

from core.process_types import (
    ProcessError,
    ProcessState,
    add_column,
    check_new_name,
    numeric_array,
    require_columns,
)

TRANSFORM_METHODS = ["log10", "ln", "zscore", "minmax", "square", "sqrt", "reciprocal", "formula"]
METHOD_NAMES = {
    "log10": "Log10 轉換", "ln": "自然對數 ln", "zscore": "Z-Score 標準化", "minmax": "Min-Max 縮放",
    "square": "平方", "sqrt": "開根號", "reciprocal": "倒數", "formula": "自訂公式",
}
METHOD_SUFFIX = {
    "log10": "log10", "ln": "ln", "zscore": "z", "minmax": "minmax", "square": "sq", "sqrt": "sqrt", "reciprocal": "inv",
}

MAX_FORMULA_LENGTH = 300
_FUNCTIONS = {
    "log10": np.log10, "ln": np.log, "exp": np.exp, "sqrt": np.sqrt, "abs": np.abs,
    "sin": np.sin, "cos": np.cos, "tan": np.tan,
}
_CONSTANTS = {"pi": np.pi, "e": np.e}
FUNCTION_NAMES = sorted(_FUNCTIONS)
_COLUMN_REF = re.compile(r"\[([^\[\]]+)\]")
_VAR_PREFIX = "__col"


# ------------------------------------------------------------------ 公式
def _evaluate(node: ast.AST, env: dict[str, np.ndarray]):
    if isinstance(node, ast.Expression):
        return _evaluate(node.body, env)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ProcessError("公式只能使用數字、欄位與運算符號。")
        return np.float64(node.value)
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if node.id in _CONSTANTS:
            return np.float64(_CONSTANTS[node.id])
        raise ProcessError(f"公式中的「{node.id}」無法辨識。欄位請用 [欄位名稱] 表示；可用函數：{'、'.join(FUNCTION_NAMES)}；常數：pi、e。")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate(node.operand, env)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp):
        operations = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide, ast.Pow: np.power}
        func = operations.get(type(node.op))
        if func is None:
            raise ProcessError("公式只支援 + - * / ** 與括號。")
        return func(_evaluate(node.left, env), _evaluate(node.right, env))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS or node.keywords or len(node.args) != 1:
            raise ProcessError(f"函數只能使用 {'、'.join(FUNCTION_NAMES)}，且每個函數只接受一個參數。")
        return _FUNCTIONS[node.func.id](_evaluate(node.args[0], env))
    raise ProcessError("公式含有不支援的語法，只能使用數字、[欄位]、+ - * / **、括號與內建函數。")


def evaluate_formula(state: ProcessState, formula: str) -> tuple[np.ndarray, list[str]]:
    """計算公式。回傳 (結果陣列, 用到的欄位)。任一用到的欄位缺失時，該列結果為缺失。"""
    formula = (formula or "").strip()
    if not formula:
        raise ProcessError("請輸入公式。")
    if len(formula) > MAX_FORMULA_LENGTH:
        raise ProcessError(f"公式過長（上限 {MAX_FORMULA_LENGTH} 字元）。")
    if _VAR_PREFIX in formula:
        raise ProcessError(f"公式不可包含「{_VAR_PREFIX}」。")

    columns: list[str] = []

    def replace(match: re.Match) -> str:
        name = match.group(1).strip()
        if name not in columns:
            columns.append(name)
        return f"{_VAR_PREFIX}{columns.index(name)}"

    expression = _COLUMN_REF.sub(replace, formula)
    if not columns:
        raise ProcessError("公式至少要包含一個欄位，例如 [HF Power] * 2。")
    require_columns(state, columns, ("Numeric",), "公式中的欄位")

    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise ProcessError(f"公式語法錯誤，請檢查括號與運算符號。（{type(exc).__name__}）") from exc

    arrays = [numeric_array(state.df[c]) for c in columns]
    env = {f"{_VAR_PREFIX}{i}": array for i, array in enumerate(arrays)}
    try:
        with np.errstate(all="ignore"):
            result = np.asarray(_evaluate(tree, env), dtype="float64")
    except (OverflowError, ValueError, TypeError, ZeroDivisionError, RecursionError) as exc:
        raise ProcessError(f"公式無法計算：{exc}") from exc

    if result.ndim == 0:
        result = np.full(len(state.df), float(result))
    valid = np.logical_and.reduce([~np.isnan(a) for a in arrays])
    bad = valid & ~np.isfinite(result)
    if bad.any():
        first = state.df.index[np.argmax(bad)]
        raise ProcessError(
            f"有 {int(bad.sum())} 筆資料算出無效結果（除以 0、對負數開根號、log 的值不是正數，或數值過大），"
            f"例如列索引 {first}。請調整公式，或先用「資料篩選」排除這些資料。"
        )
    return np.where(valid, result, np.nan), columns


# ------------------------------------------------------------------ 內建轉換
def _example(df: pd.DataFrame, array: np.ndarray, bad: np.ndarray) -> str:
    return f"例如列索引 {df.index[np.argmax(bad)]} 的值 {array[np.argmax(bad)]:g}"


def _builtin(state: ProcessState, method: str, column: str) -> np.ndarray:
    array = numeric_array(state.df[column])
    valid = ~np.isnan(array)
    values = array[valid]
    if values.size == 0:
        raise ProcessError(f"「{column}」沒有任何有效數值。")

    def reject(condition: np.ndarray, rule: str) -> None:
        bad = valid & condition
        if bad.any():
            raise ProcessError(f"「{column}」有 {int(bad.sum())} 筆{rule}，{_example(state.df, array, bad)}。請先用「資料篩選」排除，或改用其他轉換。")

    with np.errstate(all="ignore"):
        if method in ("log10", "ln"):
            reject(array <= 0, "不是正數，無法取對數")
            result = np.log10(array) if method == "log10" else np.log(array)
        elif method == "sqrt":
            reject(array < 0, "是負數，無法開根號")
            result = np.sqrt(array)
        elif method == "reciprocal":
            reject(array == 0, "等於 0，無法取倒數")
            result = 1.0 / array
        elif method == "square":
            result = array**2
        elif method == "zscore":
            if values.size < 2:
                raise ProcessError("Z-Score 需要至少 2 筆有效資料。")
            std = values.std(ddof=1)
            if std == 0:
                raise ProcessError(f"「{column}」所有值都相同（標準差為 0），無法標準化。")
            result = (array - values.mean()) / std
        elif method == "minmax":
            low, high = values.min(), values.max()
            if high == low:
                raise ProcessError(f"「{column}」所有值都相同，無法做 Min-Max 縮放。")
            result = (array - low) / (high - low)
        else:
            raise ProcessError(f"未知的轉換方法：{method}")
    bad = valid & ~np.isfinite(result)
    if bad.any():
        raise ProcessError(f"轉換後有 {int(bad.sum())} 筆數值過大或無效，{_example(state.df, array, bad)}。")
    return np.where(valid, result, np.nan)


def apply_transform(state: ProcessState, params: dict) -> tuple[ProcessState, str]:
    """params: method、new_name；內建轉換需 column；formula 需 formula。結果一律存成新欄位。"""
    method = params.get("method")
    new_name = check_new_name(state.df, params.get("new_name", ""))
    if method == "formula":
        result, columns = evaluate_formula(state, params.get("formula", ""))
        source = f"公式 {params['formula'].strip()}"
    elif method in TRANSFORM_METHODS:
        column = params.get("column")
        require_columns(state, [column] if column else [], ("Numeric",), "轉換")
        result = _builtin(state, method, column)
        source = f"{METHOD_NAMES[method]}（{column}）"
    else:
        raise ProcessError(f"未知的轉換方法：{method}")
    series = pd.Series(result, index=state.df.index, dtype="float64")
    new_state = add_column(state, new_name, series, "Float", "Numeric")
    return new_state, f"新增欄位「{new_name}」＝{source}，{int(series.notna().sum()):,} 筆有值"
