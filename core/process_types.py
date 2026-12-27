"""資料前處理共用的型別與小工具（不依賴 Streamlit）。"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

FLAG_YES = "是"
FLAG_NO = "否"


class ProcessError(Exception):
    """可直接顯示給使用者的處理錯誤。"""


@dataclass
class ProcessState:
    df: pd.DataFrame
    schema: dict[str, dict[str, str]]
    derived: list[str] = field(default_factory=list)  # 由處理步驟新增的欄位（標記、轉換結果）

    def clone(self, df: pd.DataFrame | None = None) -> "ProcessState":
        return ProcessState(
            self.df if df is None else df,
            {name: dict(spec) for name, spec in self.schema.items()},
            list(self.derived),
        )


def numeric_array(series: pd.Series) -> np.ndarray:
    """數值欄位轉 float64 陣列，缺失值為 NaN。"""
    return series.to_numpy(dtype="float64", na_value=np.nan)


def require_columns(state: ProcessState, columns: list[str], roles: tuple[str, ...] | None = None, purpose: str = "") -> None:
    if not columns:
        raise ProcessError("請至少選擇一個欄位。")
    absent = [c for c in columns if c not in state.df.columns]
    if absent:
        raise ProcessError(f"找不到欄位：{'、'.join(absent)}")
    if roles:
        bad = [c for c in columns if state.schema[c]["role"] not in roles]
        if bad:
            detail = "、".join(f"{c}（{state.schema[c]['role']}）" for c in bad)
            raise ProcessError(f"{purpose}只能用於 {' / '.join(roles)} 欄位，下列欄位不適用：{detail}")


def unique_name(df: pd.DataFrame, base: str) -> str:
    name, counter = base, 2
    while name in df.columns:
        name = f"{base}_{counter}"
        counter += 1
    return name


def check_new_name(df: pd.DataFrame, name: str) -> str:
    name = (name or "").strip()
    if not name:
        raise ProcessError("請輸入新欄位名稱。")
    if name in df.columns:
        raise ProcessError(f"欄位名稱「{name}」已存在，請換一個名稱（不會覆蓋原有欄位）。")
    return name


def add_column(state: ProcessState, name: str, series: pd.Series, dtype: str, role: str) -> ProcessState:
    df = state.df.copy()
    df[name] = series
    new = state.clone(df)
    new.schema[name] = {"dtype": dtype, "role": role}
    new.derived.append(name)
    return new


def flag_series(mask: np.ndarray, index: pd.Index) -> pd.Series:
    return pd.Series(np.where(mask, FLAG_YES, FLAG_NO), index=index).astype("category")
