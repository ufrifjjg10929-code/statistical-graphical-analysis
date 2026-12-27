"""表格顯示輔助。

Streamlit 的 st.dataframe 會把數值欄位的空值（NaN）顯示成「None」，即使用 Styler 的 na_rep 也一樣。
這裡先把數值轉成文字（空值顯示為「—」），再設定靠右對齊，讓整張表看起來仍像數字表。
轉成文字後不能在表頭點選排序；需要排序的地方請在計算時排好（本專案的排序都在 core 中完成）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

NA_TEXT = "—"


def format_value(value, spec: str, na: str = NA_TEXT) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)) or value is pd.NA:
        return na
    try:
        return spec.format(value)
    except (ValueError, TypeError):
        return str(value)


def to_text_table(df: pd.DataFrame, formats: dict[str, str], na: str = NA_TEXT) -> pd.DataFrame:
    """依 formats（欄名 → 格式字串）把指定欄位轉成文字；其他欄位維持原樣。"""
    out = df.copy()
    for column, spec in formats.items():
        if column in out.columns:
            out[column] = [format_value(v, spec, na) for v in out[column]]
    return out


def show_table(df: pd.DataFrame, formats: dict[str, str], *, hide_index: bool = True, height: int | None = None, na: str = NA_TEXT, wide: tuple[str, ...] = ()) -> None:
    """顯示表格：formats 內的欄位轉成文字（空值為「—」）並靠右對齊；wide 內的文字欄位加寬（例如較長的項目名稱）。"""
    shown = to_text_table(df, formats, na)
    config = {c: st.column_config.TextColumn(alignment="right") for c in formats if c in shown.columns}
    config.update({c: st.column_config.TextColumn(width="medium") for c in wide if c in shown.columns and c not in formats})
    st.dataframe(shown, hide_index=hide_index, width="stretch", column_config=config, **({} if height is None else {"height": height}))
