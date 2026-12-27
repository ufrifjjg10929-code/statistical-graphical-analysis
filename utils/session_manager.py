"""集中管理跨頁面的資料狀態，頁面不直接散落讀寫 st.session_state。"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import streamlit as st

from core import data_validator as validator
from core.data_loader import LoadResult
from core.pipeline import Pipeline
from utils.file_handler import file_fingerprint

_DATASET = "dataset"
_VERSION = "dataset_version"
_UPLOADER = "uploader_version"
_PIPELINE = "pipeline"
_FLASH = "flash_messages"

# 各分析頁的 widget key 前綴；app.py 換頁時會保留這些值，讓使用者的選擇不會因為切到別頁而消失
KEEP_PREFIXES = ("gb_s_", "ds_s_", "co_s_", "rg_s_")
SOURCE_NAMES = {"processed": "處理後資料（Processed）", "raw": "原始資料（Raw，已依欄位型態轉換）"}


@dataclass
class Dataset:
    file_name: str
    file_size: int
    file_hash: str
    raw: pd.DataFrame  # 原始資料，任何功能都不得修改
    data: pd.DataFrame  # 依欄位型態轉換後的資料
    schema: dict[str, dict[str, str]]
    warnings: list[str]
    load_notes: list[str]
    sheet: str | None
    encoding: str | None
    delimiter: str | None
    content: bytes = b""  # 原始檔案內容（載入專案時可直接重用，不必重新上傳）


def init_state() -> None:
    st.session_state.setdefault(_DATASET, None)
    st.session_state.setdefault(_VERSION, 0)
    st.session_state.setdefault(_UPLOADER, 0)
    st.session_state.setdefault(_PIPELINE, None)
    st.session_state.setdefault(_FLASH, [])


def get_dataset() -> Dataset | None:
    return st.session_state.get(_DATASET)


def dataset_version() -> int:
    return st.session_state[_VERSION]


def uploader_version() -> int:
    return st.session_state[_UPLOADER]


def get_pipeline() -> Pipeline | None:
    """處理步驟管線。Processed Data 一律從 pipeline.current 取得。"""
    return st.session_state.get(_PIPELINE)


def processed_state():
    """目前的處理後資料（ProcessState）；尚未匯入資料時為 None。"""
    pipeline = get_pipeline()
    return None if pipeline is None else pipeline.current


def flash(message: str, level: str = "success") -> None:
    """在下一次重新整理時顯示的訊息（用於 st.rerun() 之前）。"""
    st.session_state[_FLASH].append((level, message))


def show_flash() -> None:
    messages, st.session_state[_FLASH] = st.session_state[_FLASH], []
    for level, message in messages:
        getattr(st, level)(message)


def set_dataset(content: bytes, file_name: str, result: LoadResult) -> Dataset:
    schema, warnings = validator.infer_schema(result.data)
    data, _ = validator.apply_schema(result.data, schema)
    dataset = Dataset(
        file_name=file_name,
        file_size=len(content),
        file_hash=file_fingerprint(content),
        raw=result.data,
        data=data,
        schema=schema,
        warnings=warnings,
        load_notes=result.notes,
        sheet=result.sheet,
        encoding=result.encoding,
        delimiter=result.delimiter,
        content=content,
    )
    st.session_state[_DATASET] = dataset
    st.session_state[_PIPELINE] = Pipeline(dataset.data, dataset.schema)
    st.session_state[_VERSION] += 1
    return dataset


def update_schema(schema: dict[str, dict[str, str]]) -> int:
    """永遠從 raw 重新轉換，所以型態改來改去不會遺失資訊。

    欄位型態改變會讓既有的處理步驟失去意義，因此處理管線一併重設。
    回傳被清除的處理步驟數。
    """
    dataset = get_dataset()
    data, _ = validator.apply_schema(dataset.raw, schema)
    dataset.schema = schema
    dataset.data = data
    removed = len(get_pipeline().steps)
    st.session_state[_PIPELINE] = Pipeline(data, schema)
    st.session_state[_VERSION] += 1
    return removed


def clear_dataset() -> None:
    st.session_state[_DATASET] = None
    st.session_state[_PIPELINE] = None
    st.session_state[_VERSION] += 1
    st.session_state[_UPLOADER] += 1


# ---------------------------------------------------------------- 分析頁共用小工具
def widget_keys(prefix: str):
    """回傳 (sk, ensure)：sk(name) 產生帶前綴的 key；ensure 在建立 widget 前先確保 session_state 有合法值，
    這樣不必對有 key 的 widget 傳 value／index（否則 Streamlit 會出現雙重設定警告）。"""

    def sk(name: str) -> str:
        return prefix + name

    def ensure(name: str, default, valid=None) -> str:
        key = sk(name)
        current = st.session_state.get(key, "__missing__")
        if (isinstance(current, str) and current == "__missing__") or (valid is not None and current not in valid):
            st.session_state[key] = default
        return key

    return sk, ensure


def select_source(ensure, name: str = "source"):
    """資料來源選擇（處理後／原始），回傳 (df, schema, source)。尚未匯入資料時顯示提示並停止頁面。"""
    dataset, pipeline = get_dataset(), get_pipeline()
    if dataset is None or pipeline is None:
        st.info("尚未匯入資料。請先到左側「資料匯入」上傳檔案。")
        st.stop()
    source = st.radio("資料來源", list(SOURCE_NAMES), horizontal=True, key=ensure(name, "processed", list(SOURCE_NAMES)), format_func=SOURCE_NAMES.get)
    state = pipeline.current if source == "processed" else pipeline.base
    return state.df, state.schema, source


def data_token(source: str) -> tuple:
    """資料或處理步驟改變時就會不同，用來判斷快取的分析結果是否仍有效。"""
    pipeline = get_pipeline()
    return (dataset_version(), None if pipeline is None else pipeline.version, source)


def theme_mode() -> str:
    """目前 Streamlit 主題是淺色或深色（圖表配色用）。"""
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"

