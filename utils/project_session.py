"""把目前的工作階段（資料、欄位型態、前處理步驟、各頁設定）存成專案，或從專案還原。

核心的格式與檢查在 core/project.py（不依賴 Streamlit）；這裡負責讀寫 st.session_state。
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import streamlit as st

from core import data_loader as loader
from core import data_validator as validator
from core import project as pj
from utils import session_manager as session

ROOT = Path(__file__).resolve().parent.parent
PROJECTS_DIR = ROOT / "projects"
SAMPLE_DIR = ROOT / "sample_data"
SAVED_GRAPHS = "gbstore_saved"
# 載入專案時要清掉的暫存（內容跟資料／設定有關，沿用舊的會與專案不一致）
TRANSIENT_PREFIXES = ("rg_pred_editor_", "rg_pred_batch_")
TRANSIENT_KEYS = ("rg_cache", "co_cache", "gbstore_exports")


def get_state(source: str):
    """(DataFrame, schema)：processed＝目前處理後資料，raw＝依欄位型態轉換後的原始資料。"""
    pipeline = session.get_pipeline()
    state = pipeline.current if source == "processed" else pipeline.base
    return state.df, state.schema


def current_source(path: str = "") -> pj.SourceRef:
    dataset = session.get_dataset()
    return pj.SourceRef(file_name=dataset.file_name, file_size=dataset.file_size, sha256=dataset.file_hash, sheet=dataset.sheet,
                        encoding=dataset.encoding, delimiter=dataset.delimiter, path=path.strip())


def capture(name: str, notes: str = "", path: str = "", include_results: bool = True) -> dict:
    """依目前狀態建立專案字典。"""
    dataset, pipeline = session.get_dataset(), session.get_pipeline()
    if dataset is None or pipeline is None:
        raise pj.ProjectError("尚未匯入資料，沒有可以保存的分析流程。")
    settings = pj.collect_settings(st.session_state)
    graph_configs = pj.sanitize_graph_configs(st.session_state.get(SAVED_GRAPHS, {}))
    results = pj.compute_results(get_state, settings) if include_results else {}
    return pj.build_project(
        name, current_source(path), dataset.schema, pipeline.steps, pipeline.pointer, settings, graph_configs, results,
        datetime.now().isoformat(timespec="seconds"), notes,
    )


def save_to_folder(project: dict, folder: Path | None = None, overwrite: bool = False) -> Path:
    folder = PROJECTS_DIR if folder is None else folder
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (pj.safe_file_stem(project["name"]) + pj.FILE_SUFFIX)
    if target.exists() and not overwrite:
        raise FileExistsError(str(target))
    target.write_bytes(pj.project_to_bytes(project))
    return target


def clear_analysis_state() -> None:
    for key in [k for k in st.session_state if isinstance(k, str) and k.startswith((*pj.SETTING_PREFIXES, *TRANSIENT_PREFIXES))]:
        del st.session_state[key]
    for key in TRANSIENT_KEYS:
        st.session_state.pop(key, None)
    st.session_state[SAVED_GRAPHS] = {}


def restore(project: dict, content: bytes, file_name: str, source_matches: bool) -> list[tuple[str, str]]:
    """從專案還原整個工作階段；回傳 (等級, 訊息) 列表（等級：success／info／warning）。

    source_matches 為 False 時（資料檔內容與儲存時不同），仍會嘗試套用欄位型態、前處理步驟與設定，
    但套用不了的部分會被略過並說明；資料本身以目前的檔案為準。
    """
    ref = pj.source_ref(project)
    messages: list[tuple[str, str]] = []
    result = loader.load_file(content, file_name, ref.sheet, ref.encoding or "自動", ref.delimiter)
    session.set_dataset(content, file_name, result)
    dataset = session.get_dataset()

    # 欄位型態：只套用目前資料中還存在的欄位
    schema = {c: dict(info) for c, info in dataset.schema.items()}
    absent = [c for c in project["schema"] if c not in schema]
    changed = False
    for col, info in project["schema"].items():
        if col in schema and schema[col] != info:
            schema[col] = dict(info)
            changed = True
    errors = validator.validate_schema(schema)
    if errors:
        messages.append(("warning", "專案中的欄位型態設定與目前的資料不相容，沿用自動判斷的型態：" + "；".join(errors)))
    elif changed:
        session.update_schema(schema)
        messages.append(("info", "已還原專案中的欄位型態設定。"))
    if absent:
        messages.append(("warning", f"專案中的 {len(absent)} 個欄位在目前的資料中找不到：{'、'.join(absent[:8])}{'…' if len(absent) > 8 else ''}。"))

    # 清掉舊的設定再套用專案的設定
    clear_analysis_state()
    steps, pointer = project["pipeline"]["steps"], project["pipeline"]["pointer"]
    if steps:
        step_messages = pj.apply_steps(session.get_pipeline(), steps, pointer)
        messages += [("warning", m) for m in step_messages]
        if not step_messages:
            messages.append(("info", f"已還原 {len(steps)} 個前處理步驟（目前套用到第 {pointer} 步）。"))
    for key, value in project["settings"].items():
        st.session_state[key] = value
    st.session_state[SAVED_GRAPHS] = dict(project["graph_configs"])
    if project["graph_configs"]:
        messages.append(("info", f"已還原 {len(project['graph_configs'])} 組已儲存的圖表設定。"))
    if project["settings"]:
        messages.append(("info", "已還原各分析頁的設定（Graph Builder、描述統計、相關性、迴歸）。"))
    if not source_matches:
        messages.append(("warning", "資料檔與儲存專案時不同：設定都已套用，但結果會和專案內記錄的不一樣。請檢查各頁面的選擇是否仍合理。"))
    return messages


def verify_results(project: dict) -> dict[str, list[str]]:
    """依目前（已還原）的設定重新計算，與專案儲存的結果逐項比對。"""
    settings = pj.collect_settings(st.session_state)
    recomputed = pj.compute_results(get_state, settings)
    return pj.compare_results(project.get("results") or {}, recomputed)
