"""專案檔（JSON）：保存分析流程，下次可以接著做。不依賴 Streamlit / Plotly。

專案檔保存的是「流程」而不是資料本身：
- 資料來源的引用資訊：檔名、大小、SHA-256、工作表、編碼、分隔符號、（選填）檔案路徑；
- 欄位型態設定（Schema）；
- 資料前處理步驟（可 Undo / Redo 的指標位置也保留）；
- 各分析頁的設定（Graph Builder、描述統計、相關性、迴歸）與已儲存的圖表設定；
- 分析結果摘要（描述統計表、相關矩陣、迴歸指標與係數、診斷檢定）：載入專案後可以重新計算並逐項比對，確認結果可重現。

資料檔本身不放進專案檔（也不上傳任何地方）。若資料檔被移動、改名或內容改變，載入時會偵測並提醒（用 SHA-256 判斷）。
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from core import correlation as co
from core import descriptive_stats as ds
from core import graph_spec as gs
from core import regression as rg
from core import residual_diagnostics as rd
from core.process_types import ProcessError

PROJECT_TYPE = "sga_project"
PROJECT_VERSION = 1
FILE_SUFFIX = ".sga.json"
SETTING_PREFIXES = ("gb_s_", "ds_s_", "co_s_", "rg_s_")
DATA_EXTENSIONS = (".csv", ".xlsx", ".xls")
MAX_SETTING_ITEMS = 400
MAX_NAME_LENGTH = 80
SOURCE_KEYS = {"processed", "raw"}


class ProjectError(Exception):
    """使用者可讀的錯誤訊息。"""


@dataclass
class SourceRef:
    file_name: str
    file_size: int
    sha256: str
    sheet: str | None = None
    encoding: str | None = None
    delimiter: str | None = None
    path: str = ""  # 選填：資料檔的完整路徑，下次載入時優先從這裡找


# ---------------------------------------------------------------------- JSON 友善化
def jsonable(value):
    """轉成能存進 JSON 的純 Python 值：numpy 型別轉原生型別，NaN／Inf 轉 None。不能轉換時丟 TypeError。"""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    raise TypeError(f"無法存成 JSON：{type(value).__name__}")


def frame_records(table: pd.DataFrame) -> list[dict]:
    return [{str(k): jsonable(v) for k, v in row.items()} for row in table.to_dict("records")]


def safe_file_stem(name: str) -> str:
    """檔名只留文字、數字、空白與 . _ -；其餘換成底線。"""
    cleaned = "".join(ch if (ch.isalnum() or ch in " ._-") else "_" for ch in name.strip())
    cleaned = cleaned.strip(" .")
    return cleaned[:MAX_NAME_LENGTH] or "專案"


# ---------------------------------------------------------------------- 各頁設定
def collect_settings(state) -> dict:
    """從 session_state（任何 Mapping）取出各分析頁的設定；不能存成 JSON 的值略過。"""
    out = {}
    for key in list(state.keys()):
        if not isinstance(key, str) or not key.startswith(SETTING_PREFIXES):
            continue
        try:
            out[key] = jsonable(state[key])
        except TypeError:
            continue
    return out


def sanitize_settings(raw) -> dict:
    """載入時再檢查一次：只接受已知前綴、純 JSON 值、合理的大小。"""
    if not isinstance(raw, dict):
        return {}
    out = {}
    for key, value in raw.items():
        if len(out) >= MAX_SETTING_ITEMS:
            break
        if not isinstance(key, str) or not key.startswith(SETTING_PREFIXES) or len(key) > 120:
            continue
        try:
            out[key] = jsonable(value)
        except TypeError:
            continue
    return out


def sanitize_graph_configs(raw) -> dict[str, dict]:
    """已儲存的圖表設定：只保留已知欄位、確認圖表種類有效。"""
    out = {}
    if not isinstance(raw, dict):
        return out
    for name, spec in raw.items():
        if not isinstance(name, str) or not isinstance(spec, dict):
            continue
        clean = {k: jsonable(spec[k]) for k in gs.SPEC_FIELDS if k in spec}
        if clean.get("chart") in gs.CHART_ORDER:
            out[name[:MAX_NAME_LENGTH]] = clean
    return out


# ---------------------------------------------------------------------- 分析結果摘要
def _state(get_state: Callable[[str], tuple[pd.DataFrame, dict]], settings: dict, prefix: str):
    source = settings.get(prefix + "source", "processed")
    source = source if source in SOURCE_KEYS else "processed"
    df, schema = get_state(source)
    return source, df, schema


def _descriptive_snapshot(get_state, settings) -> dict | None:
    chosen = settings.get("ds_s_vars")
    if not isinstance(chosen, list) or not chosen:
        return None
    source, df, schema = _state(get_state, settings, "ds_s_")
    by = settings.get("ds_s_by")
    overall = bool(settings.get("ds_s_overall", True))
    info = {"source": source, "variables": chosen, "by": by, "overall": overall}
    try:
        result = ds.describe(df, schema, [c for c in chosen if c in df.columns], by=by if by in df.columns else None, include_overall=overall)
    except (ds.DescribeError, KeyError, ValueError) as exc:
        return {**info, "error": str(exc)}
    return {**info, "rows": len(df), "table": frame_records(result.table)}


def _correlation_snapshot(get_state, settings) -> dict | None:
    chosen = settings.get("co_s_cols")
    if not isinstance(chosen, list) or len(chosen) < co.MIN_COLUMNS:
        return None
    source, df, schema = _state(get_state, settings, "co_s_")
    method = settings.get("co_s_method", "pearson")
    method = method if method in co.METHODS else "pearson"
    info = {"source": source, "method": method, "columns": chosen}
    try:
        analysis = co.correlation_analysis(df, [c for c in chosen if c in df.columns], method, schema)
    except (co.CorrelationError, KeyError, ValueError) as exc:
        return {**info, "error": str(exc)}
    return {**info, "rows": len(df), "r": frame_records(analysis.r.reset_index(names="欄位")), "p": frame_records(analysis.p.reset_index(names="欄位")),
            "n": frame_records(analysis.n.reset_index(names="欄位"))}


def _regression_snapshot(get_state, settings) -> dict | None:
    y, xs = settings.get("rg_s_y"), settings.get("rg_s_x")
    if not isinstance(y, str) or not isinstance(xs, list) or not xs:
        return None
    source, df, schema = _state(get_state, settings, "rg_s_")
    try:
        spec = rg.ModelSpec(y, tuple(xs), int(settings.get("rg_s_degree", 1)), bool(settings.get("rg_s_interaction", False)),
                            bool(settings.get("rg_s_intercept", True)), float(settings.get("rg_s_alpha", 0.05)))
    except (TypeError, ValueError):
        return None
    info = {"source": source, "y": spec.y, "x": list(spec.xs), "degree": spec.degree, "interactions": spec.interactions, "intercept": spec.intercept, "alpha": spec.alpha}
    try:
        result = rg.fit(df, schema, spec)
        diag = rd.diagnose(result, df, schema, spec.alpha)
    except (rg.RegressionError, KeyError, ValueError) as exc:
        return {**info, "error": str(exc)}
    keep = ("n", "p", "r2", "adj_r2", "rmse", "mae", "f", "f_p", "sse", "mse")
    return {**info, "rows": len(df), "metrics": {k: jsonable(result.metrics[k]) for k in keep}, "equation": result.equation,
            "coefficients": frame_records(result.coefficients[["項目", "估計值", "標準誤", "t", "P 值"]]), "tests": frame_records(diag.tests[["檢查項目", "統計量", "P 值"]]),
            "vif": frame_records(diag.vif)}


def compute_results(get_state: Callable[[str], tuple[pd.DataFrame, dict]], settings: dict) -> dict:
    """依各頁目前的設定重新計算分析結果摘要。尚未設定（沒開過）的分析不會出現。"""
    results = {}
    for key, builder in (("descriptive", _descriptive_snapshot), ("correlation", _correlation_snapshot), ("regression", _regression_snapshot)):
        snapshot = builder(get_state, settings)
        if snapshot is not None:
            results[key] = snapshot
    return results


RESULT_NAMES = {"descriptive": "描述統計", "correlation": "相關性分析", "regression": "迴歸分析"}


def _diff(a, b, path: str, out: list[str], rel: float, ab: float) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                out.append(f"{path}.{key}：只出現在其中一邊")
            else:
                _diff(a[key], b[key], f"{path}.{key}", out, rel, ab)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}：項目數不同（{len(a)} → {len(b)}）")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _diff(x, y, f"{path}[{i}]", out, rel, ab)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        if not math.isclose(a, b, rel_tol=rel, abs_tol=ab):
            out.append(f"{path}：{a:.10g} → {b:.10g}")
    elif a != b:
        out.append(f"{path}：{a!r} → {b!r}")


def compare_results(saved: dict, recomputed: dict, rel_tol: float = 1e-9, abs_tol: float = 1e-12) -> dict[str, list[str]]:
    """逐項比對儲存時與現在重算的結果。回傳 {分析名稱: 差異列表}；列表為空代表完全一致。只比對專案內有存的分析。"""
    report = {}
    for key, old in (saved or {}).items():
        label = RESULT_NAMES.get(key, key)
        new = recomputed.get(key)
        if new is None:
            report[label] = ["現在無法重新計算（設定不見了）"]
            continue
        differences: list[str] = []
        _diff(old, new, key, differences, rel_tol, abs_tol)
        report[label] = differences[:30]
    return report


# ---------------------------------------------------------------------- 專案檔
def build_project(name: str, source: SourceRef, schema: dict, steps: list[dict], pointer: int, settings: dict, graph_configs: dict,
                  results: dict | None, saved_at: str, notes: str = "") -> dict:
    return {
        "type": PROJECT_TYPE, "version": PROJECT_VERSION, "name": name.strip()[:MAX_NAME_LENGTH] or "未命名專案", "saved_at": saved_at, "notes": notes[:2000],
        "source": asdict(source),
        "schema": {col: {"dtype": info["dtype"], "role": info["role"]} for col, info in schema.items()},
        "pipeline": {"steps": [{"type": s["type"], "params": jsonable(s["params"])} for s in steps], "pointer": int(pointer)},
        "settings": settings, "graph_configs": graph_configs, "results": results or {},
    }


def project_to_bytes(project: dict) -> bytes:
    try:
        return json.dumps(project, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ProjectError(f"專案內容無法存成 JSON：{exc}") from exc


def _string(value, field_name: str, required: bool = True) -> str:
    if value is None and not required:
        return ""
    if not isinstance(value, str) or (required and not value.strip()):
        raise ProjectError(f"專案檔的「{field_name}」格式不正確。")
    return value


def project_from_bytes(content: bytes) -> dict:
    """讀取並檢查專案檔，回傳整理過（只含已知欄位）的專案字典。"""
    try:
        raw = json.loads(content.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ProjectError("無法讀取專案檔：不是有效的 JSON。") from exc
    if not isinstance(raw, dict) or raw.get("type") != PROJECT_TYPE:
        raise ProjectError("這不是 Statistical Graphical Analysis 的專案檔。")
    version = raw.get("version")
    if not isinstance(version, int) or version > PROJECT_VERSION:
        raise ProjectError(f"專案檔的版本（{version}）比這個程式支援的版本（{PROJECT_VERSION}）新，請更新程式。")
    src = raw.get("source")
    if not isinstance(src, dict):
        raise ProjectError("專案檔缺少「資料來源」資訊。")
    source = SourceRef(
        file_name=_string(src.get("file_name"), "資料來源.檔名"), file_size=int(src.get("file_size") or 0), sha256=_string(src.get("sha256"), "資料來源.SHA-256"),
        sheet=src.get("sheet") if isinstance(src.get("sheet"), str) else None, encoding=src.get("encoding") if isinstance(src.get("encoding"), str) else None,
        delimiter=src.get("delimiter") if isinstance(src.get("delimiter"), str) else None, path=_string(src.get("path"), "資料來源.路徑", required=False),
    )
    schema = {}
    for col, info in (raw.get("schema") or {}).items():
        if isinstance(col, str) and isinstance(info, dict) and isinstance(info.get("dtype"), str) and isinstance(info.get("role"), str):
            schema[col] = {"dtype": info["dtype"], "role": info["role"]}
    pipeline = raw.get("pipeline") or {}
    steps = []
    for step in pipeline.get("steps") or []:
        if isinstance(step, dict) and isinstance(step.get("type"), str) and isinstance(step.get("params"), dict):
            steps.append({"type": step["type"], "params": step["params"]})
    pointer = pipeline.get("pointer")
    pointer = len(steps) if not isinstance(pointer, int) else min(max(pointer, 0), len(steps))
    results = raw.get("results") if isinstance(raw.get("results"), dict) else {}
    return {
        "type": PROJECT_TYPE, "version": version, "name": _string(raw.get("name") or "未命名專案", "名稱")[:MAX_NAME_LENGTH],
        "saved_at": raw.get("saved_at") if isinstance(raw.get("saved_at"), str) else "", "notes": raw.get("notes") if isinstance(raw.get("notes"), str) else "",
        "source": asdict(source), "schema": schema, "pipeline": {"steps": steps, "pointer": pointer},
        "settings": sanitize_settings(raw.get("settings")), "graph_configs": sanitize_graph_configs(raw.get("graph_configs")), "results": results,
    }


def source_ref(project: dict) -> SourceRef:
    return SourceRef(**project["source"])


# ---------------------------------------------------------------------- 資料來源比對
def check_source(content: bytes, expected: SourceRef) -> tuple[bool, str]:
    """比對資料檔內容與專案儲存時是否相同（SHA-256）。"""
    import hashlib

    digest = hashlib.sha256(content).hexdigest()
    if digest == expected.sha256:
        return True, "資料檔與儲存專案時完全相同（SHA-256 一致）。"
    if len(content) == expected.file_size:
        return False, "檔案大小相同但內容不同（SHA-256 不一致）：資料可能被修改過。"
    return False, f"檔案內容與儲存專案時不同（大小 {expected.file_size:,} → {len(content):,} 位元組，SHA-256 不一致）：資料可能已更新或被修改。"


def find_source_file(expected: SourceRef, search_dirs: list[Path]) -> tuple[Path | None, list[str]]:
    """依序找資料檔：專案記錄的路徑 → 各資料夾中同檔名的檔案。只接受內容（SHA-256）完全相同的檔案。
    回傳 (路徑或 None, 嘗試過的說明)。"""
    import hashlib

    tried = []
    candidates: list[Path] = []
    if expected.path:
        candidates.append(Path(expected.path))
    for folder in search_dirs:
        candidates.append(Path(folder) / expected.file_name)
    seen = set()
    for path in candidates:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        try:
            if not path.is_file():
                tried.append(f"找不到：{path}")
                continue
            if path.suffix.lower() not in DATA_EXTENSIONS:
                tried.append(f"不是支援的資料檔格式：{path}")
                continue
            if hashlib.sha256(path.read_bytes()).hexdigest() == expected.sha256:
                return path, tried
            tried.append(f"檔案存在但內容不同：{path}")
        except OSError as exc:
            tried.append(f"無法讀取 {path}：{exc.__class__.__name__}")
    return None, tried


def apply_steps(pipeline, steps: list[dict], pointer: int) -> list[str]:
    """把專案的處理步驟重播到管線上。某一步失敗就停在那一步之前，回傳提醒訊息。"""
    messages = []
    for index, step in enumerate(steps):
        try:
            pipeline.apply(step)
        except (ProcessError, KeyError, TypeError, ValueError) as exc:
            messages.append(f"第 {index + 1} 個前處理步驟無法套用到目前的資料，已停在這一步之前（{exc}）。後面的 {len(steps) - index} 個步驟沒有套用。")
            return messages
    # 全部套用後，把指標移回儲存時的位置（Undo 過的狀態）
    while pipeline.pointer > pointer:
        pipeline.undo()
    return messages


def list_project_files(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted((p for p in folder.iterdir() if p.is_file() and p.name.endswith(FILE_SUFFIX)), key=lambda p: p.stat().st_mtime, reverse=True)
