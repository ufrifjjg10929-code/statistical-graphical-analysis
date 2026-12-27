"""處理步驟管線：Processed Data ＝ Raw Data ＋ 依序重播的處理步驟。

- 步驟只是可存成 JSON 的參數，所以日後可以直接存進專案檔。
- Undo / Redo 只移動指標；Raw Data 從不被修改。
"""
from __future__ import annotations

import json

import pandas as pd

from core import data_processor as dp
from core import data_restructure as dr
from core import data_transformer as dt
from core.process_types import ProcessError, ProcessState

HANDLERS = {
    "missing": dp.apply_missing,
    "duplicates": dp.apply_duplicates,
    "outlier": dp.apply_outliers,
    "filter": dp.apply_filter,
    "transform": dt.apply_transform,
    "structure": dr.apply_structure,
    "split": dr.apply_split,
}


def apply_step(state: ProcessState, step: dict) -> tuple[ProcessState, str]:
    handler = HANDLERS.get(step.get("type"))
    if handler is None:
        raise ProcessError(f"未知的處理步驟：{step.get('type')}")
    new_state, detail = handler(state, step.get("params", {}))
    if len(new_state.df) == 0:
        raise ProcessError("這個步驟會刪除全部資料，已阻止。")
    return new_state, detail


def describe_step(step: dict) -> str:
    p, kind = step["params"], step["type"]
    if kind == "missing":
        return f"缺失值：{dp.MISSING_METHOD_NAMES[p['method']]}（{'、'.join(p['columns'])}）"
    if kind == "duplicates":
        scope = "、".join(p["columns"]) if p.get("columns") else "所有原始欄位"
        verb = "標記重複" if p["action"] == "mark" else "刪除重複"
        return f"重複資料：{verb}（依 {scope}，{dp.KEEP_OPTIONS[p['keep']]}）"
    if kind == "outlier":
        action = {"flag": "標記", "remove": "刪除", "set_missing": "改為缺失值"}[p["action"]]
        return f"離群值：{dp.OUTLIER_METHOD_NAMES[p['method']]}，{action}（{'、'.join(p['columns'])}）"
    if kind == "filter":
        return "篩選：" + dp.describe_filter(p)
    if kind == "transform":
        if p["method"] == "formula":
            return f"欄位轉換：{p['new_name']} ＝ {p['formula'].strip()}"
        return f"欄位轉換：{dt.METHOD_NAMES[p['method']]}（{p['column']}）→ {p['new_name']}"
    if kind == "structure":
        return dr.describe_structure(p)
    if kind == "split":
        return dr.describe_split(p)
    return kind


def make_step(kind: str, **params) -> dict:
    step = {"type": kind, "params": params}
    json.dumps(step)  # 確保可存成 JSON（參數不可含 numpy 型別）
    return step


class Pipeline:
    def __init__(self, df: pd.DataFrame, schema: dict[str, dict[str, str]]):
        self.base = ProcessState(df, {k: dict(v) for k, v in schema.items()}, [])
        self.steps: list[dict] = []
        self.pointer = 0
        self.version = 0
        self._current = self.base

    @property
    def current(self) -> ProcessState:
        return self._current

    @property
    def can_undo(self) -> bool:
        return self.pointer > 0

    @property
    def can_redo(self) -> bool:
        return self.pointer < len(self.steps)

    def preview(self, step: dict) -> tuple[ProcessState, str]:
        """試算，不改變任何狀態。"""
        return apply_step(self._current, step)

    def apply(self, step: dict, result: tuple[ProcessState, str] | None = None) -> str:
        new_state, detail = result if result is not None else self.preview(step)
        record = {
            **step,
            "label": describe_step(step),
            "detail": detail,
            "rows_before": len(self._current.df),
            "rows_after": len(new_state.df),
            "cols_after": new_state.df.shape[1],
        }
        del self.steps[self.pointer :]  # 放棄原本可 Redo 的步驟
        self.steps.append(record)
        self.pointer += 1
        self._current = new_state
        self.version += 1
        return detail

    def _replay(self, upto: int) -> ProcessState:
        state = self.base
        for step in self.steps[:upto]:
            state, _ = apply_step(state, step)
        return state

    def undo(self) -> None:
        if self.can_undo:
            self.pointer -= 1
            self._current = self._replay(self.pointer)
            self.version += 1

    def redo(self) -> None:
        if self.can_redo:
            self.pointer += 1
            self._current = self._replay(self.pointer)
            self.version += 1

    def restore_raw(self) -> None:
        """回到原始資料。步驟仍保留，可以用 Redo 逐步回來。"""
        if self.pointer:
            self.pointer = 0
            self._current = self.base
            self.version += 1

    def history(self) -> list[dict]:
        return [
            {
                "#": i + 1,
                "步驟": s["label"],
                "狀態": "已套用" if i < self.pointer else "已復原（可 Redo）",
                "處理前列數": s["rows_before"],
                "處理後列數": s["rows_after"],
                "處理後欄數": s["cols_after"],
                "說明": s["detail"],
            }
            for i, s in enumerate(self.steps)
        ]
