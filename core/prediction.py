"""用已擬合的迴歸模型對「新的 X 數值」計算預測值。不依賴 Streamlit / Plotly。

給定 x₀（一組 X 的數值），模型的設計向量 z₀（置中、取次方、交互作用的方式與建模時完全相同）：
    預測值         ŷ₀ = z₀ᵀ β̂
    平均反應的標準誤  SE_mean = √( MSE · h₀ )，h₀ = z₀ᵀ (ZᵀZ)⁻¹ z₀   （h₀ 就是這個點的槓桿值）
    單筆觀測的標準誤  SE_pred = √( MSE · (1 + h₀) )
    信賴區間（Confidence Interval）：ŷ₀ ± t(1−α/2, n−p) · SE_mean   → 「平均而言」Y 會落在哪裡
    預測區間（Prediction Interval）：ŷ₀ ± t(1−α/2, n−p) · SE_pred   → 「下一筆實際量測」Y 會落在哪裡（比信賴區間寬）

外插檢查：
    1. 範圍外：任何一個 X 低於建模資料的最小值或高於最大值。
    2. 隱性外插（hidden extrapolation）：每個 X 都在各自的範圍內，但整個組合（例如 HF Power 高而 LF Power 低）
       在建模資料中沒有出現過；判斷方式是 h₀ 大於建模資料中最大的槓桿值。
    兩種情況下的預測值都是模型的「推算」，不是資料支持的結果，區間也會低估真正的不確定性。

預測區間與信賴區間都假設殘差獨立、變異固定、近似常態；違反時請參考殘差診斷。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from core.process_types import numeric_array
from core.regression import RegressionResult, _term_column

MAX_ROWS = 2000  # 一次最多預測幾列
RANGE_TOL = 1e-9  # 判斷「剛好等於最小／最大值」的相對容差
STATUS_OK = "範圍內"
STATUS_HIDDEN = "範圍內但組合少見（隱性外插）"
STATUS_OUT = "超出建模範圍（外插）"
STATUS_BAD = "輸入不完整"


class PredictionError(Exception):
    """使用者可讀的錯誤訊息。"""


@dataclass
class Prediction:
    table: pd.DataFrame
    alpha: float
    max_leverage: float
    ranges: pd.DataFrame
    notes: list[str] = field(default_factory=list)

    @property
    def level(self) -> str:
        return f"{(1 - self.alpha) * 100:g}%"

    @property
    def ci_columns(self) -> tuple[str, str]:
        return f"{self.level} 信賴區間下限", f"{self.level} 信賴區間上限"

    @property
    def pi_columns(self) -> tuple[str, str]:
        return f"{self.level} 預測區間下限", f"{self.level} 預測區間上限"


# ---------------------------------------------------------------------- 建模資料的範圍
def x_ranges(result: RegressionResult) -> pd.DataFrame:
    rows = []
    for x in result.spec.xs:
        arr = result.x_raw[x]
        rows.append({"X": x, "最小值": float(arr.min()), "平均值": float(arr.mean()), "最大值": float(arr.max())})
    return pd.DataFrame(rows)


def default_inputs(result: RegressionResult) -> dict[str, float]:
    """預設輸入：各 X 的平均值（模型的「中心點」）。"""
    return {x: float(result.x_raw[x].mean()) for x in result.spec.xs}


# ---------------------------------------------------------------------- 設計向量
def _design_rows(result: RegressionResult, values: dict[str, np.ndarray]) -> np.ndarray:
    """把原始 X 數值轉成與建模時相同的設計矩陣（有截距：先置中、含常數欄）。未縮放。"""
    n = len(next(iter(values.values())))
    cols = {x: (values[x] - result.means[x]) if result.spec.intercept else values[x] for x in result.spec.xs}
    columns = ([np.ones(n)] if result.spec.intercept else []) + [_term_column(t, cols) for t in result.terms]
    return np.column_stack(columns)


def _scales(result: RegressionResult) -> np.ndarray:
    return np.linalg.norm(result.design, axis=0)


def training_max_leverage(result: RegressionResult) -> float:
    """建模資料中最大的槓桿值（隱性外插的判斷基準）。"""
    zs = result.design / _scales(result)
    inverse = np.linalg.inv(zs.T @ zs)
    return float(np.einsum("ij,jk,ik->i", zs, inverse, zs).max())


# ---------------------------------------------------------------------- 預測
def predict(result: RegressionResult, new: pd.DataFrame, alpha: float | None = None) -> Prediction:
    """對 new 的每一列（需含所有 X 欄位）計算預測值與區間。X 缺失或不是有限數值的列，結果為空白並標示「輸入不完整」。"""
    alpha = result.spec.alpha if alpha is None else float(alpha)
    if not 0 < alpha < 1:
        raise PredictionError("顯著水準 α 必須介於 0 與 1 之間。")
    xs = list(result.spec.xs)
    missing = [x for x in xs if x not in new.columns]
    if missing:
        raise PredictionError(f"預測資料缺少欄位：{'、'.join(missing)}")
    if len(new) == 0:
        raise PredictionError("沒有要預測的資料列。")
    if len(new) > MAX_ROWS:
        raise PredictionError(f"一次最多預測 {MAX_ROWS} 列（目前 {len(new):,} 列）。")

    values = {}
    for x in xs:
        try:
            values[x] = numeric_array(pd.to_numeric(new[x], errors="coerce"))
        except (TypeError, ValueError) as exc:
            raise PredictionError(f"「{x}」不是數值：{exc}") from exc
    valid = np.ones(len(new), dtype=bool)
    for arr in values.values():
        valid &= np.isfinite(arr)

    n = len(new)
    yhat = np.full(n, np.nan)
    se_mean = np.full(n, np.nan)
    se_pred = np.full(n, np.nan)
    h0 = np.full(n, np.nan)
    ci = np.full((n, 2), np.nan)
    pi = np.full((n, 2), np.nan)

    max_h = training_max_leverage(result)
    ranges = x_ranges(result)
    lows = ranges.set_index("X")["最小值"]
    highs = ranges.set_index("X")["最大值"]

    mse = result.metrics["mse"]
    if valid.any():
        scales = _scales(result)
        z = _design_rows(result, {x: values[x][valid] for x in xs}) / scales
        model = result.model
        beta = np.asarray(model.params, dtype=float)
        cov = np.asarray(model.cov_params(), dtype=float)  # 縮放座標下的 MSE·(ZᵀZ)⁻¹
        fit = z @ beta
        var_mean = np.maximum(np.einsum("ij,jk,ik->i", z, cov, z), 0.0)
        t_crit = float(stats.t.ppf(1 - alpha / 2, result.df_resid))
        sm_ = np.sqrt(var_mean)
        sp_ = np.sqrt(mse + var_mean)
        yhat[valid] = fit
        se_mean[valid] = sm_
        se_pred[valid] = sp_
        h0[valid] = var_mean / mse if mse > 0 else np.nan
        ci[valid] = np.column_stack([fit - t_crit * sm_, fit + t_crit * sm_])
        pi[valid] = np.column_stack([fit - t_crit * sp_, fit + t_crit * sp_])

    status, detail = [], []
    for i in range(n):
        if not valid[i]:
            status.append(STATUS_BAD)
            detail.append("；".join(f"{x} 未填或不是數值" for x in xs if not np.isfinite(values[x][i])))
            continue
        out = []
        for x in xs:
            v = values[x][i]
            tol = RANGE_TOL * max(abs(lows[x]), abs(highs[x]), 1.0)
            if v < lows[x] - tol:
                out.append(f"{x} 低於最小值 {lows[x]:.6g}")
            elif v > highs[x] + tol:
                out.append(f"{x} 高於最大值 {highs[x]:.6g}")
        if out:
            status.append(STATUS_OUT)
            detail.append("；".join(out))
        elif h0[i] > max_h * (1 + 1e-9):
            status.append(STATUS_HIDDEN)
            detail.append(f"槓桿值 {h0[i]:.4g} 大於建模資料的最大值 {max_h:.4g}")
        else:
            status.append(STATUS_OK)
            detail.append("")

    level = f"{(1 - alpha) * 100:g}%"
    table = pd.DataFrame({x: values[x] for x in xs})
    table["預測值"] = yhat
    table["平均反應標準誤"] = se_mean
    table[f"{level} 信賴區間下限"], table[f"{level} 信賴區間上限"] = ci[:, 0], ci[:, 1]
    table[f"{level} 預測區間下限"], table[f"{level} 預測區間上限"] = pi[:, 0], pi[:, 1]
    table["槓桿值 h₀"] = h0
    table["外插檢查"] = status
    table["說明"] = detail
    table.index = new.index

    notes = []
    counts = pd.Series(status).value_counts()
    if counts.get(STATUS_BAD, 0):
        notes.append(f"{int(counts[STATUS_BAD])} 列的 X 未填或不是數值，沒有預測值。")
    if counts.get(STATUS_OUT, 0):
        notes.append(f"{int(counts[STATUS_OUT])} 列超出建模資料的 X 範圍：這是外插，預測值與區間都不可靠"
                     + ("（二次、三次項在範圍外會快速偏離）。" if result.spec.degree > 1 else "。"))
    if counts.get(STATUS_HIDDEN, 0):
        notes.append(f"{int(counts[STATUS_HIDDEN])} 列的每個 X 都在範圍內，但這個組合在建模資料中很少出現（隱性外插）：預測值僅供參考。")
    if result.df_resid < 5:
        notes.append(f"誤差自由度只有 {result.df_resid}，區間的可信度很低。")
    return Prediction(table=table, alpha=alpha, max_leverage=max_h, ranges=ranges, notes=notes)


def predict_one(result: RegressionResult, values: dict[str, float], alpha: float | None = None) -> Prediction:
    return predict(result, pd.DataFrame([{x: values.get(x, np.nan) for x in result.spec.xs}]), alpha)


# ---------------------------------------------------------------------- 各項的貢獻
def term_contributions(result: RegressionResult, values: dict[str, float]) -> pd.DataFrame:
    """把單一預測值拆成各項：貢獻 ＝ 係數 × 該項的設計值（置中後的值、次方或乘積）；各項加總 ＝ 預測值。"""
    if any(not np.isfinite(values.get(x, np.nan)) for x in result.spec.xs):
        raise PredictionError("每個 X 都要填入有限的數值，才能拆解各項貢獻。")
    row = _design_rows(result, {x: np.array([float(values[x])]) for x in result.spec.xs})[0]
    coef = result.coefficients["估計值"].to_numpy(dtype=float)
    out = pd.DataFrame({"項目": result.design_names, "項目的值": row, "係數": coef, "貢獻": coef * row})
    out.insert(1, "類型", result.coefficients["類型"].to_numpy())
    return out


# ---------------------------------------------------------------------- 單一 X 掃描
def sweep(result: RegressionResult, base: dict[str, float], x: str, points: int = 81, extend: float = 0.15, alpha: float | None = None) -> Prediction:
    """固定其他 X（base），讓 x 在「建模範圍兩端各外延 extend 倍全距」內變動，逐點預測；範圍外的點會標示外插。"""
    if x not in result.spec.xs:
        raise PredictionError(f"「{x}」不是模型的 X。")
    if points < 3:
        raise PredictionError("掃描點數至少 3。")
    lo, hi = float(result.x_raw[x].min()), float(result.x_raw[x].max())
    span = hi - lo
    grid = np.linspace(lo - extend * span, hi + extend * span, int(points))
    frame = pd.DataFrame({c: np.full(len(grid), float(base[c])) for c in result.spec.xs})
    frame[x] = grid
    return predict(result, frame, alpha)
