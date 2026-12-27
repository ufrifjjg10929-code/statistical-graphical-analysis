"""統計小工具。分位數採 JMP 定義：第 p 分位數位於排序後第 (n+1)p 個位置，線性內插。"""
from __future__ import annotations

import numpy as np


def jmp_quantile(values, q):
    """JMP 式分位數（numpy 的 weibull 法）。忽略 NaN / 無限值。"""
    array = np.asarray(values, dtype="float64")
    array = array[np.isfinite(array)]
    if array.size == 0:
        raise ValueError("沒有有效資料可計算分位數。")
    result = np.quantile(array, q, method="weibull")
    return float(result) if np.ndim(result) == 0 else result


def mean_sd_ci(values, level: float = 0.95) -> dict:
    """平均值、樣本標準差（n−1）、平均值的 t 分布信賴區間。n<2 時 SD 與區間為 NaN。"""
    from scipy import stats

    array = np.asarray(values, dtype="float64")
    array = array[np.isfinite(array)]
    n = int(array.size)
    nan = float("nan")
    if n == 0:
        return {"n": 0, "mean": nan, "sd": nan, "sem": nan, "half": nan, "low": nan, "high": nan}
    mean = float(array.mean())
    if n < 2:
        return {"n": n, "mean": mean, "sd": nan, "sem": nan, "half": nan, "low": nan, "high": nan}
    sd = float(array.std(ddof=1))
    sem = sd / float(np.sqrt(n))
    half = float(stats.t.ppf(0.5 + level / 2, n - 1)) * sem
    return {"n": n, "mean": mean, "sd": sd, "sem": sem, "half": half, "low": mean - half, "high": mean + half}


def format_p(p: float) -> str:
    """P 值顯示：小於 0.0001 寫成「<0.0001」（JMP 慣例），避免顯示成 0.0 被誤會沒算出來。"""
    if p is None or not np.isfinite(p):
        return "—"
    return "<0.0001" if p < 0.0001 else f"{p:.4f}"


def clean_zero(value: float, tol: float = 1e-9) -> float:
    """把浮點誤差造成的 -0.0 與極小值顯示為 0。"""
    return 0.0 if abs(value) < tol else float(value)
