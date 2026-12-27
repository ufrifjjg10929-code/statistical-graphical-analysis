"""描述統計（Descriptive Statistics）。不依賴 Streamlit / Plotly。

統計定義（與 JMP 的 Distributions 報表一致）：
- Std / Variance：樣本標準差與變異數，分母 n−1。
- Q1 / Q2 / Q3：JMP 分位數，第 p 分位數位於排序後第 (n+1)p 個位置、線性內插（Q2 = 中位數）。
- Skewness：樣本偏態 G1（含小樣本修正，與 JMP、Excel SKEW、pandas .skew() 相同），n ≥ 3 才能計算。
- Kurtosis：樣本「超額峰度」G2（常態分布 = 0，與 JMP、Excel KURT、pandas .kurt() 相同），n ≥ 4 才能計算。
- 缺失值（NaN、±Inf）不納入計算；Missing = 該組列數 − N。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from core.process_types import numeric_array
from core.stat_utils import jmp_quantile

STAT_ORDER = ["N", "Missing", "Mean", "Median", "Std", "Variance", "Min", "Max", "Range", "Q1", "Q2", "Q3", "IQR", "Skewness", "Kurtosis"]
STAT_HELP = {
    "N": "有效樣本數（非缺失）",
    "Missing": "缺失值數量",
    "Mean": "平均值",
    "Median": "中位數",
    "Std": "樣本標準差（分母 n−1）",
    "Variance": "樣本變異數（分母 n−1）",
    "Min": "最小值",
    "Max": "最大值",
    "Range": "全距 = Max − Min",
    "Q1": "第一四分位數（JMP 定義，第 (n+1)×0.25 個位置）",
    "Q2": "第二四分位數 = 中位數",
    "Q3": "第三四分位數（JMP 定義，第 (n+1)×0.75 個位置）",
    "IQR": "四分位距 = Q3 − Q1",
    "Skewness": "偏態（樣本 G1）：0 = 對稱，正值＝右尾較長，負值＝左尾較長",
    "Kurtosis": "超額峰度（樣本 G2）：0 = 與常態相同，正值＝尾端較厚，負值＝較平坦",
}
MAX_GROUPS = 30
MISSING_GROUP = "(缺失)"
ALL_GROUP = "(全部)"
MAX_REMARKS = 14


class DescribeError(Exception):
    """可直接顯示給使用者的描述統計錯誤。"""


@dataclass
class DescribeResult:
    table: pd.DataFrame
    remarks: list[str] = field(default_factory=list)  # 針對各變數的提醒
    notes: list[str] = field(default_factory=list)  # 一般說明
    grouped: bool = False


def describe_values(values, n_rows: int | None = None) -> dict:
    """對一組數值計算 15 項統計。n_rows 是該組的總列數（用來算 Missing），預設為 len(values)。"""
    raw = np.asarray(values, dtype="float64")
    total = int(raw.size if n_rows is None else n_rows)
    x = raw[np.isfinite(raw)]
    n = int(x.size)
    nan = float("nan")
    out = {name: nan for name in STAT_ORDER}
    out["N"], out["Missing"] = n, total - n
    if n == 0:
        return out
    q1, q2, q3 = (float(v) for v in jmp_quantile(x, [0.25, 0.5, 0.75]))
    out.update(
        Mean=float(x.mean()), Median=float(np.median(x)), Min=float(x.min()), Max=float(x.max()),
        Range=float(x.max() - x.min()), Q1=q1, Q2=q2, Q3=q3, IQR=q3 - q1,
    )
    if n >= 2:
        out["Std"] = float(x.std(ddof=1))
        out["Variance"] = float(x.var(ddof=1))
    if out["Std"] and out["Std"] > 0:  # 全部相同時偏態、峰度沒有意義
        if n >= 3:
            out["Skewness"] = float(stats.skew(x, bias=False))
        if n >= 4:
            out["Kurtosis"] = float(stats.kurtosis(x, fisher=True, bias=False))
    return out


def group_labels(series: pd.Series, role: str, name: str, max_groups: int = MAX_GROUPS) -> tuple[pd.Series, list[str]]:
    """把分組欄位轉成文字標籤與顯示順序（缺失值歸為「(缺失)」放最後）。"""
    if role not in ("Categorical", "Identifier"):
        raise DescribeError(f"「{name}」的角色是 {role}，分組欄位只能使用 Categorical 或 Identifier。")
    labels = series.astype(object).where(series.notna(), MISSING_GROUP).astype(str)
    observed = set(labels)
    if isinstance(series.dtype, pd.CategoricalDtype):
        order = [str(c) for c in series.cat.categories if str(c) in observed]
    else:
        order = sorted(observed - {MISSING_GROUP})
    if MISSING_GROUP in observed:
        order.append(MISSING_GROUP)
    if len(order) > max_groups:
        raise DescribeError(f"「{name}」有 {len(order)} 種不同的值，超過分組上限 {max_groups}。請改用種類較少的欄位，或先在「資料前處理」篩選。")
    return labels, order


def describe(df: pd.DataFrame, schema: dict, columns: list[str], by: str | None = None, include_overall: bool = True) -> DescribeResult:
    """計算描述統計。by 不為 None 時依該欄位分組；include_overall 會在每個變數的分組前加上「(全部)」。"""
    if not columns:
        raise DescribeError("請至少選擇一個數值欄位。")
    absent = [c for c in columns if c not in df.columns]
    if absent:
        raise DescribeError(f"找不到欄位：{'、'.join(absent)}")
    bad = [f"{c}（{schema[c]['role']}）" for c in columns if schema[c]["role"] != "Numeric"]
    if bad:
        raise DescribeError(f"描述統計只能用於 Numeric 欄位，下列欄位不適用：{'、'.join(bad)}。識別碼（Lot、Wafer 等）不能當數值計算平均或標準差。")
    if by is not None and by not in df.columns:
        raise DescribeError(f"找不到分組欄位：{by}")
    if by is not None and by in columns:
        raise DescribeError("分組欄位不能同時是要分析的變數。")

    rows: list[dict] = []
    notes: list[str] = []
    arrays = {c: numeric_array(df[c]) for c in columns}
    infinite = [c for c in columns if np.isinf(arrays[c]).any()]
    if infinite:
        notes.append(f"{'、'.join(infinite)} 含 ±Inf，已當作缺失值處理。")
    if by is None:
        for c in columns:
            rows.append({"變數": c, **describe_values(arrays[c], len(df))})
    else:
        labels, order = group_labels(df[by], schema[by]["role"], by)
        label_values = labels.to_numpy()
        for c in columns:
            if include_overall:
                rows.append({"分組": ALL_GROUP, "變數": c, **describe_values(arrays[c], len(df))})
            for level in order:
                mask = label_values == level
                rows.append({"分組": level, "變數": c, **describe_values(arrays[c][mask], int(mask.sum()))})
        notes.append(f"依「{by}」分成 {len(order)} 組；各組的 Missing 是該組內的缺失筆數。")
    table = pd.DataFrame(rows)
    int_cols = ["N", "Missing"]
    table[int_cols] = table[int_cols].astype(int)
    notes.append("Std、Variance 的分母為 n−1；分位數採 JMP 定義；Skewness 為樣本偏態 G1、Kurtosis 為超額峰度 G2（常態 = 0）。")
    return DescribeResult(table, build_remarks(table), notes, grouped=by is not None)


def build_remarks(table: pd.DataFrame) -> list[str]:
    """依統計結果產生白話提醒（偏態、尾端、樣本數、缺失、無變異）。"""
    lines: list[str] = []
    for _, row in table.iterrows():
        who = row["變數"] if "分組" not in table.columns else f"{row['變數']}［{row['分組']}］"
        n, missing = int(row["N"]), int(row["Missing"])
        if n == 0:
            lines.append(f"{who}：沒有有效資料。")
            continue
        total = n + missing
        if missing and missing / total >= 0.2:
            lines.append(f"{who}：缺失 {missing} 筆（{missing / total:.0%}），比例偏高，統計值可能不具代表性。")
        if n < 3:
            lines.append(f"{who}：有效資料只有 {n} 筆，無法計算偏態與峰度。")
            continue
        if not row["Std"] > 0:
            lines.append(f"{who}：所有值相同（標準差為 0），沒有變異可分析。")
            continue
        skew, kurt = row["Skewness"], row["Kurtosis"]
        if np.isfinite(skew) and abs(skew) >= 1:
            side = "右" if skew > 0 else "左"
            lines.append(f"{who}：明顯偏態（Skewness = {skew:.2f}，{side}尾較長），平均值會被拉向長尾，建議同時參考中位數。")
        elif np.isfinite(skew) and abs(skew) >= 0.5:
            lines.append(f"{who}：中度偏態（Skewness = {skew:.2f}）。")
        if np.isfinite(kurt) and kurt >= 1:
            lines.append(f"{who}：尾端較厚（Kurtosis = {kurt:.2f}），可能有離群值，可到「資料前處理」檢查。")
        if n < 30 and np.isfinite(skew):
            lines.append(f"{who}：有效資料只有 {n} 筆，偏態與峰度的參考性有限。")
    if len(lines) > MAX_REMARKS:
        extra = len(lines) - MAX_REMARKS
        lines = lines[:MAX_REMARKS] + [f"另有 {extra} 項提醒未列出，請查看表格。"]
    return lines


def transpose_for_display(table: pd.DataFrame) -> pd.DataFrame:
    """統計項目為列、（分組×）變數為欄的轉置表，欄位多時比較好讀。"""
    keys = [c for c in ("分組", "變數") if c in table.columns]
    flipped = table.set_index(keys)[STAT_ORDER].T
    flipped.columns = [" / ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in flipped.columns]
    flipped.insert(0, "說明", [STAT_HELP[s] for s in flipped.index])
    return flipped.reset_index(names="統計項目")


def export_sheets(result, source_label: str, n_rows: int, chosen: list[str], by: str | None) -> dict:
    """描述統計 Excel 的工作表（頁面下載與「專案與匯出」頁共用）。"""
    import pandas as pd

    setup = pd.DataFrame({
        "項目": ["資料來源", "資料列數", "分析欄位", "分組欄位", "統計定義"],
        "內容": [
            source_label, n_rows, "、".join(chosen), by or "（不分組）",
            "Std/Variance 分母 n−1；分位數採 JMP 定義；Skewness=G1、Kurtosis=超額峰度 G2",
        ],
    })
    definitions = pd.DataFrame({"統計項目": STAT_ORDER, "說明": [STAT_HELP[s] for s in STAT_ORDER]})
    return {"描述統計": result.table, "統計項目說明": definitions, "設定": setup}
