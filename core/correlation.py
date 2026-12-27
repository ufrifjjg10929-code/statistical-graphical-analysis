"""相關性分析（Correlation）。不依賴 Streamlit / Plotly。

三種係數與其 P 值（皆為「母體相關 = 0」的雙尾檢定，由 scipy 計算）：
- Pearson r：線性相關，檢定使用 t 分布，假設兩變數接近常態、關係大致為直線；對離群值敏感。
- Spearman ρ：先轉成等級再算 Pearson（遇同值用平均等級），只要求單調關係，對離群值較穩健。
- Kendall τ（tau-b）：以一致／不一致配對計算，同值已修正；n ≤ 33 且無同值時用精確分布，否則用常態近似。

每一對欄位各自排除缺失值（成對刪除），所以每一格的有效筆數 n 可能不同；n < 3、或任一欄在該對資料中全部相同時，
不計算（回傳 NaN），而不是給一個沒有意義的數字。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from core.process_types import numeric_array

METHODS = ("pearson", "spearman", "kendall")
METHOD_NAMES = {"pearson": "Pearson 相關", "spearman": "Spearman 等級相關", "kendall": "Kendall τ 相關"}
METHOD_SYMBOL = {"pearson": "r", "spearman": "ρ", "kendall": "τ"}
MIN_COLUMNS, MAX_COLUMNS = 2, 30
MIN_PAIRS = 3  # 每一對至少需要的有效筆數
STRENGTH_BINS = [(0.2, "極弱或幾乎無"), (0.4, "弱"), (0.6, "中等"), (0.8, "強"), (1.01, "很強")]

LIMITATIONS = [
    "**相關不等於因果。** 兩個變數一起變動，可能是 X 影響 Y、Y 影響 X、被第三個變數（例如機台、批次、時間）同時影響，或純屬巧合。",
    "**Pearson 只衡量直線關係。** 先看散佈圖：U 形或其他曲線關係的 r 可能接近 0，卻有很強的關係；少數離群值也能讓 r 大幅上升或下降。",
    "**P 值只回答「相關是否不等於 0」。** 樣本數很大時，很小的相關也會顯著；顯著不代表在工程上有意義，請同時看相關係數的大小。",
    "**樣本數少時結果不穩定。** n 很小時 r 的變動很大，不顯著也不代表沒有關係，只是證據不足。",
    "**同時檢定很多對欄位會有假陽性。** 即使全部都沒有關係，檢定 m 對也預期有 m×α 對「顯著」，請參考 Bonferroni 校正後的 P 值。",
    "**強度的文字（弱、中等、強）只是常見的參考分級，不是統計檢定。** Kendall τ 的數值通常比 Pearson、Spearman 小，同樣的分級不宜直接比較。",
    "**群體混合會造成假相關。** 若資料混了不同機台或配方，整體相關可能與各組內的相關不同（Simpson 悖論），可到 Graph Builder 依 Chamber、Recipe 分色或分格觀察。",
]


class CorrelationError(Exception):
    """可直接顯示給使用者的相關性分析錯誤。"""


@dataclass
class CorrelationResult:
    method: str
    columns: list[str]
    r: pd.DataFrame
    p: pd.DataFrame
    n: pd.DataFrame
    notes: list[str] = field(default_factory=list)


def pair_stat(x, y, method: str = "pearson") -> tuple[float, float, int]:
    """一對欄位的 (係數, P 值, 有效筆數)；不足以計算時係數與 P 值為 NaN。"""
    if method not in METHODS:
        raise CorrelationError(f"未知的相關係數：{method}")
    a, b = np.asarray(x, dtype="float64"), np.asarray(y, dtype="float64")
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = int(a.size)
    nan = float("nan")
    if n < MIN_PAIRS or np.ptp(a) == 0 or np.ptp(b) == 0:
        return nan, nan, n
    if method == "pearson":
        res = stats.pearsonr(a, b)
        r, p = float(res.statistic), float(res.pvalue)
    elif method == "spearman":
        res = stats.spearmanr(a, b)
        r, p = float(res.statistic), float(res.pvalue)
    else:
        res = stats.kendalltau(a, b)  # 預設 variant="b"（處理同值）
        r, p = float(res.statistic), float(res.pvalue)
    return float(np.clip(r, -1.0, 1.0)), p, n


def correlation_analysis(df: pd.DataFrame, columns: list[str], method: str = "pearson", schema: dict | None = None) -> CorrelationResult:
    """相關係數矩陣、P 值矩陣與有效筆數矩陣（兩兩成對刪除缺失值）。"""
    if method not in METHODS:
        raise CorrelationError(f"未知的相關係數：{method}")
    columns = list(columns)
    if len(columns) != len(set(columns)):
        raise CorrelationError("欄位選擇重複，請移除重複的欄位。")
    if len(columns) < MIN_COLUMNS:
        raise CorrelationError(f"至少需要選擇 {MIN_COLUMNS} 個數值欄位。")
    if len(columns) > MAX_COLUMNS:
        raise CorrelationError(f"一次最多分析 {MAX_COLUMNS} 個欄位（目前 {len(columns)} 個）。")
    absent = [c for c in columns if c not in df.columns]
    if absent:
        raise CorrelationError(f"找不到欄位：{'、'.join(absent)}")
    if schema is not None:
        bad = [f"{c}（{schema[c]['role']}）" for c in columns if schema[c]["role"] != "Numeric"]
        if bad:
            raise CorrelationError(f"相關性分析只能用於 Numeric 欄位，下列欄位不適用：{'、'.join(bad)}。識別碼不能當連續數值計算相關。")

    arrays = {c: numeric_array(df[c]) for c in columns}
    size = len(columns)
    r = np.full((size, size), np.nan)
    p = np.full((size, size), np.nan)
    n = np.zeros((size, size), dtype=int)
    for i in range(size):
        valid = np.isfinite(arrays[columns[i]])
        n[i, i] = int(valid.sum())
        if n[i, i] >= 2 and np.ptp(arrays[columns[i]][valid]) > 0:
            r[i, i] = 1.0
        for j in range(i + 1, size):
            rij, pij, nij = pair_stat(arrays[columns[i]], arrays[columns[j]], method)
            r[i, j] = r[j, i] = rij
            p[i, j] = p[j, i] = pij
            n[i, j] = n[j, i] = nij
    index = pd.Index(columns)
    result = CorrelationResult(method, columns, pd.DataFrame(r, index, index), pd.DataFrame(p, index, index), pd.DataFrame(n, index, index))

    constant = [c for i, c in enumerate(columns) if n[i, i] >= 2 and not np.isfinite(r[i, i])]
    sparse = [c for i, c in enumerate(columns) if n[i, i] < 2]
    if constant:
        result.notes.append(f"{'、'.join(constant)} 的值全部相同，沒有變異，無法計算相關係數（空白格）。")
    if sparse:
        result.notes.append(f"{'、'.join(sparse)} 的有效資料不足 2 筆，無法計算（空白格）。")
    skipped = [(columns[i], columns[j]) for i in range(size) for j in range(i + 1, size) if not np.isfinite(r[i, j]) and columns[i] not in constant + sparse and columns[j] not in constant + sparse]
    if skipped:
        names = "；".join(f"{a} × {b}" for a, b in skipped[:5])
        result.notes.append(f"有 {len(skipped)} 對欄位的共同有效筆數不足 {MIN_PAIRS} 筆或其中一欄在共同資料中全部相同，未計算：{names}{'…' if len(skipped) > 5 else ''}")
    low = int((n[np.triu_indices(size, 1)] < 30).sum()) if size > 1 else 0
    if low:
        result.notes.append(f"有 {low} 對欄位的共同有效筆數少於 30，相關係數不穩定，請謹慎解讀。")
    result.notes.append(f"{METHOD_NAMES[method]}；每一對欄位各自排除缺失值（成對刪除），因此各格的有效筆數 n 可能不同。")
    return result


# ---------------------------------------------------------------- 解讀
def strength_label(r: float) -> str:
    if r is None or not np.isfinite(r):
        return "—"
    for limit, label in STRENGTH_BINS:
        if abs(r) < limit:
            return label
    return STRENGTH_BINS[-1][1]


def direction_label(r: float) -> str:
    if r is None or not np.isfinite(r):
        return "—"
    return "正相關" if r > 0 else "負相關" if r < 0 else "無相關"


def significance_stars(p: float) -> str:
    if p is None or not np.isfinite(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def _rows(pairs: list[tuple[str, str, float, float, int]], alpha: float) -> pd.DataFrame:
    tested = [pr for pr in pairs if np.isfinite(pr[3])]
    m = len(tested)
    records = []
    for a, b, r, p, n in pairs:
        records.append({
            "變數 1": a, "變數 2": b, "相關係數": r, "P 值": p,
            "校正 P 值（Bonferroni）": float(min(1.0, p * m)) if np.isfinite(p) else float("nan"),
            "n": n, "方向": direction_label(r), "強度": strength_label(r),
            f"顯著（α={alpha:g}）": "—" if not np.isfinite(p) else ("是" if p < alpha else "否"),
        })
    return pd.DataFrame(records)


SORT_OPTIONS = {
    "abs_r": "相關係數絕對值：大 → 小",
    "r_desc": "相關係數：大 → 小（正相關在前）",
    "r_asc": "相關係數：小 → 大（負相關在前）",
    "p_asc": "P 值：小 → 大",
}


def sort_table(table: pd.DataFrame, sort: str) -> pd.DataFrame:
    if sort not in SORT_OPTIONS:
        raise CorrelationError(f"未知的排序方式：{sort}")
    r = table["相關係數"]
    if sort == "abs_r":
        key = r.abs()
        ascending = False
    elif sort == "r_desc":
        key, ascending = r, False
    elif sort == "r_asc":
        key, ascending = r, True
    else:
        key, ascending = table["P 值"], True
    order = key.sort_values(ascending=ascending, kind="stable", na_position="last").index
    return table.loc[order].reset_index(drop=True)


def pairs_table(result: CorrelationResult, alpha: float = 0.05, sort: str = "abs_r") -> pd.DataFrame:
    """所有不重複欄位配對（上三角）的相關係數、P 值、校正 P 值與白話標籤，並依指定方式排序。"""
    cols = result.columns
    pairs = [
        (cols[i], cols[j], float(result.r.iloc[i, j]), float(result.p.iloc[i, j]), int(result.n.iloc[i, j]))
        for i in range(len(cols)) for j in range(i + 1, len(cols))
    ]
    return sort_table(_rows(pairs, alpha), sort)


def target_table(df: pd.DataFrame, schema: dict, target: str, candidates: list[str], method: str = "pearson", alpha: float = 0.05) -> pd.DataFrame:
    """指定目標欄位與其他欄位的相關係數，依絕對值由大到小排序。"""
    if target not in df.columns:
        raise CorrelationError(f"找不到目標欄位：{target}")
    if schema[target]["role"] != "Numeric":
        raise CorrelationError(f"目標欄位「{target}」的角色是 {schema[target]['role']}，只能使用 Numeric 欄位。")
    others = [c for c in candidates if c != target and c in df.columns and schema[c]["role"] == "Numeric"]
    if not others:
        raise CorrelationError("沒有其他數值欄位可以比較。")
    ty = numeric_array(df[target])
    pairs = []
    for c in others:
        r, p, n = pair_stat(ty, numeric_array(df[c]), method)
        pairs.append((target, c, r, p, n))
    table = _rows(pairs, alpha).drop(columns=["變數 1"]).rename(columns={"變數 2": "變數"})
    return sort_table(table, "abs_r")


def compare_methods(x, y) -> pd.DataFrame:
    """同一對資料用三種係數並列，方便判斷是否受離群值或非線性影響。"""
    rows = []
    for method in METHODS:
        r, p, n = pair_stat(x, y, method)
        rows.append({"方法": METHOD_NAMES[method], "相關係數": r, "P 值": p, "n": n, "方向": direction_label(r), "強度": strength_label(r)})
    return pd.DataFrame(rows)


def interpret_pair(x_name: str, y_name: str, r: float, p: float, n: int, method: str, alpha: float = 0.05) -> list[str]:
    """一對欄位的白話解讀（每項一行）。不下因果結論。"""
    symbol = METHOD_SYMBOL[method]
    if not np.isfinite(r):
        return [f"{x_name} 與 {y_name}：共同有效筆數 {n} 筆，或其中一欄全部相同，無法計算相關係數。"]
    lines = [f"{METHOD_NAMES[method]}：{symbol} = {r:.4f}（{direction_label(r)}，強度「{strength_label(r)}」），P 值 {_fmt_p(p)}，有效樣本 n = {n}。"]
    meaningful = abs(r) >= 0.2 or (np.isfinite(p) and p < alpha)
    if not meaningful:
        lines.append(f"方向：相關係數接近 0，資料中看不出 {x_name} 與 {y_name} 有明顯的一起變動趨勢。")
    elif r > 0:
        lines.append(f"方向：{x_name} 較大的資料列，{y_name} 傾向也較大。這描述的是資料中的關聯，不表示改變 {x_name} 就會改變 {y_name}。")
    else:
        lines.append(f"方向：{x_name} 較大的資料列，{y_name} 傾向較小。這描述的是資料中的關聯，不表示改變 {x_name} 就會改變 {y_name}。")
    if method == "pearson":
        lines.append(f"r² = {r * r:.3f}：兩者的直線關係可對應約 {r * r:.0%} 的共同變動；其餘變動與另一個變數的直線關係無關。")
    if np.isfinite(p) and p < alpha:
        lines.append(f"統計檢定：在 α = {alpha:g} 下，有足夠證據認為母體的相關不等於 0。")
        if abs(r) < 0.2:
            lines.append("注意：相關係數很小卻顯著，通常是樣本數大的緣故；請評估這個關聯在工程上是否真的有意義。")
    elif np.isfinite(p):
        lines.append(f"統計檢定：在 α = {alpha:g} 下，沒有足夠證據認為相關不等於 0。" + ("樣本數偏少，檢定力不足，不顯著不代表沒有關係。" if n < 30 else ""))
    if n < 30:
        lines.append(f"樣本數只有 {n} 筆，相關係數的不確定性很大。")
    return lines


def _fmt_p(p: float) -> str:
    if p is None or not np.isfinite(p):
        return "—"
    return "< 0.0001" if p < 0.0001 else f"= {p:.4f}"


def method_disagreement(table: pd.DataFrame) -> str | None:
    """Pearson 與 Spearman 差距大時，提醒可能有離群值或非線性（輸入 compare_methods 的結果）。"""
    r = dict(zip(table["方法"], table["相關係數"]))
    pe, sp = r[METHOD_NAMES["pearson"]], r[METHOD_NAMES["spearman"]]
    if np.isfinite(pe) and np.isfinite(sp) and abs(pe - sp) >= 0.2:
        return f"Pearson（{pe:.2f}）與 Spearman（{sp:.2f}）差距較大，關係可能不是直線，或少數離群值影響了 Pearson；請檢視散佈圖。"
    return None


def export_sheets(analysis, pairs_all, source_label: str, method: str, alpha: float, chosen: list[str]) -> dict:
    """相關矩陣 Excel 的工作表（頁面下載與「專案與匯出」頁共用）。"""
    import pandas as pd

    return {
        "相關係數": analysis.r.reset_index(names="欄位"), "P 值": analysis.p.reset_index(names="欄位"),
        "有效筆數": analysis.n.reset_index(names="欄位"), "配對排序": pairs_all,
        "設定與說明": pd.DataFrame({"項目": ["資料來源", "相關係數", "顯著水準 α", "分析欄位", "缺失值處理", "P 值"],
                               "內容": [source_label, METHOD_NAMES[method], alpha, "、".join(chosen), "每一對欄位各自排除缺失值（成對刪除）",
                                      "雙尾檢定（H0：母體相關 = 0），由 scipy 計算；校正 P 值為 Bonferroni（P × 配對數，上限 1）"]}),
    }
