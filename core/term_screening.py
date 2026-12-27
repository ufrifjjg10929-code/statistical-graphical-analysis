"""二次項與交互作用的篩選（Effect Screening）。不依賴 Streamlit / Plotly。

相關係數只看兩個欄位之間的「直線」關係，看不到：
- 二次項（曲線）：Y 隨 X 先升後降，或升得越來越快。
- 交互作用：X₁ 對 Y 的影響會隨 X₂ 的高低而改變（例如 HF Power 的效果要看 LF Power）。

作法：先把每個 X 標準化（Z = (x − 平均)/標準差），建立模型
    Y = β₀ + Σ βᵢ·Zᵢ + Σ γᵢ·(Zᵢ² − 平均) + Σ δᵢⱼ·Zᵢ·Zⱼ + ε
再用普通最小平方法（OLS）列出每一項的估計值、標準誤、t、P 值，以及「獨有貢獻」ΔR²。
標準化與平方項置中是為了降低各項之間的共線性；二次項與交互作用的 t、P 值不受標準化影響
（與用原始單位建模的結果相同）。主效應的估計值則是「X 增加 1 個標準差時 Y 的變化」（在其他項為 0 時）。

這是「篩選」：用來判斷哪些項值得放進正式模型。完整的迴歸結果、殘差診斷與 VIF 在迴歸分析頁。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from core.process_types import numeric_array

MAX_X = 8
MIN_X = 1
EXTRA_ROWS = 5  # 資料筆數至少要比模型的項數多幾筆


class ScreenError(Exception):
    """使用者可讀的錯誤訊息。"""


@dataclass
class Term:
    kind: str  # main / square / interaction
    names: tuple[str, ...]

    @property
    def label(self) -> str:
        if self.kind == "main":
            return self.names[0]
        if self.kind == "square":
            return f"{self.names[0]}²"
        return f"{self.names[0]} × {self.names[1]}"

    @property
    def kind_label(self) -> str:
        return {"main": "主效應", "square": "二次項", "interaction": "交互作用"}[self.kind]


@dataclass
class ScreenResult:
    y: str
    xs: list[str]
    n: int
    terms: pd.DataFrame
    models: pd.DataFrame
    means: dict[str, float]
    sds: dict[str, float]
    r2: float
    adj_r2: float
    df_resid: int
    notes: list[str] = field(default_factory=list)


def build_terms(xs: list[str], squares: bool, interactions: bool) -> list[Term]:
    terms = [Term("main", (x,)) for x in xs]
    if squares:
        terms += [Term("square", (x,)) for x in xs]
    if interactions:
        terms += [Term("interaction", pair) for pair in combinations(xs, 2)]
    return terms


def _check(df: pd.DataFrame, schema: dict, y: str, xs: list[str]) -> None:
    if y not in df.columns:
        raise ScreenError(f"找不到欄位：{y}")
    if schema[y]["role"] != "Numeric":
        raise ScreenError(f"「{y}」的角色是 {schema[y]['role']}，Y 必須是 Numeric。")
    if not xs or len(xs) < MIN_X:
        raise ScreenError("請至少選擇 1 個 X 欄位。")
    if len(xs) > MAX_X:
        raise ScreenError(f"X 欄位最多 {MAX_X} 個（二次項與交互作用的項數會快速增加）。")
    if len(set(xs)) != len(xs):
        raise ScreenError("X 欄位有重複選取。")
    if y in xs:
        raise ScreenError("Y 不能同時是 X。")
    for name in xs:
        if name not in df.columns:
            raise ScreenError(f"找不到欄位：{name}")
        if schema[name]["role"] != "Numeric":
            raise ScreenError(f"「{name}」的角色是 {schema[name]['role']}，X 必須是 Numeric。類別欄位請看「類別對數值的影響」。")


def _standardize(df: pd.DataFrame, y: str, xs: list[str]):
    """成對完整的列（Y 與所有 X 都有值）→ (y 陣列, 標準化後的 X 欄位 dict, 平均, 標準差)。"""
    cols = {c: numeric_array(df[c]) for c in [y, *xs]}
    ok = np.ones(len(df), dtype=bool)
    for arr in cols.values():
        ok &= np.isfinite(arr)
    n = int(ok.sum())
    means, sds, z = {}, {}, {}
    for x in xs:
        v = cols[x][ok]
        if n < 3:
            raise ScreenError(f"同時有 Y 與所有 X 資料的列只有 {n} 筆，無法建立模型。")
        sd = float(v.std(ddof=1))
        if not sd > 0:
            raise ScreenError(f"「{x}」在有效資料中全部相同，沒有變化，無法估計它的影響。請從 X 中移除。")
        means[x], sds[x] = float(v.mean()), sd
        z[x] = (v - means[x]) / sd
    return cols[y][ok], z, means, sds, n


def _column(term: Term, z: dict[str, np.ndarray]) -> np.ndarray:
    if term.kind == "main":
        return z[term.names[0]]
    if term.kind == "square":
        sq = z[term.names[0]] ** 2
        return sq - sq.mean()
    return z[term.names[0]] * z[term.names[1]]


def _ols(X: np.ndarray, y: np.ndarray):
    """OLS，回傳 係數、標準誤、殘差平方和、自由度、(XᵀX)⁻¹。"""
    n, p = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    resid = y - X @ beta
    sse = float(resid @ resid)
    df = n - p
    sigma2 = sse / df
    se = np.sqrt(np.diag(xtx_inv) * sigma2)
    return beta, se, sse, df, xtx_inv


def _fit(terms: list[Term], z: dict[str, np.ndarray], y: np.ndarray):
    X = np.column_stack([np.ones(len(y))] + [_column(t, z) for t in terms])
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ScreenError("模型的各項之間完全共線（例如某些 X 是另一些 X 的組合），無法估計。請減少 X 欄位。")
    return X, *_ols(X, y)


def _terms_description(term: Term, estimate: float) -> str:
    if term.kind == "main":
        return "X 增加 1 個標準差時 Y " + ("增加" if estimate > 0 else "減少") + "（其他項在平均時）"
    if term.kind == "square":
        return "開口向上（U 形，兩端翹起）" if estimate > 0 else "開口向下（∩ 形，中間凸起）"
    a, b = term.names
    return f"{a} 變大時，{b} 的效果{'增強' if estimate > 0 else '減弱'}（反之亦然）"


def _model_row(name: str, n_terms: int, sse: float, sst: float, n: int, prev: dict | None) -> dict:
    p_total = n_terms + 1
    df = n - p_total
    r2 = 1 - sse / sst
    row = {"模型": name, "項數": n_terms, "R²": r2, "Adjusted R²": 1 - (1 - r2) * (n - 1) / df, "RMSE": float(np.sqrt(sse / df)), "新增項的 F": float("nan"), "新增項的 P 值": float("nan")}
    if prev is not None and n_terms > prev["n_terms"]:
        extra = n_terms - prev["n_terms"]
        f = ((prev["sse"] - sse) / extra) / (sse / df)
        row["新增項的 F"] = float(f)
        row["新增項的 P 值"] = float(stats.f.sf(f, extra, df))
    return row


def screen(df: pd.DataFrame, schema: dict, y: str, xs: list[str], squares: bool = True, interactions: bool = True, alpha: float = 0.05) -> ScreenResult:
    """建立「主效應 ＋（二次項）＋（交互作用）」模型，列出每一項的檢定結果與逐步加入各類項目的模型比較。"""
    _check(df, schema, y, xs)
    yv, z, means, sds, n = _standardize(df, y, xs)
    terms = build_terms(xs, squares, interactions)
    if n <= len(terms) + EXTRA_ROWS:
        raise ScreenError(f"有效資料只有 {n} 筆，但模型有 {len(terms)} 項；至少需要 {len(terms) + EXTRA_ROWS + 1} 筆。請減少 X 欄位，或取消二次項／交互作用。")
    sst = float(((yv - yv.mean()) ** 2).sum())
    if not sst > 0:
        raise ScreenError(f"「{y}」在有效資料中全部相同，無法分析。")
    X, beta, se, sse, dfr, xtx_inv = _fit(terms, z, yv)
    r2 = 1 - sse / sst
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), dfr)
    rows = []
    for i, term in enumerate(terms, start=1):
        sr2 = float(t[i] ** 2 * (1 - r2) / dfr)  # 該項的獨有貢獻（semipartial R²）：移除該項後 R² 的減少量
        rows.append({
            "項目": term.label, "類型": term.kind_label, "估計值（Y 單位／1 SD）": float(beta[i]), "標準誤": float(se[i]), "t": float(t[i]), "P 值": float(p[i]),
            "ΔR²（獨有貢獻）": sr2, f"顯著（α={alpha:g}）": "是" if p[i] < alpha else "否", "說明": _terms_description(term, float(beta[i])),
        })
    table = pd.DataFrame(rows)
    table = table.reindex(table["t"].abs().sort_values(ascending=False, kind="stable").index).reset_index(drop=True)
    # 逐步加入各類項目的巢狀模型比較
    stages = [("線性（只有主效應）", [t_ for t_ in terms if t_.kind == "main"])]
    if squares:
        stages.append(("＋二次項", [t_ for t_ in terms if t_.kind in ("main", "square")]))
    if interactions:
        stages.append(("＋交互作用" if not squares else "＋二次項＋交互作用", terms))
    model_rows, prev = [], None
    for name, subset in stages:
        _, _, _, sse_s, _, _ = _fit(subset, z, yv)
        model_rows.append(_model_row(name, len(subset), sse_s, sst, n, prev))
        prev = {"n_terms": len(subset), "sse": sse_s}
    notes: list[str] = []
    dropped = len(df) - n
    if dropped:
        notes.append(f"Y 或任何一個 X 缺失的 {dropped} 列不納入（只用 {n} 筆完整資料）。")
    corr = np.corrcoef(X[:, 1:], rowvar=False) if X.shape[1] > 2 else np.array([[1.0]])
    vif = np.diag(np.linalg.inv(corr)) if corr.shape[0] > 1 else np.array([1.0])
    if np.max(vif) >= 10:
        worst = terms[int(np.argmax(vif))].label
        notes.append(f"「{worst}」與其他項高度共線（VIF = {np.max(vif):.1f}），它的估計值與 P 值不穩定；個別項的結論請保守，完整的 VIF 診斷在迴歸分析頁。")
    notes.append("估計值以「X 的 1 個標準差」為單位，可以直接比較各項大小；t 與 P 值不受單位影響。ΔR² 是移除該項後 R² 的減少量。")
    notes.append("同時檢定很多項，會有一些項只是碰巧顯著（假陽性）；請搭配 ΔR² 的大小與工程知識判斷，並用重複實驗或確認實驗驗證。")
    notes.append("若二次項或交互作用顯著，通常也要保留相關的主效應（階層原則）。")
    return ScreenResult(y=y, xs=list(xs), n=n, terms=table, models=pd.DataFrame(model_rows), means=means, sds=sds, r2=float(r2), adj_r2=float(1 - (1 - r2) * (n - 1) / dfr), df_resid=int(dfr), notes=notes)


# ------------------------------------------------------------------ 單一項目的詳細檢視
@dataclass
class QuadraticDetail:
    x: str
    y: str
    n: int
    x_values: np.ndarray
    y_values: np.ndarray
    grid: np.ndarray
    linear_fit: np.ndarray
    quad_fit: np.ndarray
    r2_linear: float
    r2_quad: float
    delta_r2: float
    p_quad: float
    coef_quad: float  # 以原始單位的二次項係數（Y／X²）
    vertex: float | None  # 曲線極值的 X 位置（只有落在資料範圍內才給）
    shape: str


def quadratic_detail(df: pd.DataFrame, schema: dict, y: str, x: str) -> QuadraticDetail:
    """單一 X 的二次項檢視：直線與二次曲線的比較。"""
    _check(df, schema, y, [x])
    yv, z, means, sds, n = _standardize(df, y, [x])
    if n <= 6:
        raise ScreenError(f"有效資料只有 {n} 筆，太少，無法比較直線與曲線。")
    zx = z[x]
    xl, *_ = _fit([Term("main", (x,))], z, yv)
    terms = [Term("main", (x,)), Term("square", (x,))]
    X2, beta2, se2, sse2, df2, _ = _fit(terms, z, yv)
    sst = float(((yv - yv.mean()) ** 2).sum())
    sse1 = float(((yv - xl @ _ols(xl, yv)[0]) ** 2).sum())
    t2 = beta2[2] / se2[2]
    p2 = float(2 * stats.t.sf(abs(t2), df2))
    raw = means[x] + sds[x] * zx
    grid_z = np.linspace(zx.min(), zx.max(), 120)
    sq_mean = float((zx**2).mean())
    lin = _ols(xl, yv)[0]
    linear_fit = lin[0] + lin[1] * grid_z
    quad_fit = beta2[0] + beta2[1] * grid_z + beta2[2] * (grid_z**2 - sq_mean)
    # 原始單位下的二次項係數：Y = … + c·x²，其中 x = mean + sd·z → c = β₂ / sd²
    coef_raw = float(beta2[2] / sds[x] ** 2)
    # 極值：dY/dz = β₁ + 2β₂z = 0
    vertex = None
    if beta2[2] != 0:
        z_star = -beta2[1] / (2 * beta2[2])
        if zx.min() <= z_star <= zx.max():
            vertex = float(means[x] + sds[x] * z_star)
    shape = "開口向上（U 形）" if beta2[2] > 0 else "開口向下（∩ 形）"
    return QuadraticDetail(x=x, y=y, n=n, x_values=raw, y_values=yv, grid=means[x] + sds[x] * grid_z, linear_fit=linear_fit, quad_fit=quad_fit,
                           r2_linear=1 - sse1 / sst, r2_quad=1 - sse2 / sst, delta_r2=(sse1 - sse2) / sst, p_quad=p2, coef_quad=coef_raw, vertex=vertex, shape=shape)


@dataclass
class InteractionDetail:
    xi: str
    xj: str
    y: str
    n: int
    xi_values: np.ndarray
    xj_values: np.ndarray
    y_values: np.ndarray
    levels: list[tuple[str, float]]  # (標籤, xj 的值)
    grid: np.ndarray  # xi 的格點
    lines: list[np.ndarray]  # 每個 xj 水準下的預測線
    slopes: pd.DataFrame
    p_interaction: float
    delta_r2: float
    coef_interaction: float  # 原始單位下的交互作用係數（Y／(Xi·Xj)）


def interaction_detail(df: pd.DataFrame, schema: dict, y: str, xi: str, xj: str) -> InteractionDetail:
    """兩個 X 的交互作用檢視：Xj 在「平均 − 1 SD、平均、平均 + 1 SD」時，Xi 對 Y 的斜率。"""
    if xi == xj:
        raise ScreenError("兩個 X 不能是同一欄。")
    _check(df, schema, y, [xi, xj])
    yv, z, means, sds, n = _standardize(df, y, [xi, xj])
    if n <= 8:
        raise ScreenError(f"有效資料只有 {n} 筆，太少，無法檢視交互作用。")
    terms = [Term("main", (xi,)), Term("main", (xj,)), Term("interaction", (xi, xj))]
    X, beta, se, sse, dfr, xtx_inv = _fit(terms, z, yv)
    sse_add = float(((yv - X[:, :3] @ _ols(X[:, :3], yv)[0]) ** 2).sum())
    sst = float(((yv - yv.mean()) ** 2).sum())
    t_int = beta[3] / se[3]
    p_int = float(2 * stats.t.sf(abs(t_int), dfr))
    sigma2 = sse / dfr
    cov = xtx_inv * sigma2
    rows, lines, levels = [], [], []
    grid_z = np.linspace(z[xi].min(), z[xi].max(), 60)
    for label, zj in (("低（平均 − 1 SD）", -1.0), ("中（平均）", 0.0), ("高（平均 + 1 SD）", 1.0)):
        slope_z = beta[1] + beta[3] * zj  # Zi 的斜率
        var = cov[1, 1] + zj**2 * cov[3, 3] + 2 * zj * cov[1, 3]
        se_s = float(np.sqrt(var))
        t_s = slope_z / se_s
        p_s = float(2 * stats.t.sf(abs(t_s), dfr))
        value = means[xj] + zj * sds[xj]
        levels.append((label, float(value)))
        lines.append(beta[0] + beta[1] * grid_z + beta[2] * zj + beta[3] * grid_z * zj)
        rows.append({f"{xj} 的水準": label, f"{xj} 的值": float(value), f"{xi} 的斜率（Y 每增加 1 單位 {xi}）": float(slope_z / sds[xi]), "標準誤": float(se_s / sds[xi]), "P 值": p_s})
    return InteractionDetail(
        xi=xi, xj=xj, y=y, n=n, xi_values=means[xi] + sds[xi] * z[xi], xj_values=means[xj] + sds[xj] * z[xj], y_values=yv, levels=levels,
        grid=means[xi] + sds[xi] * grid_z, lines=lines, slopes=pd.DataFrame(rows), p_interaction=p_int, delta_r2=(sse_add - sse) / sst,
        coef_interaction=float(beta[3] / (sds[xi] * sds[xj])),
    )


def interpret_terms(result: ScreenResult, alpha: float = 0.05) -> list[str]:
    """用白話整理篩選結果。"""
    t = result.terms
    sig = t[t["P 值"] < alpha]
    lines = [f"共 {len(t)} 項、{result.n} 筆完整資料；模型 R² = {result.r2:.3f}（Adjusted R² = {result.adj_r2:.3f}）。"]
    extra = sig[sig["類型"] != "主效應"]
    if extra.empty:
        lines.append(f"在 α = {alpha:g} 下，沒有二次項或交互作用顯著：目前的資料沒有明顯超出「直線、各自獨立」的證據。")
    else:
        names = "、".join(f"{r['項目']}（ΔR² = {r['ΔR²（獨有貢獻）']:.3f}）" for _, r in extra.head(6).iterrows())
        lines.append(f"顯著的二次項／交互作用：{names}。這些項值得放進正式模型，並以圖形確認形狀。")
        small = extra[extra["ΔR²（獨有貢獻）"] < 0.005]
        if len(small):
            lines.append(f"其中 {'、'.join(small['項目'])} 的獨有貢獻小於 0.5% R²，樣本大時很小的曲度也會顯著；是否值得納入要看工程意義。")
    models = result.models
    if len(models) > 1:
        gain = models["Adjusted R²"].iloc[-1] - models["Adjusted R²"].iloc[0]
        lines.append(f"加入二次項／交互作用後，Adjusted R² 由 {models['Adjusted R²'].iloc[0]:.3f} 變成 {models['Adjusted R²'].iloc[-1]:.3f}（{'+' if gain >= 0 else ''}{gain:.3f}）。")
    lines.append("R² 提高或 P 值顯著，都不代表因果；模型是否適用還要看殘差診斷（迴歸分析頁）。")
    return lines
