"""線性迴歸（Regression）：簡單線性、多元線性、多項式（二次、三次）、交互作用。不依賴 Streamlit / Plotly。

模型：Y = β₀ + Σ βⱼ·(Xⱼ − X̄ⱼ) ＋ Σ（高次項）＋ Σ（成對交互作用）＋ ε，用普通最小平方法（OLS）估計。

與 JMP 對齊的約定：
- 有截距時，X 先減去平均值（置中）再做平方、立方與交互作用，所以：
    * 截距 β₀ ＝ 所有 X 都在平均值時 Y 的預測值；
    * 一次項係數 ＝ 在平均值處的斜率（模型有高次項或交互作用時，斜率會隨 X 改變，這個值只在平均處成立）；
    * 置中大幅降低 X 與 X²、X³ 之間的共線性（VIF 才有意義）。
  置中不改變模型的預測，也不改變最高次項與交互作用的係數、t、P。需要拿去直接代入原始數值時，用「原始單位方程式」。
- 沒有截距時不置中（置中後的模型沒有截距就不是同一個模型），R² 以 0 為基準（Σy² 當總變異），不能和有截距的模型的 R² 比較。
- RMSE ＝ √(SSE ÷ (n − p))（誤差自由度，等於 JMP 的 Root Mean Square Error）；MAE ＝ 平均絕對殘差（分母 n）。
- 缺失值：只要 Y 或任何一個 X 缺失（或是 ±Inf），整列排除，並回報排除筆數。
- 交互作用只加「兩個 X 一次項的乘積」（成對交互作用），不加高次項的交互作用。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from core.process_types import numeric_array

MAX_X = 8
MAX_TERMS = 60  # 不含截距
DEGREES = (1, 2, 3)
DEGREE_NAMES = {1: "一次（直線）", 2: "二次", 3: "三次"}
WARN_ROWS_PER_PARAM = 10  # 每個參數至少建議的資料筆數
SUPERSCRIPT = {1: "", 2: "²", 3: "³"}


class RegressionError(Exception):
    """使用者可讀的錯誤訊息。"""


@dataclass(frozen=True)
class ModelSpec:
    y: str
    xs: tuple[str, ...]
    degree: int = 1
    interactions: bool = False
    intercept: bool = True
    alpha: float = 0.05


@dataclass(frozen=True)
class ModelTerm:
    kind: str  # power（一次、二次、三次項）/ interaction
    names: tuple[str, ...]
    power: int = 1

    @property
    def label(self) -> str:
        if self.kind == "interaction":
            return f"{self.names[0]} × {self.names[1]}"
        return f"{self.names[0]}{SUPERSCRIPT[self.power]}"

    @property
    def kind_label(self) -> str:
        if self.kind == "interaction":
            return "交互作用"
        return {1: "一次項", 2: "二次項", 3: "三次項"}[self.power]


def build_terms(xs: tuple[str, ...] | list[str], degree: int, interactions: bool) -> list[ModelTerm]:
    terms = [ModelTerm("power", (x,), k) for x in xs for k in range(1, degree + 1)]
    if interactions:
        terms += [ModelTerm("interaction", pair) for pair in combinations(xs, 2)]
    return terms


def model_name(spec: ModelSpec) -> str:
    k = len(spec.xs)
    if spec.degree > 1:
        name = f"{'二次' if spec.degree == 2 else '三次'}多項式迴歸（Polynomial Regression, degree {spec.degree}）"
    elif k == 1:
        name = "簡單線性迴歸（Simple Linear Regression）"
    else:
        name = "多元線性迴歸（Multiple Linear Regression）"
    if spec.interactions and k >= 2:
        name += "，含交互作用"
    return name


def n_params(spec: ModelSpec) -> int:
    k = len(spec.xs)
    return len(build_terms(spec.xs, spec.degree, spec.interactions)) + (1 if spec.intercept else 0) if k else 0


@dataclass
class RegressionResult:
    spec: ModelSpec
    terms: list[ModelTerm]
    n: int
    p: int  # 參數個數（含截距）
    df_model: int
    df_resid: int
    index: pd.Index  # 參與計算的列的原始索引
    y: np.ndarray
    fitted: np.ndarray
    resid: np.ndarray
    x_raw: dict[str, np.ndarray]  # 各 X 的原始數值（只含參與計算的列）
    means: dict[str, float]
    design: np.ndarray  # 設計矩陣（含截距欄，如果有截距）
    design_names: list[str]
    metrics: dict[str, float]
    coefficients: pd.DataFrame
    anova: pd.DataFrame
    equation: str
    raw_coefficients: pd.DataFrame | None
    raw_equation: str | None
    model: object  # statsmodels RegressionResults（診斷用；以「各欄除以自身長度」的設計矩陣估計，影響值與預測值與原設計矩陣相同）
    n_missing_rows: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return model_name(self.spec)

    @property
    def sig_column(self) -> str:
        return f"顯著（α={self.spec.alpha:g}）"


# ---------------------------------------------------------------------- 檢查與整理資料
def _validate(df: pd.DataFrame, schema: dict, spec: ModelSpec) -> None:
    if spec.y not in df.columns:
        raise RegressionError(f"找不到欄位：{spec.y}")
    if schema[spec.y]["role"] != "Numeric":
        raise RegressionError(f"「{spec.y}」的角色是 {schema[spec.y]['role']}，Y 必須是 Numeric。")
    if not spec.xs:
        raise RegressionError("請至少選擇 1 個 X 欄位。")
    if len(spec.xs) > MAX_X:
        raise RegressionError(f"X 欄位最多 {MAX_X} 個（高次項與交互作用的項數會快速增加）。")
    if len(set(spec.xs)) != len(spec.xs):
        raise RegressionError("X 欄位有重複選取。")
    if spec.y in spec.xs:
        raise RegressionError("Y 不能同時是 X。")
    if spec.degree not in DEGREES:
        raise RegressionError(f"多項式階數只支援 {'、'.join(map(str, DEGREES))}。")
    if not 0 < spec.alpha < 1:
        raise RegressionError("顯著水準 α 必須介於 0 與 1 之間。")
    for name in spec.xs:
        if name not in df.columns:
            raise RegressionError(f"找不到欄位：{name}")
        if schema[name]["role"] != "Numeric":
            raise RegressionError(f"「{name}」的角色是 {schema[name]['role']}，X 必須是 Numeric。類別欄位請看「相關性分析」的「類別對數值的影響」。")
    terms = build_terms(spec.xs, spec.degree, spec.interactions)
    if len(terms) > MAX_TERMS:
        raise RegressionError(f"模型有 {len(terms)} 個項目，超過上限 {MAX_TERMS}。請減少 X 欄位、降低階數或取消交互作用。")


def _term_column(term: ModelTerm, cols: dict[str, np.ndarray]) -> np.ndarray:
    if term.kind == "interaction":
        return cols[term.names[0]] * cols[term.names[1]]
    return cols[term.names[0]] ** term.power


def _fmt(value: float) -> str:
    return f"{value:.4g}"


def _signed(value: float) -> str:
    return f"{'+' if value >= 0 else '−'} {_fmt(abs(value))}"


def _centered_name(name: str, mean: float) -> str:
    return f"({name} − {_fmt(mean)})" if mean >= 0 else f"({name} + {_fmt(abs(mean))})"


def _equation(spec: ModelSpec, terms: list[ModelTerm], coefs: np.ndarray, means: dict[str, float] | None) -> str:
    """方程式文字。means 不為 None 時用置中的寫法 (X − 平均)；None 時用原始單位。"""

    def factor(name: str) -> str:
        return _centered_name(name, means[name]) if means is not None else name

    parts = []
    offset = 0
    if spec.intercept:
        parts.append(_fmt(coefs[0]))
        offset = 1
    for value, term in zip(coefs[offset:], terms):
        if term.kind == "interaction":
            body = f"{factor(term.names[0])}·{factor(term.names[1])}"
        else:
            body = factor(term.names[0]) + SUPERSCRIPT[term.power]
        parts.append(f"{_signed(value)}·{body}" if parts else f"{_fmt(value)}·{body}")
    return f"{spec.y} = " + " ".join(parts)


def _raw_unit_fit(spec: ModelSpec, terms: list[ModelTerm], x_raw: dict[str, np.ndarray], y: np.ndarray, fitted: np.ndarray):
    """用原始（未置中）的 X 重新擬合同一個模型，得到可直接代入原始數值的係數。
    列縮放只為了數值穩定；並用預測值核對它與置中模型是同一個模型，核對不過就不提供（回傳 None）。"""
    columns = [np.ones(len(y))] if spec.intercept else []
    columns += [_term_column(t, x_raw) for t in terms]
    design = np.column_stack(columns)
    scale = np.abs(design).max(axis=0)
    scale[scale == 0] = 1.0
    coef_scaled, *_ = np.linalg.lstsq(design / scale, y, rcond=None)
    coef = coef_scaled / scale
    predicted = design @ coef
    tolerance = 1e-6 * max(float(np.abs(y).max()), 1.0)
    if not np.all(np.isfinite(coef)) or float(np.abs(predicted - fitted).max()) > tolerance:
        return None
    return coef


def scaled_design(design: np.ndarray) -> np.ndarray:
    """各欄除以自己的長度（只改變係數的單位，不改變模型）；診斷計算用，避免尺度差太多造成數值問題。"""
    return design / np.linalg.norm(design, axis=0)


def fit(df: pd.DataFrame, schema: dict, spec: ModelSpec) -> RegressionResult:
    _validate(df, schema, spec)
    terms = build_terms(spec.xs, spec.degree, spec.interactions)
    notes: list[str] = []
    if spec.interactions and len(spec.xs) < 2:
        notes.append("只有 1 個 X，沒有可以加入的交互作用。")

    cols = {c: numeric_array(df[c]) for c in (spec.y, *spec.xs)}
    ok = np.ones(len(df), dtype=bool)
    for arr in cols.values():
        ok &= np.isfinite(arr)
    n = int(ok.sum())
    n_missing_rows = int(len(df) - n)
    p = len(terms) + (1 if spec.intercept else 0)
    if n < p + 1:
        raise RegressionError(f"同時有 Y 與所有 X 資料的列只有 {n} 筆，但模型有 {p} 個參數（含截距），資料筆數必須大於參數個數。請減少 X 欄位或降低階數。")
    y = cols[spec.y][ok]
    x_raw = {x: cols[x][ok] for x in spec.xs}
    for x in spec.xs:
        if not float(x_raw[x].std(ddof=1)) > 0:
            raise RegressionError(f"「{x}」在有效資料中全部相同，沒有變化，無法估計它的影響。請從 X 中移除。")
    if not float(y.std(ddof=1)) > 0:
        raise RegressionError(f"Y（{spec.y}）在有效資料中全部相同，沒有變化，無法建立迴歸模型。")
    means = {x: float(x_raw[x].mean()) for x in spec.xs}
    centered = {x: x_raw[x] - means[x] for x in spec.xs} if spec.intercept else x_raw

    design_names = (["截距"] if spec.intercept else []) + [t.label for t in terms]
    columns = ([np.ones(n)] if spec.intercept else []) + [_term_column(t, centered) for t in terms]
    design = np.column_stack(columns)
    # 各欄先除以自己的長度再估計（數學上完全等價）：X 的數值很大或很小（例如電容 1e-12、功率 1e6）、
    # 或取到 2～3 次方時，各欄的尺度會差到十幾個數量級，不縮放會被誤判為共線或損失精度。
    scales = np.linalg.norm(design, axis=0)
    design_scaled = design / scales
    if np.linalg.matrix_rank(design_scaled) < design.shape[1]:
        raise RegressionError("模型的各項之間完全共線（例如某個 X 是另一些 X 的組合，或兩個 X 完全相同），無法估計。請減少 X 欄位。")

    model = sm.OLS(y, design_scaled).fit()
    fitted = np.asarray(model.fittedvalues, dtype=float)
    resid = y - fitted
    sse = float(resid @ resid)
    df_resid = n - p
    df_model = p - 1 if spec.intercept else p
    if spec.intercept:
        sst = float(((y - y.mean()) ** 2).sum())
    else:
        sst = float(y @ y)
    ssm = sst - sse
    mse = sse / df_resid if df_resid > 0 else float("nan")
    rmse = float(np.sqrt(mse))
    r2 = 1.0 - sse / sst
    adj_r2 = 1.0 - (1.0 - r2) * ((n - 1) if spec.intercept else n) / df_resid if df_resid > 0 else float("nan")
    mae = float(np.abs(resid).mean())
    near_perfect = sse <= 1e-12 * sst
    if near_perfect:
        f_value, f_p = float("inf"), 0.0
        notes.append("模型幾乎完美擬合（殘差接近 0）：標準誤、t 與 P 值在數值上不可靠，通常表示 Y 是由 X 直接算出來的，或資料太少。")
    else:
        f_value = (ssm / df_model) / mse
        f_p = float(stats.f.sf(f_value, df_model, df_resid))

    est = np.asarray(model.params, dtype=float) / scales  # 縮放後的係數換回原本的單位
    se = np.asarray(model.bse, dtype=float) / scales
    with np.errstate(divide="ignore", invalid="ignore"):
        t_values = est / se
    p_values = 2 * stats.t.sf(np.abs(t_values), df_resid)
    half = stats.t.ppf(1 - spec.alpha / 2, df_resid) * se
    sd_y = float(y.std(ddof=1))
    column_sd = design.std(axis=0, ddof=1)
    std_est = est * column_sd / sd_y
    if spec.intercept:
        std_est[0] = np.nan  # 截距沒有標準化估計值
    sig = f"顯著（α={spec.alpha:g}）"
    coefficients = pd.DataFrame({
        "項目": design_names,
        "類型": (["截距"] if spec.intercept else []) + [t.kind_label for t in terms],
        "估計值": est, "標準誤": se, "t": t_values, "P 值": p_values,
        f"{(1 - spec.alpha) * 100:g}% CI 下限": est - half, f"{(1 - spec.alpha) * 100:g}% CI 上限": est + half,
        "標準化估計值": std_est,
        "方向": np.where(est > 0, "＋", np.where(est < 0, "−", "0")),
        sig: np.where(p_values < spec.alpha, "是", "否"),
    })
    anova_rows = [
        ("模型（Model）", ssm, df_model, ssm / df_model, f_value, f_p),
        ("誤差（Error）", sse, df_resid, mse, np.nan, np.nan),
        ("總和（C. Total）" if spec.intercept else "總和（未置中）", sst, n - 1 if spec.intercept else n, np.nan, np.nan, np.nan),
    ]
    anova = pd.DataFrame(anova_rows, columns=["來源", "平方和 SS", "自由度", "均方 MS", "F", "Prob > F"])

    equation = _equation(spec, terms, est, means if spec.intercept else None)
    raw_coef = _raw_unit_fit(spec, terms, x_raw, y, fitted)
    raw_coefficients, raw_equation = None, None
    if raw_coef is not None:
        raw_coefficients = pd.DataFrame({"項目": design_names, "係數（原始單位）": raw_coef})
        raw_equation = _equation(spec, terms, raw_coef, None)
    elif spec.intercept:
        notes.append("原始單位的方程式因數值誤差過大而無法提供（X 的數值範圍與次方相差太大）；請用置中的方程式搭配平均值代入。")

    if n_missing_rows:
        notes.append(f"有 {n_missing_rows} 列因為 Y 或某個 X 缺失（或為 ±Inf）而排除，實際使用 {n} 列。")
    if n < WARN_ROWS_PER_PARAM * p:
        notes.append(f"資料筆數 {n} 對 {p} 個參數偏少（建議每個參數至少約 {WARN_ROWS_PER_PARAM} 筆）：係數估計不穩定，容易過度擬合，R² 會偏樂觀。")
    if df_resid < 5:
        notes.append(f"誤差自由度只有 {df_resid}，t、F 檢定與信賴區間的可信度很低。")
    if not spec.intercept:
        notes.append("模型沒有截距：R² 以 0 為基準（Σy² 當總變異），不能與有截距模型的 R² 比較；殘差平均也不一定為 0。X 不置中。")
    if spec.degree > 1 and spec.intercept:
        notes.append("X 已置中後再取平方、立方：一次項係數是「在平均值處的斜率」；原始單位的方程式見下方。")

    metrics = {
        "n": float(n), "p": float(p), "df_model": float(df_model), "df_resid": float(df_resid),
        "r2": r2, "adj_r2": adj_r2, "rmse": rmse, "mae": mae, "f": f_value, "f_p": f_p,
        "sse": sse, "ssm": ssm, "sst": sst, "mse": mse, "mean_y": float(y.mean()), "sd_y": sd_y,
    }
    return RegressionResult(
        spec=spec, terms=terms, n=n, p=p, df_model=df_model, df_resid=df_resid, index=df.index[ok], y=y, fitted=fitted, resid=resid, x_raw=x_raw,
        means=means, design=design, design_names=design_names, metrics=metrics, coefficients=coefficients, anova=anova, equation=equation,
        raw_coefficients=raw_coefficients, raw_equation=raw_equation, model=model, n_missing_rows=n_missing_rows, notes=notes,
    )


# ---------------------------------------------------------------------- 白話解讀
def _p_text(p: float) -> str:
    return "P < 0.0001" if p < 0.0001 else f"P = {p:.4f}"


def strength_text(r2: float) -> str:
    return "很低" if r2 < 0.1 else "偏低" if r2 < 0.3 else "中等" if r2 < 0.6 else "偏高" if r2 < 0.85 else "很高"


def interpret_model(result: RegressionResult) -> list[str]:
    """逐項白話解讀。只描述資料中的關聯與模型的適用性，不下因果結論。"""
    spec, m = result.spec, result.metrics
    alpha = spec.alpha
    lines = []
    significant_model = m["f_p"] < alpha
    lines.append(
        f"整體模型的 F 檢定 F = {m['f']:.4g}（{_p_text(m['f_p'])}）：" +
        (f"在 α = {alpha:g} 下，至少有一項對 {spec.y} 有顯著的解釋力。" if significant_model else f"在 α = {alpha:g} 下，沒有足夠證據顯示這些項目整體上能解釋 {spec.y} 的變化。")
    )
    base = "（有截距）" if spec.intercept else "（沒有截距，R² 以 0 為基準）"
    lines.append(
        f"R² = {m['r2']:.4f}，Adjusted R² = {m['adj_r2']:.4f}{base}：模型解釋了 {spec.y} 約 {m['r2'] * 100:.1f}% 的變異（{strength_text(m['r2'])}）。"
        "R² 高不代表模型形式正確，也不代表預測可靠；請搭配殘差診斷。"
    )
    ratio = m["rmse"] / m["sd_y"]
    lines.append(
        f"RMSE = {m['rmse']:.4g}（{spec.y} 的單位）：典型的預測誤差；{spec.y} 本身的標準差是 {m['sd_y']:.4g}，RMSE 約為它的 {ratio * 100:.0f}%。"
        f"MAE = {m['mae']:.4g}。這些是用建模資料算的（樣本內），用在新資料時誤差通常會更大。"
    )
    if ratio > 1.0:
        lines.append(
            f"注意：RMSE 比 {spec.y} 的標準差還大，這個模型的預測誤差比「直接用平均值預測」還差。"
            + ("沒有截距時 R² 以 0 為基準，所以即使 R² 很高也可能是這種情況，請勿用它判斷模型好壞；通常應該保留截距。" if not spec.intercept else "請檢查模型設定與資料。")
        )
    table = result.coefficients
    has_higher = any(t.kind == "interaction" or t.power > 1 for t in result.terms)
    sig_col = result.sig_column
    significant_terms, weak_terms = [], []
    for _, row in table.iterrows():
        if row["類型"] == "截距":
            continue
        (significant_terms if row[sig_col] == "是" else weak_terms).append(row)
    for row in significant_terms:
        name, est, kind = row["項目"], row["估計值"], row["類型"]
        stat = f"（估計值 {est:+.4g}，{_p_text(row['P 值'])}）"
        if kind == "一次項":
            slope = "增加" if est > 0 else "減少"
            where = "（在其他項為平均值時的斜率；模型有高次項或交互作用，斜率會隨 X 改變）" if has_higher else "（其他 X 不變時）"
            lines.append(f"{name}{stat}：{name} 每增加 1 個單位，{spec.y} 平均{slope} {abs(est):.4g}{where}。")
        elif kind in ("二次項", "三次項"):
            if kind == "二次項":
                shape = "開口向下（∩ 形，邊際效果遞減或先升後降）" if est < 0 else "開口向上（U 形，邊際效果遞增或先降後升）"
                lines.append(f"{name}{stat}：{name} 與 {spec.y} 的關係有明顯彎曲，{shape}。")
            else:
                lines.append(f"{name}{stat}：{name} 與 {spec.y} 的關係有 S 形的彎曲；三次項容易過度擬合，請確認資料範圍夠寬並看殘差圖。")
        else:
            direction = "同向加強" if est > 0 else "互相削弱"
            lines.append(f"{name}{stat}：兩個 X 的效果{direction}：其中一個越高，另一個對 {spec.y} 的影響就越{'大' if est > 0 else '小'}（斜率隨另一個 X 改變）。")
    if not significant_terms:
        lines.append(f"在 α = {alpha:g} 下，沒有任何項目個別顯著。")
    if weak_terms:
        names = "、".join(r["項目"] for r in weak_terms)
        lines.append(f"不顯著的項目：{names}。不顯著不等於沒有影響（可能是樣本不足或與其他項目共線）；是否移除請同時看共線性（VIF）與殘差診斷，一次只移除一項再重新檢視。")
    lines.append("係數反映的是資料中的關聯與模型的預測關係，不是因果證明：沒放進模型的因素（機台、配方、時間、批次）可能同時影響 X 與 Y。P 值顯著也不代表實際影響夠大，請對照係數的大小與 X 的實際變動範圍。")
    return lines
