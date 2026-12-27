"""迴歸結果與殘差診斷的圖表。只組出 Plotly Figure，不依賴 Streamlit。

配色與版面沿用 core/graph_engine.py：同一組分類色盤、淺色／深色主題、文字一律用文字色。
標記（離群、高槓桿、高影響）同時使用「形狀＋外圈」，不只靠顏色區分。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from statsmodels.nonparametric.smoothers_lowess import lowess

from core.effect_figures import NEUTRAL, _axes, _layout
from core.graph_engine import CATEGORICAL, FONT, MISSING_COLOR, MISSING_GROUP, SYMBOLS, THEMES, GraphError, _h, _rgba, group_labels
from core.regression import RegressionResult
from core.residual_diagnostics import Diagnostics

MAX_GROUP_LEVELS = 8
LOWESS_MAX_N = 3000  # 超過就隨機抽樣後再算平滑線，避免畫圖太慢


# ---------------------------------------------------------------------- 共用
def group_array(result: RegressionResult, df: pd.DataFrame, schema: dict, column: str) -> tuple[np.ndarray, list[str]]:
    """取得參與迴歸的各列在某個欄位上的組別標籤，供殘差圖著色用。"""
    if column not in df.columns:
        raise GraphError(f"找不到欄位：{column}")
    series = df[column].loc[result.index]
    labels, levels = group_labels(series, schema[column]["role"], column, MAX_GROUP_LEVELS, "著色")
    return labels.to_numpy(dtype=object), levels


def _flag_masks(diag: Diagnostics) -> dict[str, np.ndarray]:
    marks = diag.table["標記"].astype(str)
    return {
        "outlier": marks.str.contains("離群").to_numpy(),
        "leverage": marks.str.contains("高槓桿").to_numpy(),
        "cook": marks.str.contains("Cook").to_numpy(),
    }


def _smooth(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """LOWESS 平滑線；資料太少、X 全部相同或失敗時回傳 None。"""
    if len(x) < 10 or np.ptp(x) <= 0:
        return None
    idx = np.arange(len(x))
    if len(x) > LOWESS_MAX_N:
        idx = np.random.default_rng(0).choice(len(x), LOWESS_MAX_N, replace=False)
    try:
        out = lowess(y[idx], x[idx], frac=0.6667, it=2, return_sorted=True)
    except Exception:
        return None
    if not np.isfinite(out).all():
        return None
    return out[:, 0], out[:, 1]


def _point_traces(fig: go.Figure, x: np.ndarray, y: np.ndarray, hover: np.ndarray, hover_template: str, mode: str, groups: tuple[np.ndarray, list[str]] | None,
                  flags: np.ndarray, size: int = 7, row: int | None = None, col: int | None = None, legend_done: set | None = None, name_prefix: str = "") -> None:
    """畫點：沒有分組就是單一顏色；有分組時每組一種顏色＋形狀。標記的點加上外圈。"""
    th = THEMES[mode]
    base_color = CATEGORICAL[mode][0]
    kwargs = dict(row=row, col=col) if row is not None else {}
    legend_done = legend_done if legend_done is not None else set()
    if groups is None:
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="markers", name=name_prefix + "資料點", showlegend=False,
            marker=dict(size=size, color=_rgba(base_color, 0.6), line=dict(width=0.6, color=th["surface"])),
            customdata=hover, hovertemplate=hover_template, cliponaxis=False,
        ), **kwargs)
    else:
        labels, levels = groups
        for i, level in enumerate(levels):
            mask = labels == level
            if not mask.any():
                continue
            color = MISSING_COLOR if level == MISSING_GROUP else CATEGORICAL[mode][i % len(CATEGORICAL[mode])]
            first = level not in legend_done
            legend_done.add(level)
            fig.add_trace(go.Scatter(
                x=x[mask], y=y[mask], mode="markers", name=str(level), legendgroup=str(level), showlegend=first,
                marker=dict(size=size, color=_rgba(color, 0.62), symbol=SYMBOLS[i % len(SYMBOLS)], line=dict(width=0.6, color=th["surface"])),
                customdata=hover[mask], hovertemplate=hover_template, cliponaxis=False,
            ), **kwargs)
    if flags.any():
        fig.add_trace(go.Scatter(
            x=x[flags], y=y[flags], mode="markers", name="被標記的點（離群／高槓桿／高影響）", legendgroup="flagged", showlegend="flagged" not in legend_done,
            marker=dict(size=size + 6, color="rgba(0,0,0,0)", line=dict(width=1.6, color=CATEGORICAL[mode][7])),
            hoverinfo="skip", cliponaxis=False,
        ), **kwargs)
        legend_done.add("flagged")


def _hover_columns(result: RegressionResult, diag: Diagnostics, extra_label: str | None = None, extra: np.ndarray | None = None) -> tuple[np.ndarray, str]:
    t = diag.table
    cols = [t["列索引"].astype(str).to_numpy(), t["實際值"].to_numpy(), t["預測值"].to_numpy(), t["殘差"].to_numpy(), t["外部學生化殘差"].to_numpy(), t["槓桿值"].to_numpy(), t["Cook's D"].to_numpy(), t["標記"].to_numpy()]
    template = ("列索引 %{customdata[0]}<br>實際值 %{customdata[1]:.5g}<br>預測值 %{customdata[2]:.5g}<br>殘差 %{customdata[3]:.5g}<br>"
                "外部學生化殘差 %{customdata[4]:.3f}<br>槓桿值 %{customdata[5]:.3f}<br>Cook's D %{customdata[6]:.3f}<br>%{customdata[7]}")
    if extra is not None:
        cols.append(np.asarray(extra, dtype=object))
        template += f"<br>{_h(extra_label)}：%{{customdata[8]}}"
    return np.column_stack(cols), template + "<extra></extra>"


# ---------------------------------------------------------------------- 實際值 vs 預測值
def actual_vs_predicted_figure(result: RegressionResult, diag: Diagnostics, mode: str = "light", transparent: bool = True, groups: tuple[np.ndarray, list[str]] | None = None, group_name: str | None = None) -> go.Figure:
    th = THEMES[mode]
    fig = go.Figure()
    lo = float(min(result.y.min(), result.fitted.min()))
    hi = float(max(result.y.max(), result.fitted.max()))
    pad = (hi - lo) * 0.04 or 1.0
    fig.add_trace(go.Scatter(x=[lo - pad, hi + pad], y=[lo - pad, hi + pad], mode="lines", name="完美預測（y = x）", line=dict(color=th["muted"], width=1.5, dash="dash"), hoverinfo="skip"))
    flags = np.logical_or.reduce(list(_flag_masks(diag).values()))
    extra = groups[0] if groups is not None else None
    hover, template = _hover_columns(result, diag, group_name, extra)
    _point_traces(fig, result.fitted, result.y, hover, template, mode, groups, flags)
    smooth = _smooth(result.fitted, result.y)
    if smooth is not None:
        fig.add_trace(go.Scatter(x=smooth[0], y=smooth[1], mode="lines", name="LOWESS 平滑線", line=dict(color=CATEGORICAL[mode][1], width=2.2), hoverinfo="skip"))
    m = result.metrics
    _layout(fig, f"實際值 vs 預測值（R² = {m['r2']:.4f}，RMSE = {m['rmse']:.4g}）", mode, transparent, 520, margin=dict(l=20, r=40, t=100, b=60), legend=True)
    _axes(fig, mode, x_title=f"預測值（{_h(result.spec.y)}）", y_title=f"實際值（{_h(result.spec.y)}）")
    fig.update_xaxes(range=[lo - pad, hi + pad])
    fig.update_yaxes(range=[lo - pad, hi + pad])
    return fig


# ---------------------------------------------------------------------- 殘差 vs 預測值
def residual_vs_predicted_figure(result: RegressionResult, diag: Diagnostics, mode: str = "light", transparent: bool = True, groups: tuple[np.ndarray, list[str]] | None = None, group_name: str | None = None) -> go.Figure:
    th = THEMES[mode]
    fig = go.Figure()
    rmse = result.metrics["rmse"]
    fig.add_hline(y=0, line=dict(color=th["muted"], width=1.5), layer="below")
    for k in (-2, 2):
        fig.add_hline(y=k * rmse, line=dict(color=th["muted"], width=1, dash="dot"), layer="below",
                      annotation_text=f"{k:+d}×RMSE", annotation_position="right", annotation_font=dict(color=th["muted"], size=11))
    flags = np.logical_or.reduce(list(_flag_masks(diag).values()))
    extra = groups[0] if groups is not None else None
    hover, template = _hover_columns(result, diag, group_name, extra)
    _point_traces(fig, result.fitted, result.resid, hover, template, mode, groups, flags)
    smooth = _smooth(result.fitted, result.resid)
    if smooth is not None:
        fig.add_trace(go.Scatter(x=smooth[0], y=smooth[1], mode="lines", name="LOWESS 平滑線（應接近 0 的水平線）", line=dict(color=CATEGORICAL[mode][1], width=2.4), hoverinfo="skip"))
    _layout(fig, "殘差 vs 預測值（Residual by Predicted）", mode, transparent, 480, margin=dict(l=20, r=70, t=100, b=60), legend=True)
    _axes(fig, mode, x_title=f"預測值（{_h(result.spec.y)}）", y_title="殘差（實際值 − 預測值）")
    return fig


# ---------------------------------------------------------------------- Normal Q-Q
def qq_figure(result: RegressionResult, diag: Diagnostics, mode: str = "light", transparent: bool = True) -> go.Figure:
    """橫軸：標準常態分位數（位置 (i−0.5)/n）；縱軸：標準化殘差（由小到大）。
    虛線 y = x 是「完全常態」的參考；淺色帶是各點的近似 95% 範圍（逐點，不是整體）。"""
    th = THEMES[mode]
    table = diag.table
    z = table["標準化殘差"].to_numpy()
    order = np.argsort(z)
    z_sorted = z[order]
    n = len(z)
    probs = (np.arange(1, n + 1) - 0.5) / n
    q = stats.norm.ppf(probs)
    se = np.sqrt(probs * (1 - probs) / n) / stats.norm.pdf(q)
    band = 1.96 * se
    fig = go.Figure()
    lim = float(max(abs(q).max(), abs(z_sorted).max())) * 1.05
    fig.add_trace(go.Scatter(x=np.r_[q, q[::-1]], y=np.r_[q + band, (q - band)[::-1]], fill="toself", mode="none", name="近似 95% 範圍（逐點）",
                             fillcolor=_rgba(NEUTRAL[mode], 0.22), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[-lim, lim], y=[-lim, lim], mode="lines", name="完全常態（y = x）", line=dict(color=th["muted"], width=1.5, dash="dash"), hoverinfo="skip"))
    flags = np.logical_or.reduce(list(_flag_masks(diag).values()))[order]
    custom = np.column_stack([table["列索引"].astype(str).to_numpy()[order], table["殘差"].to_numpy()[order], z_sorted])
    fig.add_trace(go.Scatter(
        x=q, y=z_sorted, mode="markers", name="標準化殘差",
        marker=dict(size=7, color=_rgba(CATEGORICAL[mode][0], 0.65), line=dict(width=0.6, color=th["surface"])),
        customdata=custom, hovertemplate="列索引 %{customdata[0]}<br>常態分位數 %{x:.3f}<br>標準化殘差 %{y:.3f}<br>殘差 %{customdata[1]:.5g}<extra></extra>",
    ))
    if flags.any():
        fig.add_trace(go.Scatter(x=q[flags], y=z_sorted[flags], mode="markers", name="被標記的點", marker=dict(size=13, color="rgba(0,0,0,0)", line=dict(width=1.6, color=CATEGORICAL[mode][7])), hoverinfo="skip"))
    p_norm = diag.values["p_norm"]
    p_text = "P < 0.0001" if p_norm < 0.0001 else f"P = {p_norm:.4f}"
    _layout(fig, f"殘差常態機率圖（Normal Q-Q Plot；{diag.tests.iloc[0]['方法'].split('（')[0]} {p_text}）", mode, transparent, 480, margin=dict(l=20, r=40, t=100, b=60), legend=True)
    _axes(fig, mode, x_title="標準常態分位數（理論值）", y_title="標準化殘差（實際值）")
    fig.update_xaxes(range=[-lim, lim])
    fig.update_yaxes(range=[-lim, lim])
    return fig


# ---------------------------------------------------------------------- 殘差直方圖
def _bin_count(n: int, values: np.ndarray) -> int:
    q75, q25 = np.percentile(values, [75, 25])
    iqr = q75 - q25
    if iqr > 0:
        width = 2 * iqr / n ** (1 / 3)
        return int(min(60, max(8, math.ceil(np.ptp(values) / width))))
    return int(min(60, max(8, math.ceil(math.log2(n) + 1))))


def residual_histogram_figure(result: RegressionResult, diag: Diagnostics, mode: str = "light", transparent: bool = True, bins: int | None = None) -> go.Figure:
    th = THEMES[mode]
    resid = result.resid
    n = len(resid)
    k = int(bins) if bins else _bin_count(n, resid)
    counts, edges = np.histogram(resid, bins=k)
    centers, widths = (edges[:-1] + edges[1:]) / 2, np.diff(edges)
    mean, sd = float(resid.mean()), float(resid.std(ddof=1))
    fig = go.Figure(go.Bar(
        x=centers, y=counts, width=widths * 0.96, name="殘差次數",
        marker=dict(color=_rgba(CATEGORICAL[mode][0], 0.55), line=dict(width=1, color=th["surface"])),
        customdata=np.column_stack([edges[:-1], edges[1:]]), hovertemplate="殘差 %{customdata[0]:.4g} ～ %{customdata[1]:.4g}<br>筆數 %{y}<extra></extra>",
    ))
    if sd > 0:
        xs = np.linspace(min(edges[0], mean - 3.5 * sd), max(edges[-1], mean + 3.5 * sd), 200)
        fig.add_trace(go.Scatter(x=xs, y=stats.norm.pdf(xs, mean, sd) * n * float(np.mean(widths)), mode="lines", name="同平均、同標準差的常態曲線", line=dict(color=CATEGORICAL[mode][1], width=2.4), hoverinfo="skip"))
    fig.add_vline(x=0, line=dict(color=th["muted"], width=1.2, dash="dash"), layer="below")
    skew, kurt = diag.values["skew"], diag.values["kurt"]
    sub = f"偏態 G1 = {skew:+.2f}，超額峰度 G2 = {kurt:+.2f}" if np.isfinite(skew) and np.isfinite(kurt) else ""
    _layout(fig, f"殘差直方圖（Residual Histogram）　{sub}", mode, transparent, 440, margin=dict(l=20, r=40, t=100, b=60), legend=True)
    _axes(fig, mode, x_title="殘差", y_title="筆數", grid_x=False)
    return fig


# ---------------------------------------------------------------------- 殘差 vs 各個 X
def residual_vs_x_figure(result: RegressionResult, diag: Diagnostics, mode: str = "light", transparent: bool = True, groups: tuple[np.ndarray, list[str]] | None = None, group_name: str | None = None) -> go.Figure:
    th = THEMES[mode]
    xs = list(result.spec.xs)
    ncols = min(3, len(xs))
    nrows = math.ceil(len(xs) / ncols)
    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=[_h(x) for x in xs], horizontal_spacing=0.07, vertical_spacing=0.16 if nrows > 1 else 0.1)
    flags = np.logical_or.reduce(list(_flag_masks(diag).values()))
    extra = groups[0] if groups is not None else None
    hover, template = _hover_columns(result, diag, group_name, extra)
    legend_done: set = set()
    for i, x in enumerate(xs):
        r, c = i // ncols + 1, i % ncols + 1
        values = result.x_raw[x]
        _point_traces(fig, values, result.resid, hover, template.replace("<extra></extra>", f"<br>{_h(x)}：%{{x:.5g}}<extra></extra>"), mode, groups, flags, size=6, row=r, col=c, legend_done=legend_done)
        smooth = _smooth(values, result.resid)
        if smooth is not None:
            fig.add_trace(go.Scatter(x=smooth[0], y=smooth[1], mode="lines", name="LOWESS 平滑線", legendgroup="smooth", showlegend=i == 0,
                                     line=dict(color=CATEGORICAL[mode][1], width=2.2), hoverinfo="skip"), row=r, col=c)
        fig.add_hline(y=0, line=dict(color=th["muted"], width=1.2), layer="below", row=r, col=c)
    height = int(min(1100, 150 + 330 * nrows))
    _layout(fig, "殘差 vs 各個 X（有彎曲＝這個 X 還有沒被模型抓到的形狀）", mode, transparent, height, margin=dict(l=20, r=30, t=110, b=90), legend=True)
    _axes(fig, mode)
    plot_h = max(100, height - 110 - 90)
    fig.update_layout(legend=dict(y=-60.0 / plot_h, yanchor="top"))  # 圖例放在最下方，避免與標題、子圖標題重疊
    fig.update_yaxes(title=dict(text="殘差", font=dict(size=12, color=th["muted"])), col=1)
    for annotation in fig.layout.annotations:
        annotation.font = dict(size=13, color=th["text"], family=FONT)
    return fig


# ---------------------------------------------------------------------- 影響點圖
def influence_figure(result: RegressionResult, diag: Diagnostics, mode: str = "light", transparent: bool = True) -> go.Figure:
    """橫軸槓桿值、縱軸外部學生化殘差、圓點大小為 Cook's D。右上／右下角的大圓點是對迴歸線影響最大的資料。"""
    th = THEMES[mode]
    t = diag.table
    thr = diag.thresholds
    cooks = t["Cook's D"].to_numpy()
    top = float(cooks.max()) if len(cooks) and np.isfinite(cooks).any() else 0.0
    size = 7 + 30 * np.sqrt(cooks / top) if top > 0 else np.full(len(cooks), 8.0)
    flagged = (t["標記"] != "").to_numpy()
    colors = [CATEGORICAL[mode][7] if f else CATEGORICAL[mode][0] for f in flagged]
    custom = np.column_stack([t["列索引"].astype(str), t["實際值"], t["預測值"], t["殘差"], t["Cook's D"], t["標記"]])
    fig = go.Figure(go.Scatter(
        x=t["槓桿值"], y=t["外部學生化殘差"], mode="markers", name="資料點（圓點大小＝Cook's D）",
        marker=dict(size=size, color=[_rgba(c, 0.55) for c in colors], symbol=["diamond" if f else "circle" for f in flagged], line=dict(width=0.8, color=th["surface"])),
        customdata=custom, hovertemplate="列索引 %{customdata[0]}<br>槓桿值 %{x:.3f}<br>外部學生化殘差 %{y:.3f}<br>Cook's D %{customdata[4]:.3f}<br>實際值 %{customdata[1]:.5g}，預測值 %{customdata[2]:.5g}<br>%{customdata[5]}<extra></extra>",
    ))
    for yv in (-thr["residual"], thr["residual"]):
        fig.add_hline(y=yv, line=dict(color=th["muted"], width=1, dash="dot"), layer="below")
    fig.add_hline(y=0, line=dict(color=th["muted"], width=1), layer="below")
    fig.add_vline(x=thr["leverage"], line=dict(color=th["muted"], width=1, dash="dot"), layer="below",
                  annotation_text=f"槓桿 2p/n = {thr['leverage']:.3f}", annotation_position="top", annotation_font=dict(color=th["muted"], size=11))
    _layout(fig, f"影響點圖（紅色菱形＝被標記；虛線：|殘差| = {thr['residual']:g}、槓桿 = 2p/n；Cook's D 門檻 4/n = {thr['cooks']:.3f}）", mode, transparent, 480, margin=dict(l=20, r=40, t=100, b=60))
    _axes(fig, mode, x_title="槓桿值（X 的組合離其他資料多遠）", y_title="外部學生化殘差")
    fig.update_xaxes(rangemode="tozero")
    return fig


# ---------------------------------------------------------------------- 係數圖
def coefficient_figure(result: RegressionResult, mode: str = "light", transparent: bool = True) -> go.Figure:
    """各項的標準化估計值（點）與其信賴區間（線）。標準化後單位相同，可以比較各項的相對大小；區間不跨過 0＝顯著。"""
    th = THEMES[mode]
    c = result.coefficients
    level = f"{(1 - result.spec.alpha) * 100:g}%"
    lower_col, upper_col = f"{level} CI 下限", f"{level} CI 上限"
    rows = c[c["類型"] != "截距"].reset_index(drop=True)
    names = list(rows["項目"])
    # 標準化因子 = 該欄的標準差 ÷ Y 的標準差（與 fit 中計算標準化估計值的方式相同）
    factors = []
    for name in names:
        j = result.design_names.index(name)
        factors.append(float(result.design[:, j].std(ddof=1)) / result.metrics["sd_y"])
    factors = np.asarray(factors)
    est = rows["標準化估計值"].to_numpy()
    lo = rows[lower_col].to_numpy() * factors
    hi = rows[upper_col].to_numpy() * factors
    sig = (rows[result.sig_column] == "是").to_numpy()
    fig = go.Figure()
    fig.add_vline(x=0, line=dict(color=th["muted"], width=1.5), layer="below")
    custom = np.column_stack([rows["估計值"], rows["P 值"], rows["類型"], lo, hi])
    fig.add_trace(go.Scatter(
        x=est, y=names, mode="markers", name="標準化估計值",
        error_x=dict(type="data", symmetric=False, array=hi - est, arrayminus=est - lo, color=th["muted"], thickness=1.8, width=5),
        marker=dict(size=11, color=[CATEGORICAL[mode][0] if s else NEUTRAL[mode] for s in sig], symbol=["circle" if s else "circle-open" for s in sig], line=dict(width=1.6, color=[CATEGORICAL[mode][0] if s else NEUTRAL[mode] for s in sig])),
        customdata=custom, hovertemplate="%{y}（%{customdata[2]}）<br>標準化估計值 %{x:.3f}<br>估計值（原單位）%{customdata[0]:.5g}<br>P %{customdata[1]:.4g}<extra></extra>",
    ))
    _layout(fig, f"各項的標準化估計值與 {level} 信賴區間（實心藍＝顯著，空心灰＝不顯著）", mode, transparent, int(min(700, max(260, 130 + 44 * len(names)))), margin=dict(l=20, r=40, t=90, b=60))
    _axes(fig, mode, x_title="標準化估計值（係數 × 該項標準差 ÷ Y 的標準差）", grid_y=False)
    fig.update_yaxes(autorange="reversed")
    return fig


# ---------------------------------------------------------------------- 預測
def prediction_profile_figure(result: RegressionResult, swept, x: str, point: dict | None = None, mode: str = "light", transparent: bool = True) -> go.Figure:
    """單一 X 掃描：固定其他 X，看預測值隨 x 的變化。深色帶＝信賴區間（平均會落在哪），淺色帶＝預測區間（下一筆實際量測會落在哪）。
    灰色底的區域是超出建模資料範圍的外插區；菱形是目前輸入的點。"""
    th = THEMES[mode]
    color = CATEGORICAL[mode][0]
    t = swept.table
    xv = t[x].to_numpy(dtype=float)
    ci_lo, ci_hi = (t[c].to_numpy(dtype=float) for c in swept.ci_columns)
    pi_lo, pi_hi = (t[c].to_numpy(dtype=float) for c in swept.pi_columns)
    yhat = t["預測值"].to_numpy(dtype=float)
    lo, hi = float(result.x_raw[x].min()), float(result.x_raw[x].max())
    fig = go.Figure()
    for x0, x1, label in ((xv.min(), lo, "外插"), (hi, xv.max(), "外插")):
        if x1 > x0:
            fig.add_vrect(x0=x0, x1=x1, fillcolor=NEUTRAL[mode], opacity=0.18, line_width=0, layer="below",
                          annotation_text=label, annotation_position="top left", annotation_font=dict(size=12, color=th["muted"]))
    level = swept.level
    fig.add_trace(go.Scatter(x=np.concatenate([xv, xv[::-1]]), y=np.concatenate([pi_hi, pi_lo[::-1]]), fill="toself", fillcolor=_rgba(color, 0.20),
                             line=dict(width=0), name=f"{level} 預測區間（下一筆實際量測）", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=np.concatenate([xv, xv[::-1]]), y=np.concatenate([ci_hi, ci_lo[::-1]]), fill="toself", fillcolor=_rgba(color, 0.34),
                             line=dict(width=0), name=f"{level} 信賴區間（平均值）", hoverinfo="skip"))
    custom = np.column_stack([ci_lo, ci_hi, pi_lo, pi_hi])
    fig.add_trace(go.Scatter(
        x=xv, y=yhat, mode="lines", name="預測值", line=dict(color=color, width=2.2), customdata=custom,
        hovertemplate=f"{x} = %{{x:.5g}}<br>預測值 %{{y:.5g}}<br>信賴區間 %{{customdata[0]:.5g}} ～ %{{customdata[1]:.5g}}<br>預測區間 %{{customdata[2]:.5g}} ～ %{{customdata[3]:.5g}}<extra></extra>",
    ))
    if point is not None and np.isfinite(point.get("x", np.nan)) and np.isfinite(point.get("y", np.nan)):
        fig.add_trace(go.Scatter(
            x=[point["x"]], y=[point["y"]], mode="markers", name="目前輸入的點",
            marker=dict(size=13, symbol="diamond", color=th["surface"], line=dict(width=2.4, color=th["text"])),
            hovertemplate=f"{x} = %{{x:.5g}}<br>預測值 %{{y:.5g}}<extra>目前輸入</extra>",
        ))
    _layout(fig, f"{result.spec.y} 的預測值隨 {x} 變化（其他 X 固定在輸入值）", mode, transparent, 430, margin=dict(l=20, r=40, t=100, b=60), legend=True)
    _axes(fig, mode, x_title=x, y_title=result.spec.y)
    return fig
