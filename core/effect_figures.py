"""類別影響與二次項／交互作用的圖表。只組出 Plotly Figure，不依賴 Streamlit。

配色與版面沿用 core/graph_engine.py（同一組 8 色分類色盤、淺色／深色主題、文字一律用文字色）。
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from scipy import stats

from core import group_effects as ge
from core import term_screening as ts
from core.graph_engine import CATEGORICAL, DIVERGING, FONT, SEQUENTIAL, THEMES, _h, _rgba

NEUTRAL = {"light": "#9a9a9a", "dark": "#7a7a7a"}


def _layout(fig: go.Figure, title: str, mode: str, transparent: bool, height: int, margin: dict | None = None, legend: bool = False) -> None:
    th = THEMES[mode]
    surface = "rgba(0,0,0,0)" if transparent else th["surface"]
    fig.update_layout(
        title=dict(text=title, x=0, xanchor="left", font=dict(size=17, color=th["text"])), font=dict(family=FONT, size=13, color=th["text"]),
        paper_bgcolor=surface, plot_bgcolor=surface, height=height, margin=margin or dict(l=20, r=40, t=70, b=60), showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, font=dict(color=th["text"])), hoverlabel=dict(font=dict(family=FONT)),
    )


def _axes(fig: go.Figure, mode: str, x_title: str | None = None, y_title: str | None = None, grid_x: bool = True, grid_y: bool = True) -> None:
    th = THEMES[mode]
    common = dict(linecolor=th["axis"], tickfont=dict(color=th["text"]), zeroline=False, automargin=True)
    fig.update_xaxes(showgrid=grid_x, gridcolor=th["grid"], title=dict(text=x_title, font=dict(size=13, color=th["muted"])) if x_title else None, **common)
    fig.update_yaxes(showgrid=grid_y, gridcolor=th["grid"], title=dict(text=y_title, font=dict(size=13, color=th["muted"])) if y_title else None, **common)


def effect_size_figure(table, y: str, mode: str = "light", transparent: bool = True) -> go.Figure:
    """各類別欄位對 y 的影響（ω²）橫條圖；虛線是 0.01／0.06／0.14 的參考分級。顯著者用藍色、其餘用灰色。"""
    th = THEMES[mode]
    sig_col = next(c for c in table.columns if c.startswith("顯著"))
    significant = (table[sig_col] == "是").to_numpy()
    values = table["ω²"].fillna(0).to_numpy()
    fig = go.Figure(go.Bar(
        y=table["類別欄位"], x=values, orientation="h",
        marker=dict(color=[CATEGORICAL[mode][0] if s else NEUTRAL[mode] for s in significant], line=dict(width=1, color=th["surface"])),
        text=[f"{v:.3f}（{label}）{'　顯著' if s else ''}" for v, label, s in zip(values, table[next(c for c in table.columns if c.startswith('效果大小'))], significant)],
        textposition="outside", textfont=dict(color=th["text"], size=12), cliponaxis=False,
        customdata=np.column_stack([table["η²"], table["ANOVA P"], table["組數"], table["n"], table["校正 P（Bonferroni）"]]),
        hovertemplate="%{y}<br>ω² = %{x:.3f}<br>η² = %{customdata[0]:.3f}<br>ANOVA P = %{customdata[1]:.3g}<br>校正 P = %{customdata[4]:.3g}<br>組數 %{customdata[2]}，n = %{customdata[3]}<extra></extra>",
    ))
    top = max(0.2, float(values.max()) * 1.35 if len(values) else 0.2)
    for x, label in ((0.01, "小"), (0.06, "中"), (0.14, "大")):
        fig.add_vline(x=x, layer="below", line=dict(color=th["muted"], width=1, dash="dash"), annotation_text=label, annotation_position="top", annotation_font=dict(color=th["muted"], size=11))
    _layout(fig, f"各類別欄位對「{_h(y)}」的影響（ω²，越大表示組別解釋的變異越多）", mode, transparent, int(min(700, max(240, 110 + 46 * len(table)))), margin=dict(l=20, r=120, t=80, b=60))
    _axes(fig, mode, x_title="ω²（虛線：0.01 小、0.06 中、0.14 大的參考分級；藍色＝校正後顯著，灰色＝不顯著）", grid_y=False)
    fig.update_xaxes(range=[0, top])
    fig.update_yaxes(autorange="reversed")
    return fig


def group_figure(effect: ge.GroupEffect, mode: str = "light", transparent: bool = True) -> go.Figure:
    """各組的資料分布（箱形圖＋全部資料點）與平均值（含 95% 信賴區間）；虛線是整體平均。"""
    th = THEMES[mode]
    blue, orange = CATEGORICAL[mode][0], CATEGORICAL[mode][1]
    fig = go.Figure()
    xs, ys = [], []
    for level in effect.levels:
        xs += [level] * len(effect.groups[level])
        ys += list(effect.groups[level])
    fig.add_trace(go.Box(
        x=xs, y=ys, name="各組資料（箱形圖與點）", boxpoints="all", jitter=0.55, pointpos=0, fillcolor=_rgba(blue, 0.14), line=dict(color=blue, width=1.5),
        marker=dict(color=_rgba(blue, 0.5), size=5, line=dict(width=0.5, color=th["surface"])), hoverinfo="y", boxmean=False,
    ))
    table = ge.group_table(effect)
    half = (table["平均 95% CI 上限"] - table["平均 95% CI 下限"]) / 2
    fig.add_trace(go.Scatter(
        x=table["組別"], y=table["平均"], mode="markers", name="平均值與 95% 信賴區間", marker=dict(symbol="diamond", size=11, color=orange, line=dict(width=1.5, color=th["surface"])),
        error_y=dict(type="data", array=half, color=orange, thickness=2, width=7), customdata=np.column_stack([table["n"], table["與整體平均的差"]]),
        hovertemplate="%{x}<br>平均 = %{y:.6g}<br>n = %{customdata[0]}<br>與整體平均的差 = %{customdata[1]:.4g}<extra></extra>",
    ))
    fig.add_hline(y=effect.grand_mean, line=dict(color=th["muted"], width=1, dash="dash"), annotation_text=f"整體平均 {effect.grand_mean:.6g}", annotation_position="top left", annotation_font=dict(color=th["muted"], size=11))
    _layout(fig, f"{_h(effect.y)} 依 {_h(effect.factor)} 分組", mode, transparent, 520, legend=True)
    _axes(fig, mode, x_title=effect.factor, y_title=effect.y, grid_x=False)
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=effect.levels)
    fig.update_yaxes(autorange=True)
    return fig


def cell_mean_figure(result: ge.TwoWayResult, mode: str = "light", transparent: bool = True) -> go.Figure:
    """兩個類別欄位各組合的平均值（格內同時標示筆數）。空白格代表該組合沒有資料。"""
    means = result.means.to_numpy(float)
    counts = result.counts.to_numpy()
    lo, hi = (np.nanmin(means), np.nanmax(means)) if np.isfinite(means).any() else (0, 1)
    fig = go.Figure(go.Heatmap(
        z=means, x=list(result.means.columns), y=list(result.means.index), colorscale=SEQUENTIAL, xgap=2, ygap=2, zmin=lo, zmax=hi,
        colorbar=dict(title=dict(text="平均", font=dict(color=THEMES[mode]["muted"])), thickness=14, tickfont=dict(color=THEMES[mode]["text"])),
        customdata=counts, hovertemplate=f"{_h(result.a)} = %{{y}}<br>{_h(result.b)} = %{{x}}<br>平均 = %{{z:.6g}}<br>n = %{{customdata}}<extra></extra>",
    ))
    span = (hi - lo) or 1.0
    n_rows = len(result.means.index)
    roomy = n_rows <= 6  # 列數少：格內分兩行（平均、n）；列數多：改成單行並縮小列高，避免文字互相重疊
    for i, a in enumerate(result.means.index):
        for j, b in enumerate(result.means.columns):
            value = means[i, j]
            if not np.isfinite(value):
                continue
            dark_cell = (value - lo) / span > 0.55
            fig.add_annotation(x=j, y=i, text=f"{value:.6g}<br>(n={counts[i, j]})" if roomy else f"{value:.6g}（n={counts[i, j]}）",
                                showarrow=False, font=dict(size=12 if roomy else 11, color="#ffffff" if dark_cell else "#191919"))
    _layout(fig, f"{_h(result.y)} 在各「{_h(result.a)} × {_h(result.b)}」組合的平均值", mode, transparent,
            int(min(1100, max(320, 110 + (64 if roomy else 30) * n_rows))))
    _axes(fig, mode, x_title=result.b, y_title=result.a, grid_x=False, grid_y=False)
    fig.update_yaxes(autorange="reversed", type="category")
    fig.update_xaxes(type="category")
    return fig


def term_pareto_figure(result: ts.ScreenResult, alpha: float = 0.05, mode: str = "light", transparent: bool = True) -> go.Figure:
    """效應篩選圖：各項的 |t|（已由大到小排序）；虛線是顯著門檻（雙尾 α）。"""
    th = THEMES[mode]
    table = result.terms
    crit = float(stats.t.ppf(1 - alpha / 2, result.df_resid))
    t_abs = table["t"].abs().to_numpy()
    sig = table["P 值"].to_numpy() < alpha
    fig = go.Figure(go.Bar(
        y=table["項目"], x=t_abs, orientation="h", marker=dict(color=[CATEGORICAL[mode][0] if s else NEUTRAL[mode] for s in sig], line=dict(width=1, color=th["surface"])),
        text=[f"t = {t:+.1f}　{'顯著' if s else ''}" for t, s in zip(table["t"], sig)], textposition="outside", textfont=dict(color=th["text"], size=12), cliponaxis=False,
        customdata=np.column_stack([table["t"], table["P 值"], table["ΔR²（獨有貢獻）"], table["類型"]]),
        hovertemplate="%{y}（%{customdata[3]}）<br>t = %{customdata[0]:.3f}<br>P 值 = %{customdata[1]:.3g}<br>ΔR² = %{customdata[2]:.4f}<extra></extra>",
    ))
    fig.add_vline(x=crit, line=dict(color=th["muted"], width=1, dash="dash"), annotation_text=f"顯著門檻 |t| = {crit:.2f}", annotation_position="top", annotation_font=dict(color=th["muted"], size=11))
    _layout(fig, f"各項對「{_h(result.y)}」的效應篩選（|t|，由大到小）", mode, transparent, int(min(1000, max(300, 110 + 30 * len(table)))), margin=dict(l=20, r=120, t=80, b=60))
    _axes(fig, mode, x_title=f"|t|（藍色＝α = {alpha:g} 下顯著，灰色＝不顯著；正負號請看標籤的 t 值）", grid_y=False)
    fig.update_xaxes(range=[0, max(float(t_abs.max()) * 1.25, crit * 1.4)])
    fig.update_yaxes(autorange="reversed")
    return fig


def quadratic_figure(d: ts.QuadraticDetail, mode: str = "light", transparent: bool = True) -> go.Figure:
    """資料點、直線擬合與二次曲線擬合的比較。"""
    th = THEMES[mode]
    blue, orange = CATEGORICAL[mode][0], CATEGORICAL[mode][1]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d.x_values, y=d.y_values, mode="markers", name="資料", marker=dict(color=_rgba(blue, 0.45), size=7, line=dict(width=0.5, color=th["surface"])),
                             hovertemplate=f"{_h(d.x)} = %{{x:.6g}}<br>{_h(d.y)} = %{{y:.6g}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=d.grid, y=d.linear_fit, mode="lines", name=f"直線（R² = {d.r2_linear:.3f}）", line=dict(color=NEUTRAL[mode], width=2.5, dash="dash"), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=d.grid, y=d.quad_fit, mode="lines", name=f"二次曲線（R² = {d.r2_quad:.3f}）", line=dict(color=orange, width=3), hoverinfo="skip"))
    if d.vertex is not None:
        idx = int(np.argmin(np.abs(d.grid - d.vertex)))
        fig.add_trace(go.Scatter(x=[d.vertex], y=[d.quad_fit[idx]], mode="markers", name=f"曲線極值（{d.x} ≈ {d.vertex:.4g}）", marker=dict(symbol="diamond", size=12, color=orange, line=dict(width=2, color=th["surface"]))))
    _layout(fig, f"{_h(d.y)} 對 {_h(d.x)}：直線與二次曲線", mode, transparent, 480, legend=True)
    _axes(fig, mode, x_title=d.x, y_title=d.y)
    fig.update_yaxes(autorange=True)
    return fig


def interaction_figure(d: ts.InteractionDetail, mode: str = "light", transparent: bool = True) -> go.Figure:
    """依 Xj 的高低把資料分三層，並畫出 Xj = 平均 − 1 SD、平均、平均 + 1 SD 時 Y 對 Xi 的擬合線。線不平行就代表有交互作用。"""
    th = THEMES[mode]
    colors = [CATEGORICAL[mode][0], CATEGORICAL[mode][1], CATEGORICAL[mode][2]]
    symbols = ["circle", "square", "diamond"]
    dashes = ["solid", "dash", "dot"]
    cuts = np.quantile(d.xj_values, [1 / 3, 2 / 3])
    tier = np.digitize(d.xj_values, cuts)  # 0 低、1 中、2 高
    tier_names = [f"{d.xj} 低（最低 1/3）", f"{d.xj} 中（中間 1/3）", f"{d.xj} 高（最高 1/3）"]
    fig = go.Figure()
    for k in range(3):
        mask = tier == k
        fig.add_trace(go.Scatter(x=d.xi_values[mask], y=d.y_values[mask], mode="markers", name=tier_names[k],
                                 marker=dict(color=_rgba(colors[k], 0.5), size=7, symbol=symbols[k], line=dict(width=0.5, color=th["surface"])),
                                 customdata=d.xj_values[mask], hovertemplate=f"{_h(d.xi)} = %{{x:.6g}}<br>{_h(d.y)} = %{{y:.6g}}<br>{_h(d.xj)} = %{{customdata:.6g}}<extra></extra>"))
    for k, ((label, value), line) in enumerate(zip(d.levels, d.lines)):
        fig.add_trace(go.Scatter(x=d.grid, y=line, mode="lines", name=f"擬合線：{d.xj} = {value:.4g}（{label.split('（')[0]}）", line=dict(color=colors[k], width=3, dash=dashes[k]), hoverinfo="skip"))
    _layout(fig, f"{_h(d.y)} 對 {_h(d.xi)}，依 {_h(d.xj)} 的高低", mode, transparent, 540, margin=dict(l=20, r=40, t=110, b=60), legend=True)
    _axes(fig, mode, x_title=d.xi, y_title=d.y)
    fig.update_yaxes(autorange=True)
    return fig
