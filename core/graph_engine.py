"""圖表產生：Graph Builder 的 10 種圖表，以及 Phase 2 的離群值箱形圖。

- 所有函式只依賴 pandas / numpy / scipy / statsmodels / plotly，不依賴 Streamlit，可單獨測試。
- 設定（spec）是純 dict（見 core/graph_spec.py），可存成 JSON。
- 顏色採固定順序的 8 色分類色盤（淺色／深色各一組）；第 9 種以上不產生新顏色，請改用 Facet 或篩選。
- 平均值、標準差、信賴區間一律用樣本統計量（SD 分母 n−1；CI 用 t 分布）。
- 箱形圖的四分位數採 JMP 的 (n+1)p 定義，與 Phase 2 離群值判定一致。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.api as sm
from plotly.subplots import make_subplots

from core import correlation as corrmod
from core import graph_spec as gs
from core.process_types import numeric_array
from core.stat_utils import clean_zero, format_p, jmp_quantile, mean_sd_ci


def outlier_boxplot(values, mask, lower, upper, name: str, labels=None) -> go.Figure:
    """箱形圖（四分位數用 JMP 定義，鬚線為 1.5×IQR 內最遠的資料點）＋ 全部資料點，離群值標紅。"""
    array = np.asarray(values, dtype="float64")
    valid = np.isfinite(array)
    data = array[valid]
    q1, median, q3 = jmp_quantile(data, [0.25, 0.5, 0.75])
    iqr = q3 - q1
    low_whisker = float(data[data >= q1 - 1.5 * iqr].min())
    high_whisker = float(data[data <= q3 + 1.5 * iqr].max())

    fig = go.Figure()
    fig.add_trace(
        go.Box(
            x=[0], q1=[q1], median=[median], q3=[q3], lowerfence=[low_whisker], upperfence=[high_whisker],
            mean=[float(data.mean())], boxmean=True, name="箱形圖", width=0.5,
            marker_color="#6b7280", line=dict(color="#374151"), fillcolor="rgba(156,163,175,0.25)", hoverinfo="skip",
        )
    )
    jitter = np.random.default_rng(0).uniform(-0.22, 0.22, array.size)
    labels = np.asarray(labels if labels is not None else np.arange(array.size)).astype(str)
    flagged = np.asarray(mask, dtype=bool) & valid
    normal = valid & ~flagged
    for selector, title, color in [(normal, "一般資料", "#4b5563"), (flagged, "離群值", "#dc2626")]:
        fig.add_trace(
            go.Scatter(
                x=jitter[selector], y=array[selector], mode="markers", name=f"{title}（{int(selector.sum())}）",
                marker=dict(color=color, size=7 if title == "離群值" else 5, opacity=0.9 if title == "離群值" else 0.5),
                text=labels[selector], hovertemplate="列索引 %{text}<br>值 %{y:.6g}<extra></extra>",
            )
        )
    for bound, label in [(lower, "下限"), (upper, "上限")]:
        if bound is not None:
            fig.add_hline(y=bound, line=dict(color="#dc2626", dash="dash", width=1),
                          annotation_text=f"{label} {bound:.6g}", annotation_position="top left")
    fig.update_layout(
        title=f"{name} 的箱形圖與離群值", yaxis_title=name, height=460, margin=dict(l=60, r=30, t=60, b=40),
        xaxis=dict(tickvals=[0], ticktext=[name], range=[-0.6, 0.6], zeroline=False),
        legend=dict(orientation="h", y=-0.12),
    )
    return fig


# =====================================================================
# Graph Builder
# =====================================================================
class GraphError(Exception):
    """設定無法繪圖（可直接顯示給使用者）。"""


class GraphIncomplete(GraphError):
    """還沒選完必要的欄位（不算錯誤，只是提示）。"""


@dataclass
class GraphResult:
    fig: go.Figure
    notes: list[str] = field(default_factory=list)
    table: pd.DataFrame | None = None
    table_title: str = ""


FONT = "Microsoft JhengHei, 微軟正黑體, Noto Sans CJK TC, PingFang TC, Arial, sans-serif"
THEMES = {
    "light": {"text": "#191919", "muted": "#666666", "grid": "rgba(0,0,0,0.08)", "axis": "#b8b8b8", "surface": "#ffffff"},
    "dark": {"text": "#efefef", "muted": "#9c9c9c", "grid": "rgba(255,255,255,0.10)", "axis": "#5a5a5a", "surface": "#191919"},
}
# 分類色盤：固定順序（藍、橘、青綠、黃、洋紅、綠、紫、紅），淺色與深色各為同一組色相的對應階層
CATEGORICAL = {
    "light": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
    "dark": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
}
MISSING_GROUP = "(缺失)"
MISSING_COLOR = "#8c8c8c"
SYMBOLS = ["circle", "square", "diamond", "triangle-up", "triangle-down", "pentagon", "hexagon", "star"]  # 與顏色並用的第二種編碼
SEQUENTIAL = [[0.0, "#cce3fd"], [0.2, "#9dc8f7"], [0.4, "#519ced"], [0.6, "#257de0"], [0.8, "#1757ac"], [1.0, "#0e3d7e"]]
DIVERGING = {  # 藍（負）— 灰（0）— 紅（正）
    "light": [[0.0, "#1757ac"], [0.25, "#84b9f3"], [0.5, "#efefef"], [0.75, "#f4908f"], [1.0, "#c93a3b"]],
    "dark": [[0.0, "#5aa6f5"], [0.25, "#1d4f8f"], [0.5, "#383838"], [0.75, "#8f2f31"], [1.0, "#ee6a6b"]],
}


def _rgba(color: str, alpha: float) -> str:
    color = color.lstrip("#")
    r, g, b = (int(color[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _h(text: str) -> str:
    """欄位名稱放進 hovertemplate 前，避免誤觸 Plotly 的 %{...} 語法。"""
    return str(text).replace("%{", "% {").replace("<", "‹").replace(">", "›")


def group_labels(series: pd.Series, role: str, name: str, max_levels: int, what: str) -> tuple[pd.Series, list[str]]:
    """把欄位轉成文字分組標籤（缺失值歸為「(缺失)」），並回傳固定排序的水準清單。"""
    levels = int(series.nunique(dropna=True))
    if levels > max_levels:
        raise GraphError(f"「{name}」有 {levels} 種值，超過{what}上限（{max_levels} 種）。請改選值較少的欄位，或先用「資料前處理」篩選。")
    if role == "Numeric":
        array = numeric_array(series)
        present = np.unique(array[np.isfinite(array)])
        labels = pd.Series([MISSING_GROUP if not np.isfinite(v) else f"{v:g}" for v in array], index=series.index)
        order = [f"{v:g}" for v in present]
    else:
        labels = series.astype(object).where(series.notna(), MISSING_GROUP).astype(str)
        seen = set(labels.unique())
        if isinstance(series.dtype, pd.CategoricalDtype):
            order = [str(c) for c in series.cat.categories if str(c) in seen]
        else:
            order = sorted(seen - {MISSING_GROUP})
    if (labels == MISSING_GROUP).any():
        order = order + [MISSING_GROUP]
    return labels, order


@dataclass
class _Panel:
    index: int
    row: int
    col: int
    label: str | None
    mask: np.ndarray


class _Ctx:
    """一次繪圖所需的狀態：已清理的資料、分組、Facet 版面與圖表物件。"""

    def __init__(self, df: pd.DataFrame, schema: dict, spec: dict, mode: str, transparent: bool):
        self.df, self.schema, self.spec, self.mode, self.transparent = df, schema, spec, mode, transparent
        self.th = THEMES[mode]
        self.chart = spec["chart"]
        roles = gs.SLOT_ROLES[self.chart]
        self.slot = {s: (spec.get(s) or None) for s in ("x", "y", "color", "size", "facet") if s in roles}
        self.cols = list(spec.get("cols") or []) if "cols" in roles else []
        self.notes: list[str] = []
        self.stat_rows: list[dict] = []
        self.table: pd.DataFrame | None = None
        self.table_title = ""
        self.d = df
        self.color_labels: pd.Series | None = None
        self.color_order: list[str] = []
        self.color_index: dict[str, int] = {}
        self.continuous_color = False
        self.facet_labels: pd.Series | None = None
        self.facet_order: list[str] = []
        self.panels: list[_Panel] = []
        self.fig: go.Figure | None = None
        self._seen: set = set()

    # ------------------------------------------------------------ 資料準備
    def prepare(self, need=(), allow_continuous=False, allow_facet=True, max_color=None) -> None:
        need = [c for c in need if c]
        color, facet = self.slot.get("color"), self.slot.get("facet") if allow_facet else None
        if color and allow_continuous and self.schema[color]["role"] == "Numeric":
            if self.df[color].nunique(dropna=True) > gs.MAX_COLOR_GROUPS:
                self.continuous_color = True
                need.append(color)
        keep = np.ones(len(self.df), dtype=bool)
        for column in dict.fromkeys(need):
            if self.schema[column]["role"] == "Numeric":
                keep &= np.isfinite(numeric_array(self.df[column]))
            else:
                keep &= self.df[column].notna().to_numpy()
        dropped = int((~keep).sum())
        if dropped:
            self.notes.append(f"已排除 {dropped:,} 筆在所選欄位含缺失值的資料列。")
        self.d = self.df[keep]
        if self.d.empty:
            raise GraphError("沒有可繪製的資料：所選欄位的有效資料為 0 筆。")

        if color and not self.continuous_color:
            self.color_labels, self.color_order = group_labels(
                self.d[color], self.schema[color]["role"], color, max_color or gs.MAX_COLOR_GROUPS, "顏色分組"
            )
            self.color_index = self._stable_color_index(color)
        if facet:
            self.facet_labels, self.facet_order = group_labels(
                self.d[facet], self.schema[facet]["role"], facet, gs.MAX_FACETS, "Facet 分格"
            )
        self._build_panels()

    def _stable_color_index(self, color: str) -> dict[str, int]:
        """顏色序號跟著分組本身：類別欄位用完整類別清單，資料被篩選掉某組時，其餘組別不換色。"""
        column = self.df[color]
        if isinstance(column.dtype, pd.CategoricalDtype) and len(column.cat.categories) <= gs.MAX_COLOR_GROUPS:
            full_order = [str(c) for c in column.cat.categories]
        elif int(column.nunique(dropna=True)) <= gs.MAX_COLOR_GROUPS:
            _, full_order = group_labels(column, self.schema[color]["role"], color, gs.MAX_COLOR_GROUPS, "顏色分組")
        else:
            full_order = self.color_order
        index = {label: i for i, label in enumerate(full_order)}
        for label in self.color_order:  # 保險：目前資料中有、但完整清單沒有的組別
            index.setdefault(label, len(index))
        return index

    def _build_panels(self) -> None:
        n = len(self.facet_order) if self.facet_labels is not None else 1
        cols = 1 if n == 1 else 2 if n in (2, 4) else 3
        rows = -(-n // cols)
        self.fig = make_subplots(
            rows=rows, cols=cols,
            subplot_titles=self.facet_order if self.facet_labels is not None else None,
            horizontal_spacing=0.07, vertical_spacing=min(0.14, 0.5 / max(rows, 1)),
        )
        self.fig.update_annotations(font=dict(size=13, color=self.th["text"]))
        self.rows, self.ncols = rows, cols
        labels = self.facet_labels.to_numpy() if self.facet_labels is not None else None
        for i in range(n):
            mask = np.ones(len(self.d), dtype=bool) if labels is None else labels == self.facet_order[i]
            self.panels.append(_Panel(i, i // cols + 1, i % cols + 1, None if labels is None else self.facet_order[i], mask))
        for p in self.panels[1:]:  # 各格座標軸範圍連動，方便比較
            self.fig.update_xaxes(matches="x", row=p.row, col=p.col)
            self.fig.update_yaxes(matches="y", row=p.row, col=p.col, showticklabels=p.col == 1)

    def axis_ids(self, p: _Panel) -> tuple[str, str]:
        return ("x" if p.index == 0 else f"x{p.index + 1}"), ("y" if p.index == 0 else f"y{p.index + 1}")

    # ------------------------------------------------------------ 顏色與圖例
    def color_of(self, group: str | None) -> str:
        if group is None:
            return self.spec.get("color_single") or CATEGORICAL[self.mode][0]
        if group == MISSING_GROUP:
            return MISSING_COLOR
        return CATEGORICAL[self.mode][self.color_index.get(group, 0) % len(CATEGORICAL[self.mode])]

    def symbol_of(self, group: str | None) -> str:
        if group is None or group == MISSING_GROUP:
            return "circle"
        return SYMBOLS[self.color_index.get(group, 0) % len(SYMBOLS)]

    def groups(self) -> list[str | None]:
        return self.color_order if self.color_labels is not None else [None]

    def cells(self):
        """逐一走過 (Facet 格, 分組, 該格該組的資料列遮罩)。"""
        labels = self.color_labels.to_numpy() if self.color_labels is not None else None
        for p in self.panels:
            for g in self.groups():
                m = p.mask if g is None else p.mask & (labels == g)
                if m.any():
                    yield p, g, m

    def legend(self, g: str | None, name: str = "") -> dict:
        first = g not in self._seen
        self._seen.add(g)
        multi = self.color_labels is not None and len(self.color_order) >= 2
        return {"name": g if g is not None else name, "legendgroup": g, "showlegend": bool(first and multi and self.spec["show_legend"])}

    def add(self, trace, p: _Panel) -> None:
        self.fig.add_trace(trace, row=p.row, col=p.col)

    def hline(self, p: _Panel, y: float, color: str, dash: str = "dash", width: float = 1.5) -> None:
        xa, ya = self.axis_ids(p)
        self.fig.add_shape(type="line", xref=f"{xa} domain", yref=ya, x0=0, x1=1, y0=y, y1=y, line=dict(color=color, width=width, dash=dash), layer="above")

    def vline(self, p: _Panel, x: float, color: str, dash: str = "dash", width: float = 1.5) -> None:
        xa, ya = self.axis_ids(p)
        self.fig.add_shape(type="line", xref=xa, yref=f"{ya} domain", x0=x, x1=x, y0=0, y1=1, line=dict(color=color, width=width, dash=dash), layer="above")

    def record(self, p: _Panel, g, variable: str, values, category: str = "") -> dict:
        s = mean_sd_ci(values)
        self.stat_rows.append(
            {"分格": p.label or "—", "分組": g or "—", "類別": category or "—", "變數": variable, "n": s["n"],
             "平均值": s["mean"], "標準差": s["sd"], "95% CI 下限": s["low"], "95% CI 上限": s["high"]}
        )
        return s

    def thin(self, sub: pd.DataFrame, limit: int = gs.MAX_POINTS) -> pd.DataFrame:
        if len(sub) <= limit:
            return sub
        note = f"資料點超過 {limit:,} 筆，圖上只畫隨機取樣的 {limit:,} 點；統計值仍以全部資料計算。"
        if note not in self.notes:
            self.notes.append(note)
        return sub.sample(limit, random_state=0)

    def axis_titles(self, x: str | None, y: str | None) -> None:
        x_title = self.spec.get("x_title") or x or ""
        y_title = self.spec.get("y_title") or y or ""
        n = len(self.panels)
        for p in self.panels:
            if p.index + self.ncols >= n:  # 該欄最下面的一格
                self.fig.update_xaxes(title_text=x_title, row=p.row, col=p.col)
            if p.col == 1:
                self.fig.update_yaxes(title_text=y_title, row=p.row, col=p.col)

    def category_axis(self, levels: list[str]) -> None:
        self.fig.update_xaxes(tickmode="array", tickvals=list(range(len(levels))), ticktext=levels, range=[-0.6, len(levels) - 0.4])

    # ------------------------------------------------------------ 收尾
    def auto_title(self) -> str:
        s, x, y = self.slot, self.slot.get("x"), self.slot.get("y")
        base = {
            "scatter": f"{y} vs {x}", "histogram": f"{x} 的分布", "box": f"{y} 的盒鬚圖", "violin": f"{y} 的小提琴圖",
            "line": f"{y} 隨 {x} 的變化", "bar": f"{y or '筆數'} 依 {x}", "regression": f"{y} 對 {x} 的迴歸",
            "residual": f"{y} 對 {x} 迴歸的殘差", "heatmap": f"相關性熱圖（{gs.METHOD_NAMES[self.spec['method']]}）",
            "splom": "散佈矩陣",
        }[self.chart]
        if s.get("color") and self.chart != "heatmap":
            base += f"，依 {s['color']} 分組"
        if s.get("facet"):
            base += f"，依 {s['facet']} 分格"
        return base

    def finish(self, height: int | None = None) -> GraphResult:
        th, spec = self.th, self.spec
        n_series = len(self.color_order) if self.color_labels is not None else 1
        height = height or (500 if len(self.panels) <= 1 else 120 + 330 * self.rows)
        surface = "rgba(0,0,0,0)" if self.transparent else th["surface"]
        self.fig.update_layout(
            title=dict(text=spec.get("title") or self.auto_title(), x=0, xanchor="left", font=dict(size=17, color=th["text"])),
            font=dict(family=FONT, size=13, color=th["text"]),
            paper_bgcolor=surface, plot_bgcolor=surface, height=height,
            margin=dict(l=70, r=30, t=70, b=60), hovermode="closest",
            hoverlabel=dict(font=dict(family=FONT)),
            showlegend=bool(spec["show_legend"] and n_series >= 2),
            legend=dict(title=dict(text=self.slot.get("color") or "", font=dict(color=th["muted"])), font=dict(color=th["text"]), bgcolor="rgba(0,0,0,0)"),
        )
        axis = dict(showgrid=True, gridcolor=th["grid"], zeroline=False, linecolor=th["axis"], ticks="outside", tickcolor=th["axis"],
                    title_font=dict(size=13, color=th["muted"]), tickfont=dict(color=th["text"]))
        self.fig.update_xaxes(**axis)
        self.fig.update_yaxes(**axis)
        # 類別 X 軸（固定範圍）搭配 Facet 的軸連動時，Plotly.js 預設的 Y 軸自動範圍會失效，
        # 退回 −1～4 而讓資料畫在視窗外。凡是沒有手動指定範圍的 Y 軸，一律明確要求自動範圍。
        for yaxis in self.fig.select_yaxes():
            if yaxis.range is None and yaxis.autorange is None:
                yaxis.update(autorange=True)
        table, title = self.table, self.table_title
        if table is None and self.stat_rows:
            table, title = pd.DataFrame(self.stat_rows), "統計摘要（樣本標準差 n−1；信賴區間為 t 分布 95%）"
            for column in ("分格", "分組", "類別"):
                if (table[column] == "—").all():
                    table = table.drop(columns=column)
        return GraphResult(self.fig, self.notes, table, title)


# ---------------------------------------------------------------- 設定檢查
def check_spec(df: pd.DataFrame, schema: dict, spec: dict) -> dict:
    """補齊預設值並檢查欄位槽位。選擇不完整丟 GraphIncomplete，其餘問題丟 GraphError。"""
    spec = {**gs.DEFAULT_SPEC, **{k: v for k, v in spec.items() if k in gs.DEFAULT_SPEC}}
    chart = spec["chart"]
    if chart not in gs.SLOT_ROLES:
        raise GraphError(f"未知的圖表類型：{chart}")
    roles = gs.SLOT_ROLES[chart]
    for slot in gs.REQUIRED[chart]:
        value = spec.get(slot)
        if not value:
            raise GraphIncomplete(f"請選擇「{gs.SLOT_LABELS[slot]}」。")
    for slot, allowed in roles.items():
        value = spec.get(slot)
        for column in (value if slot == "cols" else [value] if value else []):
            if column not in df.columns:
                raise GraphError(f"找不到欄位「{column}」，可能已被資料前處理移除。請重新選擇。")
            role = schema[column]["role"]
            if role not in allowed:
                raise GraphError(f"「{column}」的角色是 {role}，不能放在「{gs.SLOT_LABELS[slot]}」（需要：{'、'.join(allowed)}）。")
    if "cols" in roles:
        low, high = gs.COLS_LIMITS[chart]
        n = len(spec["cols"])
        if n < low:
            raise GraphIncomplete(f"請至少選擇 {low} 個數值欄位。")
        if n > high:
            raise GraphError(f"這種圖最多選 {high} 個欄位（目前 {n} 個）。")
    return spec


def build_figure(df: pd.DataFrame, schema: dict, spec: dict, mode: str = "light", transparent: bool = True) -> GraphResult:
    """依設定建立圖表。mode：light / dark；transparent=False 時背景為實色（匯出 PNG／HTML 用）。"""
    spec = check_spec(df, schema, spec)
    ctx = _Ctx(df, schema, spec, mode if mode in THEMES else "light", transparent)
    return BUILDERS[spec["chart"]](ctx)


# ---------------------------------------------------------------- 共用小工具
def _sizes(values: np.ndarray, base: float, lo: float, hi: float) -> np.ndarray:
    if hi <= lo:
        return np.full(values.shape, base * 1.8)
    return base + base * 3.5 * np.sqrt((values - lo) / (hi - lo))


def _jitter(n: int, width: float, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-width, width, n)


def _scatter_cls(n: int):
    return go.Scattergl if n > gs.GL_THRESHOLD else go.Scatter


def _marker_line(ctx: _Ctx) -> dict:
    return dict(width=1, color=ctx.th["surface"])  # 重疊的點以底色描邊，避免糊成一團


# ---------------------------------------------------------------- 散佈圖
def _scatter(ctx: _Ctx) -> GraphResult:
    s = ctx.spec
    x, y, size, color = ctx.slot["x"], ctx.slot["y"], ctx.slot.get("size"), ctx.slot.get("color")
    ctx.prepare([x, y, size], allow_continuous=True)
    d = ctx.d
    x_numeric = ctx.schema[x]["role"] == "Numeric"
    base = float(s["point_size"])
    if size:
        sv = numeric_array(d[size])
        lo, hi = float(sv.min()), float(sv.max())
        ctx.notes.append(f"點的大小代表「{size}」：{lo:g}（小）～ {hi:g}（大）。")
    if ctx.continuous_color:
        cv = numeric_array(d[color])
        cmin, cmax = float(cv.min()), float(cv.max())
    shown_bar = False
    for p, g, m in ctx.cells():
        sub = d[m]
        drawn = ctx.thin(sub)
        marker = dict(
            size=_sizes(numeric_array(drawn[size]), base, lo, hi) if size else base,
            opacity=float(s["opacity"]), symbol=ctx.symbol_of(g), line=_marker_line(ctx),
            color=ctx.color_of(g),
        )
        if ctx.continuous_color:
            marker.update(color=numeric_array(drawn[color]), colorscale=SEQUENTIAL, cmin=cmin, cmax=cmax, symbol="circle",
                          showscale=not shown_bar, colorbar=dict(title=dict(text=color, font=dict(color=ctx.th["muted"])), thickness=12, len=0.8))
            shown_bar = True
        hover = f"{_h(x)}: %{{x}}<br>{_h(y)}: %{{y}}<br>列索引: %{{customdata[0]}}"
        custom = [drawn.index.to_numpy()]
        if size:
            hover += f"<br>{_h(size)}: %{{customdata[1]:g}}"
            custom.append(numeric_array(drawn[size]))
        if ctx.continuous_color:
            hover += f"<br>{_h(color)}: %{{customdata[{len(custom)}]:g}}"
            custom.append(numeric_array(drawn[color]))
        trace = _scatter_cls(len(drawn))(
            x=drawn[x], y=drawn[y], mode="markers", marker=marker, customdata=np.column_stack(custom),
            hovertemplate=hover + "<extra>%{fullData.name}</extra>", **ctx.legend(g, y),
        )
        ctx.add(trace, p)
        yv = numeric_array(sub[y])
        sy = ctx.record(p, g, y, yv) if (s["show_mean"] or s["show_sd"]) else None
        if sy is not None:
            sx = ctx.record(p, g, x, numeric_array(sub[x])) if x_numeric else {"mean": float("nan"), "sd": float("nan")}
            x_mean = sx["mean"] if x_numeric else sub[x].mean()
            ctx.add(
                go.Scatter(
                    x=[x_mean], y=[sy["mean"]], mode="markers", showlegend=False, legendgroup=g,
                    marker=dict(symbol="diamond", size=base * 2.0, color=ctx.color_of(g), line=dict(width=2, color=ctx.th["text"])),
                    error_y=dict(type="data", array=[sy["sd"] if s["show_sd"] else 0], visible=bool(s["show_sd"]), color=ctx.color_of(g), thickness=2, width=5),
                    error_x=dict(type="data", array=[sx["sd"] if s["show_sd"] else 0], visible=bool(s["show_sd"] and x_numeric), color=ctx.color_of(g), thickness=2, width=5),
                    hovertemplate=f"平均值：({_h(x)} %{{x:.4g}}, {_h(y)} %{{y:.4g}})" + ("<br>誤差線 ±1 SD" if s["show_sd"] else "") + "<extra>%{fullData.name}</extra>",
                    name=f"{g or ''} 平均值",
                ),
                p,
            )
    ctx.axis_titles(x, y)
    if s["show_mean"] or s["show_sd"]:
        ctx.notes.append("◆ 為各組的平均值" + ("，誤差線為 ±1 個樣本標準差。" if s["show_sd"] else "。"))
    return ctx.finish()


# ---------------------------------------------------------------- 直方圖
def histogram_counts(values: np.ndarray, edges: np.ndarray, norm: str) -> np.ndarray:
    counts, _ = np.histogram(values, bins=edges)
    widths = np.diff(edges)
    if norm == "percent":
        return counts / max(len(values), 1) * 100
    if norm == "density":
        return counts / (max(len(values), 1) * widths)
    return counts.astype(float)


def _bin_edges(values: np.ndarray, bins: int) -> np.ndarray:
    low, high = float(values.min()), float(values.max())
    if high == low:
        return np.array([low - 0.5, high + 0.5])
    if bins and bins > 0:
        return np.linspace(low, high, int(bins) + 1)
    edges = np.histogram_bin_edges(values, bins="auto")
    return edges if len(edges) <= 101 else np.linspace(low, high, 101)


def _histogram(ctx: _Ctx) -> GraphResult:
    s, x = ctx.spec, ctx.slot["x"]
    ctx.prepare([x])
    d = ctx.d
    values = numeric_array(d[x])
    edges = _bin_edges(values, int(s["bins"]))
    centers, widths = (edges[:-1] + edges[1:]) / 2, np.diff(edges)
    overlay = s["barmode"] == "overlay" and ctx.color_labels is not None
    ymax = {p.index: 0.0 for p in ctx.panels}
    for p, g, m in ctx.cells():
        v = values[m]
        y = histogram_counts(v, edges, s["histnorm"])
        counts = np.histogram(v, bins=edges)[0]
        ymax[p.index] = max(ymax[p.index], float(y.max()))
        color = ctx.color_of(g)
        ctx.add(
            go.Bar(
                x=centers, y=y, width=widths, marker=dict(color=color, opacity=min(float(s["opacity"]), 0.7) if overlay else float(s["opacity"]),
                                                          line=dict(width=1, color=ctx.th["surface"])),
                customdata=np.column_stack([edges[:-1], edges[1:], counts]),
                hovertemplate=f"{_h(x)}: %{{customdata[0]:.4g}} ～ %{{customdata[1]:.4g}}<br>筆數: %{{customdata[2]}}<br>"
                              + f"{gs.HISTNORM_NAMES[s['histnorm']]}: %{{y:.4g}}<extra>%{{fullData.name}}</extra>",
                **ctx.legend(g, x),
            ),
            p,
        )
        if s["show_mean"] or s["show_sd"]:
            st = ctx.record(p, g, x, v)
            line_color = color
            if s["show_mean"]:
                ctx.vline(p, st["mean"], line_color, "dash", 2)
            if s["show_sd"] and st["n"] > 1:
                for k in (-1, 1):
                    ctx.vline(p, st["mean"] + k * st["sd"], line_color, "dot", 1.5)
    ctx.fig.update_layout(barmode="overlay" if overlay or ctx.color_labels is None else "stack", bargap=0)
    ctx.axis_titles(x, gs.HISTNORM_NAMES[s["histnorm"]])
    if s["show_mean"] or s["show_sd"]:
        ctx.notes.append("虛線為平均值" + ("，點線為平均值 ±1 個樣本標準差。" if s["show_sd"] else "。"))
    ctx.notes.append(f"共 {len(edges) - 1} 個區間，所有分格與分組使用相同的區間邊界。")
    return ctx.finish()


# ---------------------------------------------------------------- 類別軸共用（盒鬚、小提琴、長條）
def _category_axis_setup(ctx: _Ctx):
    """回傳 (各資料列的 X 類別標籤, X 水準清單, 位置函式, 單一分組寬度)。"""
    x, color = ctx.slot.get("x"), ctx.slot.get("color")
    if x:
        labels, order = group_labels(ctx.d[x], ctx.schema[x]["role"], x, gs.MAX_X_LEVELS, "X 軸類別")
    elif color:
        labels, order = ctx.color_labels, ctx.color_order
    else:
        labels, order = pd.Series([""] * len(ctx.d), index=ctx.d.index), [""]
    dodge = bool(color and x and color != x and ctx.color_labels is not None)
    groups = len(ctx.color_order) if dodge else 1
    width = 0.8 / groups
    index = {lv: i for i, lv in enumerate(order)}
    gindex = {g: i for i, g in enumerate(ctx.color_order)}

    def position(level: str, group: str | None) -> float:
        offset = (gindex[group] - (groups - 1) / 2) * width if dodge and group is not None else 0.0
        return index[level] + offset

    return labels, order, position, width


def box_stats(values: np.ndarray) -> dict:
    """盒鬚圖統計量：JMP 四分位數；鬚線到 1.5×IQR 內最遠的資料點，其餘為離群點。"""
    v = np.asarray(values, dtype="float64")
    v = v[np.isfinite(v)]
    q1, median, q3 = jmp_quantile(v, [0.25, 0.5, 0.75])
    iqr = q3 - q1
    low = float(v[v >= q1 - 1.5 * iqr].min())
    high = float(v[v <= q3 + 1.5 * iqr].max())
    return {"q1": float(q1), "median": float(median), "q3": float(q3), "low": low, "high": high,
            "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if v.size > 1 else float("nan"), "n": int(v.size)}


def _box(ctx: _Ctx) -> GraphResult:
    s, y = ctx.spec, ctx.slot["y"]
    ctx.prepare([y])
    d = ctx.d
    xl, order, position, width = _category_axis_setup(ctx)
    xl_arr, yv = xl.to_numpy(), numeric_array(d[y])
    for p, g, m in ctx.cells():
        pos, rows = [], {k: [] for k in ("q1", "median", "q3", "low", "high", "mean", "sd")}
        pts_x, pts_y, pts_i = [], [], []
        for level in order:
            sel = m & (xl_arr == level)
            if not sel.any():
                continue
            st = box_stats(yv[sel])
            pos.append(position(level, g))
            for k in rows:
                rows[k].append(st[k])
            ctx.record(p, g, y, yv[sel], level)
            if s["points"] != "none":
                vals, idx = yv[sel], d.index.to_numpy()[sel]
                keep = np.ones(vals.size, bool) if s["points"] == "all" else (vals < st["low"]) | (vals > st["high"])
                pts_x.append(position(level, g) + _jitter(int(keep.sum()), width * 0.3, len(pts_x)))
                pts_y.append(vals[keep])
                pts_i.append(idx[keep])
        color = ctx.color_of(g)
        ctx.add(
            go.Box(
                x=pos, q1=rows["q1"], median=rows["median"], q3=rows["q3"], lowerfence=rows["low"], upperfence=rows["high"],
                mean=rows["mean"], sd=rows["sd"], boxmean="sd" if s["show_sd"] else bool(s["show_mean"]), width=width * 0.78,
                marker=dict(color=color), line=dict(color=color, width=1.8), fillcolor=_rgba(color, 0.22), **ctx.legend(g, y),
            ),
            p,
        )
        if pts_x and sum(map(len, pts_x)):
            ctx.add(
                go.Scatter(
                    x=np.concatenate(pts_x), y=np.concatenate(pts_y), mode="markers", showlegend=False, legendgroup=g,
                    marker=dict(color=color, size=5 if s["points"] == "all" else 7, opacity=0.5 if s["points"] == "all" else 0.95, line=dict(width=1, color=ctx.th["surface"])),
                    customdata=np.concatenate(pts_i), hovertemplate=f"{_h(y)}: %{{y:.5g}}<br>列索引: %{{customdata}}<extra>%{{fullData.name}}</extra>", name=g or y,
                ),
                p,
            )
    ctx.category_axis(order)
    ctx.axis_titles(ctx.slot.get("x") or (ctx.slot.get("color") if ctx.color_labels is not None else ""), y)
    ctx.notes.append("盒鬚圖四分位數採 JMP 定義 (n+1)p；鬚線為 1.5×IQR 內最遠的資料點。")
    if s["show_mean"] or s["show_sd"]:
        ctx.notes.append("虛線為平均值" + ("，菱形範圍為平均值 ±1 個樣本標準差。" if s["show_sd"] else "。"))
    return ctx.finish()


def _violin(ctx: _Ctx) -> GraphResult:
    s, y = ctx.spec, ctx.slot["y"]
    ctx.prepare([y])
    d = ctx.d
    xl, order, position, width = _category_axis_setup(ctx)
    xl_arr, yv, index = xl.to_numpy(), numeric_array(d[y]), d.index.to_numpy()
    skipped = 0
    for p, g, m in ctx.cells():
        xs, ys, idx = [], [], []
        for level in order:
            sel = m & (xl_arr == level)
            if sel.sum() < 2:
                skipped += int(sel.sum() > 0)
                continue
            xs.append(np.full(int(sel.sum()), position(level, g)))
            ys.append(yv[sel])
            idx.append(index[sel])
            ctx.record(p, g, y, yv[sel], level)
        if not xs:
            continue
        color = ctx.color_of(g)
        ctx.add(
            go.Violin(
                x=np.concatenate(xs), y=np.concatenate(ys), width=width * 0.9, spanmode="hard", scalemode="width",
                points=False if s["points"] == "none" else "all" if s["points"] == "all" else "outliers",
                pointpos=0, jitter=0.35, box=dict(visible=bool(s["show_box"]), width=0.25, fillcolor=ctx.th["surface"], line=dict(color=ctx.th["text"], width=1.2)),
                meanline=dict(visible=bool(s["show_mean"]), color=ctx.th["text"], width=2),
                line=dict(color=color, width=1.5), fillcolor=_rgba(color, 0.28), marker=dict(color=color, size=4, opacity=0.6),
                customdata=np.concatenate(idx), hovertemplate=f"{_h(y)}: %{{y:.5g}}<br>列索引: %{{customdata}}<extra>%{{fullData.name}}</extra>",
                **ctx.legend(g, y),
            ),
            p,
        )
    if skipped:
        ctx.notes.append(f"有 {skipped} 個類別只有 1 筆資料，無法估計分布而略過。")
    ctx.category_axis(order)
    ctx.axis_titles(ctx.slot.get("x") or (ctx.slot.get("color") if ctx.color_labels is not None else ""), y)
    ctx.notes.append("小提琴圖為核密度估計（寬度＝相對密度，範圍限於資料最小～最大值）。")
    return ctx.finish()


# ---------------------------------------------------------------- 長條圖與折線圖
def aggregate(values: np.ndarray, how: str) -> float:
    v = values[np.isfinite(values)]
    if how == "count":
        return float(v.size)
    if v.size == 0:
        return float("nan")
    return float({"mean": v.mean, "median": lambda: np.median(v), "sum": v.sum}[how]())


def _bar(ctx: _Ctx) -> GraphResult:
    s, x, y = ctx.spec, ctx.slot["x"], ctx.slot.get("y")
    ctx.prepare([y])
    d = ctx.d
    how = s["agg"] if y and s["agg"] in ("mean", "median", "sum", "count") else ("count" if not y else "mean")
    if not y and s["agg"] != "count":
        ctx.notes.append("未選 Y 軸，改為計算各類別的筆數。")
    xl, order, position, width = _category_axis_setup(ctx)
    xl_arr = xl.to_numpy()
    yv = numeric_array(d[y]) if y else np.ones(len(d))
    for p, g, m in ctx.cells():
        pos, val, err, cnt = [], [], [], []
        for level in order:
            sel = m & (xl_arr == level)
            if not sel.any():
                continue
            values = yv[sel]
            pos.append(position(level, g))
            val.append(aggregate(values, how))
            st = mean_sd_ci(values) if y else None
            if y:
                ctx.record(p, g, y, values, level)
            half = 0.0
            if st is not None and how == "mean":
                half = st["sd"] if s["show_sd"] else st["half"] if s["show_ci"] else 0.0
            err.append(0.0 if not np.isfinite(half) else half)
            cnt.append(int(sel.sum()))
        color = ctx.color_of(g)
        show_err = bool(y and how == "mean" and (s["show_sd"] or s["show_ci"]))
        ctx.add(
            go.Bar(
                x=pos, y=val, width=width * 0.82, customdata=np.column_stack([cnt]), marker=dict(color=color, opacity=float(s["opacity"]) if s["opacity"] > 0.85 else 0.9, line=dict(width=1, color=ctx.th["surface"])),
                error_y=dict(type="data", array=err, visible=show_err, color=ctx.th["muted"], thickness=1.5, width=4),
                hovertemplate=f"{gs.AGG_NAMES[how]}: %{{y:.5g}}<br>筆數: %{{customdata[0]}}<extra>%{{fullData.name}}</extra>", **ctx.legend(g, y or "筆數"),
            ),
            p,
        )
    if (s["show_sd"] or s["show_ci"]) and how != "mean":
        ctx.notes.append("誤差線只適用於「平均值」彙總。")
    elif s["show_sd"] or s["show_ci"]:
        ctx.notes.append("誤差線為 ±1 個樣本標準差。" if s["show_sd"] else "誤差線為平均值的 95% 信賴區間（t 分布）。")
    ctx.fig.update_layout(barmode="overlay")
    ctx.category_axis(order)
    if not s["y_from_zero"] and how != "count":
        tops = [t.y[i] + (t.error_y.array[i] if t.error_y.visible else 0) for t in ctx.fig.data for i in range(len(t.y))]
        bottoms = [t.y[i] - (t.error_y.array[i] if t.error_y.visible else 0) for t in ctx.fig.data for i in range(len(t.y))]
        finite = [v for v in tops + bottoms if np.isfinite(v)]
        if finite:
            pad = (max(finite) - min(finite)) * 0.15 or abs(max(finite)) * 0.05 or 1.0
            ctx.fig.update_yaxes(range=[min(finite) - pad, max(finite) + pad])
            ctx.notes.append("⚠ Y 軸沒有從 0 開始，長條的長度不再與數值成正比，只適合比較組間差異。")
    ctx.axis_titles(x, f"{y or '筆數'}（{gs.AGG_NAMES[how]}）" if y else "筆數")
    return ctx.finish()


def _line(ctx: _Ctx) -> GraphResult:
    s, x, y = ctx.spec, ctx.slot["x"], ctx.slot["y"]
    ctx.prepare([x, y])
    d = ctx.d
    role = ctx.schema[x]["role"]
    categorical = role in ("Categorical", "Identifier")
    if categorical:
        xl, order, position, _ = _category_axis_setup(ctx)
        xkey = xl.map({lv: i for i, lv in enumerate(order)}).to_numpy()
    else:
        xkey = d[x].to_numpy()
    yv = numeric_array(d[y])
    how = s["agg"] if s["agg"] in ("mean", "median") else "none"
    bands = bool(s["show_sd"] or s["show_ci"]) and how == "mean"
    if (s["show_sd"] or s["show_ci"]) and not bands:
        ctx.notes.append("標準差／信賴區間帶只適用於「平均值」彙總。")
    for p, g, m in ctx.cells():
        frame = pd.DataFrame({"x": xkey[m], "y": yv[m]})
        if how == "none":
            grouped = frame.sort_values("x", kind="stable")
            xs, ys = grouped["x"].to_numpy(), grouped["y"].to_numpy()
            lows = highs = None
        else:
            rows = []
            for value, part in frame.groupby("x", sort=True):
                st = mean_sd_ci(part["y"].to_numpy())
                center = st["mean"] if how == "mean" else float(np.median(part["y"]))
                half = st["sd"] if s["show_sd"] else st["half"]
                rows.append((value, center, center - half, center + half, st["n"]))
            xs = np.array([r[0] for r in rows])
            ys = np.array([r[1] for r in rows], dtype=float)
            lows = np.array([r[2] for r in rows], dtype=float)
            highs = np.array([r[3] for r in rows], dtype=float)
        color = ctx.color_of(g)
        if categorical:
            xs = np.asarray(xs, dtype=float)
        ctx.add(
            go.Scatter(
                x=xs, y=ys, mode="lines+markers" if s["markers"] else "lines", line=dict(color=color, width=2),
                marker=dict(size=max(float(s["point_size"]) - 1, 4), color=color, line=dict(width=1.5, color=ctx.th["surface"])),
                hovertemplate=f"{_h(y)}: %{{y:.5g}}<extra>%{{fullData.name}}</extra>", **ctx.legend(g, y),
            ),
            p,
        )
        if bands and lows is not None:
            ok = np.isfinite(lows) & np.isfinite(highs)
            if ok.sum() >= 2:
                ctx.add(
                    go.Scatter(
                        x=np.concatenate([xs[ok], xs[ok][::-1]]) if not categorical else np.concatenate([xs[ok], xs[ok][::-1]]),
                        y=np.concatenate([highs[ok], lows[ok][::-1]]), fill="toself", fillcolor=_rgba(color, 0.16),
                        line=dict(width=0), hoverinfo="skip", showlegend=False, legendgroup=g, name=g or y,
                    ),
                    p,
                )
            else:
                ctx.notes.append("各 X 位置的資料不足 2 筆，無法畫出標準差／信賴區間帶。")
        if s["show_mean"]:
            st = ctx.record(p, g, y, yv[m])
            ctx.hline(p, st["mean"], color, "dash", 1.5)
    if categorical:
        ctx.category_axis(order)
    ctx.axis_titles(x, y if how == "none" else f"{y}（{gs.AGG_NAMES[how]}）")
    if bands:
        ctx.notes.append("色帶為平均值 ±1 個樣本標準差。" if s["show_sd"] else "色帶為平均值的 95% 信賴區間（t 分布）。")
    if s["show_mean"]:
        ctx.notes.append("水平虛線為各組 Y 的整體平均值。")
    return ctx.finish()


# ---------------------------------------------------------------- 迴歸與殘差
def fit_poly(x: np.ndarray, y: np.ndarray, degree: int) -> dict:
    """以普通最小平方法擬合多項式（先標準化 x 以維持數值穩定）。

    回傳係數（以 (x−x̄) 為變數的原始單位）、R²、Adjusted R²、RMSE（分母 n−p，同 JMP）、殘差，
    以及可算信賴／預測區間的 predict()。
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n, p = x.size, degree + 1
    if n < p + 1:
        raise GraphError(f"資料只有 {n} 筆，不足以擬合 {degree} 次模型（至少需要 {p + 1} 筆）。")
    xbar, sx = float(x.mean()), float(x.std(ddof=1))
    if sx == 0:
        raise GraphError("X 的值全部相同，無法擬合。")
    design = lambda v: np.vander((np.asarray(v, dtype=float) - xbar) / sx, p, increasing=True)  # noqa: E731
    result = sm.OLS(y, design(x)).fit()
    z_coef = np.asarray(result.params)
    centered = z_coef / sx ** np.arange(p)  # y = c0 + c1(x−x̄) + c2(x−x̄)² + …
    fitted = np.asarray(result.fittedvalues)

    def predict(values, alpha: float = 0.05):
        frame = result.get_prediction(design(values)).summary_frame(alpha=alpha)
        return (frame["mean"].to_numpy(), frame["mean_ci_lower"].to_numpy(), frame["mean_ci_upper"].to_numpy(),
                frame["obs_ci_lower"].to_numpy(), frame["obs_ci_upper"].to_numpy())

    return {
        "n": n, "degree": degree, "xbar": xbar, "coef_centered": centered, "r2": float(result.rsquared),
        "adj_r2": float(result.rsquared_adj), "rmse": float(np.sqrt(result.mse_resid)), "fitted": fitted,
        "residuals": y - fitted, "p_values": np.asarray(result.pvalues), "predict": predict,
        "intercept_raw": float(centered[0] - (centered[1] * xbar if degree == 1 else 0.0)),
        "slope_raw": float(centered[1]) if degree == 1 else float("nan"),
    }


def equation_text(fit: dict, x: str, y: str) -> str:
    if fit["degree"] == 1:
        b0, b1 = fit["intercept_raw"], fit["slope_raw"]
        return f"{y} = {b0:.4g} {'+' if b1 >= 0 else '−'} {abs(b1):.4g}·{x}"
    sup = {1: "", 2: "²", 3: "³"}
    text = f"{y} = {fit['coef_centered'][0]:.4g}"
    for k in range(1, fit["degree"] + 1):
        c = fit["coef_centered"][k]
        text += f" {'+' if c >= 0 else '−'} {abs(c):.4g}·(x−{fit['xbar']:.4g}){sup[k]}"
    return text


def _fits_for_cells(ctx: _Ctx):
    """對每個 (格, 組) 擬合；資料不足的略過並記錄。"""
    d, x, y, degree = ctx.d, ctx.slot["x"], ctx.slot["y"], int(ctx.spec["degree"])
    xv, yv = numeric_array(d[x]), numeric_array(d[y])
    for p, g, m in ctx.cells():
        try:
            yield p, g, m, fit_poly(xv[m], yv[m], degree)
        except GraphError as exc:
            ctx.notes.append(f"{p.label + ' / ' if p.label else ''}{g + '：' if g else ''}{exc}")
            yield p, g, m, None


def _regression(ctx: _Ctx) -> GraphResult:
    s, x, y = ctx.spec, ctx.slot["x"], ctx.slot["y"]
    ctx.prepare([x, y])
    d = ctx.d
    xv, yv = numeric_array(d[x]), numeric_array(d[y])
    base = float(s["point_size"])
    rows = []
    for p, g, m, fit in _fits_for_cells(ctx):
        color = ctx.color_of(g)
        drawn = ctx.thin(d[m])
        ctx.add(
            _scatter_cls(len(drawn))(
                x=drawn[x], y=drawn[y], mode="markers", marker=dict(size=base, color=color, opacity=float(s["opacity"]) * 0.75, symbol=ctx.symbol_of(g), line=_marker_line(ctx)),
                customdata=drawn.index.to_numpy(), hovertemplate=f"{_h(x)}: %{{x}}<br>{_h(y)}: %{{y}}<br>列索引: %{{customdata}}<extra>%{{fullData.name}}</extra>",
                **ctx.legend(g, y),
            ),
            p,
        )
        if fit is None:
            continue
        grid = np.linspace(xv[m].min(), xv[m].max(), 120)
        mean, ci_lo, ci_hi, _, _ = fit["predict"](grid)
        if s["show_ci"]:
            ctx.add(
                go.Scatter(x=np.concatenate([grid, grid[::-1]]), y=np.concatenate([ci_hi, ci_lo[::-1]]), fill="toself", fillcolor=_rgba(color, 0.18),
                           line=dict(width=0), hoverinfo="skip", showlegend=False, legendgroup=g, name=g or y),
                p,
            )
        ctx.add(
            go.Scatter(x=grid, y=mean, mode="lines", line=dict(color=color, width=2.5), showlegend=False, legendgroup=g, name=g or y,
                       hovertemplate=f"預測值: %{{y:.5g}}<extra>%{{fullData.name}} 擬合線</extra>"),
            p,
        )
        row = {"分格": p.label or "—", "分組": g or "—", "n": fit["n"], "R²": fit["r2"], "Adjusted R²": fit["adj_r2"], "RMSE": fit["rmse"],
               "方程式": equation_text(fit, x, y)}
        if fit["degree"] == 1:
            row["斜率 P 值"] = format_p(float(fit["p_values"][1]))
        rows.append(row)
    if rows:
        table = pd.DataFrame(rows)
        for column in ("分格", "分組"):
            if (table[column] == "—").all():
                table = table.drop(columns=column)
        ctx.table, ctx.table_title = table, "迴歸擬合結果（RMSE 分母為 n−p，與 JMP 相同）"
        if len(rows) == 1 and s["show_equation"]:
            r = rows[0]
            xa, ya = ctx.axis_ids(ctx.panels[0])
            ctx.fig.add_annotation(
                xref=f"{xa} domain", yref=f"{ya} domain", x=0.02, y=0.98, xanchor="left", yanchor="top", showarrow=False, align="left",
                text=f"{r['方程式']}<br>R² = {r['R²']:.4f}　RMSE = {r['RMSE']:.4g}　n = {r['n']}",
                font=dict(size=12, color=ctx.th["text"]), bgcolor=_rgba(ctx.th["surface"], 0.85), bordercolor=ctx.th["axis"], borderwidth=1, borderpad=6,
            )
    else:
        raise GraphError("所有分組的資料都不足以擬合，請改用較低的次數或減少分組。")
    ctx.axis_titles(x, y)
    ctx.notes.append("陰影為平均反應的 95% 信賴區間；R² 高不代表模型正確，請搭配殘差圖檢查。" if s["show_ci"] else "R² 高不代表模型正確，請搭配殘差圖檢查。")
    if int(s["degree"]) > 1:
        ctx.notes.append("多項式方程式以 (x − x̄) 表示（中心化），係數單位與原始 X 相同。")
    return ctx.finish()


def _residual(ctx: _Ctx) -> GraphResult:
    s, x, y = ctx.spec, ctx.slot["x"], ctx.slot["y"]
    ctx.prepare([x, y])
    d = ctx.d
    base = float(s["point_size"])
    xv = numeric_array(d[x])
    rows = []
    zero_drawn = set()
    for p, g, m, fit in _fits_for_cells(ctx):
        if fit is None:
            continue
        color = ctx.color_of(g)
        axis_values = fit["fitted"] if s["resid_axis"] == "predicted" else xv[m]
        res = fit["residuals"]
        sub = d[m]
        ctx.add(
            _scatter_cls(len(sub))(
                x=axis_values, y=res, mode="markers", marker=dict(size=base, color=color, opacity=float(s["opacity"]), symbol=ctx.symbol_of(g), line=_marker_line(ctx)),
                customdata=sub.index.to_numpy(), hovertemplate=f"{'預測值' if s['resid_axis'] == 'predicted' else _h(x)}: %{{x:.5g}}<br>殘差: %{{y:.5g}}<br>列索引: %{{customdata}}<extra>%{{fullData.name}}</extra>",
                **ctx.legend(g, "殘差"),
            ),
            p,
        )
        if p.index not in zero_drawn:
            ctx.hline(p, 0.0, ctx.th["muted"], "solid", 1.2)
            zero_drawn.add(p.index)
        if s["show_sd"]:
            for k in (-2, 2):
                ctx.hline(p, k * fit["rmse"], color, "dot", 1.3)
        rows.append({"分格": p.label or "—", "分組": g or "—", "n": fit["n"], "殘差平均": clean_zero(float(res.mean())), "殘差標準差": float(res.std(ddof=1)),
                     "RMSE": fit["rmse"], "R²": fit["r2"]})
    if not rows:
        raise GraphError("所有分組的資料都不足以擬合，無法計算殘差。")
    table = pd.DataFrame(rows)
    for column in ("分格", "分組"):
        if (table[column] == "—").all():
            table = table.drop(columns=column)
    ctx.table, ctx.table_title = table, "殘差摘要（殘差 = 實際值 − 預測值）"
    ctx.axis_titles("預測值" if s["resid_axis"] == "predicted" else x, f"殘差（{y}）")
    ctx.notes.append("理想的殘差圖：點隨機散布在 0 附近，沒有曲線趨勢，也沒有隨預測值變大而變寬的漏斗形。完整殘差診斷（Q-Q、直方圖、常態性檢定、VIF）在 Phase 5。")
    if s["show_sd"]:
        ctx.notes.append("點線為 ±2 倍 RMSE。")
    return ctx.finish()


# ---------------------------------------------------------------- 相關性熱圖與散佈矩陣
def correlation_matrix(df: pd.DataFrame, cols: list[str], method: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """兩兩成對刪除缺失值後的相關係數矩陣，以及每一對的有效筆數（計算集中在 core/correlation.py）。"""
    result = corrmod.correlation_analysis(df, cols, method)
    return result.r, result.n


def _heatmap(ctx: _Ctx) -> GraphResult:
    s, cols = ctx.spec, ctx.cols
    try:
        analysis = corrmod.correlation_analysis(ctx.df, cols, s["method"])
    except corrmod.CorrelationError as exc:
        raise GraphError(str(exc)) from exc
    corr, counts, pvals = analysis.r, analysis.n, analysis.p
    z = corr.to_numpy()
    ctx.d = ctx.df
    ctx.fig = go.Figure()
    ctx.panels = [_Panel(0, 1, 1, None, np.ones(len(ctx.df), bool))]
    ctx.rows, ctx.ncols = 1, 1
    th = ctx.th
    ctx.fig.add_trace(
        go.Heatmap(
            z=z, x=cols, y=cols, zmin=-1, zmax=1, colorscale=DIVERGING[ctx.mode], xgap=2, ygap=2,
            colorbar=dict(title=dict(text="r", font=dict(color=th["muted"])), thickness=14, len=0.85, tickfont=dict(color=th["text"])),
            customdata=np.dstack([counts.to_numpy(), pvals.to_numpy()]),
            hovertemplate=f"%{{y}} × %{{x}}<br>{corrmod.METHOD_SYMBOL[s['method']]} = %{{z:.4f}}<br>P 值 = %{{customdata[1]:.3g}}<br>有效筆數 n = %{{customdata[0]}}<extra></extra>",
        )
    )
    n_cols = len(cols)
    if s["show_values"]:
        for i, row_name in enumerate(cols):
            for j, col_name in enumerate(cols):
                value = z[i, j]
                if not np.isfinite(value):
                    continue
                strong = abs(value) > (0.6 if ctx.mode == "light" else 0.75)
                white = strong if ctx.mode == "light" else not strong
                stars = corrmod.significance_stars(pvals.iloc[i, j]) if s["show_sig"] and i != j else ""
                ctx.fig.add_annotation(x=col_name, y=row_name, text=f"{value:.2f}{stars}", showarrow=False,
                                       font=dict(size=12 if n_cols <= 12 else 10, color="#ffffff" if white else "#191919"))
    ctx.fig.update_yaxes(autorange="reversed", scaleanchor="x", constrain="domain")
    ctx.fig.update_xaxes(side="bottom", constrain="domain")
    n = len(cols)
    result = ctx.finish(height=int(min(900, max(480, 70 * n + 170))))
    ctx.fig.update_xaxes(showgrid=False)
    ctx.fig.update_yaxes(showgrid=False)
    ctx.notes.extend(analysis.notes[:-1])
    ctx.notes.append(f"{gs.METHOD_NAMES[s['method']]} 相關係數，每一對欄位各自排除缺失值（成對刪除）；hover 可看 P 值與有效筆數。相關不等於因果。完整的排序、目標欄位篩選與解讀請到「相關性分析」頁。")
    return result


def target_bar_figure(table: pd.DataFrame, target: str, method: str, threshold: float = 0.5, mode: str = "light", transparent: bool = True) -> go.Figure:
    """目標欄位與各變數的相關係數橫條圖（已依絕對值排序的 target_table 結果）。
    方向用左右位置表示（左負右正），顏色只是輔助；虛線標出篩選門檻 ±threshold。"""
    th = THEMES[mode]
    low, high = DIVERGING[mode][0][1], DIVERGING[mode][-1][1]
    data = table[np.isfinite(table["相關係數"])]
    symbol = corrmod.METHOD_SYMBOL[method]
    fig = go.Figure(
        go.Bar(
            y=data["變數"], x=data["相關係數"], orientation="h",
            marker=dict(color=[high if v > 0 else low for v in data["相關係數"]], line=dict(width=1, color=th["surface"])),
            text=[f"{v:.2f}" for v in data["相關係數"]], textposition="outside", textfont=dict(color=th["text"], size=12), cliponaxis=False,
            customdata=np.column_stack([data["P 值"], data["n"]]) if len(data) else None,
            hovertemplate=f"%{{y}}<br>{symbol} = %{{x:.4f}}<br>P 值 = %{{customdata[0]:.3g}}<br>有效筆數 n = %{{customdata[1]}}<extra></extra>",
        )
    )
    for value in (-threshold, threshold):
        fig.add_vline(x=value, line=dict(color=th["muted"], width=1, dash="dash"))
    surface = "rgba(0,0,0,0)" if transparent else th["surface"]
    fig.update_layout(
        title=dict(text=f"與「{target}」的{corrmod.METHOD_NAMES[method]}（依絕對值排序）", x=0, xanchor="left", font=dict(size=17, color=th["text"])),
        font=dict(family=FONT, size=13, color=th["text"]), paper_bgcolor=surface, plot_bgcolor=surface,
        height=int(min(1000, max(260, 90 + 30 * len(data)))), margin=dict(l=20, r=50, t=70, b=50), showlegend=False, bargap=0.35,
    )
    fig.update_xaxes(range=[-1.15, 1.15], title=dict(text=f"相關係數 {symbol}（左：負相關　右：正相關；虛線：門檻 ±{threshold:g}）", font=dict(size=13, color=th["muted"])),
                     showgrid=True, gridcolor=th["grid"], zeroline=True, zerolinecolor=th["axis"], linecolor=th["axis"], tickfont=dict(color=th["text"]))
    fig.update_yaxes(autorange="reversed", showgrid=False, linecolor=th["axis"], tickfont=dict(color=th["text"]), automargin=True)
    return fig


def _splom(ctx: _Ctx) -> GraphResult:
    s, cols = ctx.spec, ctx.cols
    ctx.prepare(allow_facet=False)
    ctx.fig = go.Figure()  # Splom 自己管理座標軸，不使用 make_subplots 建立的版面
    ctx.d = ctx.thin(ctx.d, gs.MAX_SPLOM_POINTS)
    labels = ctx.color_labels.loc[ctx.d.index] if ctx.color_labels is not None else None
    for g in ctx.groups():
        sub = ctx.d if g is None else ctx.d[labels.to_numpy() == g]
        if sub.empty:
            continue
        color = ctx.color_of(g)
        ctx.fig.add_trace(
            go.Splom(
                dimensions=[dict(label=c, values=numeric_array(sub[c])) for c in cols], diagonal_visible=False, showupperhalf=bool(s["show_upper"]),
                marker=dict(size=max(float(s["point_size"]) * 0.6, 3), color=color, opacity=float(s["opacity"]), symbol=ctx.symbol_of(g), line=dict(width=0.5, color=ctx.th["surface"])),
                text=sub.index.astype(str), hovertemplate="%{xaxis.title.text}: %{x}<br>%{yaxis.title.text}: %{y}<br>列索引: %{text}<extra>%{fullData.name}</extra>",
                **ctx.legend(g, ""),
            )
        )
    result = ctx.finish(height=int(min(1100, 150 * len(cols) + 130)))
    ctx.fig.update_layout(dragmode="select")
    ctx.fig.update_xaxes(showgrid=True, tickfont=dict(size=10, color=ctx.th["text"]))
    ctx.fig.update_yaxes(showgrid=True, tickfont=dict(size=10, color=ctx.th["text"]))
    ctx.notes.append("對角線為各欄位自己，因此留白；缺失值只影響含該欄位的那幾格。")
    return result


BUILDERS = {
    "scatter": _scatter, "histogram": _histogram, "box": _box, "line": _line, "bar": _bar, "violin": _violin,
    "heatmap": _heatmap, "regression": _regression, "residual": _residual, "splom": _splom,
}
