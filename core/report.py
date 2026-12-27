"""PDF 結論報告的核心：篩出高相關配對、產生結論文字、組成 A4 版面的 HTML。

不依賴 Streamlit、Plotly 或瀏覽器；圖片由呼叫端（utils/report_pdf.py）產生後以位元組傳入。
報告的所有數字都直接來自 core/correlation.py，與「相關性分析」頁一致；文字只描述資料中的關聯，不下因果結論。
"""
from __future__ import annotations

import base64
import html
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from core import correlation as co

DEFAULT_THRESHOLD = 0.70  # 「高相關」的預設門檻：|相關係數| ≥ 0.70
MIN_THRESHOLD, MAX_THRESHOLD = 0.30, 0.99
DEFAULT_CHARTS, MAX_CHARTS, CHARTS_PER_PAGE = 6, 12, 6
MAX_TABLE_ROWS = 12  # 報告表格最多列出幾組（其餘在註記中說明）
MAX_HEATMAP_VARS = 10
MAX_REPORT_COLUMNS = 30  # 一份報告最多分析幾個欄位（配對數 = n(n-1)/2）
REDUNDANT_LIMIT = 0.90  # |r| 達到這個值視為幾乎重複的變數
DEFAULT_TITLE = "Statistical Graphical Analysis 分析結論報告"
OTHER_METHODS = {"pearson": "Pearson r", "spearman": "Spearman ρ", "kendall": "Kendall τ"}


class ReportError(Exception):
    """可直接顯示給使用者的報告錯誤。"""


@dataclass
class ReportOptions:
    title: str = DEFAULT_TITLE
    method: str = "pearson"
    threshold: float = DEFAULT_THRESHOLD
    alpha: float = 0.05
    only_significant: bool = True
    max_charts: int = DEFAULT_CHARTS
    note: str = ""


@dataclass
class Selection:
    analysis: co.CorrelationResult
    pairs: pd.DataFrame  # 全部配對（依 |r| 由大到小）
    high: pd.DataFrame  # 達到門檻的配對，另含三種方法的係數
    strongest: pd.Series | None  # 全部配對中 |r| 最大的一組（即使沒達到門檻）
    n_tested: int = 0
    n_bonferroni: int = 0


@dataclass
class ChartItem:
    key: str
    x: str
    y: str
    title: str
    caption: str


@dataclass
class Meta:
    file_name: str
    source_label: str
    rows_used: int
    rows_raw: int
    steps: list[str]
    generated_at: str


@dataclass
class ReportContent:
    options: ReportOptions
    meta: Meta
    selection: Selection
    conclusions: list[str]
    table: pd.DataFrame
    hidden_rows: int
    charts: list[ChartItem]
    hidden_charts: int
    heatmap_columns: list[str]
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- 驗證與篩選
def validate_options(options: ReportOptions) -> ReportOptions:
    if options.method not in co.METHODS:
        raise ReportError(f"未知的相關係數方法：{options.method}")
    if not (MIN_THRESHOLD <= options.threshold <= MAX_THRESHOLD):
        raise ReportError(f"高相關門檻必須介於 {MIN_THRESHOLD:g} 與 {MAX_THRESHOLD:g} 之間。")
    if not (0 < options.alpha < 1):
        raise ReportError("顯著水準 α 必須介於 0 與 1 之間。")
    if not (1 <= options.max_charts <= MAX_CHARTS):
        raise ReportError(f"圖表數量必須介於 1 與 {MAX_CHARTS} 之間。")
    return options


def select_high_pairs(df: pd.DataFrame, schema: dict, columns: list[str], options: ReportOptions) -> Selection:
    """依設定的方法計算所有配對，篩出 |係數| ≥ 門檻（且 P < α）者，並補上三種方法的係數供對照。"""
    validate_options(options)
    if len(columns) > MAX_REPORT_COLUMNS:
        raise ReportError(f"報告最多分析 {MAX_REPORT_COLUMNS} 個欄位（目前 {len(columns)} 個），請減少欄位。")
    try:
        analysis = co.correlation_analysis(df, columns, options.method, schema)
    except co.CorrelationError as exc:
        raise ReportError(str(exc)) from exc
    pairs = co.pairs_table(analysis, options.alpha, "abs_r")
    valid = pairs[np.isfinite(pairs["相關係數"]) & np.isfinite(pairs["P 值"])].reset_index(drop=True)
    mask = valid["相關係數"].abs() >= options.threshold - 1e-12
    if options.only_significant:
        mask &= valid["P 值"] < options.alpha
    high = valid[mask].reset_index(drop=True).copy()
    for method, label in OTHER_METHODS.items():
        high[label] = [co.pair_stat(df[a], df[b], method)[0] for a, b in zip(high["變數 1"], high["變數 2"])]
    n_bonf = int((high["校正 P 值（Bonferroni）"] < options.alpha).sum()) if len(high) else 0
    strongest = valid.iloc[0] if len(valid) else None
    return Selection(analysis, pairs, high, strongest, n_tested=len(valid), n_bonferroni=n_bonf)


def heatmap_columns(selection: Selection, chosen: list[str]) -> list[str]:
    """熱圖要放哪些欄位：優先放出現在高相關配對的欄位（最多 10 個，連結最多者優先），沒有高相關時放前 8 個欄位。"""
    high = selection.high
    if len(high):
        counts = pd.concat([high["變數 1"], high["變數 2"]]).value_counts()
        top = list(counts.index[:MAX_HEATMAP_VARS])
        return [c for c in chosen if c in top]
    return chosen[:8]


def chart_pairs(selection: Selection, max_charts: int) -> tuple[list[tuple[str, str, pd.Series]], int]:
    """要畫圖的配對（依 |r| 由大到小，最多 max_charts 組），以及因數量上限而沒畫的組數。"""
    rows = [(r["變數 1"], r["變數 2"], r) for _, r in selection.high.iterrows()]
    return rows[:max_charts], max(0, len(rows) - max_charts)


# ---------------------------------------------------------------- 文字
def _fmt_p(p: float) -> str:
    if p is None or not np.isfinite(p):
        return "—"
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}"


def _p_phrase(p: float) -> str:
    return f"P {'< 0.0001' if p < 0.0001 else '= ' + format(p, '.4f')}"


def build_conclusions(sel: Selection, options: ReportOptions, n_columns: int) -> list[str]:
    """結論重點（每項一行，**…** 表示粗體）。只描述資料中的關聯，不下因果結論。"""
    sym = co.METHOD_SYMBOL[options.method]
    rule = f"|{sym}| ≥ {options.threshold:.2f}" + (f" 且 P < {options.alpha:g}" if options.only_significant else "")
    high, lines = sel.high, []
    k = len(high)
    if k == 0:
        lines.append(f"在 {n_columns} 個數值欄位、{sel.n_tested} 組配對中（{co.METHOD_NAMES[options.method]}），**沒有任何配對符合「{rule}」**。")
        if sel.strongest is not None:
            s = sel.strongest
            lines.append(f"相關最大的一組是 **{s['變數 1']} × {s['變數 2']}**：{sym} = {s['相關係數']:.3f}（{s['方向']}，強度「{s['強度']}」），n = {int(s['n'])}。可以降低門檻（例如 0.50）再產生報告，或確認選取的欄位。")
    else:
        pos, neg = int((high["相關係數"] > 0).sum()), int((high["相關係數"] < 0).sum())
        lines.append(f"在 {n_columns} 個數值欄位、{sel.n_tested} 組配對中（{co.METHOD_NAMES[options.method]}），有 **{k} 組**符合「{rule}」：正相關 {pos} 組、負相關 {neg} 組。"
                     f"以 Bonferroni 校正 {sel.n_tested} 次檢定後，仍顯著的有 {sel.n_bonferroni} 組。")
        s = high.iloc[0]
        lines.append(f"最強的一組是 **{s['變數 1']} × {s['變數 2']}**：{sym} = {s['相關係數']:.3f}（{s['方向']}，強度「{s['強度']}」），{_p_phrase(s['P 值'])}，n = {int(s['n'])}。"
                     "這表示兩者在資料中同時變動的程度，不表示其中一個造成另一個的變化。")
        if k >= 2:
            counts = pd.concat([high["變數 1"], high["變數 2"]]).value_counts()
            hub, links = counts.index[0], int(counts.iloc[0])
            if links >= 3:
                lines.append(f"**{hub}** 與其他 {links} 個變數都有高相關，是這批資料中關聯最集中的變數；分析它的變化時，其他變數可能同步變動。")
        # Pearson 與 Spearman 差距大：可能非直線或有離群值
        odd = high[(high["Pearson r"] - high["Spearman ρ"]).abs() >= 0.2]
        for _, r in odd.head(2).iterrows():
            lines.append(f"**{r['變數 1']} × {r['變數 2']}**：Pearson（{r['Pearson r']:.2f}）與 Spearman（{r['Spearman ρ']:.2f}）差距較大，關係可能不是直線，或少數離群值影響了 Pearson；請看第 2 頁的對應圖表。")
        # 幾乎重複的變數
        dup = high[high["相關係數"].abs() >= REDUNDANT_LIMIT]
        for _, r in dup.head(2).iterrows():
            lines.append(f"**{r['變數 1']} 與 {r['變數 2']}** 幾乎同步變動（|{sym}| = {abs(r['相關係數']):.3f}）；若兩者都放進迴歸模型，會有共線性（VIF 偏高）的問題，建議擇一或改用其組合。")
        small = high[high["n"] < 30]
        if len(small):
            names = "、".join(f"{a} × {b}" for a, b in zip(small["變數 1"].head(3), small["變數 2"].head(3)))
            lines.append(f"有 {len(small)} 組的有效樣本少於 30 筆（{names}），相關係數的不確定性大，請謹慎解讀。")
    return lines


def caption_for(row: pd.Series, method: str) -> str:
    sym = co.METHOD_SYMBOL[method]
    return f"{sym} = {row['相關係數']:.3f}（{row['方向']}、{row['強度']}）　{_p_phrase(row['P 值'])}　n = {int(row['n'])}"


LIMITS = [
    "相關係數描述的是資料中兩個變數一起變動的程度，**不是因果證明**；同時變動也可能來自第三個變數（例如機台、配方或批次）。",
    "P 值只檢定「母體相關是否為 0」，樣本數大時很小的相關也會顯著；是否有工程意義要另外判斷。同時檢查很多配對時，偶然出現高相關的機率會上升，請參考校正後 P 值。",
    "Pearson 只看直線關係，容易受離群值影響；與 Spearman／Kendall 差距大時，請看散佈圖。資料列視為彼此獨立，同一片晶圓的多個量測點並不獨立，P 值會偏樂觀。",
]


def build_content(df_used: pd.DataFrame, schema: dict, columns: list[str], options: ReportOptions, file_name: str, source_label: str,
                  rows_raw: int, steps: list[str], generated_at: str) -> ReportContent:
    sel = select_high_pairs(df_used, schema, columns, options)
    conclusions = build_conclusions(sel, options, len(columns))
    table = sel.high.head(MAX_TABLE_ROWS)
    charts_rows, hidden_charts = chart_pairs(sel, options.max_charts)
    items = []
    for i, (a, b, row) in enumerate(charts_rows, start=1):
        items.append(ChartItem(f"pair{i}", a, b, f"{a} × {b}", caption_for(row, options.method)))
    notes = list(sel.analysis.notes)
    return ReportContent(options, Meta(file_name, source_label, len(df_used), rows_raw, steps, generated_at), sel, conclusions, table,
                         max(0, len(sel.high) - MAX_TABLE_ROWS), items, hidden_charts, heatmap_columns(sel, columns), notes)


# ---------------------------------------------------------------- HTML
CSS = """
@page { size: A4; margin: 11mm 12mm; }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { margin: 0; font-family: "Microsoft JhengHei", "微軟正黑體", "PingFang TC", "Noto Sans CJK TC", "Noto Sans TC", "Heiti TC", sans-serif;
       font-size: 9pt; line-height: 1.5; color: #1f2933; }
.page { break-after: page; page-break-after: always; }
.page:last-child { break-after: auto; page-break-after: auto; }
header { border-bottom: 2.2pt solid #1d4ed8; padding-bottom: 3mm; margin-bottom: 3.5mm; }
header h1 { font-size: 18pt; margin: 0 0 1mm 0; letter-spacing: .5pt; }
header .sub { color: #52606d; font-size: 8.5pt; }
h2 { font-size: 11pt; margin: 4mm 0 1.8mm 0; padding-left: 2.4mm; border-left: 3pt solid #1d4ed8; line-height: 1.2; }
.meta { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 1.2mm 5mm; background: #f3f6fb; border: .6pt solid #d5deec; border-radius: 1.5mm; padding: 2.4mm 3.4mm; font-size: 8.3pt; }
.meta b { color: #3e4c59; font-weight: 600; }
.cols { display: grid; grid-template-columns: 1.12fr 1fr; gap: 5mm; align-items: start; }
ul.concl { margin: 0; padding-left: 4.2mm; }
ul.concl li { margin-bottom: 1.8mm; }
.hm { text-align: center; }
.hm img { width: 100%; border: .5pt solid #d5deec; border-radius: 1mm; }
.cap { color: #52606d; font-size: 7.6pt; margin-top: .6mm; }
table { width: 100%; border-collapse: collapse; font-size: 7.9pt; }
th { background: #1d4ed8; color: #fff; font-weight: 600; padding: 1.2mm 1.4mm; text-align: center; }
td { padding: 1mm 1.4mm; border-bottom: .5pt solid #dbe2ec; text-align: center; }
td.l, th.l { text-align: left; }
tr:nth-child(even) td { background: #f7f9fc; }
.pos { color: #1d4ed8; font-weight: 600; } .neg { color: #b42318; font-weight: 600; }
.grid { display: grid; grid-template-columns: 1fr 1fr; gap: 3.5mm 5mm; }
figure { margin: 0; break-inside: avoid; page-break-inside: avoid; }
figure img { width: 100%; border: .5pt solid #d5deec; border-radius: 1mm; display: block; }
figure .plot { width: 100%; height: 62mm; }
figcaption { margin-top: .8mm; font-size: 7.8pt; color: #3e4c59; }
figcaption b { color: #1f2933; }
.limits { margin-top: 3.5mm; background: #fff8e6; border: .6pt solid #f2d58a; border-radius: 1.5mm; padding: 2.2mm 3.4mm; font-size: 7.8pt; color: #5c4a14; }
.limits ul { margin: 0; padding-left: 4mm; } .limits li { margin: .4mm 0; }
.empty { color: #52606d; padding: 6mm 0; text-align: center; border: .6pt dashed #c3cfdf; border-radius: 1.5mm; }
.foot { margin-top: 3mm; color: #7b8794; font-size: 7.4pt; text-align: right; }
"""


def _e(text) -> str:
    return html.escape(str(text), quote=False)


def _bold(text: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", _e(text))


def _img(data: bytes, alt: str) -> str:
    return f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{base64.b64encode(data).decode("ascii")}">'


def _table_html(content: ReportContent) -> str:
    sym = co.METHOD_SYMBOL[content.options.method]
    head = ["#", "變數 1", "變數 2", "方向", f"{sym}（主）", "P 值", "校正 P", "n", "強度", "Pearson r", "Spearman ρ", "Kendall τ"]
    cells = "".join(f'<th class="l">{h}</th>' if h in ("變數 1", "變數 2") else f"<th>{h}</th>" for h in head)
    rows = []
    for i, (_, r) in enumerate(content.table.iterrows(), start=1):
        css = "pos" if r["相關係數"] > 0 else "neg"
        rows.append(
            f'<tr><td>{i}</td><td class="l">{_e(r["變數 1"])}</td><td class="l">{_e(r["變數 2"])}</td><td class="{css}">{_e(r["方向"])}</td>'
            f'<td class="{css}">{r["相關係數"]:.3f}</td><td>{_fmt_p(r["P 值"])}</td><td>{_fmt_p(r["校正 P 值（Bonferroni）"])}</td><td>{int(r["n"])}</td><td>{_e(r["強度"])}</td>'
            f'<td>{r["Pearson r"]:.3f}</td><td>{r["Spearman ρ"]:.3f}</td><td>{r["Kendall τ"]:.3f}</td></tr>')
    note = f'<div class="cap">另有 {content.hidden_rows} 組未列出；完整清單可在「相關性分析」頁的「配對排序」查看或匯出。</div>' if content.hidden_rows else ""
    return f"<table><thead><tr>{cells}</tr></thead><tbody>{''.join(rows)}</tbody></table>{note}"


def _figure(item: ChartItem, visual: tuple[str, object] | None) -> str:
    if visual is None:
        body = '<div class="empty">此圖無法產生</div>'
    elif visual[0] == "png":
        body = _img(visual[1], item.title)
    else:
        body = f'<div class="plot">{visual[1]}</div>'
    return f"<figure>{body}<figcaption><b>{_e(item.title)}</b><br>{_e(item.caption)}</figcaption></figure>"


def render_html(content: ReportContent, images: dict[str, tuple[str, object]] | None = None) -> str:
    """組成報告 HTML。images 的鍵是 "heatmap" 與各 ChartItem.key，值是 ("png", bytes) 或 ("html", 片段字串)。"""
    images = images or {}
    o, m = content.options, content.meta
    steps = "、".join(m.steps) if m.steps else "無（使用原始資料）"
    sym = co.METHOD_SYMBOL[o.method]
    criteria = f"|{sym}| ≥ {o.threshold:.2f}" + (f"，且 P < {o.alpha:g}" if o.only_significant else "")
    meta = (f'<div class="meta"><div><b>資料檔：</b>{_e(m.file_name)}</div><div><b>資料來源：</b>{_e(m.source_label)}（{m.rows_used:,} 列）</div>'
            f'<div><b>相關係數：</b>{_e(co.METHOD_NAMES[o.method])}</div><div><b>高相關條件：</b>{_e(criteria)}</div>'
            f'<div><b>分析欄位：</b>{len(content.selection.analysis.columns)} 個數值欄位</div><div><b>產生時間：</b>{_e(m.generated_at)}</div>'
            f'<div style="grid-column: 1 / -1"><b>前處理步驟：</b>{_e(steps)}</div></div>')
    sub = "本報告列出達到高相關門檻的變數配對與對應圖表；僅描述資料中的關聯，不代表因果。" + (f"　{_e(o.note)}" if o.note.strip() else "")
    concl = "".join(f"<li>{_bold(t)}</li>" for t in content.conclusions)
    hm = images.get("heatmap")
    hm_html = ""
    if hm is not None:
        hm_html = (f'<div class="hm">{_img(hm[1], "相關性熱圖") if hm[0] == "png" else hm[1]}'
                   f'<div class="cap">相關性熱圖（{_e(co.METHOD_NAMES[o.method])}；* 表示 P &lt; 0.05）</div></div>')
    if content.selection.high.empty:
        table_html = '<div class="empty">沒有符合條件的高相關配對。</div>'
    else:
        table_html = _table_html(content)
    page1 = (f'<section class="page"><header><h1>{_e(o.title)}</h1><div class="sub">{sub}</div></header>{meta}'
             f'<h2>結論重點</h2><div class="cols"><ul class="concl">{concl}</ul>{hm_html}</div>'
             f'<h2>高相關配對（依相關係數絕對值排序）</h2>{table_html}</section>')

    pages = []
    items = content.charts
    chunks = [items[i:i + CHARTS_PER_PAGE] for i in range(0, len(items), CHARTS_PER_PAGE)] or [[]]
    limits = "".join(f"<li>{_bold(t)}</li>" for t in LIMITS)
    for index, chunk in enumerate(chunks):
        last = index == len(chunks) - 1
        title = "高相關配對的散佈圖與趨勢線" + ("" if len(chunks) == 1 else f"（{index + 1}／{len(chunks)}）")
        if chunk:
            grid = '<div class="grid">' + "".join(_figure(it, images.get(it.key)) for it in chunk) + "</div>"
        else:
            grid = '<div class="empty">沒有高相關配對，所以沒有圖表。</div>'
        extra = ""
        if last and content.hidden_charts:
            extra += f'<div class="cap">另有 {content.hidden_charts} 組高相關配對因圖表數量上限（{o.max_charts} 張）未畫出，可在 Graph Builder 以「迴歸圖」自行繪製。</div>'
        if last:
            extra += f'<div class="limits"><b>解讀時的注意事項</b><ul>{limits}</ul></div>'
        pages.append(f'<section class="page"><h2>{title}</h2>{grid}{extra}'
                     f'<div class="foot">Statistical Graphical Analysis　·　{_e(m.generated_at)}　·　資料在本機處理，未上傳雲端</div></section>')
    return f'<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8"><title>{_e(o.title)}</title><style>{CSS}</style></head><body>{page1}{"".join(pages)}</body></html>'
