"""PDF 結論報告：高相關配對的篩選與統計正確性、結論文字、HTML 版面、PDF 產生（需要 Chrome／Edge，沒有時略過）。"""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from core import report as rp
from tests.conftest import numeric_frame
from utils import report_pdf

NEED_BROWSER = pytest.mark.skipif(report_pdf.find_browser() is None, reason="找不到 Chrome／Edge，略過 PDF 實際輸出測試")


def known_frame(n=120, seed=3):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    return numeric_frame(
        a=a, b=2 * a + rng.normal(scale=0.3, size=n),  # 與 a 強正相關
        c=-a + rng.normal(scale=0.5, size=n),  # 與 a 負相關
        noise=rng.normal(size=n),  # 與其他都無關
    )


# ----------------------------------------------------------------- 篩選與數字
def test_high_pairs_match_scipy_and_threshold():
    df, schema = known_frame()
    sel = rp.select_high_pairs(df, schema, list(df.columns), rp.ReportOptions(threshold=0.7))
    names = {frozenset((a, b)) for a, b in zip(sel.high["變數 1"], sel.high["變數 2"])}
    assert frozenset(("a", "b")) in names and frozenset(("a", "c")) in names
    assert not any("noise" in n for n in names)
    for _, row in sel.high.iterrows():
        r, p = stats.pearsonr(df[row["變數 1"]], df[row["變數 2"]])
        assert row["相關係數"] == pytest.approx(r, abs=1e-12) and row["P 值"] == pytest.approx(p, rel=1e-9, abs=1e-300)
        assert row["Spearman ρ"] == pytest.approx(stats.spearmanr(df[row["變數 1"]], df[row["變數 2"]])[0], abs=1e-12)
        assert row["Kendall τ"] == pytest.approx(stats.kendalltau(df[row["變數 1"]], df[row["變數 2"]])[0], abs=1e-12)
        assert abs(row["相關係數"]) >= 0.7


def test_high_pairs_sorted_by_abs_r_and_both_signs_kept():
    df, schema = known_frame()
    sel = rp.select_high_pairs(df, schema, list(df.columns), rp.ReportOptions(threshold=0.5))
    absr = sel.high["相關係數"].abs().tolist()
    assert absr == sorted(absr, reverse=True)
    assert (sel.high["相關係數"] < 0).any() and (sel.high["相關係數"] > 0).any()


def test_threshold_is_inclusive_and_raising_it_shrinks_result():
    df, schema = numeric_frame(x=np.arange(10.0), y=np.arange(10.0))  # r = 1
    assert len(rp.select_high_pairs(df, schema, ["x", "y"], rp.ReportOptions(threshold=0.99)).high) == 1
    df2, schema2 = known_frame()
    cols = list(df2.columns)
    low = len(rp.select_high_pairs(df2, schema2, cols, rp.ReportOptions(threshold=0.5)).high)
    high = len(rp.select_high_pairs(df2, schema2, cols, rp.ReportOptions(threshold=0.9)).high)
    assert high <= low


def test_only_significant_flag():
    df, schema = numeric_frame(x=[1.0, 2, 3, 4], y=[1.1, 2.2, 2.9, 4.2])  # n 很小：r 高但 P 未必 < 0.001
    strict = rp.select_high_pairs(df, schema, ["x", "y"], rp.ReportOptions(threshold=0.7, alpha=0.001, only_significant=True))
    loose = rp.select_high_pairs(df, schema, ["x", "y"], rp.ReportOptions(threshold=0.7, alpha=0.001, only_significant=False))
    assert len(loose.high) == 1 and len(strict.high) == 0


def test_spearman_method_is_used_for_main_column():
    df, schema = numeric_frame(x=np.arange(1.0, 31), y=np.exp(np.arange(1.0, 31) / 5))  # 單調但非直線
    sel = rp.select_high_pairs(df, schema, ["x", "y"], rp.ReportOptions(method="spearman", threshold=0.9))
    assert sel.high["相關係數"].iloc[0] == pytest.approx(1.0)
    assert sel.high["Pearson r"].iloc[0] < 0.99


def test_no_high_pairs_gives_strongest_and_hint():
    rng = np.random.default_rng(8)
    df, schema = numeric_frame(a=rng.normal(size=60), b=rng.normal(size=60), c=rng.normal(size=60))
    opts = rp.ReportOptions(threshold=0.9)
    content = rp.build_content(df, schema, list(df.columns), opts, "f.csv", "處理後資料", len(df), [], "2026-01-01 00:00")
    assert content.selection.high.empty and content.selection.strongest is not None
    text = "\n".join(content.conclusions)
    assert "沒有任何配對符合" in text and "相關最大的一組" in text and content.charts == []


def test_conclusions_never_claim_causation_and_mention_key_numbers():
    df, schema = known_frame()
    content = rp.build_content(df, schema, list(df.columns), rp.ReportOptions(threshold=0.7), "f.csv", "處理後資料", len(df), [], "t")
    text = "\n".join(content.conclusions)
    assert "不表示其中一個造成另一個" in text
    for bad in ("導致", "造成了", "因此會使", "證明"):
        assert bad not in text.replace("不表示其中一個造成另一個的變化", "")
    top = content.selection.high.iloc[0]
    assert f"{top['相關係數']:.3f}" in text and top["變數 1"] in text


def test_collinearity_and_method_disagreement_remarks():
    rng = np.random.default_rng(1)
    x = rng.normal(size=80)
    df, schema = numeric_frame(x=x, y=x * 3 + rng.normal(scale=0.01, size=80))
    text = "\n".join(rp.build_content(df, schema, ["x", "y"], rp.ReportOptions(), "f", "s", 80, [], "t").conclusions)
    assert "共線性" in text
    y = np.r_[np.arange(30.0), [500.0]]  # 一個極端離群值：Pearson 與 Spearman 差距大
    x2 = np.r_[np.arange(30.0)[::-1] * 0.01, [9.0]]
    df2, schema2 = numeric_frame(x=x2, y=y)
    sel = rp.select_high_pairs(df2, schema2, ["x", "y"], rp.ReportOptions(threshold=0.5, only_significant=False))
    if len(sel.high) and abs(sel.high.iloc[0]["Pearson r"] - sel.high.iloc[0]["Spearman ρ"]) >= 0.2:
        assert "差距較大" in "\n".join(rp.build_conclusions(sel, rp.ReportOptions(threshold=0.5, only_significant=False), 2))


def test_small_sample_warning():
    df, schema = numeric_frame(x=np.arange(12.0), y=np.arange(12.0) * 2 + np.sin(np.arange(12.0)))
    text = "\n".join(rp.build_content(df, schema, ["x", "y"], rp.ReportOptions(), "f", "s", 12, [], "t").conclusions)
    assert "少於 30" in text


# ----------------------------------------------------------------- 圖表與錯誤
def test_chart_count_limit_and_hidden_count():
    rng = np.random.default_rng(5)
    base = rng.normal(size=100)
    df, schema = numeric_frame(**{f"v{i}": base + rng.normal(scale=0.2, size=100) for i in range(5)})  # 10 組高相關
    content = rp.build_content(df, schema, list(df.columns), rp.ReportOptions(threshold=0.7, max_charts=4), "f", "s", 100, [], "t")
    assert len(content.selection.high) == 10 and len(content.charts) == 4 and content.hidden_charts == 6
    assert len(content.table) == 10 and content.hidden_rows == 0
    assert [c.title for c in content.charts] == [f"{a} × {b}" for a, b in zip(content.selection.high["變數 1"][:4], content.selection.high["變數 2"][:4])]


@pytest.mark.parametrize("bad", [dict(threshold=0.1), dict(threshold=1.0), dict(alpha=0), dict(max_charts=0), dict(max_charts=99), dict(method="x")])
def test_invalid_options_raise_clear_error(bad):
    df, schema = known_frame()
    with pytest.raises(rp.ReportError):
        rp.select_high_pairs(df, schema, list(df.columns), rp.ReportOptions(**bad))


def test_too_few_or_too_many_columns_and_identifier_rejected(sample_frame):
    df, schema = known_frame()
    with pytest.raises(rp.ReportError):
        rp.select_high_pairs(df, schema, ["a"], rp.ReportOptions())
    big, bschema = numeric_frame(**{f"c{i}": np.arange(5.0) for i in range(rp.MAX_REPORT_COLUMNS + 1)})
    with pytest.raises(rp.ReportError, match="最多"):
        rp.select_high_pairs(big, bschema, list(big.columns), rp.ReportOptions())
    data, sch = sample_frame
    ident = [c for c in data.columns if sch[c]["role"] == "Identifier"][0]
    with pytest.raises(rp.ReportError):
        rp.select_high_pairs(data, sch, [ident, "HF Power"], rp.ReportOptions())


def test_constant_column_does_not_crash():
    df, schema = numeric_frame(a=np.arange(20.0), b=np.ones(20), c=np.arange(20.0) * 2)
    sel = rp.select_high_pairs(df, schema, ["a", "b", "c"], rp.ReportOptions())
    assert len(sel.high) == 1 and set(sel.high.iloc[0][["變數 1", "變數 2"]]) == {"a", "c"}


# ----------------------------------------------------------------- HTML
def test_html_escapes_user_text_and_has_two_pages_for_few_charts():
    df, schema = known_frame()
    opts = rp.ReportOptions(title="<script>alert(1)</script>報告", note="<b>x</b>")
    content = rp.build_content(df, schema, list(df.columns), opts, "a<b>.csv", "處理後資料", len(df), ["步驟 <1>"], "t")
    html = rp.render_html(content, {})
    assert "<script>alert" not in html and "&lt;script&gt;" in html and "a&lt;b&gt;.csv" in html and "步驟 &lt;1&gt;" in html
    assert html.count('<section class="page">') == 2


def test_html_page_count_grows_with_many_charts():
    rng = np.random.default_rng(5)
    base = rng.normal(size=100)
    df, schema = numeric_frame(**{f"v{i}": base + rng.normal(scale=0.2, size=100) for i in range(5)})
    html = rp.render_html(rp.build_content(df, schema, list(df.columns), rp.ReportOptions(max_charts=12), "f", "s", 100, [], "t"), {})
    assert html.count('<section class="page">') == 3  # 1 頁摘要 + 10 張圖 → 2 頁圖表


def test_count_pages_helper():
    assert report_pdf.count_pages(b"<< /Type /Pages >> << /Type /Page >> << /Type/Page >>") == 2


def test_default_file_stem_is_safe():
    stem = report_pdf.default_file_stem('a/b:"c".csv')
    assert stem.endswith("_高相關報告") and not any(ch in stem for ch in '/\\:"')
    assert report_pdf.default_file_stem("") == "report_高相關報告"


def test_missing_browser_gives_clear_error(monkeypatch):
    monkeypatch.setattr(report_pdf, "find_browser", lambda: None)
    with pytest.raises(report_pdf.export_manager.ExportError, match="Chrome"):
        report_pdf.html_to_pdf("<html></html>")


def test_no_browser_falls_back_to_html(monkeypatch, sample_frame):
    monkeypatch.setattr(report_pdf, "find_browser", lambda: None)
    data, schema = sample_frame
    cols = [c for c in data.columns if schema[c]["role"] == "Numeric"]
    res = report_pdf.generate(data, schema, cols, rp.ReportOptions(), "x.csv", "處理後資料", len(data), [], make_pdf=True)
    assert res.pdf is None and res.html.startswith("<!DOCTYPE html>") and any("PDF 未產生" in n or "未產生 PDF" in n for n in res.notes)


# ----------------------------------------------------------------- 實際輸出 PDF
@NEED_BROWSER
def test_real_pdf_is_two_pages_and_numbers_are_in_it(sample_frame):
    data, schema = sample_frame
    cols = [c for c in data.columns if schema[c]["role"] == "Numeric"]
    res = report_pdf.generate(data, schema, cols, rp.ReportOptions(threshold=0.5, max_charts=6), "x.csv", "處理後資料", len(data), [])
    assert res.pdf is not None and res.pdf.startswith(b"%PDF") and res.pages == 2
    assert len(res.content.charts) == len(res.content.selection.high.head(6)) and all(k in res.images for k in ("heatmap", *[c.key for c in res.content.charts]))
    top = res.content.selection.high.iloc[0]
    pair = data[[top["變數 1"], top["變數 2"]]].dropna()
    assert top["相關係數"] == pytest.approx(stats.pearsonr(pair.iloc[:, 0], pair.iloc[:, 1])[0], abs=1e-12)


@NEED_BROWSER
def test_real_pdf_without_high_pairs_still_two_pages(sample_frame):
    data, schema = sample_frame
    cols = [c for c in data.columns if schema[c]["role"] == "Numeric"]
    res = report_pdf.generate(data, schema, cols, rp.ReportOptions(threshold=0.99), "x.csv", "處理後資料", len(data), [])
    assert res.pdf is not None and res.pages == 2 and res.content.charts == []
