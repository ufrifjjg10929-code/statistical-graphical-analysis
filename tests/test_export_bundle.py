"""utils/export_bundle.py：匯出的 Excel 內容與獨立計算一致、預設值與錯誤情況。"""
import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats

from core import data_loader as loader
from core import data_validator as validator
from core import pipeline as pl
from utils import export_bundle as eb
from tests.conftest import SAMPLE_FILE


@pytest.fixture(scope="module")
def prepared():
    raw = loader.load_file(SAMPLE_FILE.read_bytes(), SAMPLE_FILE.name).data
    schema, _ = validator.infer_schema(raw)
    data, _ = validator.apply_schema(raw, schema)
    return data, schema


@pytest.fixture(scope="module")
def get_state(prepared):
    return lambda source: prepared


def sheets(data: bytes) -> dict[str, pd.DataFrame]:
    return pd.read_excel(io.BytesIO(data), sheet_name=None, header=None)


def flat(frame: pd.DataFrame) -> list:
    return [v for v in frame.to_numpy().ravel().tolist() if not (isinstance(v, float) and np.isnan(v))]


# ------------------------------------------------------------------ 預設值
def test_defaults_follow_the_pages(get_state, prepared):
    df, schema = prepared
    numeric = [c for c in df.columns if schema[c]["role"] == "Numeric"]
    cfg, default = eb.descriptive_settings(get_state, {})
    assert default and cfg["chosen"] == numeric[:6] and cfg["by"] is None
    cfg, default = eb.correlation_settings(get_state, {})
    assert default and cfg["chosen"] == numeric[:8] and cfg["method"] == "pearson"
    spec, source, default = eb.regression_settings(get_state, {})
    assert default and spec.y == numeric[-1] and list(spec.xs) == [c for c in numeric if c != spec.y][:3] and source == "processed"


def test_settings_with_unknown_columns_fall_back_to_defaults(get_state):
    cfg, default = eb.descriptive_settings(get_state, {"ds_s_vars": ["不存在"], "ds_s_by": "也不存在", "ds_s_source": "神秘"})
    assert default and cfg["by"] is None and cfg["source"] == "processed"
    spec, _, default = eb.regression_settings(get_state, {"rg_s_y": "Lot ID", "rg_s_x": ["HF Power"]})
    assert default and spec.y != "Lot ID"
    spec, _, _ = eb.regression_settings(get_state, {"rg_s_y": "Vth", "rg_s_x": ["HF Power"], "rg_s_degree": "壞", "rg_s_alpha": 7})
    assert spec.degree == 1 and spec.alpha == 0.05


def test_identifier_columns_never_enter_default_analyses(get_state, prepared):
    df, schema = prepared
    for col in ("Lot ID", "Wafer ID"):
        assert schema[col]["role"] != "Numeric"
        assert col not in eb.descriptive_settings(get_state, {})[0]["chosen"]
        assert col not in eb.correlation_settings(get_state, {})[0]["chosen"]


# ------------------------------------------------------------------ 內容與獨立計算一致
def test_descriptive_workbook_numbers(get_state, prepared):
    df, _ = prepared
    data, note = eb.descriptive_workbook(get_state, {"ds_s_vars": ["Avg Thickness", "Vth"]})
    assert "目前的設定" in note
    values = flat(pd.concat(sheets(data).values()))
    assert any(isinstance(v, float) and v == pytest.approx(df["Avg Thickness"].mean(), rel=1e-9) for v in values)
    assert any(isinstance(v, float) and v == pytest.approx(df["Vth"].std(ddof=1), rel=1e-9) for v in values)
    assert any(isinstance(v, float) and v == pytest.approx(stats.skew(df["Vth"].dropna(), bias=False), rel=1e-6) for v in values)


def test_regression_workbook_matches_statsmodels(get_state, prepared):
    df, _ = prepared
    settings = {"rg_s_y": "Avg Thickness", "rg_s_x": ["HF Power", "LF Power"], "rg_s_degree": 1}
    data, note = eb.regression_workbook(get_state, settings)
    assert "目前的設定" in note
    d = df[["Avg Thickness", "HF Power", "LF Power"]].dropna()
    fit = sm.OLS(d["Avg Thickness"], sm.add_constant(d[["HF Power", "LF Power"]])).fit()
    values = flat(pd.concat(sheets(data).values()))
    for expected in (fit.rsquared, fit.rsquared_adj, np.sqrt(fit.mse_resid), *fit.params.to_numpy()):
        assert any(isinstance(v, (int, float)) and v == pytest.approx(expected, rel=1e-6, abs=1e-9) for v in values), expected


def test_correlation_workbook_pvalues(get_state, prepared):
    df, _ = prepared
    data, _ = eb.correlation_workbook(get_state, {"co_s_cols": ["HF Power", "Avg Thickness"], "co_s_method": "kendall"})
    pair = df[["HF Power", "Avg Thickness"]].dropna()
    tau, p = stats.kendalltau(pair["HF Power"], pair["Avg Thickness"])
    values = flat(pd.concat(sheets(data).values()))
    assert any(isinstance(v, float) and v == pytest.approx(tau, abs=1e-9) for v in values)
    assert any(isinstance(v, float) and v == pytest.approx(p, rel=1e-6, abs=1e-12) for v in values)


# ------------------------------------------------------------------ 不能產生時要說明、不丟例外
def test_workbooks_report_instead_of_raising():
    frame = pd.DataFrame({"a": ["x", "y"], "b": ["u", "v"]})
    schema = {c: {"dtype": "String", "role": "Categorical"} for c in frame}
    state = lambda s: (frame, schema)  # noqa: E731
    for builder in (eb.descriptive_workbook, eb.correlation_workbook, eb.regression_workbook):
        data, note = builder(state, {})
        assert data is None and "未產生" in note


def test_regression_with_too_few_rows_reports(get_state, prepared):
    df, schema = prepared
    tiny = df[["HF Power", "Avg Thickness"]].head(2)
    state = lambda s: (tiny, {c: schema[c] for c in tiny.columns})  # noqa: E731
    data, note = eb.regression_workbook(state, {"rg_s_y": "Avg Thickness", "rg_s_x": ["HF Power"]})
    assert data is None and "未產生" in note


# ------------------------------------------------------------------ ZIP
def test_build_zip_structure_and_project_file(prepared, get_state):
    df, schema = prepared
    pipeline = pl.Pipeline(df, schema)
    pipeline.apply(pl.make_step("filter", conditions=[{"column": "HF Power", "op": ">", "value": 480}], combine="AND", action="keep"))
    project_bytes = json.dumps({"x": 1}).encode()
    blob, notes = eb.build_zip("sim.csv", pipeline, lambda s: (pipeline.current.df, pipeline.current.schema), {}, {"圖/1": {"chart": "histogram", "x": "Vth"}}, project_bytes)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        names = z.namelist()
        assert z.testzip() is None
        assert {"處理後資料/sim_處理後.csv", "處理後資料/sim_處理後.xlsx", "分析結果/描述統計.xlsx", "分析結果/相關矩陣.xlsx", "分析結果/迴歸結果.xlsx", "專案檔.sga.json", "說明.txt"} <= set(names)
        csv = pd.read_csv(io.BytesIO(z.read("處理後資料/sim_處理後.csv")), encoding="utf-8-sig")
        assert len(csv) == len(pipeline.current.df) < len(df)
        assert z.read("專案檔.sga.json") == project_bytes
        assert "尚未" in z.read("說明.txt").decode("utf-8")
        assert any(n.startswith("圖表/") and n.endswith(".html") for n in names)  # 檔名中的 / 被換成底線，不會跑出資料夾外
        assert not any(".." in n for n in names)
    assert notes


def test_graph_names_cannot_escape_folder_and_duplicates_are_numbered(get_state):
    cfg = {"chart": "histogram", "x": "Vth"}
    files, _ = eb.graph_files(get_state, {}, {"../../壞/名字": cfg, "a b": cfg, "a/b": cfg}, include_png=False)
    assert len(files) == 3 and all(n.startswith("圖表/") and n.count("/") == 1 and not n.split("/")[1].startswith(".") for n in files)


def test_incomplete_or_invalid_graph_is_noted_not_raised(get_state):
    files, notes = eb.graph_files(get_state, {}, {"缺欄位": {"chart": "scatter", "x": "HF Power"}, "不存在": {"chart": "histogram", "x": "不存在"}}, include_png=False)
    assert files == {} and sum("未輸出" in n for n in notes) == 2
