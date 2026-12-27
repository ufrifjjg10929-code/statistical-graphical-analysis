"""core/project.py：專案檔的格式與檢查、各頁設定的收集、分析結果摘要與重算比對、資料來源比對、前處理步驟重播。"""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from core import data_loader as loader
from core import data_validator as validator
from core import pipeline as pl
from core import project as pj
from tests.conftest import SAMPLE_FILE


@pytest.fixture(scope="module")
def sample():
    raw = loader.load_file(SAMPLE_FILE.read_bytes(), SAMPLE_FILE.name).data
    schema, _ = validator.infer_schema(raw)
    data, _ = validator.apply_schema(raw, schema)
    return data, schema


@pytest.fixture(scope="module")
def get_state(sample):
    df, schema = sample
    return lambda source: (df, schema)


SETTINGS = {
    "ds_s_vars": ["Avg Thickness", "Vth"], "ds_s_by": "Chamber", "ds_s_overall": True, "ds_s_source": "processed",
    "co_s_cols": ["HF Power", "LF Power", "Gas Flow", "Avg Thickness"], "co_s_method": "spearman", "co_s_alpha": 0.05,
    "rg_s_y": "Avg Thickness", "rg_s_x": ["HF Power", "LF Power", "Gas Flow"], "rg_s_degree": 2, "rg_s_interaction": True, "rg_s_intercept": True, "rg_s_alpha": 0.05,
}


def make_project(settings=None, results=None, steps=None, pointer=0, graphs=None, path=""):
    source = pj.SourceRef("sim.csv", 123, "a" * 64, None, "utf-8-sig", ",", path)
    schema = {"A": {"dtype": "Float", "role": "Numeric"}, "Lot": {"dtype": "String", "role": "Identifier"}}
    return pj.build_project("測試專案", source, schema, steps or [], pointer, settings or {}, graphs or {}, results, "2026-12-08T21:00:00", "備註")


# ================================================================== JSON 友善化與設定收集
def test_jsonable_converts_numpy_and_nan():
    assert pj.jsonable(np.float64(1.5)) == 1.5 and isinstance(pj.jsonable(np.int64(3)), int) and pj.jsonable(np.bool_(True)) is True
    assert pj.jsonable(float("nan")) is None and pj.jsonable(float("inf")) is None
    assert pj.jsonable({"a": [np.float32(2.0), (1, 2)]}) == {"a": [2.0, [1, 2]]}
    assert pj.jsonable(pd.Timestamp("2026-01-02")) == "2026-01-02T00:00:00"
    with pytest.raises(TypeError):
        pj.jsonable(object())


def test_collect_settings_only_known_prefixes_and_serialisable():
    state = {"gb_s_chart": "scatter", "ds_s_vars": ["A"], "co_s_alpha": np.float64(0.05), "rg_s_x": ("a", "b"), "dataset": "不收", "pipeline": object(),
             "gb_s_bad": object(), "other_s_x": 1, 5: "非字串鍵"}
    out = pj.collect_settings(state)
    assert out == {"gb_s_chart": "scatter", "ds_s_vars": ["A"], "co_s_alpha": 0.05, "rg_s_x": ["a", "b"]}
    json.dumps(out, allow_nan=False)


def test_sanitize_settings_drops_unknown_and_unserialisable():
    out = pj.sanitize_settings({"gb_s_a": 1, "evil": 2, "ds_s_b": {"x": float("nan")}, "rg_s_" + "k" * 200: 1, "co_s_c": object()})
    assert out == {"gb_s_a": 1, "ds_s_b": {"x": None}}
    assert pj.sanitize_settings("不是字典") == {}


def test_sanitize_settings_caps_the_number_of_items():
    raw = {f"gb_s_{i}": i for i in range(pj.MAX_SETTING_ITEMS + 50)}
    assert len(pj.sanitize_settings(raw)) == pj.MAX_SETTING_ITEMS


def test_sanitize_graph_configs_keeps_known_fields_and_valid_charts():
    out = pj.sanitize_graph_configs({"好": {"chart": "scatter", "x": "A", "y": "B", "危險欄位": "x"}, "壞": {"chart": "不存在"}, "更壞": "字串", 5: {"chart": "box"}})
    assert out == {"好": {"chart": "scatter", "x": "A", "y": "B"}}


def test_safe_file_stem():
    assert pj.safe_file_stem('膜厚 / 模型: v1?') == "膜厚 _ 模型_ v1_"
    assert pj.safe_file_stem("  ..  ") == "專案" and pj.safe_file_stem("") == "專案"
    assert len(pj.safe_file_stem("甲" * 300)) == pj.MAX_NAME_LENGTH


# ================================================================== 專案檔往返與檢查
def test_project_roundtrip_is_lossless():
    steps = [{"type": "filter", "params": {"conditions": [{"column": "A", "op": ">", "value": 1}], "combine": "AND", "action": "keep"}}]
    project = make_project(SETTINGS, {"x": {"y": 1.5}}, steps, 1, {"圖": {"chart": "box", "y": "A"}}, r"D:\data\a.csv")
    back = pj.project_from_bytes(pj.project_to_bytes(project))
    assert back["name"] == "測試專案" and back["notes"] == "備註" and back["saved_at"] == "2026-12-08T21:00:00"
    assert back["source"] == project["source"] and back["source"]["path"] == r"D:\data\a.csv"
    assert back["schema"] == project["schema"] and back["pipeline"] == {"steps": steps, "pointer": 1}
    assert back["settings"] == SETTINGS and back["graph_configs"] == {"圖": {"chart": "box", "y": "A"}} and back["results"] == {"x": {"y": 1.5}}


def test_project_file_is_valid_json_without_nan():
    project = make_project(results={"r": {"v": float("nan")}})
    with pytest.raises(pj.ProjectError, match="JSON"):
        pj.project_to_bytes(project)  # NaN 不是合法 JSON，必須先轉成 None
    json.loads(pj.project_to_bytes(make_project()))


@pytest.mark.parametrize("content,message", [
    (b"not json", "JSON"), (b"[1, 2]", "不是 Statistical Graphical Analysis"), (json.dumps({"type": "其他"}).encode(), "不是 Statistical Graphical Analysis"),
    (json.dumps({"type": pj.PROJECT_TYPE, "version": 99}).encode(), "更新程式"), (json.dumps({"type": pj.PROJECT_TYPE, "version": 1}).encode(), "資料來源"),
    (json.dumps({"type": pj.PROJECT_TYPE, "version": 1, "source": {"file_name": "", "sha256": "x"}}).encode(), "檔名"),
    (b"\xff\xfe\x00", "JSON"),
])
def test_project_from_bytes_rejects_bad_files(content, message):
    with pytest.raises(pj.ProjectError, match=message):
        pj.project_from_bytes(content)


def test_project_from_bytes_cleans_the_content():
    project = make_project(SETTINGS)
    project["pipeline"] = {"steps": [{"type": "filter", "params": {}}, "壞步驟", {"type": 3}, {"type": "x", "params": "不是字典"}], "pointer": 99}
    project["settings"]["hacker"] = "x"
    project["schema"]["壞"] = "不是字典"
    back = pj.project_from_bytes(json.dumps(project).encode())
    assert back["pipeline"]["steps"] == [{"type": "filter", "params": {}}] and back["pipeline"]["pointer"] == 1
    assert "hacker" not in back["settings"] and "壞" not in back["schema"]


def test_name_defaults_and_length_limit():
    project = make_project()
    project["name"] = ""
    assert pj.project_from_bytes(json.dumps(project).encode())["name"] == "未命名專案"
    project["name"] = "甲" * 500
    assert len(pj.project_from_bytes(json.dumps(project).encode())["name"]) == pj.MAX_NAME_LENGTH


# ================================================================== 分析結果摘要
def test_compute_results_matches_independent_calculations(sample, get_state):
    df, _ = sample
    results = pj.compute_results(get_state, SETTINGS)
    assert set(results) == {"descriptive", "correlation", "regression"}
    json.dumps(results, allow_nan=False)  # 全部可以存成 JSON

    desc = pd.DataFrame(results["descriptive"]["table"])
    row = desc[(desc["分組"] == "(全部)") & (desc["變數"] == "Avg Thickness")].iloc[0]
    assert row["Mean"] == pytest.approx(df["Avg Thickness"].mean(), rel=1e-12) and row["Std"] == pytest.approx(df["Avg Thickness"].std(ddof=1), rel=1e-12)

    corr = results["correlation"]
    r_table = pd.DataFrame(corr["r"]).set_index("欄位")
    pair = df[["HF Power", "Avg Thickness"]].dropna()
    assert r_table.loc["HF Power", "Avg Thickness"] == pytest.approx(stats.spearmanr(pair["HF Power"], pair["Avg Thickness"])[0], rel=1e-10)

    reg = results["regression"]
    assert reg["degree"] == 2 and reg["interactions"] is True and reg["metrics"]["n"] > 0 and 0 < reg["metrics"]["r2"] < 1
    assert reg["coefficients"][0]["項目"] == "截距" and reg["tests"][0]["檢查項目"] == "殘差常態性"


def test_compute_results_skips_unconfigured_analyses(get_state):
    assert pj.compute_results(get_state, {}) == {}
    only = pj.compute_results(get_state, {"co_s_cols": ["HF Power", "LF Power"]})
    assert set(only) == {"correlation"} and only["correlation"]["method"] == "pearson"
    assert pj.compute_results(get_state, {"co_s_cols": ["HF Power"]}) == {}  # 少於 2 個欄位
    assert pj.compute_results(get_state, {"rg_s_y": "Avg Thickness", "rg_s_x": []}) == {}


def test_compute_results_records_errors_instead_of_crashing(get_state):
    out = pj.compute_results(get_state, {"rg_s_y": "Avg Thickness", "rg_s_x": ["HF Power"], "rg_s_degree": 1, "ds_s_vars": ["不存在的欄位"]})
    assert out["regression"]["metrics"]["n"] > 0
    assert "error" in out["descriptive"]
    bad = pj.compute_results(get_state, {"rg_s_y": "Lot ID", "rg_s_x": ["HF Power"]})
    assert "error" in bad["regression"]


def test_compute_results_ignores_unknown_source_and_garbage_numbers(get_state):
    out = pj.compute_results(get_state, {"rg_s_y": "Avg Thickness", "rg_s_x": ["HF Power"], "rg_s_source": "神秘", "rg_s_degree": "x"})
    assert out == {}  # degree 不是數字 → 設定無效，不算也不當掉


def test_compute_results_uses_the_chosen_source():
    base = pd.DataFrame({"x": [1.0, 2, 3, 4, 5], "y": [2.0, 4, 5, 4, 5]})
    cut = base.iloc[:4]
    schema = {c: {"dtype": "Float", "role": "Numeric"} for c in base.columns}
    state = {"raw": (base, schema), "processed": (cut, schema)}
    settings = {"rg_s_y": "y", "rg_s_x": ["x"], "rg_s_source": "raw"}
    assert pj.compute_results(lambda s: state[s], settings)["regression"]["metrics"]["n"] == 5
    assert pj.compute_results(lambda s: state[s], {**settings, "rg_s_source": "processed"})["regression"]["metrics"]["n"] == 4


# ================================================================== 結果比對
def test_compare_results_identical_means_no_differences(get_state):
    saved = pj.compute_results(get_state, SETTINGS)
    again = pj.compute_results(get_state, SETTINGS)
    report = pj.compare_results(saved, again)
    assert set(report) == {"描述統計", "相關性分析", "迴歸分析"} and all(v == [] for v in report.values())


def test_compare_results_detects_changes_beyond_tolerance(get_state):
    saved = pj.compute_results(get_state, SETTINGS)
    changed = json.loads(json.dumps(saved))
    changed["regression"]["metrics"]["r2"] += 1e-6
    changed["regression"]["coefficients"][1]["估計值"] *= 1.001
    changed["correlation"]["method"] = "pearson"
    report = pj.compare_results(saved, changed)
    assert any("r2" in line for line in report["迴歸分析"]) and any("估計值" in line for line in report["迴歸分析"])
    assert any("method" in line for line in report["相關性分析"]) and report["描述統計"] == []


def test_compare_results_tolerates_float_noise(get_state):
    saved = pj.compute_results(get_state, SETTINGS)
    noisy = json.loads(json.dumps(saved))
    noisy["regression"]["metrics"]["r2"] *= 1 + 1e-12
    assert pj.compare_results(saved, noisy)["迴歸分析"] == []


def test_compare_results_reports_row_count_and_missing_analysis(get_state):
    saved = pj.compute_results(get_state, SETTINGS)
    shorter = json.loads(json.dumps(saved))
    shorter["regression"]["coefficients"].pop()
    del shorter["correlation"]
    report = pj.compare_results(saved, shorter)
    assert any("項目數不同" in line for line in report["迴歸分析"]) and report["相關性分析"] == ["現在無法重新計算（設定不見了）"]


def test_compare_results_with_nothing_saved():
    assert pj.compare_results({}, {"regression": {}}) == {} and pj.compare_results(None, {}) == {}


# ================================================================== 資料來源比對
def test_check_source_detects_identical_modified_and_resized(tmp_path):
    content = b"a,b\n1,2\n"
    ref = pj.SourceRef("x.csv", len(content), hashlib.sha256(content).hexdigest())
    ok, message = pj.check_source(content, ref)
    assert ok and "完全相同" in message
    same_size = b"a,b\n1,3\n"
    ok, message = pj.check_source(same_size, ref)
    assert not ok and "大小相同但內容不同" in message
    ok, message = pj.check_source(content + b"3,4\n", ref)
    assert not ok and "大小" in message and "不同" in message


def test_find_source_file_by_recorded_path_then_by_name(tmp_path):
    content = b"a,b\n1,2\n"
    digest = hashlib.sha256(content).hexdigest()
    folder, other = tmp_path / "資料", tmp_path / "別處"
    folder.mkdir(), other.mkdir()
    (folder / "x.csv").write_bytes(content)
    ref = pj.SourceRef("x.csv", len(content), digest, path=str(folder / "x.csv"))
    found, _ = pj.find_source_file(ref, [other])
    assert found == folder / "x.csv"  # 記錄的路徑優先
    by_name = pj.SourceRef("x.csv", len(content), digest, path=str(tmp_path / "已搬走" / "x.csv"))
    found, tried = pj.find_source_file(by_name, [other, folder])
    assert found == folder / "x.csv" and any("找不到" in t for t in tried)


def test_find_source_file_rejects_changed_content_missing_and_wrong_extension(tmp_path):
    content = b"a,b\n1,2\n"
    digest = hashlib.sha256(content).hexdigest()
    (tmp_path / "x.csv").write_bytes(b"a,b\n9,9\n")
    found, tried = pj.find_source_file(pj.SourceRef("x.csv", len(content), digest), [tmp_path])
    assert found is None and any("內容不同" in t for t in tried)
    found, tried = pj.find_source_file(pj.SourceRef("y.csv", 1, digest), [tmp_path])
    assert found is None and any("找不到" in t for t in tried)
    (tmp_path / "z.txt").write_bytes(content)
    found, tried = pj.find_source_file(pj.SourceRef("z.txt", len(content), digest), [tmp_path])
    assert found is None and any("不是支援的資料檔格式" in t for t in tried)


def test_find_source_file_survives_unreadable_paths(tmp_path):
    ref = pj.SourceRef("x.csv", 1, "0" * 64, path=str(tmp_path))  # 路徑是資料夾，不是檔案
    found, tried = pj.find_source_file(ref, [tmp_path / "不存在"])
    assert found is None and tried


def test_find_source_file_on_real_sample_data():
    content = SAMPLE_FILE.read_bytes()
    ref = pj.SourceRef(SAMPLE_FILE.name, len(content), hashlib.sha256(content).hexdigest())
    found, _ = pj.find_source_file(ref, [SAMPLE_FILE.parent])
    assert found == SAMPLE_FILE


# ================================================================== 前處理步驟重播
def fresh_pipeline(sample):
    df, schema = sample
    return pl.Pipeline(df, schema)


def test_apply_steps_replays_and_restores_pointer(sample):
    steps = [
        pl.make_step("duplicates", action="drop", keep="first", columns=[]),
        pl.make_step("filter", conditions=[{"column": "HF Power", "op": ">", "value": 480}], combine="AND", action="keep"),
    ]
    direct = fresh_pipeline(sample)
    for step in steps:
        direct.apply(step)
    restored = fresh_pipeline(sample)
    assert pj.apply_steps(restored, [{"type": s["type"], "params": s["params"]} for s in steps], 2) == []
    assert restored.pointer == 2 and len(restored.steps) == 2
    pd.testing.assert_frame_equal(restored.current.df, direct.current.df)

    undone = fresh_pipeline(sample)
    assert pj.apply_steps(undone, steps, 1) == []
    assert undone.pointer == 1 and len(undone.steps) == 2 and undone.can_redo
    assert len(undone.current.df) > len(direct.current.df)  # 只套用到第 1 步（還沒篩選）


def test_apply_steps_stops_at_the_failing_step(sample):
    good = pl.make_step("duplicates", action="drop", keep="first", columns=[])
    bad = pl.make_step("filter", conditions=[{"column": "不存在", "op": ">", "value": 1}], combine="AND", action="keep")
    pipeline = fresh_pipeline(sample)
    messages = pj.apply_steps(pipeline, [good, bad, good], 3)
    assert len(messages) == 1 and "第 2 個" in messages[0] and "後面的 2 個步驟沒有套用" in messages[0]
    assert pipeline.pointer == 1 and len(pipeline.steps) == 1


def test_list_project_files_sorted_newest_first(tmp_path):
    import os

    for i, name in enumerate(["a", "b", "c"]):
        path = tmp_path / f"{name}{pj.FILE_SUFFIX}"
        path.write_text("{}")
        os.utime(path, (1_000_000 + i * 100, 1_000_000 + i * 100))
    (tmp_path / "其他.txt").write_text("x")
    assert [p.name for p in pj.list_project_files(tmp_path)] == [f"c{pj.FILE_SUFFIX}", f"b{pj.FILE_SUFFIX}", f"a{pj.FILE_SUFFIX}"]
    assert pj.list_project_files(tmp_path / "不存在") == []


def test_compare_results_detects_keys_present_on_only_one_side():
    saved = {"regression": {"metrics": {"r2": 0.5, "n": 10}}}
    again = {"regression": {"metrics": {"r2": 0.5, "n": 10, "extra": 1.0}}}
    report = pj.compare_results(saved, again)
    assert any("只出現在其中一邊" in line and "extra" in line for line in report["迴歸分析"])
    report = pj.compare_results(again, saved)
    assert any("只出現在其中一邊" in line for line in report["迴歸分析"])
