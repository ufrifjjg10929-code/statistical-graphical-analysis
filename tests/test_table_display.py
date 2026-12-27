"""表格顯示輔助：空值要顯示為「—」，不能是「None」或「nan」。"""
import numpy as np
import pandas as pd

from utils import table_display as td


def test_nan_none_and_inf_become_dash():
    assert [td.format_value(v, "{:.3f}") for v in (1.23456, np.nan, None, np.inf, pd.NA)] == ["1.235", "—", "—", "—", "—"]
    assert td.format_value(7, "{:d}") == "7" and td.format_value("abc", "{:.2f}") == "abc"  # 格式不符時原樣輸出


def test_only_listed_columns_are_converted():
    df = pd.DataFrame({"名稱": ["a", "b"], "值": [0.123456, np.nan], "n": [3, 40]})
    out = td.to_text_table(df, {"值": "{:.3g}", "n": "{:d}", "不存在": "{:.1f}"})
    assert out["名稱"].tolist() == ["a", "b"] and out["值"].tolist() == ["0.123", "—"] and out["n"].tolist() == ["3", "40"]
    assert df["值"].isna().iloc[1]  # 不改動原表


def test_descriptive_table_shows_dash_for_undefined_stats(sample_frame):
    from core import descriptive_stats as ds

    data, schema = sample_frame
    table = ds.describe(data, schema, ["HF Power"], by="Chamber").table
    text = td.to_text_table(table, {c: "{:.6g}" for c in ds.STAT_ORDER[2:]})
    missing_group = text[text["分組"] == "(缺失)"].iloc[0]  # 只有 2 筆 → 偏態、峰度算不出來
    assert missing_group["Skewness"] == "—" and missing_group["Kurtosis"] == "—"
    assert not text.astype(str).apply(lambda col: col.str.contains("None|nan")).any().any()
