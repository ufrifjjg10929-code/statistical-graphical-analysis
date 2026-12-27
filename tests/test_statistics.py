"""描述統計：已知答案（手算）＋ 與 numpy / pandas / scipy 獨立交叉驗證。"""
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from core import descriptive_stats as ds
from core.stat_utils import jmp_quantile
from tests.conftest import numeric_frame

DATA = [2, 4, 4, 4, 5, 5, 7, 9]  # 經典範例：平均 5、離差平方和 32


def moment_skew_kurt(values):
    """用定義式（動差）獨立算出 G1、G2，不使用 scipy。"""
    x = np.asarray(values, float)
    n = len(x)
    d = x - x.mean()
    m2, m3, m4 = (d**2).mean(), (d**3).mean(), (d**4).mean()
    g1 = m3 / m2**1.5
    g2 = m4 / m2**2 - 3
    big_g1 = g1 * math.sqrt(n * (n - 1)) / (n - 2)
    big_g2 = (n - 1) / ((n - 2) * (n - 3)) * ((n + 1) * g2 + 6)
    return big_g1, big_g2


def test_hand_calculated_known_answers():
    s = ds.describe_values(DATA)
    assert s["N"] == 8 and s["Missing"] == 0
    assert s["Mean"] == 5.0 and s["Median"] == 4.5
    assert s["Variance"] == pytest.approx(32 / 7) and s["Std"] == pytest.approx(math.sqrt(32 / 7))  # 分母 n−1
    assert (s["Min"], s["Max"], s["Range"]) == (2.0, 9.0, 7.0)
    # JMP 分位數：Q1 位於第 (8+1)×0.25 = 2.25 個 → 4；Q3 位於第 6.75 個 → 5 + 0.75×(7−5) = 6.5
    assert (s["Q1"], s["Q2"], s["Q3"], s["IQR"]) == (4.0, 4.5, 6.5, 2.5)
    g1, g2 = moment_skew_kurt(DATA)
    assert s["Skewness"] == pytest.approx(g1) == pytest.approx(0.81848755, abs=1e-6)
    assert s["Kurtosis"] == pytest.approx(g2) == pytest.approx(0.940625, abs=1e-6)


def test_quartiles_of_one_to_eleven():
    s = ds.describe_values(range(1, 12))
    assert (s["Q1"], s["Q2"], s["Q3"]) == (3.0, 6.0, 9.0)  # (11+1)×0.25 = 第 3 個；×0.75 = 第 9 個
    assert s["Skewness"] == pytest.approx(0.0, abs=1e-12) and s["Kurtosis"] == pytest.approx(-1.2)  # 均勻分布的超額峰度


def test_matches_numpy_pandas_scipy_on_random_data():
    rng = np.random.default_rng(11)
    x = rng.gamma(2.0, 3.0, size=137)
    s = ds.describe_values(x)
    series = pd.Series(x)
    assert s["Mean"] == pytest.approx(x.mean()) and s["Median"] == pytest.approx(np.median(x))
    assert s["Std"] == pytest.approx(series.std()) and s["Variance"] == pytest.approx(series.var())  # pandas 預設 ddof=1
    assert s["Min"] == x.min() and s["Max"] == x.max()
    assert s["Skewness"] == pytest.approx(series.skew()) == pytest.approx(stats.skew(x, bias=False))
    assert s["Kurtosis"] == pytest.approx(series.kurt()) == pytest.approx(stats.kurtosis(x, bias=False))
    g1, g2 = moment_skew_kurt(x)
    assert (s["Skewness"], s["Kurtosis"]) == pytest.approx((g1, g2))
    q = np.quantile(x, [0.25, 0.5, 0.75], method="weibull")
    assert (s["Q1"], s["Q2"], s["Q3"]) == pytest.approx(tuple(q)) and s["Q2"] == pytest.approx(s["Median"])
    assert s["IQR"] == pytest.approx(jmp_quantile(x, 0.75) - jmp_quantile(x, 0.25))


def test_missing_and_infinite_are_excluded_and_counted():
    s = ds.describe_values([1.0, 2.0, np.nan, 4.0, np.inf, -np.inf, 5.0], n_rows=9)  # 9 列中 5 筆有效
    assert s["N"] == 4 and s["Missing"] == 5 and s["Mean"] == pytest.approx(3.0) and s["Max"] == 5.0
    assert s["Std"] == pytest.approx(np.std([1, 2, 4, 5], ddof=1))


@pytest.mark.parametrize(
    "values, defined",
    [([], set()), ([7.0], {"Mean"}), ([1.0, 3.0], {"Mean", "Std", "Variance"}), ([1.0, 2.0, 4.0], {"Mean", "Std", "Variance", "Skewness"}),
     ([1.0, 2.0, 4.0, 9.0], {"Mean", "Std", "Variance", "Skewness", "Kurtosis"})],
)
def test_small_samples_report_only_what_is_defined(values, defined):
    s = ds.describe_values(values)
    optional = {"Mean", "Std", "Variance", "Skewness", "Kurtosis"}
    for name in optional:
        assert (not math.isnan(s[name])) == (name in defined), (len(values), name)
    assert s["N"] == len(values)


def test_constant_column_has_no_skew_or_kurtosis():
    s = ds.describe_values([5.0] * 10)
    assert s["Std"] == 0 and s["Range"] == 0 and math.isnan(s["Skewness"]) and math.isnan(s["Kurtosis"])


def test_describe_table_shape_and_order():
    df, schema = numeric_frame(a=DATA, b=list(range(8)))
    result = ds.describe(df, schema, ["a", "b"])
    assert list(result.table.columns) == ["變數", *ds.STAT_ORDER]
    assert result.table["變數"].tolist() == ["a", "b"] and result.table["N"].tolist() == [8, 8]
    assert result.table["N"].dtype.kind == "i" and not result.grouped


def test_grouped_statistics_match_pandas_groupby(sample_frame):
    data, schema = sample_frame
    result = ds.describe(data, schema, ["Avg Thickness", "Vth"], by="Chamber")
    table = result.table
    assert table["分組"].unique().tolist() == ["(全部)", "A", "B", "C", "(缺失)"]
    labels = data["Chamber"].astype(object).where(data["Chamber"].notna(), "(缺失)").astype(str)
    for variable in ("Avg Thickness", "Vth"):
        grouped = data[variable].groupby(labels)
        for level in ("A", "B", "C", "(缺失)"):
            row = table[(table["分組"] == level) & (table["變數"] == variable)].iloc[0]
            part = grouped.get_group(level)
            assert row["N"] == part.count() and row["Missing"] == len(part) - part.count()
            if part.count() >= 2:
                assert row["Mean"] == pytest.approx(part.mean()) and row["Std"] == pytest.approx(part.std())
            if part.count() >= 3:
                assert row["Skewness"] == pytest.approx(part.skew())
        overall = table[(table["分組"] == "(全部)") & (table["變數"] == variable)].iloc[0]
        assert overall["N"] == data[variable].count() and overall["Mean"] == pytest.approx(data[variable].mean())
    assert result.grouped and any("分成 4 組" in note for note in result.notes)


def test_group_without_overall_row_and_category_order(sample_frame):
    data, schema = sample_frame
    result = ds.describe(data, schema, ["Vth"], by="Recipe", include_overall=False)
    assert result.table["分組"].tolist() == ["RCP_HT", "RCP_STD"]  # 沿用 Category 的順序，沒有 (全部)
    assert result.table["N"].sum() == data["Vth"].count()


def test_group_counts_sum_to_total_rows(sample_frame):
    data, schema = sample_frame
    table = ds.describe(data, schema, ["Gas Flow"], by="Chamber", include_overall=False).table
    assert (table["N"] + table["Missing"]).sum() == len(data)  # 每一列都歸入某一組（含缺失組）


def test_sample_data_known_values(sample_frame):
    data, schema = sample_frame
    row = ds.describe(data, schema, ["Avg Thickness"]).table.iloc[0]
    values = data["Avg Thickness"].to_numpy(float)
    assert row["N"] == 255 and row["Missing"] == 0
    assert row["Mean"] == pytest.approx(values.mean()) and row["Mean"] == pytest.approx(996.765, abs=5e-4)
    assert row["Std"] == pytest.approx(21.3069, abs=5e-5)
    assert (row["Min"], row["Max"]) == pytest.approx((925.19, 1106.46))
    missing = ds.describe(data, schema, ["Gas Flow", "Pressure", "Vth", "Yield"]).table.set_index("變數")["Missing"].to_dict()
    assert missing == {"Gas Flow": 6, "Pressure": 5, "Vth": 9, "Yield": 7}  # 與資料前處理頁看到的缺失值一致


@pytest.mark.parametrize(
    "columns, by, message",
    [([], None, "至少選擇"), (["不存在"], None, "找不到欄位"), (["Lot ID"], None, "只能用於 Numeric"), (["Chamber"], None, "只能用於 Numeric"),
     (["Vth"], "不存在", "找不到分組欄位"), (["Vth"], "Vth", "不能同時"), (["Vth"], "HF Power", "只能使用 Categorical 或 Identifier")],
)
def test_invalid_requests_give_clear_errors(sample_frame, columns, by, message):
    data, schema = sample_frame
    with pytest.raises(ds.DescribeError, match=message):
        ds.describe(data, schema, columns, by=by)


def test_too_many_groups_is_rejected():
    df = pd.DataFrame({"v": np.arange(100.0), "g": [f"g{i}" for i in range(100)]})
    schema = {"v": {"dtype": "Float", "role": "Numeric"}, "g": {"dtype": "String", "role": "Categorical"}}
    with pytest.raises(ds.DescribeError, match="超過分組上限"):
        ds.describe(df, schema, ["v"], by="g")


def test_identifier_can_group_even_if_digits():
    df = pd.DataFrame({"v": [1.0, 2.0, 3.0, 4.0], "lot": ["001", "001", "002", "002"]})
    schema = {"v": {"dtype": "Float", "role": "Numeric"}, "lot": {"dtype": "String", "role": "Identifier"}}
    table = ds.describe(df, schema, ["v"], by="lot", include_overall=False).table
    assert table["分組"].tolist() == ["001", "002"] and table["Mean"].tolist() == [1.5, 3.5]


def test_infinite_values_are_treated_as_missing_with_a_note():
    df, schema = numeric_frame(v=[1.0, 2.0, np.inf, 4.0])
    result = ds.describe(df, schema, ["v"])
    assert result.table.iloc[0]["N"] == 3 and result.table.iloc[0]["Missing"] == 1 and any("Inf" in n for n in result.notes)


def test_remarks_flag_skew_tails_missing_and_small_samples():
    rng = np.random.default_rng(5)
    skewed = rng.lognormal(0, 1.0, 400)
    df, schema = numeric_frame(skewed=skewed, normal=rng.normal(size=400), flat=[3.0] * 400, sparse=[np.nan] * 300 + list(rng.normal(size=100)))
    remarks = "\n".join(ds.describe(df, schema, ["skewed", "normal", "flat", "sparse"]).remarks)
    assert "skewed：明顯偏態" in remarks and "右尾較長" in remarks
    assert "flat：所有值相同" in remarks and "sparse：缺失 300 筆（75%）" in remarks
    assert not any(line.startswith("normal") for line in remarks.splitlines())  # 常態資料不該被誤報
    tiny, schema2 = numeric_frame(t=[1.0, 2.0, 3.0, 10.0, 11.0])
    assert "只有 5 筆" in "\n".join(ds.describe(tiny, schema2, ["t"]).remarks)


def test_remarks_are_capped():
    rng = np.random.default_rng(1)
    cols = {f"c{i}": rng.lognormal(0, 1.5, 60) for i in range(15)}
    df, schema = numeric_frame(**cols)
    remarks = ds.describe(df, schema, list(cols)).remarks
    assert len(remarks) == ds.MAX_REMARKS + 1 and "另有" in remarks[-1]


def test_transposed_display(sample_frame):
    data, schema = sample_frame
    flipped = ds.transpose_for_display(ds.describe(data, schema, ["Vth", "Yield"]).table)
    assert flipped["統計項目"].tolist() == ds.STAT_ORDER and list(flipped.columns) == ["統計項目", "說明", "Vth", "Yield"]
    grouped = ds.transpose_for_display(ds.describe(data, schema, ["Vth"], by="Recipe").table)
    assert {"(全部) / Vth", "RCP_HT / Vth", "RCP_STD / Vth"} <= set(grouped.columns)


def test_large_data_runs_and_stays_correct():
    rng = np.random.default_rng(2)
    values = rng.normal(100, 5, 300_000)
    df, schema = numeric_frame(v=values)
    row = ds.describe(df, schema, ["v"]).table.iloc[0]
    assert row["N"] == 300_000 and row["Mean"] == pytest.approx(values.mean()) and row["Std"] == pytest.approx(values.std(ddof=1))
