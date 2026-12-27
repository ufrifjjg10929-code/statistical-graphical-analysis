"""產生模擬半導體製程資料（純亂數模擬，非任何晶圓廠的真實資料）。

用法：python sample_data/generate_sample_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT = Path(__file__).parent


def build_dataset(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_lots, wafers_per_lot = 10, 25
    n = n_lots * wafers_per_lot

    lot = np.repeat([f"SIM{i:04d}" for i in range(1, n_lots + 1)], wafers_per_lot)
    wafer = np.tile([f"{i:02d}" for i in range(1, wafers_per_lot + 1)], n_lots)
    date = np.repeat(pd.date_range("2026-01-05", periods=n_lots, freq="7D"), wafers_per_lot)
    chamber = rng.choice(["A", "B", "C"], size=n)
    recipe = np.repeat(rng.choice(["RCP_STD", "RCP_HT"], size=n_lots), wafers_per_lot)

    hf = rng.uniform(450, 550, n).round(1)
    lf = rng.uniform(80, 120, n).round(1)
    gas = rng.normal(200, 8, n).round(1)
    pressure = rng.normal(4.0, 0.15, n).round(3)

    chamber_offset = pd.Series(chamber).map({"A": 0.0, "B": 6.0, "C": -4.0}).to_numpy()
    thickness = (
        1000 + 0.60 * (hf - 500) + 0.35 * (lf - 100) + 0.80 * (gas - 200)
        - 15 * (pressure - 4.0) - 0.004 * (hf - 500) ** 2 + chamber_offset + rng.normal(0, 5, n)
    )
    vth = 0.450 + 0.0006 * (thickness - 1000) + rng.normal(0, 0.006, n)
    idsat = 600 - 700 * (vth - 0.450) + rng.normal(0, 4, n)
    yield_pct = np.clip(96 - 0.12 * np.abs(thickness - 1000) + rng.normal(0, 1.2, n), 0, 100)

    df = pd.DataFrame(
        {
            "Lot ID": lot, "Wafer ID": wafer, "Measure Date": date, "Chamber": chamber,
            "Recipe": recipe, "HF Power": hf, "LF Power": lf, "Gas Flow": gas,
            "Pressure": pressure, "Avg Thickness": thickness.round(2), "Vth": vth.round(4),
            "Idsat": idsat.round(2), "Yield": yield_pct.round(2),
        }
    )

    # 離群值
    for row, column, delta in [(12, "Avg Thickness", 90), (77, "Avg Thickness", -85),
                               (140, "Vth", 0.12), (201, "Idsat", -110), (233, "Yield", -25)]:
        df.loc[row, column] += delta
    # 缺失值：5 個欄位，共 28 格
    for column, count in [("Gas Flow", 6), ("Pressure", 5), ("Vth", 8), ("Yield", 7), ("Chamber", 2)]:
        df.loc[rng.choice(n, size=count, replace=False), column] = np.nan
    # 重複資料：複製 5 列附在最後
    duplicated = df.iloc[[3, 45, 90, 150, 222]]
    return pd.concat([df, duplicated], ignore_index=True)


def main() -> None:
    df = build_dataset()
    with pd.ExcelWriter(OUTPUT / "simulated_process_data.xlsx", engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="SIMULATED_DATA", index=False)
        pd.DataFrame({"說明": ["本檔為亂數模擬資料，僅供程式測試，非真實晶圓廠資料。"]}).to_excel(
            writer, sheet_name="README", index=False
        )
    df.to_csv(OUTPUT / "simulated_process_data.csv", index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    chinese = df.rename(
        columns={"Lot ID": "批號", "Wafer ID": "片號", "Measure Date": "量測日期", "Chamber": "腔體",
                 "Recipe": "配方", "Avg Thickness": "平均膜厚", "Yield": "良率"}
    )
    chinese.to_csv(OUTPUT / "simulated_process_data_big5.csv", index=False, encoding="cp950", date_format="%Y-%m-%d")
    print(f"已產生模擬資料：{len(df)} 列 × {df.shape[1]} 欄")


if __name__ == "__main__":
    main()
