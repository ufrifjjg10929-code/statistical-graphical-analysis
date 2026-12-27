"""產生「已知答案」的模擬資料 simulated_effects_demo.csv，用來驗證二次項／交互作用／類別影響的分析。

這是亂數模擬資料，不是任何晶圓廠的真實資料。刻意埋入的效應（真值）：
  Avg Thickness = 1000 + 0.55·(HF−500) + 0.20·(LF−100) − 0.5·(Gas−200)
                  + 0.006·(HF−500)·(LF−100)          ← HF × LF 交互作用
                  − 0.12·(Gas−200)²                  ← Gas Flow 二次項（開口向下）
                  + 15 若 Chamber = C 且 Recipe = RCP_HT  ← 只有「C 腔體 × HT 配方」異常偏高
                  + 常態雜訊（標準差 8）
Pressure 與 Lot ID 對厚度沒有任何影響（對照組）。
執行：python sample_data/generate_effects_demo.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261207)
n = 300
hf = rng.uniform(450, 550, n).round(1)
lf = rng.uniform(80, 120, n).round(1)
gas = rng.normal(200, 8, n).round(1)
pressure = rng.normal(4.0, 0.15, n).round(3)
chamber = rng.choice(["A", "B", "C"], n)
recipe = rng.choice(["RCP_STD", "RCP_HT"], n)
lot = np.array([f"LOT{(i // 30) + 1:02d}" for i in range(n)])
wafer = np.array([f"{(i % 25) + 1:02d}" for i in range(n)])
thickness = (
    1000 + 0.55 * (hf - 500) + 0.20 * (lf - 100) - 0.5 * (gas - 200)
    + 0.006 * (hf - 500) * (lf - 100) - 0.12 * (gas - 200) ** 2
    + 15 * ((chamber == "C") & (recipe == "RCP_HT")) + rng.normal(0, 8, n)
).round(2)
frame = pd.DataFrame({
    "Lot ID": lot, "Wafer ID": wafer, "Chamber": chamber, "Recipe": recipe, "HF Power": hf, "LF Power": lf,
    "Gas Flow": gas, "Pressure": pressure, "Avg Thickness": thickness,
})
out = Path(__file__).with_name("simulated_effects_demo.csv")
frame.to_csv(out, index=False, encoding="utf-8-sig")
print(f"已輸出 {out}（{len(frame)} 列）")
