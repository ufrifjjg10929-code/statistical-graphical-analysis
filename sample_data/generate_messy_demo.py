"""產生「格式雜亂」的虛構銷售資料 messy_sales_demo.xlsx，用來練習指定標題列與欄位分割。

姓名、生日、居住地、產品與金額全部是亂數虛構，不對應任何真實人物或交易。
刻意加入：報表標題列、一格塞多筆資料、1 列重複、1 列全空、3 個帶單位的單價、11 個缺少的數量。
執行：python sample_data/generate_messy_demo.py
"""
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from openpyxl import Workbook

OUTPUT = Path(__file__).with_name("messy_sales_demo.xlsx")
HEADER = ["姓名,性別,生日,居住地", "生日", "性別", "產品", "單價", "銷售日期", "數量"]
PRODUCTS = [("文具 - 筆記本", 60), ("文具 - 原子筆", 25), ("文具 - 資料夾", 45), ("家用 - 水杯", 180), ("家用 - 毛巾", 120),
            ("家用 - 檯燈", 890), ("戶外 - 雨傘", 350), ("戶外 - 背包", 1280), ("電子 - 滑鼠", 490), ("電子 - 鍵盤", 990)]


def build_rows(seed: int = 20261226) -> list[list]:
    """回傳標題列以下的 298 列。"""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(1, 297):
        gender = "女" if rng.random() < 0.5 else "男"
        birthday = datetime(1960, 1, 1) + timedelta(days=int(rng.integers(0, 16000)))
        if i == 1:
            gender, birthday = "女", datetime(2000, 1, 1)
        area = f"臺灣測試市{'ABCDEFGH'[i % 8 - 1]}區"
        product, price = PRODUCTS[int(rng.integers(len(PRODUCTS)))]
        sold = datetime(2024, 1, 1) + timedelta(days=int(rng.integers(0, 730)))
        rows.append([f"測試{i:03d},{gender},{birthday:%Y-%m-%d},{area}", birthday, gender, product, price, sold, int(rng.integers(1, 4))])
    for i in (40, 120, 200):
        rows[i][4] = "890NTD"
    for i in rng.choice(np.arange(10, 296), size=11, replace=False):
        rows[i][6] = None
    rows.insert(1, list(rows[0]))  # 重複列
    rows.insert(7, [None] * 7)  # 全空列
    return rows


def main() -> None:
    book = Workbook()
    sheet = book.active
    sheet.title = "SIMULATED_SALES"
    sheet.append(["產品銷售紀錄"])
    sheet.append(HEADER)
    for r, row in enumerate(build_rows(), start=3):
        for c, value in enumerate(row, start=1):
            sheet.cell(r, c, value)
    book.save(OUTPUT)
    print(f"已輸出 {OUTPUT.name}")


if __name__ == "__main__":
    main()
