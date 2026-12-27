"""Graph Builder 的圖表定義：圖表種類、各欄位槽位可用的欄位角色、預設設定。

不依賴 Streamlit 或 Plotly，頁面與圖表引擎共用同一份定義。
設定（spec）是純 dict，可直接存成 JSON。
"""
from __future__ import annotations

CHART_ORDER = ["scatter", "histogram", "box", "line", "bar", "violin", "heatmap", "regression", "residual", "splom"]
CHART_NAMES = {
    "scatter": "散佈圖 Scatter Plot",
    "histogram": "直方圖 Histogram",
    "box": "盒鬚圖 Box Plot",
    "line": "折線圖 Line Chart",
    "bar": "長條圖 Bar Chart",
    "violin": "小提琴圖 Violin Plot",
    "heatmap": "相關性熱圖 Correlation Heatmap",
    "regression": "迴歸圖 Regression Plot",
    "residual": "殘差圖 Residual Plot",
    "splom": "散佈矩陣 Scatter Matrix",
}

NUMERIC = ("Numeric",)
GROUP = ("Categorical", "Identifier", "Numeric")  # Numeric 只有在值很少（≤8 種）時才能當分組
CATEGORY_AXIS = ("Categorical", "Identifier", "Numeric")  # Numeric 只有在值不多時才能當類別軸

# 每種圖表可使用的欄位槽位，以及各槽位允許的欄位角色
SLOT_ROLES = {
    "scatter": {"x": ("Numeric", "DateTime"), "y": NUMERIC, "color": GROUP, "size": NUMERIC, "facet": GROUP},
    "histogram": {"x": NUMERIC, "color": GROUP, "facet": GROUP},
    "box": {"x": CATEGORY_AXIS, "y": NUMERIC, "color": GROUP, "facet": GROUP},
    "line": {"x": ("Numeric", "DateTime", "Categorical", "Identifier"), "y": NUMERIC, "color": GROUP, "facet": GROUP},
    "bar": {"x": CATEGORY_AXIS, "y": NUMERIC, "color": GROUP, "facet": GROUP},
    "violin": {"x": CATEGORY_AXIS, "y": NUMERIC, "color": GROUP, "facet": GROUP},
    "heatmap": {"cols": NUMERIC},
    "regression": {"x": NUMERIC, "y": NUMERIC, "color": GROUP, "facet": GROUP},
    "residual": {"x": NUMERIC, "y": NUMERIC, "color": GROUP, "facet": GROUP},
    "splom": {"cols": NUMERIC, "color": GROUP},
}
REQUIRED = {
    "scatter": ["x", "y"], "histogram": ["x"], "box": ["y"], "line": ["x", "y"], "bar": ["x"],
    "violin": ["y"], "heatmap": ["cols"], "regression": ["x", "y"], "residual": ["x", "y"], "splom": ["cols"],
}
SLOT_LABELS = {
    "x": "X 軸", "y": "Y 軸", "color": "顏色／分組（Overlay）", "size": "點的大小", "facet": "Facet／By Group（分格）", "cols": "數值欄位",
}
# 各圖表中某些槽位的用法說明（顯示在欄位選擇器下方）
SLOT_HINTS = {
    "box": {"x": "不選時，若有「顏色／分組」就以分組當作 X 軸。"},
    "violin": {"x": "不選時，若有「顏色／分組」就以分組當作 X 軸。"},
    "bar": {"y": "不選 Y 時，改為計算各類別的筆數。"},
    "histogram": {"x": "要看分布的數值欄位。"},
    "scatter": {"color": "選數值欄位（超過 8 種值）時改為連續色階。"},
}
COLS_LIMITS = {"heatmap": (2, 20), "splom": (2, 8)}

# 各圖表會顯示哪些額外選項（頁面依此產生控制項）
OPTIONS = {
    "scatter": ["show_mean", "show_sd"],
    "histogram": ["bins", "barmode", "histnorm", "show_mean", "show_sd"],
    "box": ["points", "show_mean", "show_sd"],
    "violin": ["points", "show_box", "show_mean"],
    "line": ["agg", "markers", "show_mean", "show_sd", "show_ci"],
    "bar": ["agg", "show_sd", "show_ci", "y_from_zero"],
    "heatmap": ["method", "show_values", "show_sig"],
    "regression": ["degree", "show_ci", "show_equation"],
    "residual": ["degree", "resid_axis", "show_sd"],
    "splom": ["show_upper"],
}

AGG_NAMES = {"mean": "平均值", "median": "中位數", "sum": "總和", "count": "筆數", "none": "不彙總（原始資料）"}
HISTNORM_NAMES = {"count": "筆數", "percent": "百分比（%）", "density": "密度"}
BARMODE_NAMES = {"overlay": "重疊（Overlay）", "stack": "堆疊（Stack）"}
POINTS_NAMES = {"outliers": "只顯示離群點", "all": "顯示全部資料點", "none": "不顯示資料點"}
METHOD_NAMES = {"pearson": "Pearson", "spearman": "Spearman", "kendall": "Kendall"}
DEGREE_NAMES = {1: "一次（直線）", 2: "二次", 3: "三次"}
RESID_AXIS_NAMES = {"predicted": "預測值（Predicted）", "x": "X 變數"}

DEFAULT_SPEC = {
    "chart": "scatter",
    "x": None, "y": None, "color": None, "size": None, "facet": None, "cols": [],
    "title": "", "x_title": "", "y_title": "",
    "show_legend": True, "color_single": "", "point_size": 7, "opacity": 0.8,
    "show_mean": False, "show_sd": False, "show_ci": False,
    "bins": 0, "barmode": "overlay", "histnorm": "count",
    "points": "outliers", "show_box": True,
    "agg": "mean", "markers": True, "y_from_zero": True,
    "method": "pearson", "show_values": True, "show_sig": False,
    "degree": 1, "show_equation": True, "resid_axis": "predicted",
    "show_upper": False,
}
SPEC_FIELDS = list(DEFAULT_SPEC)

# 各種上限（避免圖表無法閱讀或瀏覽器卡住）
MAX_COLOR_GROUPS = 8
MAX_FACETS = 12
MAX_X_LEVELS = 60
MAX_POINTS = 50_000
MAX_SPLOM_POINTS = 5_000
GL_THRESHOLD = 20_000  # 資料點超過這個數量改用 WebGL 繪製
