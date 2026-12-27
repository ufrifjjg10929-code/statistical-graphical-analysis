"""迴歸分析頁：簡單／多元線性迴歸、多項式（2、3 次）、交互作用，以及完整的殘差診斷。"""
import streamlit as st

from core import regression as rg
from core import residual_diagnostics as rd
from utils import regression_panel as panel
from utils import session_manager as session

ALPHAS = [0.10, 0.05, 0.01]

st.title("迴歸分析")
session.show_flash()

sk, ensure = session.widget_keys("rg_s_")
df, schema, source = session.select_source(ensure)
numeric = [c for c in df.columns if schema[c]["role"] == "Numeric"]
identifiers = [c for c in df.columns if schema[c]["role"] == "Identifier"]
if len(numeric) < 2:
    st.warning(f"迴歸分析至少需要 2 個 Numeric 欄位（1 個 Y、1 個以上的 X），目前只有 {len(numeric)} 個。請到「資料匯入」檢查欄位型態。")
    st.stop()
st.caption(f"{len(df):,} 列 × {df.shape[1]} 欄；可當 Y 或 X 的 Numeric 欄位 {len(numeric)} 個。")
if identifiers:
    st.caption("不能當 X 的識別碼欄位：" + "、".join(identifiers) + "（識別碼即使是數字，也不是連續數值）。")
mode = session.theme_mode()
token = session.data_token(source)


def cached(key: tuple, build):
    """只保留最近幾筆計算結果；資料、處理步驟或設定改變就重算。"""
    store = st.session_state.setdefault("rg_cache", {})
    full = (token, *key)
    if full not in store:
        if len(store) >= 12:
            store.pop(next(iter(store)))
        store[full] = build()
    return store[full]


# ---------------------------------------------------------------- 模型設定
st.markdown("#### 模型設定")
top = st.columns([1.2, 3], gap="large")
y = top[0].selectbox("Y（Response，要解釋的數值欄位）", numeric, key=ensure("y", numeric[-1], numeric))
x_candidates = [c for c in numeric if c != y]
previous = st.session_state.get(sk("x"))
if previous is None:
    st.session_state[sk("x")] = x_candidates[: min(3, len(x_candidates))]
else:
    kept = [c for c in previous if c in x_candidates]  # 換了 Y 之後，原本選的 X 若就是新的 Y 要拿掉
    st.session_state[sk("x")] = kept if kept or not previous else x_candidates[: min(3, len(x_candidates))]
xs = top[1].multiselect(f"X（Predictors，1～{rg.MAX_X} 個數值欄位）", x_candidates, key=sk("x"), placeholder="選擇數值欄位")

opts = st.columns([1.2, 1, 1, 1, 1])
degree = opts[0].selectbox("多項式階數（Degree）", list(rg.DEGREES), key=ensure("degree", 1, list(rg.DEGREES)), format_func=lambda d: rg.DEGREE_NAMES[d])
interaction = opts[1].checkbox("交互作用（X₁ × X₂）", key=ensure("interaction", False), disabled=len(xs) < 2,
                               help="加入每一對 X 的乘積項；需要至少 2 個 X。")
intercept = opts[2].checkbox("包含截距（Intercept）", key=ensure("intercept", True),
                             help="除非 X = 0 時 Y 必為 0，否則請保留截距；取消後 R² 的算法會改變。")
alpha = opts[3].selectbox("顯著水準 α", ALPHAS, key=ensure("alpha", 0.05, ALPHAS), format_func=lambda a: f"{a:g}")
interaction_on = bool(interaction) and len(xs) >= 2

if not xs:
    st.info("請至少選擇 1 個 X 欄位。")
    st.stop()

spec = rg.ModelSpec(y=y, xs=tuple(xs), degree=int(degree), interactions=interaction_on, intercept=bool(intercept), alpha=float(alpha))
n_terms = rg.n_params(spec)
opts[4].metric("模型參數個數", n_terms, help=f"含截距；上限 {rg.MAX_TERMS} 個。")
if not intercept:
    st.warning("沒有截距：X 不置中，R² 改以 Σy² 為基準，不能與有截距的模型比較。")

try:
    with st.spinner("計算迴歸與殘差診斷中…"):
        result = cached(("fit", spec), lambda: rg.fit(df, schema, spec))
        diag = cached(("diag", spec), lambda: rd.diagnose(result, df, schema, alpha))
except rg.RegressionError as exc:
    st.warning(str(exc))
    st.stop()

tab_model, tab_diag, tab_influence, tab_predict, tab_limits = st.tabs(["模型結果", "殘差診斷", "共線性與異常點", "預測", "說明與限制"])
with tab_model:
    panel.model_tab(result, diag, mode)
    panel.export_button(result, diag, session.SOURCE_NAMES[source])
with tab_diag:
    panel.diagnostics_tab(result, diag, df, schema, mode, ensure)
with tab_influence:
    panel.influence_tab(result, diag, mode)
with tab_predict:
    panel.prediction_tab(result, diag, mode, ensure, session.SOURCE_NAMES[source])
with tab_limits:
    panel.limits_tab(result)
