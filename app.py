"""Statistical Graphical Analysis 入口：設定頁面導覽。啟動方式：streamlit run app.py"""
import streamlit as st

from utils import session_manager as session


st.set_page_config(page_title="Statistical Graphical Analysis 工程數據分析", page_icon="📊", layout="wide")
session.init_state()

# 換頁時 Streamlit 會清掉沒有顯示的元件狀態；重新指定一次，讓 Graph Builder 的設定在跨頁後仍保留
for _key in [k for k in st.session_state if k.startswith(session.KEEP_PREFIXES)]:
    st.session_state[_key] = st.session_state[_key]

pages = [
    st.Page("views/home.py", title="首頁", default=True),
    st.Page("views/data_import.py", title="資料匯入"),
    st.Page("views/data_processing.py", title="資料前處理", url_path="data_processing"),
    st.Page("views/graph_builder.py", title="Graph Builder", url_path="graph_builder"),
    st.Page("views/descriptive_statistics.py", title="描述統計", url_path="descriptive_statistics"),
    st.Page("views/correlation.py", title="相關性分析", url_path="correlation"),
    st.Page("views/regression.py", title="迴歸分析", url_path="regression"),
    st.Page("views/project_export.py", title="專案與匯出", url_path="project_export"),
]
navigation = st.navigation(pages)

dataset = session.get_dataset()
with st.sidebar:
    if dataset is None:
        st.caption("尚未匯入資料")
    else:
        st.caption(f"目前資料：{dataset.file_name}")
        st.caption(f"原始：{len(dataset.data):,} 列 × {dataset.data.shape[1]} 欄")
        processed = session.processed_state()
        if processed is not None:
            st.caption(f"處理後：{len(processed.df):,} 列 × {processed.df.shape[1]} 欄")

navigation.run()
