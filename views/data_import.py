import streamlit as st

from core import data_loader as loader
from core import data_validator as validator
from utils import session_manager as session
from utils.file_handler import format_size

st.title("資料匯入")


def import_section() -> None:
    uploaded = st.file_uploader(
        "選擇 Excel 或 CSV 檔案",
        type=["xlsx", "xls", "csv"],
        key=f"uploader_{session.uploader_version()}",
    )
    if uploaded is None:
        return

    content = uploaded.getvalue()
    sheet, encoding, delimiter = None, "自動", None
    try:
        if loader.get_extension(uploaded.name) == ".csv":
            left, middle, right = st.columns(3)
            encoding = left.selectbox("文字編碼", loader.ENCODING_CHOICES)
            choice = middle.selectbox("分隔符號", [*loader.DELIMITER_CHOICES, "自訂"])
            if choice == "自訂":
                delimiter = right.text_input("自訂分隔符號（單一字元）", max_chars=1) or None
                if delimiter is None:
                    st.info("請輸入分隔符號。")
                    return
            else:
                delimiter = loader.DELIMITER_CHOICES[choice]
        else:
            sheet = st.selectbox("工作表（Sheet）", loader.list_sheets(content, uploaded.name))

        replacing = session.get_dataset() is not None
        label = "匯入並取代目前資料" if replacing else "匯入資料"
        if st.button(label, type="primary"):
            with st.spinner("讀取資料並判斷欄位型態中…"):
                result = loader.load_file(content, uploaded.name, sheet, encoding, delimiter)
                session.set_dataset(content, uploaded.name, result)
            st.rerun()
    except loader.DataLoadError as exc:
        st.error(str(exc))


def overview_section(dataset: session.Dataset) -> None:
    st.divider()
    source = [f"檔案：{dataset.file_name}（{format_size(dataset.file_size)}）"]
    if dataset.sheet:
        source.append(f"工作表：{dataset.sheet}")
    if dataset.encoding:
        shown = {"\t": "Tab"}.get(dataset.delimiter, dataset.delimiter)
        source.append(f"編碼：{dataset.encoding}")
        source.append(f"分隔符號：{shown}")
    st.caption("　|　".join(source))

    summary = validator.summarize_dataset(dataset.data)
    cards = st.columns(4)
    cards[0].metric("資料筆數", f"{summary['rows']:,}")
    cards[1].metric("欄位數量", f"{summary['columns']:,}")
    cards[2].metric("缺失值（格）", f"{summary['missing_cells']:,}")
    cards[3].metric("重複資料（列）", f"{summary['duplicate_rows']:,}", help="完全相同的列，不含第一次出現的那一列。")

    messages = dataset.load_notes + dataset.warnings
    if messages:
        with st.expander(f"資料提醒（{len(messages)} 項）", expanded=True):
            for message in messages:
                st.warning(message)

    st.subheader("資料預覽")
    n_rows = st.number_input("顯示前幾筆", min_value=1, max_value=len(dataset.data), value=min(100, len(dataset.data)))
    st.dataframe(dataset.data.head(int(n_rows)), width="stretch")

    st.subheader("欄位資訊")
    st.dataframe(validator.summarize_columns(dataset.data, dataset.schema), width="stretch", hide_index=True)


def schema_section(dataset: session.Dataset) -> None:
    st.subheader("修改欄位型態")
    st.caption(
        "只有角色為 Numeric 的欄位會進入平均、相關性與迴歸分析。"
        "Lot / Wafer / Die 等識別碼請維持 Identifier。轉換永遠以原始資料為基礎，可隨時改回。"
    )
    table = validator.summarize_columns(dataset.data, dataset.schema)[["欄位名稱", "資料型態", "分析角色"]]
    pipeline = session.get_pipeline()
    if pipeline is not None and pipeline.steps:
        st.warning(f"注意：目前已有 {len(pipeline.steps)} 個資料前處理步驟。修改欄位型態會清除這些步驟（原始資料不受影響）。")
    with st.form(f"schema_form_{session.dataset_version()}"):
        edited = st.data_editor(
            table,
            hide_index=True,
            width="stretch",
            disabled=["欄位名稱"],
            column_config={
                "資料型態": st.column_config.SelectboxColumn(options=validator.DATA_TYPES, required=True),
                "分析角色": st.column_config.SelectboxColumn(options=validator.ROLES, required=True),
            },
            key=f"schema_editor_{session.dataset_version()}",
        )
        allow_loss = st.checkbox("允許無法轉換的值變成缺失值（原始資料不受影響）")
        submitted = st.form_submit_button("套用型態設定")

    if not submitted:
        return

    schema = {
        row["欄位名稱"]: validator.resolve_schema_edit(
            dataset.schema[row["欄位名稱"]], {"dtype": row["資料型態"], "role": row["分析角色"]}
        )
        for row in edited.to_dict("records")
    }
    errors = validator.validate_schema(schema)
    if errors:
        for error in errors:
            st.error(error)
        return

    changed = [name for name in schema if schema[name]["dtype"] != dataset.schema[name]["dtype"]]
    losses = {}
    for name in changed:
        _, failed = validator.convert_column(dataset.raw[name], schema[name]["dtype"])
        if failed:
            losses[name] = failed
    if losses and not allow_loss:
        for name, count in losses.items():
            st.error(f"「{name}」有 {count} 筆無法轉成 {schema[name]['dtype']}。")
        st.info("尚未套用。若確定要把這些值當成缺失值，請勾選上方選項後再按一次。")
        return

    removed = session.update_schema(schema)
    if removed:
        session.flash(f"欄位型態已更新。因型態改變，原有的 {removed} 個資料前處理步驟已清除，請重新處理。", "warning")
    else:
        session.flash("欄位型態已更新。")
    st.rerun()


session.show_flash()
import_section()
current = session.get_dataset()
if current is not None:
    overview_section(current)
    schema_section(current)
    st.divider()
    if st.button("清除目前資料"):
        session.clear_dataset()
        st.rerun()
