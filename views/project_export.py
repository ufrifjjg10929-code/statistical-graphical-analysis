"""專案與匯出頁：儲存／載入專案（分析流程），以及處理後資料、分析結果、圖表的匯出。"""
import io
import json
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from core import data_loader as loader
from core import project as pj
from core import report as rp
from core.pipeline import describe_step
from utils import export_bundle as bundle
from utils import report_pdf
from utils import export_manager, file_handler, table_display
from utils import project_session as ps
from utils import session_manager as session

MIME_XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
PAGE_GROUPS = {"gb_s_": "Graph Builder", "ds_s_": "描述統計", "co_s_": "相關性分析", "rg_s_": "迴歸分析"}
LOADED = "pj_loaded"  # 最近載入的專案（用來驗證結果）
BUILT = "pj_built"  # 最近產生、等著下載的專案檔
EXPORTS = "pj_exports"  # 最近產生的匯出內容
REPORT = "pj_pdf_report"  # 最近產生的 PDF 結論報告

st.title("專案與匯出")
session.show_flash()

dataset, pipeline = session.get_dataset(), session.get_pipeline()
tab_project, tab_export = st.tabs(["專案：儲存與載入", "匯出結果"])


def show_messages(messages: list[tuple[str, str]]) -> None:
    for level, text in messages:
        getattr(st, level)(text)


def configured_pages(settings: dict) -> list[str]:
    return [name for prefix, name in PAGE_GROUPS.items() if any(k.startswith(prefix) for k in settings)]


def project_summary(project: dict) -> None:
    ref = pj.source_ref(project)
    st.markdown(f"**{project['name']}**" + (f"　（儲存於 {project['saved_at'].replace('T', ' ')}）" if project["saved_at"] else ""))
    if project["notes"]:
        st.caption(project["notes"])
    cols = st.columns(4)
    cols[0].metric("資料檔", ref.file_name)
    cols[1].metric("前處理步驟", len(project["pipeline"]["steps"]))
    cols[2].metric("已設定的分析頁", len(configured_pages(project["settings"])))
    cols[3].metric("已儲存的圖表設定", len(project["graph_configs"]))
    detail = [f"資料檔大小 {file_handler.format_size(ref.file_size)}", f"SHA-256 {ref.sha256[:12]}…"]
    if ref.sheet:
        detail.append(f"工作表「{ref.sheet}」")
    if ref.encoding:
        detail.append(f"編碼 {ref.encoding}")
    if ref.path:
        detail.append(f"記錄的路徑：{ref.path}")
    st.caption("　|　".join(detail))
    if project["results"]:
        names = "、".join(pj.RESULT_NAMES.get(k, k) for k in project["results"])
        st.caption(f"專案內有分析結果摘要：{names}（載入後可以重新計算並逐項比對）。")


# ====================================================================== 專案
with tab_project:
    st.markdown("#### 儲存專案")
    st.caption("專案檔只保存「分析流程」：資料檔的引用資訊（檔名、SHA-256）、欄位型態、前處理步驟、各頁設定、已儲存的圖表設定與結果摘要。**不包含資料本身**，資料檔請自行保管。")
    if dataset is None or pipeline is None:
        st.info("尚未匯入資料，沒有可以保存的流程。要接著做先前的專案，請看下方「載入專案」（載入時會一併讀入資料檔）。")
    else:
        settings_now = pj.collect_settings(st.session_state)
        graphs_now = st.session_state.get(ps.SAVED_GRAPHS, {})
        cols = st.columns(4)
        cols[0].metric("資料檔", dataset.file_name)
        cols[1].metric("前處理步驟", len(pipeline.steps))
        cols[2].metric("已設定的分析頁", len(configured_pages(settings_now)))
        cols[3].metric("已儲存的圖表設定", len(graphs_now))
        stem = dataset.file_name.rsplit(".", 1)[0]
        name = st.text_input("專案名稱", value=f"{stem} 分析", key="pj_name", max_chars=pj.MAX_NAME_LENGTH)
        notes = st.text_area("備註（選填）", key="pj_notes", height=70, max_chars=2000, placeholder="例如：Chamber 比較、膜厚模型第一版")
        path_note = st.text_input("資料檔的完整路徑（選填）", key="pj_path", placeholder=r"例如：D:\data\lot123.xlsx",
                                  help="瀏覽器上傳檔案時，程式拿不到檔案原本的位置。填了之後，下次載入專案會先從這個路徑找資料檔；不填也可以，載入時再指定。")
        include_results = st.checkbox("同時保存分析結果摘要（描述統計表、相關矩陣、迴歸指標）", value=True, key="pj_results",
                                      help="只保存各分析頁目前已設定的分析。載入專案後可以重新計算並與這份摘要逐項比對，確認結果可重現。")
        left, right = st.columns(2)
        target_name = pj.safe_file_stem(name) + pj.FILE_SUFFIX
        exists = (ps.PROJECTS_DIR / target_name).exists()
        overwrite = True
        if exists:
            overwrite = left.checkbox(f"覆蓋已存在的「{target_name}」", key="pj_overwrite")
        if left.button("儲存到 projects 資料夾", type="primary", disabled=not name.strip() or (exists and not overwrite)):
            try:
                with st.spinner("計算並保存中…"):
                    project = ps.capture(name, notes, path_note, include_results)
                    saved_path = ps.save_to_folder(project, overwrite=overwrite)
                session.flash(f"已儲存：{saved_path}")
                st.rerun()
            except (pj.ProjectError, OSError) as exc:
                st.error(f"儲存失敗：{exc}")
        if right.button("產生專案檔（下載用）", disabled=not name.strip()):
            try:
                with st.spinner("計算中…"):
                    project = ps.capture(name, notes, path_note, include_results)
                    st.session_state[BUILT] = {"name": target_name, "bytes": pj.project_to_bytes(project)}
            except pj.ProjectError as exc:
                st.error(f"產生失敗：{exc}")
        built = st.session_state.get(BUILT)
        if built:
            right.download_button(f"下載 {built['name']}", built["bytes"], built["name"], "application/json", key="pj_download")

    st.divider()
    st.markdown("#### 載入專案")
    st.caption("載入會取代目前的資料與所有分析頁的設定。資料檔會依序從：專案記錄的路徑、`projects`、`sample_data` 與程式資料夾中尋找，並用 SHA-256 確認內容與儲存時相同。")
    files = pj.list_project_files(ps.PROJECTS_DIR)
    labels = {str(p): f"{p.name}（{datetime.fromtimestamp(p.stat().st_mtime):%Y-%m-%d %H:%M}）" for p in files}
    choice = st.selectbox("projects 資料夾中的專案", [""] + list(labels), format_func=lambda k: "（請選擇）" if not k else labels[k], key="pj_pick")
    uploaded = st.file_uploader("或上傳專案檔（.sga.json）", type=["json"], key="pj_upload")

    raw_project = None
    project_dir = None
    if uploaded is not None:
        raw_project, project_dir = uploaded.getvalue(), None
    elif choice:
        try:
            raw_project, project_dir = Path(choice).read_bytes(), Path(choice).parent
        except OSError as exc:
            st.error(f"無法讀取專案檔：{exc}")
    if raw_project is None:
        st.info("請選擇或上傳一個專案檔。")
    else:
        try:
            project = pj.project_from_bytes(raw_project)
        except pj.ProjectError as exc:
            st.error(str(exc))
            project = None
        if project is not None:
            project_summary(project)
            ref = pj.source_ref(project)
            search = [d for d in [project_dir, ps.PROJECTS_DIR, ps.SAMPLE_DIR, ps.ROOT, Path.cwd()] if d is not None]
            found, tried = pj.find_source_file(ref, search)
            content, file_name, matches = None, ref.file_name, False

            if found is not None:
                st.success(f"已找到資料檔：{found}（內容與儲存專案時相同）")
                content, file_name, matches = found.read_bytes(), found.name, True
            elif dataset is not None and dataset.file_hash == ref.sha256 and dataset.content:
                st.success(f"目前已匯入的「{dataset.file_name}」與專案的資料檔內容相同，將直接使用。")
                content, file_name, matches = dataset.content, dataset.file_name, True
            else:
                st.warning("找不到專案記錄的資料檔（可能已被移動、改名或內容已改變）。請重新指定資料來源。")
                with st.expander("尋找過的位置", key="pj_tried"):
                    st.write("\n".join(f"- {t}" for t in tried) or "（沒有可嘗試的位置）")
                new_file = st.file_uploader("上傳資料檔（.csv、.xlsx、.xls）", type=["csv", "xlsx", "xls"], key="pj_data_upload")
                typed = st.text_input("或輸入資料檔的完整路徑", key="pj_data_path", placeholder=r"D:\data\lot123.xlsx")
                if new_file is not None:
                    content, file_name = new_file.getvalue(), new_file.name
                elif typed.strip():
                    candidate = Path(typed.strip().strip('"'))
                    if candidate.suffix.lower() not in pj.DATA_EXTENSIONS:
                        st.error("路徑必須指向 .csv、.xlsx 或 .xls 檔案。")
                    else:
                        try:
                            content, file_name = candidate.read_bytes(), candidate.name
                        except OSError as exc:
                            st.error(f"無法讀取這個路徑：{exc.__class__.__name__}（請確認檔案存在且路徑正確）")
                if content is not None:
                    matches, message = pj.check_source(content, ref)
                    (st.success if matches else st.warning)(message)

            ready = content is not None
            force = False
            if ready and not matches:
                force = st.checkbox("資料與專案不同，仍要套用專案的設定（結果會與專案記錄不同）", key="pj_force")
            if st.button("載入專案", type="primary", disabled=not ready or (not matches and not force)):
                try:
                    with st.spinner("載入資料並還原設定中…"):
                        messages = ps.restore(project, content, file_name, matches)
                except (loader.DataLoadError, pj.ProjectError) as exc:
                    st.error(f"載入失敗：{exc}")
                else:
                    st.session_state[LOADED] = project
                    session.flash(f"已載入專案「{project['name']}」。", "success")
                    for level, text in messages:
                        session.flash(text, level)
                    st.rerun()

    loaded = st.session_state.get(LOADED)
    if loaded is not None and dataset is not None:
        st.divider()
        st.markdown(f"#### 驗證結果：{loaded['name']}")
        if not loaded["results"]:
            st.caption("這個專案沒有保存分析結果摘要，無法比對。")
        else:
            st.caption("依目前還原的資料與設定重新計算，和專案儲存時的結果逐項比對（數值容差 1e-9）。")
            if st.button("重新計算並比對", key="pj_verify"):
                with st.spinner("重新計算中…"):
                    st.session_state["pj_report"] = ps.verify_results(loaded)
            report = st.session_state.get("pj_report")
            if report:
                for label, differences in report.items():
                    if differences:
                        st.warning(f"{label}：有 {len(differences)} 處不同")
                        st.code("\n".join(differences), language=None)
                    else:
                        st.success(f"{label}：與儲存時完全一致")

# ====================================================================== 匯出
with tab_export:
    if dataset is None or pipeline is None:
        st.info("尚未匯入資料。請先到左側「資料匯入」上傳檔案。")
        st.stop()
    settings = pj.collect_settings(st.session_state)
    graphs = pj.sanitize_graph_configs(st.session_state.get(ps.SAVED_GRAPHS, {}))
    stem = pj.safe_file_stem(dataset.file_name.rsplit(".", 1)[0])
    token = json.dumps([session.dataset_version(), pipeline.version, pipeline.pointer, settings, graphs], sort_keys=True, default=str)

    st.markdown("#### 1. 資料")
    which = st.radio("匯出內容", list(bundle.SOURCE_LABELS), format_func=bundle.SOURCE_LABELS.get, horizontal=True, key="pj_export_source")
    state = pipeline.current if which == "processed" else pipeline.base
    st.caption(f"{len(state.df):,} 列 × {state.df.shape[1]} 欄；已套用 {pipeline.pointer} 個前處理步驟。處理後資料不會覆蓋原始資料，原始檔案維持原樣。")
    left, right = st.columns(2)
    try:
        left.download_button("下載 Excel（資料＋前處理步驟＋欄位型態）", export_manager.to_excel_bytes(bundle.processed_sheets(dataset.file_name, pipeline, which, bundle.SOURCE_LABELS[which])),
                             file_name=f"{stem}_{'處理後' if which == 'processed' else '原始'}.xlsx", mime=MIME_XLSX, width="stretch")
    except export_manager.ExportError as exc:
        left.warning(str(exc))
    right.download_button("下載 CSV（UTF-8，Excel 可直接開啟）", export_manager.to_csv_bytes(state.df), file_name=f"{stem}_{'處理後' if which == 'processed' else '原始'}.csv", mime="text/csv", width="stretch")

    st.divider()
    st.markdown("#### 2. 分析結果與圖表")
    st.caption("使用各分析頁**目前的設定**；還沒開過的頁面會使用預設設定（會在說明中註明）。")
    include_png = st.checkbox("圖表同時輸出 PNG（較慢，需要本機有 Chrome 或 Edge）", value=False, key="pj_png")
    if st.button("產生分析結果與圖表", type="primary", key="pj_make"):
        with st.spinner("計算並產生檔案中…"):
            project_bytes = pj.project_to_bytes(ps.capture(stem, "", "", include_results=False))
            zip_bytes, notes_out = bundle.build_zip(dataset.file_name, pipeline, ps.get_state, settings, graphs, project_bytes, include_png)
            with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
                entries = {n.split("/")[-1]: archive.read(n) for n in archive.namelist() if n.startswith("分析結果/")}
                n_charts = sum(1 for n in archive.namelist() if n.startswith("圖表/"))
            st.session_state[EXPORTS] = {"token": token, "entries": entries, "notes": notes_out, "zip": zip_bytes, "charts": n_charts}
    made = st.session_state.get(EXPORTS)
    if made is not None:
        if made["token"] != token:
            st.warning("資料或設定在產生之後又改變了，下面的檔案是舊的；請重新按「產生分析結果與圖表」。")
        for line in made["notes"]:
            st.caption(line)
        names = {"描述統計.xlsx": "描述統計 Excel", "相關矩陣.xlsx": "相關矩陣 Excel（含 P 值）", "迴歸結果.xlsx": "迴歸結果 Excel（含殘差診斷）"}
        cols = st.columns(3)
        for i, (file, label) in enumerate(names.items()):
            if file in made["entries"]:
                cols[i].download_button(label, made["entries"][file], file_name=file, mime=MIME_XLSX, width="stretch", key=f"pj_dl_{i}")
        if made["charts"]:
            st.caption(f"圖表 {made['charts']} 個檔案已包含在下方的 ZIP 中（資料夾「圖表」）。")
        st.download_button("下載全部（ZIP：處理後資料、分析結果、圖表）", made["zip"], file_name=f"{stem}_匯出.zip", mime="application/zip", key="pj_dl_zip", type="primary")
    st.divider()
    st.markdown("#### 3. PDF 結論報告（高相關性）")
    st.caption("約 2 頁：第 1 頁是結論重點、相關性熱圖與高相關配對表，第 2 頁是每一組高相關配對的散佈圖與趨勢線，以及解讀時的注意事項。"
               "資料與圖表都在本機產生，不上傳雲端。")
    rsource = st.radio("報告使用的資料", list(bundle.SOURCE_LABELS), format_func=bundle.SOURCE_LABELS.get, horizontal=True, key="pj_rp_source")
    rdf, rschema = ps.get_state(rsource)
    rnumeric = [c for c in rdf.columns if rschema[c]["role"] == "Numeric"]
    if len(rnumeric) < 2:
        st.info("需要至少 2 個 Numeric 欄位才能產生相關性報告。請先到「資料匯入」確認欄位型態。")
    else:
        cfg, _ = bundle.correlation_settings(ps.get_state, {**settings, "co_s_source": rsource})
        default_cols = [c for c in cfg["chosen"] if c in rnumeric] or rnumeric[:8]
        r1, r2 = st.columns(2)
        rcols = r1.multiselect("分析的數值欄位", rnumeric, default=default_cols[:rp.MAX_REPORT_COLUMNS], key=f"pj_rp_cols_{rsource}",
                               help=f"預設與「相關性分析」頁相同（沒設定過就取前 8 個）。最多 {rp.MAX_REPORT_COLUMNS} 個。識別碼與類別欄位不會列入。")
        rmethod = r2.selectbox("相關係數", list(rp.co.METHODS), index=list(rp.co.METHODS).index(cfg["method"]),
                               format_func=lambda m: rp.co.METHOD_NAMES[m], key="pj_rp_method")
        r3, r4, r5 = st.columns(3)
        rthr = r3.slider("高相關門檻 |係數| ≥", rp.MIN_THRESHOLD + 0.2, 0.95, rp.DEFAULT_THRESHOLD, 0.05, key="pj_rp_thr",
                         help="預設 0.70（強相關）。0.6–0.8 為「強」，0.8 以上為「很強」。")
        rmax = r4.number_input("圖表最多幾張", 1, rp.MAX_CHARTS, rp.DEFAULT_CHARTS, 1, key="pj_rp_max",
                               help="每頁放 6 張；超過 6 張時報告會多出一頁。")
        rsig = r5.checkbox(f"同時要求 P < {cfg['alpha']:g}", value=True, key="pj_rp_sig")
        rtitle = st.text_input("報告標題", rp.DEFAULT_TITLE, key="pj_rp_title")
        rnote = st.text_input("補充說明（選填，會顯示在標題下方）", "", key="pj_rp_note", max_chars=120)
        options = rp.ReportOptions(rtitle.strip() or rp.DEFAULT_TITLE, rmethod, float(rthr), cfg["alpha"], bool(rsig), int(rmax), rnote.strip())
        rtoken = json.dumps([token, rsource, rcols, rmethod, rthr, rsig, int(rmax), options.title, options.note, cfg["alpha"]], default=str)
        if len(rcols) < 2:
            st.warning("請至少選 2 個數值欄位。")
        elif st.button("產生 PDF 報告", type="primary", key="pj_rp_make"):
            steps = [describe_step(s) for s in pipeline.steps[:pipeline.pointer]] if rsource == "processed" else []
            try:
                with st.spinner("計算相關性、繪製圖表並產生 PDF 中…（第一次約需 10–20 秒）"):
                    result = report_pdf.generate(rdf, rschema, rcols, options, dataset.file_name, bundle.SOURCE_LABELS[rsource],
                                                 len(pipeline.base.df), steps)
                st.session_state[REPORT] = {"token": rtoken, "result": result, "stem": report_pdf.default_file_stem(dataset.file_name)}
            except rp.ReportError as exc:
                st.session_state.pop(REPORT, None)
                st.warning(str(exc))
        report = st.session_state.get(REPORT)
        if report is not None:
            if report["token"] != rtoken:
                st.warning("資料或報告設定在產生之後又改變了，下面是舊的報告；請重新按「產生 PDF 報告」。")
            result = report["result"]
            for line in result.notes:
                st.caption(line)
            if result.pdf is not None:
                msg = f"PDF 已產生，共 {result.pages} 頁。"
                (st.success if result.pages == 2 else st.info)(msg if result.pages == 2 else msg + "（高相關配對較多時會超過 2 頁。）")
            elif result.chart_mode == "html":
                st.warning("圖表無法轉成圖片，所以沒有 PDF；請下載 HTML 報告，用瀏覽器開啟後「列印 → 另存為 PDF」。")
            else:
                st.warning("沒有產生 PDF（原因見上方說明）；可先下載 HTML 報告，用瀏覽器開啟後「列印 → 另存為 PDF」。")
            d1, d2 = st.columns(2)
            if result.pdf is not None:
                d1.download_button("下載 PDF 報告", result.pdf, file_name=f"{report['stem']}.pdf", mime="application/pdf", type="primary", width="stretch", key="pj_rp_dl_pdf")
            d2.download_button("下載 HTML 報告（可離線開啟、列印）", result.html.encode("utf-8"), file_name=f"{report['stem']}.html", mime="text/html", width="stretch", key="pj_rp_dl_html")
            with st.expander("報告內容預覽", expanded=True):
                for line in result.content.conclusions:
                    st.markdown("- " + line)
                if not result.content.selection.high.empty:
                    keep = ["變數 1", "變數 2", "方向", "相關係數", "P 值", "校正 P 值（Bonferroni）", "n", "強度"]
                    table_display.show_table(result.content.table[keep], {"相關係數": "{:.4f}", "P 值": "{:.3g}", "校正 P 值（Bonferroni）": "{:.3g}", "n": "{:d}"})
                    shown = [it for it in result.content.charts if it.key in result.images and result.images[it.key][0] == "png"]
                    for i in range(0, len(shown), 2):
                        row = st.columns(2)
                        for col, it in zip(row, shown[i:i + 2]):
                            col.image(result.images[it.key][1], caption=f"{it.title}　{it.caption}", width="stretch")
                else:
                    st.info("沒有符合條件的高相關配對，報告只會列出相關最大的一組與說明。可以降低門檻再產生。")
    st.divider()
    st.caption("圖表一律使用淺色、實色背景，方便貼進報告。互動式 HTML 內含 plotly.js，離線也能開啟並縮放；單張圖也可以在 Graph Builder 頁匯出。分析結果只描述資料中的關聯，不是因果證明。")
