# Windows 環境設定教學

適用：Windows 10／11 + Anaconda（或 Miniconda）。全部在本機執行，不需要網路連線到任何 AI 服務；只有「安裝套件」那一步需要連到 PyPI／conda-forge。

## 1. 需要什麼

| 項目 | 版本 | 說明 |
|---|---|---|
| Python | 3.12 以上（建議 3.13） | 由 conda 環境提供 |
| 瀏覽器 | Edge、Chrome 或 Firefox | 介面在瀏覽器中顯示；**匯出圖表 PNG 需要本機有 Chrome 或 Edge** |
| 套件 | 見 `requirements.txt` | streamlit、pandas、numpy、scipy、statsmodels、plotly、kaleido、openpyxl、xlrd、pytest |

## 2. 第一次安裝（只做一次）

1. 把 `statistical-graphical-analysis-main.zip` 解壓縮到你要放的位置，例如 `C:\dev\statistical-graphical-analysis`（路徑建議不要含空白與特殊符號）。
2. 開啟 **Anaconda Prompt**（開始功能表搜尋 “Anaconda Prompt”），依序執行（路徑請改成你的位置）：

```
conda create -n data_analysis --override-channels -c conda-forge python=3.13 pip -y
conda activate data_analysis
cd /d C:\dev\statistical-graphical-analysis
python -m pip install -r requirements.txt
python check_env.py
```

3. `check_env.py` 最後應顯示「環境檢查通過」。每個套件顯示 `[OK]`；若顯示 `[不符]` 或 `[缺少]`，重新執行 `python -m pip install -r requirements.txt`。

> **注意**
> - 套件一律用 `pip` 裝在 `data_analysis` 環境內；不要裝在 base，也不要對同一批套件再用 `conda install`（會造成版本衝突）。
> - **授權提醒**：Anaconda Distribution 對 200 人以上的公司有授權規定。上面的指令只從 conda-forge 取得 Python，但不會免除 Anaconda 安裝程式本身的授權要求；公司電腦請向 IT 確認。也可以改用 Miniforge（免費）。

## 3. 每次使用：一鍵啟動

雙擊專案資料夾中的 **`start.bat`**：

1. 會自動尋找 Anaconda（`D:\anaconda3`、使用者資料夾、ProgramData 等常見位置）並啟用 `data_analysis` 環境。
2. 啟動後瀏覽器開啟 <http://localhost:8501>（若沒有自動開啟，請手動輸入這個網址）。
3. **關閉黑色視窗即停止程式。**

如果你的環境名稱不是 `data_analysis`，用記事本開啟 `start.bat` 與 `test.bat`，修改第 4 行 `set "ENV_NAME=data_analysis"`。

### 手動啟動（備用）

```
conda activate data_analysis
cd /d C:\dev\statistical-graphical-analysis
python -m streamlit run app.py
```

## 4. 執行測試

雙擊 **`test.bat`**，或在上述環境中執行 `python -m pytest -q`。完整測試約 3～4 分鐘，共 **781 項**，應全部通過。`.xls` 測試會出現 xlrd 將棄用的警告，不影響結果。

## 5. 資料夾說明

| 資料夾／檔案 | 用途 |
|---|---|
| `app.py` | 程式入口（頁面導覽） |
| `views/` | 各頁面（首頁、資料匯入、前處理、Graph Builder、描述統計、相關性、迴歸、專案與匯出） |
| `core/` | 計算邏輯（不依賴網頁，可單獨測試） |
| `utils/` | Session 狀態、匯出、專案存取 |
| `sample_data/` | **模擬**範例資料（不是真實晶圓廠資料）與產生程式 |
| `projects/` | 專案檔（`*.sga.json`）預設存放位置，內含一個範例專案 |
| `tests/` | 自動測試 |
| `docs/` | 操作手冊、統計方法、驗證報告、錯誤排除、截圖 |

## 6. 資料與隱私

- 所有資料都在你的電腦處理，**不會上傳到雲端，也不呼叫任何外部 AI 服務**。
- 專案檔只保存「分析流程」（資料檔的檔名與 SHA-256 指紋、欄位型態、前處理步驟、各頁設定、結果摘要），**不包含資料本身**。分享專案檔不會洩漏原始資料，但對方需要有相同的資料檔才能載入。
- 瀏覽器重新整理會清除目前載入的資料；若要保留工作，請先到「專案與匯出」儲存專案。

## 7. 更新或移除

- **更新**：解壓縮新版 ZIP 到新資料夾，把舊的 `projects\` 內的專案檔複製過去即可。環境不需要重建；若 `requirements.txt` 版本有變，再執行一次 `python -m pip install -r requirements.txt`。
- **移除**：刪除專案資料夾；若要連環境一起刪除，在 Anaconda Prompt 執行 `conda env remove -n data_analysis`。
