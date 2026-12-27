"""讀取 Excel / CSV。只負責把檔案讀成 Raw Data，不做型態轉換。"""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field

import pandas as pd

SUPPORTED_EXTENSIONS = (".xlsx", ".xls", ".csv")
ENCODING_CHOICES = ["自動", "utf-8-sig", "cp950", "utf-16", "gbk", "shift_jis", "latin-1"]
DELIMITER_CHOICES = {"自動": None, "逗號 ,": ",", "Tab": "\t", "分號 ;": ";", "直線 |": "|"}


class DataLoadError(Exception):
    """可直接顯示給使用者的匯入錯誤。"""


@dataclass
class LoadResult:
    data: pd.DataFrame
    notes: list[str] = field(default_factory=list)
    sheet: str | None = None
    encoding: str | None = None
    delimiter: str | None = None


def get_extension(file_name: str) -> str:
    dot = file_name.rfind(".")
    return file_name[dot:].lower() if dot >= 0 else ""


def _excel_engine(file_name: str) -> str:
    return "xlrd" if get_extension(file_name) == ".xls" else "openpyxl"


def list_sheets(content: bytes, file_name: str) -> list[str]:
    """回傳 Excel 的工作表名稱。"""
    try:
        with pd.ExcelFile(io.BytesIO(content), engine=_excel_engine(file_name)) as book:
            return [str(name) for name in book.sheet_names]
    except Exception as exc:
        raise DataLoadError(
            f"無法開啟 Excel 檔案，可能已損毀、有密碼保護，或副檔名與實際格式不符。詳細訊息：{exc}"
        ) from exc


def decode_bytes(content: bytes, encoding: str = "自動") -> tuple[str, str]:
    """把 CSV 位元組解成文字，回傳 (文字, 實際使用的編碼)。"""
    if encoding != "自動":
        try:
            return content.decode(encoding), encoding
        except (UnicodeDecodeError, LookupError) as exc:
            raise DataLoadError(f"無法用 {encoding} 讀取此檔案，請改選其他編碼。") from exc

    if content.startswith((b"\xff\xfe", b"\xfe\xff")):
        candidates = ["utf-16"]
    else:
        candidates = ["utf-8-sig", "cp950"]
    for name in candidates:
        try:
            return content.decode(name), name
        except UnicodeDecodeError:
            continue
    raise DataLoadError("自動判斷編碼失敗（已嘗試 UTF-8 與 Big5），請手動指定編碼。")


def detect_delimiter(text: str) -> str:
    """依前 50 列各分隔符號切出的欄數是否一致來判斷。"""
    sample = "\n".join(text.splitlines()[:50])
    best, best_score = ",", (0.0, 1)
    for delimiter in [",", "\t", ";", "|"]:
        rows = [row for row in csv.reader(io.StringIO(sample), delimiter=delimiter) if row]
        if not rows or len(rows[0]) < 2:
            continue
        width = len(rows[0])
        consistency = sum(len(row) == width for row in rows) / len(rows)
        if (consistency, width) > best_score:
            best, best_score = delimiter, (consistency, width)
    return best


def _clean_column_names(df: pd.DataFrame, notes: list[str]) -> pd.DataFrame:
    """欄名轉為不重複的字串。"""
    names: list[str] = []
    used: set[str] = set()
    for position, column in enumerate(df.columns, start=1):
        name = str(column).strip()
        if not name or name.startswith("Unnamed:"):
            name = f"未命名欄位_{position}"
            notes.append(f"第 {position} 欄沒有欄位名稱，已命名為「{name}」。")
        base, counter = name, 1
        while name in used:
            name = f"{base}_{counter}"
            counter += 1
        if name != base:
            notes.append(f"欄位名稱「{base}」重複，已改為「{name}」。")
        used.add(name)
        names.append(name)
    df.columns = names
    return df


def _duplicated_header_notes(header: list[str]) -> list[str]:
    seen: set[str] = set()
    notes = []
    for name in header:
        key = name.strip()
        if key and key in seen:
            notes.append(f"檔案中欄位名稱「{key}」出現多次，後者已自動加上編號。")
        seen.add(key)
    return notes


def load_csv(content: bytes, encoding: str = "自動", delimiter: str | None = None) -> LoadResult:
    """讀取 CSV。所有值先以文字讀入，保留 Wafer 01 這類前導零。"""
    if not content.strip():
        raise DataLoadError("檔案是空的。")
    text, used_encoding = decode_bytes(content, encoding)
    used_delimiter = delimiter or detect_delimiter(text)
    if len(used_delimiter) != 1:
        raise DataLoadError("分隔符號必須是單一字元。")

    try:
        header = next(csv.reader(io.StringIO(text), delimiter=used_delimiter), [])
        df = pd.read_csv(io.StringIO(text), sep=used_delimiter, dtype=str)
    except pd.errors.EmptyDataError as exc:
        raise DataLoadError("檔案沒有可讀取的資料。") from exc
    except (pd.errors.ParserError, csv.Error) as exc:
        raise DataLoadError(f"CSV 格式錯誤，請確認分隔符號與各列欄位數是否一致。詳細訊息：{exc}") from exc

    # 資料列欄位比標題多時，pandas 會默默把前幾欄當成索引，必須擋下
    if not isinstance(df.index, pd.RangeIndex):
        raise DataLoadError("資料列的欄位數多於標題列，請檢查分隔符號，或移除行尾多餘的分隔符號。")
    if df.shape[1] == 0:
        raise DataLoadError("沒有偵測到任何欄位。")
    if df.shape[0] == 0:
        raise DataLoadError("檔案只有標題列，沒有資料。")

    notes = _duplicated_header_notes(header)
    df = _clean_column_names(df, notes)
    return LoadResult(df, notes, encoding=used_encoding, delimiter=used_delimiter)


def load_excel(content: bytes, file_name: str, sheet: str | None = None) -> LoadResult:
    """讀取 Excel 指定工作表，第一列視為標題列。"""
    sheets = list_sheets(content, file_name)
    target = sheet if sheet is not None else sheets[0]
    if target not in sheets:
        raise DataLoadError(f"找不到工作表「{target}」。")
    try:
        df = pd.read_excel(
            io.BytesIO(content), sheet_name=target, dtype=object, engine=_excel_engine(file_name)
        )
    except Exception as exc:
        raise DataLoadError(f"讀取工作表「{target}」失敗：{exc}") from exc
    if df.shape[1] == 0 or df.shape[0] == 0:
        raise DataLoadError(f"工作表「{target}」沒有資料（第一列需為標題列，第二列起為資料）。")

    notes: list[str] = []
    df = _clean_column_names(df.reset_index(drop=True), notes)
    return LoadResult(df, notes, sheet=target)


def load_file(
    content: bytes,
    file_name: str,
    sheet: str | None = None,
    encoding: str = "自動",
    delimiter: str | None = None,
) -> LoadResult:
    extension = get_extension(file_name)
    if extension not in SUPPORTED_EXTENSIONS:
        raise DataLoadError(f"不支援的檔案格式「{extension or '無副檔名'}」，請使用 .xlsx、.xls 或 .csv。")
    if extension == ".csv":
        return load_csv(content, encoding, delimiter)
    return load_excel(content, file_name, sheet)
