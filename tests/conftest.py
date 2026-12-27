"""新測試檔共用的資料夾具（較早的測試檔各自定義，不受影響）。"""
from pathlib import Path

import pandas as pd
import pytest

from core import data_loader as loader
from core import data_validator as validator

SAMPLE_FILE = Path(__file__).parent.parent / "sample_data" / "simulated_process_data.csv"


@pytest.fixture(scope="session")
def sample_frame():
    """樣本資料（已依自動辨識的欄位型態轉換）→ (df, schema)。"""
    raw = loader.load_file(SAMPLE_FILE.read_bytes(), SAMPLE_FILE.name).data
    schema, _ = validator.infer_schema(raw)
    data, _ = validator.apply_schema(raw, schema)
    return data, schema


def numeric_frame(**columns):
    """以數值欄位建立 (df, schema)，全部標為 Numeric（測試已知答案用，不經過自動辨識）。"""
    df = pd.DataFrame(columns)
    return df, {c: {"dtype": "Float", "role": "Numeric"} for c in df.columns}
