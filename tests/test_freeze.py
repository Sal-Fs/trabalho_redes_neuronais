import json
from pathlib import Path

import pandas as pd
import pytest

import freeze

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed" / "v1"


def test_hash_ignores_dtype_spelling_but_not_values():
    a = pd.DataFrame({"trip_id": pd.array(["V1_000", "V2_001"], dtype="string"), "speed": [10.0000001, 20.0]})
    b = pd.DataFrame({"trip_id": ["V1_000", "V2_001"], "speed": [10.0, 20.0]})
    c = b.assign(speed=[10.0, 20.5])
    assert freeze.table_hash(a) == freeze.table_hash(b)
    assert freeze.table_hash(b) != freeze.table_hash(c)


def test_local_data_match_the_frozen_version():
    if not (PROCESSED / "series.parquet").exists():
        pytest.skip(f"{PROCESSED} missing; run preprocess.py first")
    frozen = json.loads(freeze.FINGERPRINT_FILE.read_text())
    assert freeze.fingerprint(PROCESSED) == frozen
