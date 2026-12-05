"""The other devs' files against 12_handoffs.md. On failure the message names the missing column."""
from pathlib import Path

import pandas as pd
import pytest

IN = Path(__file__).resolve().parents[1] / "data" / "inputs"
REQ = ["flight_id", "weight_class", "scheduled_arrival", "predicted_arrival", "predicted_delay", "eta_p10", "eta_p90", "priority", "flags", "Dest"]


def test_arrival_table_columns_and_band():
    p = IN / "arrival_table_dec.csv"
    if not p.exists():
        pytest.skip("no regression CSV in data/inputs")
    df = pd.read_csv(p, nrows=20000)
    missing = [c for c in REQ if c not in df.columns]
    assert not missing, f"arrival_table_dec.csv is missing columns: {missing}"
    for c in ("predicted_arrival", "eta_p10", "eta_p90"):
        df[c] = pd.to_datetime(df[c])
    assert (df.eta_p10 <= df.predicted_arrival).all() and (df.predicted_arrival <= df.eta_p90).all(), "P10 <= ETA <= P90 violated"


def test_patch_predictions_if_delivered():
    p = IN / "patch_predictions.csv"
    if not p.exists():
        pytest.skip("CV predictions not delivered yet (NoisyCV is used)")
    df = pd.read_csv(p)
    missing = [c for c in ["path", "label", "split", "source", "group", "pred_label", "confidence"] if c not in df.columns]
    assert not missing, f"patch_predictions.csv is missing columns: {missing}"
    assert set(df.label) <= {"clear", "aircraft", "vehicle", "debris"}
    assert df.confidence.between(0, 1).all()


def test_joined_arrivals_have_truth():
    p = Path(__file__).resolve().parents[1] / "data" / "arrivals_dec.parquet"
    df = pd.read_parquet(p)
    assert df.actual_arrival.notna().all()
    assert (df.truth_source == "bts_join").mean() > 0.95
