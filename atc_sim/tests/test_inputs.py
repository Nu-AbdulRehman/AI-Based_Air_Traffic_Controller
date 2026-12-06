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
    assert (df.truth_source == "bts").mean() > 0.95
    assert (df.eta_p10 <= df.predicted_arrival).all() and (df.predicted_arrival <= df.eta_p90).all()


def test_regression_predicts_same_on_cpu_and_gpu():
    from atc.regression import MODEL_DIR, Predictor, pick_device
    if not (MODEL_DIR / "model.ubj").exists():
        pytest.skip("regression model not trained yet (python scripts/train_regression.py)")
    row = dict(arr_hour=17, dow=4, month=12, Distance=600.0, CRSElapsedTime=110.0, DepDelay=25.0, TaxiOut=18.0,
               sknt=12.0, gust=20.0, vsby=10.0, skyl1=3000.0, Origin="LGA", Reporting_Airline="DL")
    df = pd.DataFrame([row, {**row, "DepDelay": -5.0, "Origin": "ZZZ"}])     # unseen airport must not crash
    cpu = Predictor(device="cpu").predict(df)
    assert (cpu[0] <= cpu[1]).all() and (cpu[1] <= cpu[2]).all()
    assert cpu[1][0] > cpu[1][1]                                             # later departure -> later arrival
    if pick_device() == "cuda":
        gpu = Predictor(device="cuda").predict(df)
        assert abs(gpu[1] - cpu[1]).max() < 0.1
