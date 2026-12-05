"""Data join (08 section 1): add `actual_arrival` to the regression CSV.

Run from atc_sim/:  python scripts/build_arrivals.py
Writes data/arrivals_dec.parquet and prints a match report.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / "data" / "inputs"
OUT = ROOT / "data" / "arrivals_dec.parquet"
FALLBACK_NOISE_MIN = 6.0


def hhmm_to_td(v):
    v = v.astype(int)
    v = v.where(v != 2400, 0)
    return pd.to_timedelta(v // 100, unit="h") + pd.to_timedelta(v % 100, unit="m")


def main():
    a = pd.read_csv(IN / "arrival_table_dec.csv")
    a["flight_id"] = a["flight_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    for c in ("scheduled_arrival", "predicted_arrival", "eta_p10", "eta_p90"):
        a[c] = pd.to_datetime(a[c])
    ext = a["flight_id"].str.extract(r"^([A-Za-z0-9]{2})(\d+)$")
    a["airline"] = ext[0]
    a["number"] = ext[1].astype(float)
    a["sched_key"] = a["scheduled_arrival"].dt.floor("min")

    if "actual_arrival" in a.columns:
        a["actual_arrival"] = pd.to_datetime(a["actual_arrival"])
        a["truth_source"] = "regression_csv"
        print("CSV already has actual_arrival; join skipped.")
    else:
        b = pd.read_parquet(IN / "bts_clean.parquet")
        b = b[(b["Cancelled"] == 0) & (b["Diverted"] == 0)].copy()
        b = b.dropna(subset=["ArrDelay", "Flight_Number_Reporting_Airline"])
        b["number"] = b["Flight_Number_Reporting_Airline"].astype(float)
        base = pd.to_datetime(b["FlightDate"]) + hhmm_to_td(b["CRSArrTime"])
        redeye = (b["CRSArrTime"] < b["CRSDepTime"]).astype(int)
        variants = {"A": base, "B": base + pd.to_timedelta(redeye, unit="D")}
        best = None
        for name, sched in variants.items():
            t = b[["Reporting_Airline", "number", "Dest", "ArrDelay"]].copy()
            t["sched_key"] = sched.dt.floor("min")
            t = t.rename(columns={"Reporting_Airline": "airline"})
            t = t.drop_duplicates(["airline", "number", "Dest", "sched_key"])
            m = a.merge(t, on=["airline", "number", "Dest", "sched_key"], how="left")
            rate = m["ArrDelay"].notna().mean()
            print(f"variant {name}: match rate {rate:.4%}")
            if best is None or rate > best[1]:
                best = (m, rate, name)
        m, rate, name = best
        # row by row: fill the unmatched rows of the best variant from the other one
        other = "B" if name == "A" else "A"
        t = b[["Reporting_Airline", "number", "Dest", "ArrDelay"]].copy()
        t["sched_key"] = variants[other].dt.floor("min")
        t = t.rename(columns={"Reporting_Airline": "airline", "ArrDelay": "ArrDelay2"})
        t = t.drop_duplicates(["airline", "number", "Dest", "sched_key"])
        m = m.merge(t, on=["airline", "number", "Dest", "sched_key"], how="left")
        m["ArrDelay"] = m["ArrDelay"].fillna(m["ArrDelay2"])
        rate = m["ArrDelay"].notna().mean()
        print(f"combined (row by row) match rate: {rate:.4%}  ({m['ArrDelay'].notna().sum()}/{len(m)})")
        dups = int(m.duplicated("flight_id").sum()) if False else int(m.duplicated(["flight_id", "scheduled_arrival"]).sum())
        print(f"duplicate (flight_id, scheduled_arrival) keys: {dups}")
        m = m.drop_duplicates(["flight_id", "scheduled_arrival"])
        matched = m["ArrDelay"].notna()
        m["actual_arrival"] = m["scheduled_arrival"] + pd.to_timedelta(m["ArrDelay"], unit="m")
        m["truth_source"] = np.where(matched, "bts_join", "synthetic_truth")
        if rate < 0.95:
            print("WARNING: match rate below 95 %. Unmatched rows get synthetic_truth (predicted + noise).")
        rng = np.random.default_rng(0)
        syn = m["predicted_arrival"] + pd.to_timedelta(rng.normal(0, FALLBACK_NOISE_MIN, len(m)), unit="m")
        m["actual_arrival"] = m["actual_arrival"].where(matched, syn)
        print(f"rows dropped as duplicates: {len(a) - len(m)}")
        a = m
    a = a[a["actual_arrival"].notna()].copy()
    err = (a["actual_arrival"] - a["predicted_arrival"]).dt.total_seconds() / 60
    print(f"|ETA - actual| > 8 min (C9 flights): {(err.abs() > 8).mean():.1%};  mean abs err {err.abs().mean():.1f} min")
    print(f"truth sources: {a['truth_source'].value_counts().to_dict()}")
    keep = ["flight_id", "weight_class", "scheduled_arrival", "predicted_arrival", "predicted_delay",
            "eta_p10", "eta_p90", "priority", "flags", "Dest", "actual_arrival", "truth_source"]
    a[keep].to_parquet(OUT, index=False)
    print(f"wrote {OUT}  ({len(a)} rows)")


if __name__ == "__main__":
    sys.exit(main())
