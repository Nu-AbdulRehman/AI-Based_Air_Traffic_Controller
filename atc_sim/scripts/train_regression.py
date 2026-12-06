"""Train the regression module (arrival-delay predictor) and rebuild data/arrivals_dec.parquet.

Run from atc_sim/:  python scripts/train_regression.py   (--no-train: reuse models/regression/, rebuild the parquet only)
Pipeline from the dev-Saliha notebook, restricted to the one airport in config (scenario.airports[0]):
  1. BTS On-Time 2024 (all 12 months) arrivals at the airport, cached in data/inputs/bts/
  2. ASOS weather at the airport (IEM), cached in data/inputs/
  3. XGBoost quantile model (P10/P50/P90): train Jan-Oct, early stop on Nov, test on Dec. Trains on the GPU if there is one.
  4. Saves models/regression/{model.ubj, meta.json} and writes the Dec traffic table the simulator reads.
"""
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atc import config as config_mod  # noqa: E402
from atc.regression import CATS, FEATS, MODEL_DIR, QUANTILES, Predictor, features, pick_device  # noqa: E402

YEAR = 2024
IN = ROOT / "data" / "inputs"
OUT = ROOT / "data" / "arrivals_dec.parquet"
WCLASS_SRC = ROOT / "data" / "arrivals_dec_tabpfn.parquet"     # the notebook's export; source of weight classes (FAA registry join)
TZ = {"ATL": "America/New_York", "ORD": "America/Chicago", "DFW": "America/Chicago"}
BTS_COLS = ["FlightDate", "Reporting_Airline", "Flight_Number_Reporting_Airline", "Origin", "Dest", "CRSDepTime", "CRSArrTime",
            "CRSElapsedTime", "Distance", "DepDelay", "TaxiOut", "ArrDelay", "Cancelled", "Diverted"]


def bts_month(airport, m):
    f = IN / "bts" / f"{airport}_{YEAR}_{m:02d}.parquet"
    if not f.exists():
        url = f"https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{YEAR}_{m}.zip"
        r = requests.get(url, timeout=600)
        r.raise_for_status()
        z = zipfile.ZipFile(io.BytesIO(r.content))
        df = pd.read_csv(z.open(z.namelist()[0]), usecols=BTS_COLS, low_memory=False)
        df = df[(df.Dest == airport) & (df.Cancelled == 0) & (df.Diverted == 0)]
        f.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(f, index=False)
    return pd.read_parquet(f)


def weather(airport):
    f = IN / f"wx_{airport}_{YEAR}.parquet"
    if not f.exists():
        parts = []
        for m in range(1, 13):
            y2, m2 = (YEAR, m + 1) if m < 12 else (YEAR + 1, 1)
            url = ("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
                   f"?station={airport}&data=sknt&data=gust&data=vsby&data=skyl1"
                   f"&year1={YEAR}&month1={m}&day1=1&year2={y2}&month2={m2}&day2=1"
                   f"&tz={TZ[airport]}&format=onlycomma&latlon=no&missing=M&trace=T&direct=no&report_type=3&report_type=4")
            parts.append(pd.read_csv(io.StringIO(requests.get(url, timeout=120).text), na_values=["M", "T"]))
            time.sleep(3)                                   # IEM asks clients to go slow
        wx = pd.concat(parts, ignore_index=True)
        wx["valid"] = pd.to_datetime(wx["valid"])
        wx.drop_duplicates("valid").to_parquet(f, index=False)
    return pd.read_parquet(f).sort_values("valid")


def hhmm(v):
    v = v.astype(int)
    return pd.to_timedelta(v // 100, unit="h") + pd.to_timedelta(v % 100, unit="m")     # 2400 -> next day 00:00


def load(airport):
    df = pd.concat([bts_month(airport, m) for m in range(1, 13)], ignore_index=True)
    df = df.dropna(subset=["ArrDelay", "DepDelay", "TaxiOut", "CRSElapsedTime"])
    day = pd.to_datetime(df.FlightDate)
    df["wc_key"] = day + hhmm(df.CRSArrTime.clip(0, 2359))                               # the notebook's scheduled_arrival
    df["sched_arr"] = day + hhmm(df.CRSArrTime) + pd.to_timedelta((df.CRSArrTime < df.CRSDepTime).astype(int), unit="D")  # red-eyes land next day
    df = df.sort_values("sched_arr")
    wx = weather(airport).rename(columns={"valid": "wx_time"})
    df = pd.merge_asof(df, wx[["wx_time", "sknt", "gust", "vsby", "skyl1"]], left_on="sched_arr", right_on="wx_time", direction="backward")
    df["gust"] = df.gust.fillna(df.sknt)              # no gust reported = same as wind
    df["skyl1"] = df.skyl1.fillna(30000)              # no cloud layer = very high ceiling
    df[["sknt", "vsby"]] = df[["sknt", "vsby"]].ffill()
    df["arr_hour"], df["dow"], df["month"] = df.sched_arr.dt.hour, df.sched_arr.dt.day_of_week, df.sched_arr.dt.month
    df["y"] = df.ArrDelay.clip(-30, 720)               # notebook used 240; real Dec delays reach ~20 h
    return df


def scores(yt, p10, p50, p90):
    err = yt - p50
    return dict(MAE=float(np.abs(err).mean()), RMSE=float(np.sqrt((err ** 2).mean())),
                R2=float(1 - (err ** 2).sum() / ((yt - yt.mean()) ** 2).sum()), p10_p90_coverage=float(((yt >= p10) & (yt <= p90)).mean()))


def train_and_score(airport, train, val, test):
    """Train, calibrate the band on November, score on December; saves models/regression/."""
    cats = {c: sorted(train[c].astype(str).unique()) for c in CATS}
    dm = lambda d: xgb.DMatrix(features(d, cats), label=d.y, enable_categorical=True)  # noqa: E731
    device = pick_device()
    print(f"training on: {device}")
    params = dict(device=device, tree_method="hist", objective="reg:quantileerror", quantile_alpha=np.array(QUANTILES),
                  learning_rate=0.05, max_depth=8, subsample=0.8, colsample_bytree=0.8, max_cat_to_onehot=1, seed=0)
    t0 = time.time()
    booster = xgb.train(params, dm(train), num_boost_round=3000, evals=[(dm(val), "nov")], early_stopping_rounds=100, verbose_eval=250)
    print(f"trained in {time.time() - t0:.0f} s, best round {booster.best_iteration}")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    booster = booster[: booster.best_iteration + 1]
    booster.save_model(MODEL_DIR / "model.ubj")
    meta = dict(airport=airport, year=YEAR, features=FEATS, quantiles=QUANTILES, categories=cats, train_device=device,
                rows=dict(train=len(train), val=len(val), test=len(test)), best_round=booster.num_boosted_rounds())
    (MODEL_DIR / "meta.json").write_text(json.dumps(meta, indent=1))

    # conformal pad (CQR): widen P10/P90 so the band holds 80 % of November's actual delays
    raw = Predictor()
    raw.meta["band_pad_min"] = 0.0
    v10, _, v90 = raw.predict(val)
    yv = val.y.to_numpy()
    meta["band_pad_min"] = float(np.quantile(np.maximum(v10 - yv, yv - v90), (QUANTILES[2] - QUANTILES[0]) * (1 + 1 / len(yv))))
    (MODEL_DIR / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"band pad from Nov: {meta['band_pad_min']:+.2f} min")

    pred = Predictor()
    print(f"inference on: {pred.device}")
    p10, p50, p90 = pred.predict(test)
    dep = test.DepDelay.to_numpy()
    base = scores(test.y.to_numpy(), dep, dep, dep)
    meta["test_dec"] = scores(test.y.to_numpy(), p10, p50, p90)
    meta["test_dec_baseline_depdelay"] = dict(MAE=base["MAE"], RMSE=base["RMSE"], R2=base["R2"])
    (MODEL_DIR / "meta.json").write_text(json.dumps(meta, indent=1))
    print("Dec test:", json.dumps(meta["test_dec"]), "\nbaseline (arr delay = dep delay):", json.dumps(meta["test_dec_baseline_depdelay"]))


def main():
    airport = config_mod.load()["scenario"]["airports"][0]
    df = load(airport)
    train, val, test = df[df.month <= 10], df[df.month == 11], df[df.month == 12]
    print(f"{airport}: train {len(train)}  val {len(val)}  test {len(test)}")
    if "--no-train" not in sys.argv:               # --no-train: keep models/regression/, only rebuild the traffic table
        train_and_score(airport, train, val, test)
    p10, p50, p90 = Predictor().predict(test)

    out = pd.DataFrame(dict(flight_id=test.Reporting_Airline + test.Flight_Number_Reporting_Airline.astype(int).astype(str),
                            scheduled_arrival=test.sched_arr, wc_key=test.wc_key, predicted_delay=p50,
                            predicted_arrival=test.sched_arr + pd.to_timedelta(p50, unit="m"),
                            eta_p10=test.sched_arr + pd.to_timedelta(p10, unit="m"), eta_p90=test.sched_arr + pd.to_timedelta(p90, unit="m"),
                            Dest=airport, actual_arrival=test.sched_arr + pd.to_timedelta(test.ArrDelay, unit="m"), truth_source="bts",
                            **{c: test[c].to_numpy() for c in FEATS}))     # model inputs: the simulator runs the predictor live
    wc = pd.read_parquet(WCLASS_SRC, columns=["flight_id", "scheduled_arrival", "weight_class"]).drop_duplicates(["flight_id", "scheduled_arrival"])
    out = out.merge(wc.rename(columns={"scheduled_arrival": "wc_key"}), on=["flight_id", "wc_key"], how="left")
    print(f"weight class found for {out.weight_class.notna().mean():.1%} of flights (rest default to M)")
    out["weight_class"] = out.weight_class.fillna("M")
    out["priority"] = np.where(np.random.default_rng(0).random(len(out)) < 0.02, "low_fuel", "normal")   # as in the notebook
    out["flags"] = np.where(p90 - p10 > 15, "uncertain", "")
    keep = ["flight_id", "weight_class", "scheduled_arrival", "predicted_arrival", "predicted_delay",
            "eta_p10", "eta_p90", "priority", "flags", "Dest", "actual_arrival", "truth_source", *FEATS]
    out = out.drop_duplicates(["flight_id", "scheduled_arrival"]).sort_values("predicted_arrival")[keep]
    out.to_parquet(OUT, index=False)
    print(f"wrote {OUT}  ({len(out)} rows)")


if __name__ == "__main__":
    sys.exit(main())
