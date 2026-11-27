# Regression Module — Arrival-Time Predictor ("the clock")

**Job:** for each already-departed inbound flight, predict arrival delay (minutes); ETA = scheduled + delay; give a P10/P50/P90 band; attach weight class and priority; export a sorted CSV. Output contract: see `01_interfaces.md`.

**For the simulator:** the Dec export also carries each flight's real `actual_arrival` (from BTS ARR_TIME). It is the simulation's ground truth only: never a model feature (see leakage list) and never read by the decision module.

## Scope (final)
- 3 destination hubs: **ATL, ORD, DFW** (changeable before data download)
- One year of BTS data; **Dec = test month**
- **TabPFN** main model; baselines for comparison; LightGBM **backup only**
- Pre-computed predictions exported to CSV; **no live inference in the app**
- Out of scope: OpenSky features (fallback only if MAE far from target), Hugging Face pickle model, flight-data APIs (FlightAware/AviationStack), hyperparameter tuning, live inference on laptop

## Inputs
| Input | Notes |
|---|---|
| Inbound flight list (CSV) | flight_id, airline, origin, scheduled dep/arr, actual wheels-off, distance, tail number; replayed from a BTS Dec day or uploaded |
| Destination weather | METAR wind, gust, visibility, ceiling; last IEM report before scheduled arrival (reuse last value if missing) |
| Priority/fuel flag | not in BTS; assigned manually or randomly per scenario (~2 % of flights); one level: `normal` / `low_fuel`; passed through |
| Weight-class table | tail/type -> wake cat L/M/H/J; unmatched tails default **Medium + `low_confidence`** |
| Context set | parquet, ~5,000 historical flights (features + ARR_DELAY), chronological sample from Jan–Oct; this is what `fit()` stores |

## Model & training
- **Target:** `ARR_DELAY`, clipped to −30…+240.
- **Features:** arrival hour, day of week, month, origin, airline (encoded), distance, block time, departure delay, taxi-out, wind, gust, visibility, ceiling.
- **LEAKAGE — never use:** ARR_TIME, WHEELS_ON, TAXI_IN, AIR_TIME, ACTUAL_ELAPSED_TIME, delay-cause columns (known only after landing).
- **Split (chronological):** Jan–Oct context/baseline training, Nov validation, Dec test.
- **TabPFN:** `pip install tabpfn`; needs Hugging Face login/`HF_TOKEN` + licence acceptance (TabPFN-2.5 weights: research/non-commercial, fine for this project). `fit()` stores context (no training loop); `predict(X, output_type="quantiles", quantiles=[0.1,0.5,0.9])` returns P10/P50/P90 in one pass. P50 -> ETA. Free GPU: ~5k context (up to 50k supported; 10–20k if memory allows). CPU-only: 1–3k.
- **Post-processing:** clamp P10 ≤ ETA ≤ P90 and ETA ≥ now.
- **Fallback ETA:** unknown departure/route -> scheduled time ±15 min, `low_confidence`.
- **Baselines:** "scheduled + departure delay", Linear Regression, Random Forest (same Jan–Oct data).
- **Backup:** 3 LightGBM models (median L1, quantiles 0.1 & 0.9); CPU, minutes; only if TabPFN slow/unavailable.

## Data prep (on Colab/Kaggle)
Read BTS monthly CSVs in chunks with only needed columns -> keep arrivals into the 3 hubs -> drop cancelled/diverted -> downcast float32/category -> save parquet (Drive / Kaggle dataset).

## Datasets (all free/public)
| Dataset | Use |
|---|---|
| BTS Reporting Carrier On-Time Performance (transtats.bts.gov) | target + flight features |
| IEM ASOS/METAR archive (Iowa Env. Mesonet) | weather; download one station-month at a time (IP rate-limited) |
| FAA Aircraft Registry (MASTER + ACFTREF) + FAA Order JO 7360.1 | weight class; MASTER lacks ICAO code, so a small hand-built table of common airliner models is a **manual mapping** |

## Metrics (Dec test) & risk
MAE (**target < 5 min**), RMSE, R², P10–P90 coverage (**≈ 80 %**); TabPFN vs every baseline in one table + error plot.
Risk: 5-min MAE is ambitious for schedule-level data; if missed, report vs baselines and state limitation (OpenSky time-to-go features only if time allows).
