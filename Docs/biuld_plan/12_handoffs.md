# Handoffs: what we need from the regression and CV devs

**Design docs (what and why):** `02_regression_module.md`, `03_cv_module.md`, `01_interfaces.md`.
**This file:** the files the other two devs give us, their formats, and what we do until they arrive. Master plan and branch rules: `07_build_plan.md`.

**Why only files:** the regression and CV devs work on their own branches (`dev-Abdul` already has a `CNN/` folder). We work on `dev-Asad`. If only files cross between us, nobody's code can break anyone else's, and nobody has to wait. Our simulator and the PPO training already run with stand-ins (the current CSV and `NoisyCV`), so **none of these deliveries blocks us**. They make the results more realistic.

**Please send by Fri 4 Dec, noon** (the end of our build stage 4), so we can swap them in during build stage 5 and still freeze the report numbers. Ask during build stage 2.

## 1. Regression dev → us: the arrival table

| What | Format |
|---|---|
| Dec arrival table | One CSV, one row per flight, sorted by ETA |
| Columns | The ones in `01_interfaces.md`: `flight_id, weight_class, scheduled_arrival, predicted_arrival, predicted_delay, eta_p10, eta_p90, priority, flags`, plus `Dest` |
| **`actual_arrival`** | **Please add this column.** `02` says the Dec export carries it, but the file we have does not. It is the real arrival time (BTS arrival time), used only as the simulator's truth |
| Times | `YYYY-MM-DD HH:MM:SS` |
| Rule to keep | `eta_p10 ≤ predicted_arrival ≤ eta_p90` on every row |
| Nice to have | `flight_id` without the `.0` suffix (the current file has `AA2548.0`; we strip it ourselves) |

**What we use until then:** `Regression Module/results/arrival_table_dec.csv` (76,403 rows). We join `actual_arrival` from the BTS file ourselves (`08_build_simulator.md`, Data join). If the new CSV has `actual_arrival`, the join is skipped.
**How we take it in:** copy the CSV to `atc_sim/data/inputs/`, run `python scripts/build_arrivals.py`.

## 2. CV dev → us: predictions for the held-out patches

| What | Format |
|---|---|
| `patch_predictions.csv` | One row per patch in the **held-out split** (`split == test`, patches the CNN was **not** trained on) |
| Columns | The ones already in `CNN/data/patches/index.csv`: `path, label, split, source, group`, plus **`pred_label`** and **`confidence`** (the model's probability for `pred_label`, between 0 and 1) |
| Class names | `clear`, `aircraft`, `vehicle`, `debris` (their names). We map `vehicle` to `ground_vehicle` on our side |
| Why held-out only | If the patches were in training, the CNN would look too good, and the controller would never see a realistic mistake |

We do **not** need the images themselves. The simulator only looks up predictions by `path`, and the 3D view does not draw patches. The `UNKNOWN` frames (bad or frozen camera) are made by the simulator, so nothing is needed for those.

**Optional, for the app's "Module demos" tab:** a function the app can call to classify one uploaded image:
```python
def classify_runway_image(path: str) -> list[tuple[str, float]]:
    # return 4 (class_name, confidence) pairs: threshold, touchdown, mid, far end
    ...
```
plus the weights file it needs. The app calls it inside `try/except` and shows "CV model not delivered yet" if it is missing or fails.

**What we use until then:** `NoisyCV`, a noise model with settings in `config/default.json` (`cv_noise`: miss rate, false-alarm rate, confidence spread). Bad frames are not part of it: they come only from the simulator's camera-failure periods (C4, `13` §2). It is a stand-in, not a model of the real CNN, and the report must say so.
**How we take it in:** copy `patch_predictions.csv` to `atc_sim/data/inputs/`, set `"cv_source": "patch_pool"` in the config.

## 3. What happens when a delivery arrives (our steps, build stage 5)
1. Copy the file to `atc_sim/data/inputs/`.
2. Run `pytest tests/test_inputs.py`. It checks the columns and names above and says exactly what is missing.
3. Switch the config key (CV) or rerun `build_arrivals.py` (regression).
4. Rerun the 17 scenarios, the batch table and the PPO evaluation (`09_build_decision.md` §8). PPO is **not** retrained: it was trained with `NoisyCV`, and evaluating it on the CV dev's real predictions shows how it copes with the real detector. If its crashes clearly rise, say so in the report, and retrain only if build stage 5 has time.
5. Note in the report which inputs were real and which were stand-ins.

## 4. What the other devs need from us
Nothing. If they want to see their module inside the closed loop, the batch table, the PPO evaluation report (`atc_sim/models/ppo/eval_report.json`) and the `NoisyCV` settings are in `atc_sim/`. If something in `01_interfaces.md` is unclear, ask before changing a column name, because the simulator reads those names.
