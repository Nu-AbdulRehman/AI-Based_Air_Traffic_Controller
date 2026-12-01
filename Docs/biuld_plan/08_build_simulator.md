# Build Guide: Simulator ("the world")

**Design docs (what and why):** `06_simulation.md`, `01_interfaces.md`.
**This file (how):** the data join, scenario builder, aircraft model, engine, CV adapter, failures and run output, as code.
**Other build docs:** decision code in `09_build_decision.md`, 3D view and app in `10_build_3d_app.md`, tests in `11_acceptance_tests.md`. Schedule, setup and folder layout: `07_build_plan.md`.

Choices that go beyond a design doc are marked **[decision]** and also listed in the table in `07_build_plan.md`.

## 1. Data join (`scripts/build_arrivals.py`), Day 1, first task
1. Load the CSV and strip `.0` from `flight_id`. Split `flight_id` into airline (letters) + number.
2. Load `bts_clean.parquet` and build its scheduled-arrival datetime **two ways**: (A) plain `FlightDate + CRSArrTime`, and (B) the same plus **1 day when `CRSArrTime < CRSDepTime`** (red-eye flights land the day after `FlightDate`). The regression notebook may have used either one, so run the join with both, print both match rates, and keep the better one (or, row by row, whichever variant matches).
3. Join on `(airline, flight number, Dest, scheduled_arrival)`. Then set `actual_arrival = scheduled_arrival + ArrDelay minutes`.
4. **Print a report:** rows matched / total, duplicate keys, and rows dropped. Don't build anything on this data until the match rate is above about 95 %. Drop duplicate keys.
5. Save to `data/arrivals_dec.parquet`.
6. *Fallback if the match fails:* `actual_arrival = predicted_arrival + noise` (normal noise with the model's MAE). Label it `synthetic_truth` and state this in the report.

## 2. Scenario builder (`sim/scenario.py`)
- Inputs: airport, date, window start, **N planes** (default 12), **density** (default 20 per hour), seed.
- The builder picks N flights whose `actual_arrival` falls inside `[start, start + N / density]`, sampling at random (seeded) when more are available. Example: N = 12 at 20/h means a 36-minute window.
- The bunching scenario uses a higher density (for example 40/h for 15 min) to force conflicts on purpose.
- **[decision]** Times stay real for the chosen flights; only the set of flights is thinned. *Why:* one runway can't take a multi-runway hub's whole flow (F3).

## 3. Aircraft model (`sim/aircraft.py`)
**[decision] Each aircraft moves in 1-D along its own path, and the x/y/altitude geometry is only for drawing.** The physics is "distance remaining along my path" plus a commanded speed. A geometry function turns that distance into x, y, altitude and heading for the 3D view. *Why:* separation is measured at the threshold in time (`04` §4 rule 1), so 1-D is enough. It also makes "time to threshold" exact, which is what the reasoning agent needs for its what-if checks.

| Piece | Default (all in `config/default.json`) |
|---|---|
| Route | Scene entry at 40 NM on a random bearing inside the arrival sector → straight to the final approach fix (FAF) on the extended centreline → straight final to the threshold |
| Altitude | 3,000 ft until the FAF. The FAF sits at 3000 / 318 ≈ 9.4 NM, then a 3° glide slope (318 ft per NM) |
| Speed | Approach 160–250 kt in 10 kt steps, deceleration limit 1 kt/s. Final speed fixed by weight class (M 140 kt, H 150 kt) |
| Vector | Adds +2, +4 or +6 NM to the path, drawn as a dog-leg (±30° off track) |
| Hold | Pauses forward progress for k × 4 min, drawn as a racetrack at the current point (fix name `HOLDA`/`HOLDB` by sector) |
| Go-around | Adds a fixed circuit of about 15 NM, then rejoins at the FAF; the flight re-enters the sequence |
| Divert | Leaves along an exit path toward ALTN, **50 NM** away (`alternate_nm`; `06` says "e.g. 100 NM", this is a **[decision]**: at 100 NM the trip alone takes 24 min, which is longer than most low-fuel flights can fly). The outcome is "diverted" if fuel covers the trip, otherwise "fuel exhausted" |
| Fuel | Minutes of endurance, burning 1 per minute. At entry: normal flights 60–90 min, low-fuel flights 25–35 min. Config keys (**pin on Day 1**): `fuel_margin_min` = 5, `pnr_lookahead_min` = 2, `alternate_nm` = 50, `alternate_speed_kt` = 250. So the divert trip takes 50 / 250 × 60 = **12 min**, and the **point-of-no-return fuel** is 12 + 5 + 2 = **19 min** (`09_build_decision.md`, Reasoning agent, low-fuel policy). Scenario 7 uses fixed numbers so both endings are reachable (`11_acceptance_tests.md`, scenarios 7a and 7b) |
| Runway occupancy | 50 s after touchdown (scenario 8 overrides one landing to 120 s) |

**Back-solving truth:** simulate the no-instruction profile once to get the nominal time from entry to threshold, `T_nom` (about 12 min). The spawn time is `actual_arrival − T_nom`.
**Day 1 test:** with a "null controller" that issues no instructions, every aircraft touches down at `actual_arrival ± 1 tick`.

## 4. Engine (`sim/engine.py`)
The engine advances in 1 s ticks. Each tick it does these steps in order:
1. Spawn aircraft whose spawn time has arrived. This is "radar contact" and counts as a re-plan event.
2. Move every aircraft and burn fuel.
3. Update the runway truth (blocks, occupancy).
4. Every 5 s, build a camera frame (section 5 of this file).
5. Build the **controller observation**: regression rows for flights not yet in the scene (with `actual_arrival` removed), observed state for flights in the scene, the CV result, and an `on_runway` flag (surface radar).
6. Call `controller.step(obs)` if something triggered it (an event, or 30 s since the last plan).
7. Apply the returned instructions.
8. Run the failure checks (section 6 of this file).
9. Record everything.

The run ends when every flight has landed, diverted or failed.

**Truth boundary:** the observation dataclass has no `actual_arrival` field. `tests/test_boundary.py` checks that nothing under `atc/decision/` reads it (it does a grep plus a dataclass field check).

**[decision] Landing traffic is tracked through the `on_runway` flag, not through the CV.** CV frames only show injected obstructions. *Why:* otherwise every landing would trigger a 3-frame block and false alarms would pile up. In real life, tower/surface radar does this job.

## 5. Runway camera and CV adapter (`sim/camera.py`)
- `CVSource.frame(t, truth_segments) → 4 × (class, confidence)` or a bad frame. There are two versions:
  - `NoisyCV` (**default**): it uses a confusion matrix from config (for example 3 % missed blocks, 1 % false alarms). Confidence is drawn from a beta distribution. A bad frame is injected for UNKNOWN.
  - `PatchPoolCV` (drop-in later): for each segment it picks a patch from the held-out pool and looks up `patch_predictions.csv` (`patch_id, class, confidence`) produced offline by the CNN team.
- `RunwayStatusTracker` lives on the decision side. BLOCKED needs **≥ 3 consecutive** non-clear frames, and CLEAR also needs ≥ 3 consecutive clear frames. A bad frame switches to UNKNOWN immediately, because UNKNOWN is never treated as CLEAR.
- Blocks come from config: probability, class, segment, start, duration, and a **late-block** option that starts the block just after the next `cleared_to_land`.

## 6. Failures (`sim/failures.py`, truth only)
| Failure | Test |
|---|---|
| Separation loss | Two threshold crossings closer in time than the wake matrix allows |
| Collision | A touchdown while another aircraft is still occupying the runway |
| Landing on a blocked runway | A touchdown while a truth block covers threshold/touchdown/mid. Far end counts only if reduced ops aren't permitted |
| Fuel exhaustion | Fuel reaches 0 while airborne |
| Low-fuel held | Any `hold` applied to a low-fuel flight (counted as a safety metric) |

When one happens: log it, flag the aircraft (red in 3D), count it, and keep running.

## 7. Run output (`sim/recorder.py`)
Each run writes these files to `runs/<run_id>/`:
- `trajectories.parquet` (one row per tick per aircraft)
- `instructions.csv`, `events.csv`, `schedule.csv`
- `safety_report.json`, `metrics.json`
- `config.json` (an exact copy, so the run can be reproduced)

The app, the batch runner and the report figures all read from these files only.
