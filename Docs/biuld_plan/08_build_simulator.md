# Build Guide: Simulator ("the world")

**Design docs (what and why):** `06_simulation.md`, `01_interfaces.md`. **Exact rules:** `13_rl_design.md` (complications §2, fuel and failures §4.2, tick order §4.5).
**This file (how):** the data join, scenario and complication generator, aircraft and fuel model, runway, camera and tracker, events and failures, engine and run output, as code.
**Other build docs:** RL controller in `09_build_decision.md`, 3D view and app in `10_build_3d_app.md`, tests in `11_acceptance_tests.md`. Schedule, setup and folder layout: `07_build_plan.md`.

Build-level choices are marked **[D#]** and listed in `07` §2. **Inputs from the other devs** (regression CSV, CV patch predictions) are read as files only (formats in `12_handoffs.md`).

## 1. Data join (`scripts/build_arrivals.py`), build stage 1
1. Load the CSV and strip `.0` from `flight_id`. Split `flight_id` into airline (letters) + number. **If the CSV already has an `actual_arrival` column** (the regression dev may add it), skip steps 2–4, check that it parses as a time, and go to step 5.
2. Load `bts_clean.parquet` and build its scheduled-arrival datetime **two ways**:
   - (A) plain `FlightDate + CRSArrTime`;
   - (B) the same plus **1 day when `CRSArrTime < CRSDepTime`** (red-eye flights land the day after `FlightDate`).

   The regression notebook may have used either one, so run the join with both, print both match rates, and keep the better one (or, row by row, whichever variant matches).
3. Join on `(airline, flight number, Dest, scheduled_arrival)`. Then set `actual_arrival = scheduled_arrival + ArrDelay minutes`.
4. **Print a report:** rows matched / total, duplicate keys, and rows dropped. Don't build anything on this data until the match rate is above about 95 %. Drop duplicate keys.
5. Save to `data/arrivals_dec.parquet`.
6. *Fallback if the match fails:* `actual_arrival = predicted_arrival + noise` (normal noise; standard deviation `fallback_truth_noise_min` in config, default 6). Label it `synthetic_truth` and state this in the report.

## 2. Scenarios and complications (`sim/scenario.py`, `sim/complications.py`)
**Traffic [D1]:**
- Inputs: airport, date, window start, **N planes** (default 12), **density** (default 20 per hour), seed.
- Picks N flights whose `actual_arrival` falls inside `[start, start + N / density]`, sampling at random (seeded) when more are available. Example: N = 12 at 20/h means a 36-minute window. Times stay real; only the set of flights is thinned.
- For training **[D15]**, each seed also draws N (6–14), density (15–35 per hour), an airport (ATL, DFW or ORD: the only three in the CSV, `07` F11), a day (1–31 Dec) and a window start (uniform between 06:00 and 22:00 local time), so the agent sees many different traffic mixes. If the window holds fewer than N flights, the start is redrawn (up to 20 tries), then N is lowered to the number available; if that is fewer than 6, the day is redrawn. An app run whose hand-picked window is too thin uses every flight in it and says so.
- Flights with `priority = low_fuel` in the CSV get complication C1 (stages 1–3; ignored in stage 0). The generator adds more (`13` §2.1).

**Complications** (table in `13` §2): `complications.generate(seed, stage)` adds them according to the curriculum stage's probabilities (`rl/curriculum.py`). Each complication is a record `Complication(type, flight_id or runway, onset_t, params)`. Examples:
- `fire` with `deadline_min = 20`;
- `block` with a segment, object class and duration.

**Solvability check** (`13` §2): after drawing, `complications.is_solvable(scenario)` runs the listed checks. If one fails, the generator redraws that complication (up to 20 tries, then drops it and logs why). `tests/test_solvability.py` runs 1,000 seeds per stage and asserts every scenario passes.

**Fixed scenarios S1–S17** are JSON files in `config/scenarios/` with every complication written out. `11_acceptance_tests.md` lists them. Nothing in them is drawn at random per run: slow vacate (C10) and pilot go-around (C13) happen **only** for flights listed in `forced`, `seed` fills left-out fields the same way every time, and `camera_seed` drives only the camera noise.

**Scenario file format [D20].** Flights are written out in full (synthetic rows, not looked up in the parquet), so each scenario's timing is exact. Times are seconds from the episode start. The example shows the format only (one flight, one engine failure, one block); it is not one of S1–S17.
```json
{
  "name": "format_example",
  "seed": 10, "camera_seed": 7, "reduced_ops_permitted": false, "altn_open": true,
  "flights": [
    {"flight_id": "S10-4", "weight_class": "M", "actual_arrival_s": 1500,
     "scheduled_s": 1440, "eta_s": 1500, "eta_p10_s": 1380, "eta_p90_s": 1620,
     "entry_bearing_deg": 0, "entry_fuel_min": 70, "fuel_state": "normal"}
  ],
  "complications": [{"type": "engine_out", "flight_id": "S10-4", "at": {"flight_id": "S10-4", "nm": 25}}],
  "closures": [{"kind": "block", "class": "debris", "segment": "touchdown",
                "at": {"t_s": 600}, "duration_s": 300, "late": false}],
  "forced": {"slow_vacate": [], "pilot_go_around": []}
}
```
- An onset `at` is one of: `{"t_s": …}` (sim time); `{"flight_id": …, "nm": …}` (when that flight is that far from the threshold, e.g. S10, S11); `{"flight_id": …, "eta_s": …}` (when its `eta_now` reaches that value, e.g. S7: "6 min from the threshold" = `360`).
- `closures` holds blocks (`"kind": "block"`, with `"late": true` for a late block) and UNKNOWN periods (`"kind": "unknown"`).
- `forced` lists flights whose slow vacate (S8) or pilot go-around happens for sure.
- A field left out takes the generator's default, drawn with `seed` (e.g. entry fuel 60–90 min). Because `camera_seed` is separate, it can be changed (`11` §1) without changing the flights.

## 3. Aircraft model (`sim/aircraft.py`) [D2]
Each aircraft moves in 1-D along its own path ("distance still to fly") at a commanded speed. A geometry function turns that distance into x, y, altitude and heading for the 3D view only.

| Piece | Default (all in `config/default.json`) |
|---|---|
| Route | Entry 40 NM from the threshold on a random bearing inside the arrival sector (within ±90° of the extended centreline, on the approach side) → straight to the FAF on the extended centreline → straight final to the threshold. Entries left of the centreline belong to holding fix `HOLDA`, entries right of it to `HOLDB` |
| Altitude | 3,000 ft until the FAF. The FAF sits at 3000 / 318 ≈ 9.4 NM, then a 3° glide slope (318 ft per NM) |
| Speed | Before the FAF: target 170 / 220 / 250 kt (220 nominal), deceleration and acceleration 1 kt/s. Final speed fixed by weight class (M 140 kt, H 150 kt; +10 kt engine-out). Engine-out max 220 kt. The 1 kt/s rate applies only to these changes before the FAF: the final speed, the go-around's 180 kt and the divert speed are taken **at once** (the worked examples in `13` §4.2.1 assume this) |
| Vector **[D16]** | Two 4-NM legs at 60° off track (to the side away from the centreline; right if on it) replace the next 4 NM of route, so the path gets **+4 NM** longer. The leg is **active** from the instruction until the aircraft rejoins the route (8 NM of flying, ≈ 2.2 min at 220 kt). Not allowed less than 4 NM before the FAF (`13` §5.3). One active at a time |
| Hold | One 4-min loop per instruction: forward progress pauses **where the aircraft is**, and the 3D view draws the racetrack there. The holding stack is **one shared pool of 6 slots** (2 fixes × 3 levels); hold is masked when all 6 are taken. The fix and level are labels for the HUD and the formatter: the aircraft's own fix (from its entry side), or the other fix if that one is full. After the loop the aircraft continues at its target speed (a speed instruction given during the loop changes that target) |
| Direct to FAF | Ends the active hold loop at once. During a vector leg, the aircraft rejoins the route at once at the matching point: after f NM of the 8-NM dog-leg it is f / 2 NM further along the route, so only the unflown share of the +4 NM is saved. The 3D view draws a straight line back to the route |
| Go-around | 15 NM circuit at 180 kt (5 min), rejoin at the FAF. Records its cause (`13` §4.2.5). During the circuit only keep and divert are allowed (`13` §5.3) |
| No clearance | Reaching 0.5 NM without a clearance starts a go-around (cause `no_clearance`) |
| Divert | Exit path toward ALTN, 50 NM away **[D3]**, at `min(250, max speed)` kt. Resolved at the divert tick (`13` §4.2.7) |
| Fuel | `fuel.py`, exactly as in `13` §4.2.1 (burn factors, `fuel_to_threshold`, MAYDAY FUEL latch, exhaustion) |
| Complication effects | From `13` §2: engine-out speed limits and burn multiplier, NORDO ignores instructions, hydraulic occupancy 600 s, and so on. `aircraft.apply_complication(c)` sets them at onset |

**Methods the env calls:** `set_speed(v)`, `vector()`, `hold()`, `direct()`, `clear()`, `go_around(cause)`, `divert()`, plus `eta_now()`, `earliest()` and `fuel_to_threshold()`, computed exactly from the remaining path pieces, including the rest of any 1 kt/s speed change (`13` §4.1).

**Back-solving truth:** simulate the no-instruction profile **for each flight** (nominal 220 kt to the FAF, then final speed) to get its nominal time from entry to threshold, `T_nom` (about 12–15 min; it depends on the entry bearing). The spawn time is `actual_arrival − T_nom`.

**Overrides from the app sidebar** (speed, distance, fuel, forced complication for one plane) change the start state, so that flight no longer lands at its `actual_arrival`. The run's `config.json` records the override, and the app labels the run "modified truth". Rules for sidebar input:
- Sidebar blocks follow the scenario-file rule: the guards (`13` §2 rule 5) can delay them, but never drop them.
- A forced complication **replaces** any on-board emergency the aircraft already has, so it never has two (`13` §2 rule 1). Forcing "low fuel" sets its fuel state instead.
- Override runs skip the solvability check, because they are already labelled "modified truth".

**Build stage 2 test (`test_backsolve.py`):** with the **null policy** (keep everything, but clear to land whenever the mask allows; `09` §6), on a scenario with no complications and flights spaced beyond the wake gap, every aircraft touches down at `actual_arrival ± 1 tick`.

## 4. Engine (`sim/engine.py`)
- `Engine.reset(scenario)` builds the aircraft list, runway, camera and tracker.
- `Engine.apply(actions)` applies one action per aircraft and emits `INSTRUCTION` events.
- `Engine.advance(seconds=15)` runs the tick loop in the exact order of `13` §4.5:
  1. spawn;
  2. complication onsets;
  3. move + burn fuel;
  4. touchdown checks and wake;
  5. occupancy;
  6. fuel exhaustion and deadlines;
  7. final spacing;
  8. MAYDAY latch;
  9. per-tick snapshots.
  Every 5 s of sim time it also builds a camera frame and updates the tracker.
- **[D17] Intervals are in seconds, not ticks.** The step (15 s), camera frame (5 s), guards and occupancy times are all in seconds, and per-tick amounts (fuel burn, R11, R12) are multiplied by the tick length (`sim.tick_s`, 1 s). So the 5-s tick of the throughput fallback (`07` §6) changes nothing else. Every interval must be a multiple of the tick.
- `Engine.observation()` returns the `Observation` dataclass. It has **no `actual_arrival` field** and no truth: regression rows for flights not yet in the scene, observed state for flights in it (`01`), the tracker's statuses, and `on_runway`.
- `Engine.done()` is true when every aircraft is resolved. After that, `Engine.finish_replay()` runs extra ticks until diverting aircraft leave the scene (replay only, `13` §4.2.7).

The env (`09` §1) is the only thing that calls these methods during training. `atc.run` uses the same env with a chosen policy [D7].

**Truth boundary:** `tests/test_boundary.py` checks that nothing under `atc/rl/`, `atc/controllers/`, `atc/tracker.py` or `atc/formatter.py` reads `actual_arrival` (a grep plus a dataclass field check on `Observation`).

## 5. Runway, camera and tracker (`sim/runway.py`, `sim/camera.py`, `tracker.py`)
**Runway truth (`runway.py`):**
- the list of blocks: segment, class, start, end;
- crash wrecks: all segments for 30 min;
- `occupied_until`.

Touchdown checks run in the order given in `13` §4.2.3. Blocks come from the scenario: class, segment, start, duration, and a **late-block** option that starts the block 5 s after the next `cleared_to_land` given ≥ 50 s before touchdown. No block starts while the runway is occupied, or while an aircraft on final is < 45 s from touchdown. No block or UNKNOWN period starts while a C1, C2, C6 or C7 flight is on final. These are the guards in `13` §2 rule 5. They also apply to blocks in scenario files, which wait but are never dropped.

**Landing traffic is tracked through the `on_runway` flag [D4], not through the camera.** The camera only shows injected obstructions and wrecks. *Why:* otherwise every landing would look like a block, and false alarms would pile up.

**Camera (`camera.py`) [D5]:** `CVSource.frame(t, truth_segments) → 4 × (class, confidence)` or a bad frame.
- `NoisyCV` (**default**; a stand-in until the CV dev delivers, it does not model any real detector): a confusion matrix from config (default 3 % missed blocks, 1 % false alarms per segment frame), confidence from a beta distribution. Bad frames come **only** from C4 camera-failure periods. There are no random bad frames, because each one would be a short UNKNOWN closure that skips the guards of `13` §2 rule 5.
- `PatchPoolCV` (the CV dev's real output): for each segment it picks a held-out patch (`split == test`) of the true class from `patch_predictions.csv`, and uses that patch's predicted class and confidence. Columns and the class-name mapping (`vehicle` → `ground_vehicle`) are in `12_handoffs.md`. UNKNOWN is still injected by the simulator. There are no wreck patches, so a wreck draws `aircraft` patches.
- Optional experiment for the report: sweep the `NoisyCV` miss rate (0, 3, 10, 20 %) and plot true failures for PPO and rule-based.

**Tracker (`tracker.py`) [D6]:**
- Keeps a status **per segment**. A segment becomes BLOCKED after **≥ 3 consecutive** non-clear frames, and CLEAR again after ≥ 3 consecutive clear frames. A bad frame switches every segment to UNKNOWN immediately. When the bad frames stop, each segment stays UNKNOWN until 3 consecutive frames agree (3 clear → CLEAR, 3 non-clear → BLOCKED).
- Derives:
  - `runway_status` and `blocked_segments` (`01`);
  - the **landing status** open / closed / unknown. The *closing segments* are threshold, touchdown and mid, plus the far end when `reduced_ops_permitted` is false. Any closing segment BLOCKED → closed; otherwise any closing segment UNKNOWN → unknown; otherwise open.
- Derives **`est_block_left_s`** for the observation, a guess and not truth:
  - for a confirmed block: clearance time by class (debris 5 min, ground vehicle 3 min, aircraft 2 min, wreck 30 min) minus the time since confirmation, then 60 s at a time while the block persists. With several blocked closing segments, take the largest. `NoisyCV` reports a wreck as class `wreck`; `PatchPoolCV` can't (it shows `aircraft`, so the estimate starts at 2 min and grows 60 s at a time). Wrecks only follow crashes;
  - for UNKNOWN: a rolling 60 s (`unknown_window_s`).
- Each closure or UNKNOWN period is written as a row of `blocked_windows.csv` (start, estimated end, real end, reason, segments).

## 6. Events and failures (`sim/events.py`, `sim/failures.py`) [D8]
- `Event(t, type, flight_id, data)`. Types:
  - `SPAWN`, `EMERGENCY_ONSET`, `FUEL_MAYDAY`;
  - `INSTRUCTION`, `GO_AROUND`, `TOUCHDOWN`, `DIVERT`;
  - `COLLISION`, `OBSTRUCTION_LANDING`, `FUEL_EXHAUSTED`, `FIRE_LOSS`;
  - `WAKE_LOSS`, `FINAL_SPACING_LOSS`, `MEDICAL_LATE`;
  - `BLOCK_START`, `BLOCK_CONFIRMED`, `BLOCK_END`, `RULE_VIOLATION` (no-mask ablation only).
- **Failure detection** is exactly `13` §4.2.3–4.2.4. On a failure: emit the event, flag the aircraft (red in 3D), keep running. A crashed aircraft is removed from the airspace.
- **Per-tick snapshot** for the reward: for each airborne aircraft, `(flight_id, weight, landing_fuel_margin)`.

## 7. Run output (`sim/recorder.py`)
Each run writes these files to `runs/<run_id>/`:
- `trajectories.parquet` (one row per tick per aircraft: state + outcome colour)
- `events.csv` (every event above), `instructions.csv` (formatter records, `01`), `landings.csv` (order, touchdown time, delay against the natural arrival time)
- `blocked_windows.csv`
- `reward_terms.csv` (one row per step: R1–R13 raw sums)
- `safety_report.json` (true failures by type, forced go-arounds, rule-mask removals), `metrics.json`
- `config.json` (an exact copy, so the run can be reproduced)

The app, the batch runner, the evaluation and the report figures all read from these files only.
