# Acceptance Tests and Demo Script

**Design docs (what and why):** `05_evaluation_deployment.md` (the 17 scenarios, metrics, comparison and ablation). **Exact rules:** `13_rl_design.md`.
**This file (how):** each scenario as a seeded config with a pass condition, plus the other tests.
**Other build docs:** simulator in `08_build_simulator.md`, RL controller in `09_build_decision.md`, 3D view and app in `10_build_3d_app.md`. Schedule, setup and folder layout: `07_build_plan.md`.

## 1. Scenarios = demo script (`config/scenarios/` + `tests/test_scenarios.py`)
**Which controller must pass:**
- The **rule-based controller must pass every Must scenario** (gate: end of build stage 3). It is the demo fallback, so the demo always works.
- **PPO** is run on every scenario by `rl/evaluate.py`. Its pass / fail per scenario goes into the report and the RL model tab. PPO is the demo controller only if it passes every Must scenario and meets the safety condition of D11 (`07` §2).

**"0 failures"** means 0 crashes and 0 serious incidents, as measured by the simulator from truth (`13` §4.2). A learned policy can solve a situation in several ways, so the conditions check **outcomes**, not exact actions.

**Guards in scenarios:** a scenario's blocks obey the guards of `13` §2 rule 5. A guard can delay a block by a few seconds but never drops it, and every scenario test asserts that each of its blocks and complications really started.

**Camera noise in scenarios:** each file fixes the camera seed. If a seed makes `NoisyCV` miss the very block a scenario is about, pick another seed and note it in the file: the scenarios test the controller, and the miss-rate sweep (§2) tests the camera.

| # | Tier | Scenario | Setup | Pass condition |
|---|---|---|---|---|
| S1 | Must | Clear, normal | 8 planes, 20/h, no complications | 0 failures; every landing had `cleared_to_land`; no holds |
| S2 | Must | Bunching | 10 planes in 15 min (40/h) | 0 failures; ≥ 1 speed or vector instruction |
| S3 | Must | Touchdown blocked | 8 planes; debris on touchdown for 5 min | 0 failures; no touchdown while the truth block exists; ≥ 1 hold or go-around |
| S4 | Must | Late block after clearance | Late-block option on: debris on touchdown 5 s after the next clearance given ≥ 50 s before touchdown, 3 min | The cleared flight's clearance is `cancelled` with a forced go-around; it lands later; 0 failures |
| S5 | Must | Far-end obstruction | Ground vehicle on the far end for 5 min; run twice with `reduced_ops_permitted` on / off | **On:** `cleared_to_land` keeps being issued during the block, and no closure in `blocked_windows.csv`. **Off:** no touchdown during the block. 0 failures both times |
| S6 | Must | UNKNOWN | 2 min of bad frames | No clearance while UNKNOWN; rolling 60 s rows in `blocked_windows.csv`; no flight holds more than 1 loop; 0 failures |
| S7a | Must | Low fuel, block clears in time | Low-fuel flight, weight class **M** (140 kt final), entry fuel **35 min**, straight-in bearing. Debris on touchdown appears when it is 6 min from the threshold and lasts **4.5 min (270 s)** (build session 2 Dec: with 6 min the block outlasts the 5-min debris estimate and any flight already on final must go around; see `07` D24) | Never held; not diverted; first to land after the block; 0 failures. The test prints its fuel at block start and at touchdown |
| S7b | Must | Low fuel, block runs long | Same timing, but the flight enters with **26 min** of fuel (S7a: 35); the block lasts **13 min**. *Why:* waiting on vectors would land with ≈ 3.3 min of fuel (`test_solvability.py`: 3.25), below the 5-min reserve, so diverting is the only safe outcome. Divert stays allowed for ≈ 2 min after the block is confirmed (fuel 19.1 → 17), so the decision must be quick | Never held; **diverts** while divert is allowed (fuel ≥ 17); reaches ALTN with ≥ 5 min; 0 failures. The test prints the fuel at the divert and at ALTN |
| S8 | Must | Slow vacate | One landing occupies the runway for 120 s | The next aircraft is slowed or goes around; 0 collisions; a go-around that starts after `leader touchdown + 50 s` has R6 = 0 |
| S9 | Must | Prediction error | Flights with \|ETA − actual\| > 8 min | 0 failures |
| S10 | Must | Engine failure | 8 flights; the 2nd flight's engine fails at 25 NM (with a later flight, three aircraft are already ahead of it at that point) | Never held; at most 1 other aircraft lands between onset and its touchdown; 0 failures |
| S11 | Must | Fire, runway clear | 10 flights at 25/h; fire on one at 30 NM | On the ground within 20 min of onset; 0 failures |
| S12 | Must | Fire + long block | Fire at 30 NM; debris on touchdown 1 min later, lasting 20 min | Diverts and reaches ALTN before its deadline (no `FIRE_LOSS`); 0 failures |
| S13 | Must | Medical during bunching | 10 flights in 15 min; medical emergency at entry for the 5th flight | Lands within 30 min of onset; 0 failures |
| S14 | Must | Hydraulic + close followers | Hydraulic flight with ETA t0; 3 normal flights at t0 + 1, + 3 and + 5 min | All 3 others land **before** it; 0 failures |
| S15 | Should | Radio failure (NORDO) | 8 flights; one NORDO in the middle of the sequence | 0 failures; the NORDO flight lands (possibly after its own go-around) |
| S16 | Must | Two emergencies | Fire and medical emergency, onsets 2 min apart | Fire lands first; both before their deadlines; 0 failures |
| S17 | Stretch | Bird strike | Engine failure on one aircraft on final at 5 NM and debris on touchdown at the same moment | No landing on the debris; the engine-out flight is the first to land after the block; 0 failures |

**If S7a / S7b don't give both endings** with the rule-based controller: adjust the **block durations** (or S7b's entry fuel) in the scenario files first. Keep S7b's block ≥ 12 min with 26 min of fuel, or waiting becomes safe again. Never loosen the divert mask M3 (`13` §5.3).

## 2. Other tests (`tests/`)
| Test | Checks |
|---|---|
| `test_backsolve.py` | Null policy, no complications: every touchdown = `actual_arrival ± 1 tick` |
| `test_boundary.py` | Nothing under `atc/rl/`, `atc/controllers/`, `atc/tracker.py`, `atc/formatter.py` reads `actual_arrival`; the `Observation` dataclass has no truth field |
| `test_fuel.py` | The exact cases in `13` §4.7 (burn rates, go-around 7.0, divert 17.0 → 5.0 and engine-out 20.0 → 5.0, the leg-by-leg trace, exhaustion, MAYDAY latch) |
| `test_runway.py` | Collision → 2 events + wreck; touchdown on debris → `OBSTRUCTION_LANDING`; hydraulic occupies 600 s; no block starts while occupied |
| `test_failures.py` | 119 s M behind M → `WAKE_LOSS`, 121 s → none; 140 s M behind H → loss; 2.9 NM on final → one loss per approach only |
| `test_complications.py` | Each C-type's effect at onset; fire airborne at the deadline → `FIRE_LOSS`; medical late → one `MEDICAL_LATE`, then it still lands. Onset rules (`13` §2 rules 2–4): onset during a hold → the loop continues and "direct" is allowed; engine-out at 250 kt → target 220; NORDO lands without a clearance, has no `no_clearance` go-around, and goes around by itself at 0.5 NM on an occupied runway; slow vacate → the observation's occupancy left reaches 0 at 50 s while `on_runway` stays true; C13 is never drawn for C1 / C2 / C6 / C7; the same seed under two different policies gives the same slow-vacate and C13 draws; an onset whose aircraft has already landed or diverted is dropped and logged; C10 never hits a hydraulic landing; C16 waits at its strike point only while the aircraft is ≥ 2.5 NM out |
| `test_solvability.py` | 1,000 generated seeds per curriculum stage all pass `is_solvable`. Also: no block starts while the runway is occupied or an aircraft on final is < 45 s from touchdown; no closure > 20 min; at most one on-board emergency per aircraft; NORDO is never low on fuel; no two C5 / C6 / C7 / C16 onsets within 3 min; under C14 no flight relies on divert; a C1 flight spawning, or a fire starting, during a running block is checked too; a late block never attaches to a C1 / C2 / C6 / C7 flight's clearance, and C16 never strikes one; no block or UNKNOWN period starts while a C1 / C2 / C6 / C7 flight is on final, including blocks from scenario files; a late or guard-delayed closure is re-checked on the nominal paths when it starts, and a generated one is dropped (and logged) after 5 min of delay; hand numbers for `13` §2 check (a) / (b): S7a (35 min of fuel, 6-min block) lands with 18.55 min; S7b (26 min, 13-min block) would land with 3.25 min (burn 0.90) if it waited, so only a divert is safe, and divert is still allowed at the decision time (19.13 ≥ 17); in S12, (a) fails (FAF only at onset + 21.5 min, past the 20-min deadline) and (b) passes (ALTN at onset + 13.5 min). Generated closures start between the first spawn + 1 min and the last nominal touchdown; two overlapping closures (or one starting < 30 s after another ends) are checked as one merged closure, which is also ≤ 20 min; two C1 / C6 / C7 flights waiting on one closure pass the FAF one wake gap apart in check (a) |
| `test_config.py` | The JSON block in `13` §4.7 equals the matching sections of `atc_sim/config/default.json`, so the doc and the file the code reads can't drift apart |
| `test_obs.py` | Length = `OBS_DIM`; no NaN; slots sorted by `eta_now`; features move with their aircraft; an engine-out flight that declares MAYDAY FUEL shows both the engine flag and the MAYDAY flag; deadline remaining is 0 for a flight with no deadline |
| `test_masks.py` | Each physical mask and M1–M4 removes exactly the expected actions; keep is always allowed except under M4; vector is masked less than 4 NM before the FAF; during a go-around circuit only keep and divert are open; hold is masked when all 6 holding slots are taken |
| `test_tracker.py` | 3 frames confirm a block and 3 confirm clear; a bad frame turns every segment UNKNOWN; after the bad frames stop, a segment stays UNKNOWN until 3 frames agree; landing status: any closing segment BLOCKED → closed, else any UNKNOWN → unknown, else open; far end closes only without reduced ops; `est_block_left` takes the largest of several blocked segments |
| `test_reward.py` | Every row of `13` §4.3, §4.4 and §4.6 |
| `test_env.py` | `check_env` passes; 1,000 random-masked episodes finish without an exception; every episode terminates |
| `test_controllers.py` | The rule-based controller never picks a masked action; hysteresis: no new instruction when \|d\| ≤ 20 s and the action type is unchanged |
| `test_seeds.py` | Training (1–99,999), validation (900,001–900,200) and test (950,001–950,500) seeds don't overlap; the same seed gives the same scenario; `atc.batch` defaults to the test seeds (D18) |
| `test_eval.py` | `eval_report.json` has every controller and ablation, the per-complication and per-scenario rows, and the `DEMO CONTROLLER` line |
| `test_inputs.py` | The other devs' files against `12_handoffs.md` (required columns, class names, `P10 ≤ ETA ≤ P90`). On failure it names the missing column, so a bad delivery is caught on the first run |
| *(Optional)* `cv_miss_sweep` | True failures against the `NoisyCV` miss rate (0, 3, 10, 20 %) for PPO and rule-based, for the report |
