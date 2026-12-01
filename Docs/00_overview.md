# Project Overview — AI Air Traffic Arrival Controller (simulated, autonomous)

**Read this first.** Then open only the file for the part you are touching.

| File | Contents |
|---|---|
| `01_interfaces.md` | Data contracts between modules and the simulator (exact fields), conflict rules |
| `02_regression_module.md` | Arrival-time predictor (TabPFN), "the clock" |
| `03_cv_module.md` | Runway obstruction detector (custom CNN), "the eyes" |
| `04_decision_module.md` | Scheduler + reasoning agent (instruction planner) + instruction formatter + safety monitor, "the brain" |
| `05_evaluation_deployment.md` | Metrics, scenarios, ablation, limits, priority tiers |
| `06_simulation.md` | Closed-loop simulator, CV-in-the-loop, failures, 3D view, HUD, app, batch runs, "the world" |

**Build docs** (how and when to build the design above; the design docs `01`–`06` are not changed by them):

| File | Contents |
|---|---|
| `07_build_plan.md` | Master plan: facts found in the data, implementation decisions, folder layout, setup commands, day-by-day schedule, cut order, risks |
| `08_build_simulator.md` | Data join, scenario builder, aircraft model, engine, CV adapter, failures, run output |
| `09_build_decision.md` | Scheduler, reasoning agent (parameter solver, utility, exhaustive search, decision tree), formatter, safety monitor, baselines |
| `10_build_3d_app.md` | Greyscale low-poly 3D replay, HUD, Streamlit app tabs |
| `11_acceptance_tests.md` | The 9 scenarios as seeded tests (= demo script) and the other tests |

## What it is
Course project: AI2002 Artificial Intelligence, Fall 2026, **Path A (software-based)**. Deadline **6 Dec 2026**.

A **simulated autonomous arrival controller** for a **single runway**. Inside a Python simulation it imitates an ATC operator:
1. predicts each inbound flight's arrival time (ETA + uncertainty band),
2. watches the runway through a (simulated) camera and detects obstructions,
3. builds a safe landing order and **instructs simulated pilots** (speed, vector, hold, cleared to land, go-around, divert) to achieve it,
4. is measured on whether every aircraft is guided to a safe outcome.

**Communication is not literal:** each instruction is a structured record plus an ICAO-style text line (e.g. `PK102, reduce speed to 180 knots`). No voice, no real pilots; simulated pilots always comply instantly.

**Not an operational system.** Autonomy exists only inside the simulation.

Key distinction: the **scheduler** answers *when and in what order should aircraft land?* The **reasoning agent** answers *what should each aircraft be told to do to achieve that plan safely?*

## Architecture: same three modules + simulator as test environment
```
                 ┌──────────────── Simulator (sky, pilots, runway camera; truth = BTS actual arrivals) ───────────────┐
                 │                                                                                                   │
 flights outside scene ─> [Regression ETAs P10/P50/P90] ─┐                                                           │
 flights inside scene  ─> observed state (pos, speed, fuel) ─> [Scheduler] -> plan                                   │
 runway frames (real dataset patches) ─> [CV: 4 segments -> CLEAR/BLOCKED/UNKNOWN]                                    │
                                                              │                                                     │
   runway CLEAR, slot == ETA         -> continue; "cleared to land" on short final                                  │
   runway CLEAR, slot later than ETA -> [Reasoning agent: speed / vector / hold]                                    │
   runway BLOCKED/UNKNOWN            -> [Reasoning agent: hold / go-around / resequence / divert; cancel clearance]  │
                                                              │                                                     │
   [Instruction formatter] -> [Safety monitor: veto + re-plan] -> instructions applied to simulated aircraft ───────┘
```
The reasoning agent has **two triggers**: a CV runway problem, or a scheduler slot later than the flight's ETA (bunching).

## Components at a glance
| Part | Type | Model | Built by |
|---|---|---|---|
| Regression | ML (tabular) | Pretrained **TabPFN** quantile regressor; baselines LinReg, RF, "sched+dep delay"; LightGBM backup | Offline, Colab/Kaggle |
| CV | ML (vision) | **Custom CNN from scratch** (~0.4 M params); baseline fine-tuned ResNet18/MobileNetV2 | Offline, PyTorch |
| Scheduler | Optimisation | Greedy + local search; MILP checker; optional PPO (stretch) | Group-built |
| Reasoning (instruction planner) | Utility + ML | Utility scoring + decision tree (labels from exhaustive search) | Group-built |
| Instruction formatter | Non-ML | Structured instruction + ICAO-style text line | Group-built |
| Safety monitor | Non-ML | Hard rules; vetoes unsafe instructions | Group-built |
| Simulator + app (test environment) | Non-ML | Python closed-loop sim; Streamlit app with 3D replay, HUD, batch runs | Group-built |

## Project-level targets
- Arrival-time **MAE < 5 min**
- Runway not-clear **recall > 95 %**
- In the closed loop: **zero** separation losses, collisions (two aircraft on the runway), landings on a blocked runway, and fuel exhaustions
- Low-fuel flights never put in a holding pattern
- Total delay-minutes **< FCFS** baseline (kept from the original targets)

## Real-world mapping
| Real ATC | Here |
|---|---|
| Arrival manager (e.g. AMAN / TBFM) predicts arrivals and sets a landing order | Regression + scheduler |
| Approach controller (TRACON) meets the order with speed, vectors and holds | Reasoning agent, trigger B |
| Tower issues "cleared to land" late on final; cancels it with a go-around if the runway becomes unsafe | Clearance on short final + go-around on late block |
| Tower eyes / surface radar watch the runway; slow vacates cause go-arounds | CV module; runway occupancy time in the sim |
| Fuel emergencies get priority | One low-fuel level: never held, landed first, diverted if it cannot wait |

**Left out (state in the report):** altitude assignments beyond the fixed profile, handoffs between sectors and frequency changes, readback/hearback checking, weather and wind, departures, published missed-approach procedures, multiple runways, the two real fuel levels ("minimum fuel" vs "Mayday fuel").

## Key constraints / decisions (do not re-litigate)
- Architecture stays at **three modules** (regression, CV, decision); the simulator and app are the test environment.
- Decision-making parts are fully group-designed: **no pretrained models** there. Pretrained allowed only in regression (TabPFN) and the CV baseline.
- Regression runs **offline**; the simulator reads a pre-computed CSV. CNN predictions on the image pool are also precomputed, so the demo laptop does no heavy inference.
- **The decision module never reads `actual_arrival`** (simulator truth only).
- All aircraft state is **synthetic** and labelled as such; instruction values (e.g. 180 kt) are meaningful only inside the simulation.
- Single runway only. US BTS data only (ATL, ORD, DFW).

## Scope history
- Source PDFs (original design docs) live outside the repo in `../my_Docs/`; these `.md` files are their distilled form.
- `ATC_Project_Scope_and_Extension.pdf` (project root) added the instruction-planning layer.
- **Scope interview, 28 Nov 2026** (this version) supersedes the PDF on two points: (1) the system is **autonomous inside the simulation** (no human approval step); (2) because the simulation provides aircraft state, instructions **are quantified** (synthetic values) instead of qualitative candidates.
