# Project Overview — AI Air Traffic Arrival Controller (simulated, autonomous)

**Read this first.** Then open only the file for the part you are touching.

| File | Contents |
|---|---|
| `01_interfaces.md` | Data contracts between modules and the simulator (exact fields) |
| `02_regression_module.md` | Arrival-time predictor (TabPFN), "the clock" |
| `03_cv_module.md` | Runway obstruction detector (custom CNN), "the eyes" |
| `04_decision_module.md` | RL controller (PPO agent) + masks (hard rules) + instruction formatter, "the brain" |
| `05_evaluation_deployment.md` | Scenarios, metrics, baselines and ablation, limits, priority tiers |
| `06_simulation.md` | Closed-loop simulator and RL environment, complications, CV-in-the-loop, failures, 3D view, HUD, app, batch runs, "the world" |

**Build docs** (how and when to build our part: the simulator and the RL controller, branch `dev-Asad`). Files are in `Docs/biuld_plan/`:

| File | Contents |
|---|---|
| `biuld_plan/07_build_plan.md` | Master plan: facts found in the data, implementation decisions, folder layout, setup commands, build-stage schedule, cut order, risks |
| `biuld_plan/08_build_simulator.md` | Data join, scenario + complication generator, aircraft and fuel model, runway, camera adapter and tracker, events and failures, run output |
| `biuld_plan/09_build_decision.md` | RL controller: Gymnasium env, observation, masks, reward, rule-based / hold-everyone / random controllers, training, evaluation, formatter |
| `biuld_plan/10_build_3d_app.md` | Greyscale low-poly 3D replay, HUD, Streamlit app tabs |
| `biuld_plan/11_acceptance_tests.md` | The 17 scenarios as seeded tests (= demo script) and the other tests |
| `biuld_plan/12_handoffs.md` | What we need from the regression and CV devs: file formats, deadlines, how we swap their files in |
| `biuld_plan/13_rl_design.md` | **Approved RL spec (exact rules):** complications, fuel model, rewards and penalties, observation, actions, masks, training and evaluation settings |
| `biuld_plan/14_build_desktop_sim.md` | **Built (D27):** live desktop 3D simulator (Panda3D + ImGui) + Streamlit as the dashboard; library choice, architecture, phases, outcome |

## What it is
Course project: AI2002 Artificial Intelligence, Fall 2026, **Path A (software-based)**. Deadline **6 Dec 2026**.

A **simulated autonomous arrival controller** for a **single runway**. Inside a Python simulation it imitates an ATC operator:
1. predicts each inbound flight's arrival time (ETA + uncertainty band),
2. watches the runway through a (simulated) camera and detects obstructions,
3. handles complications (low fuel, engine failure, fire, medical emergency, hydraulic failure, runway blocks, …) and **instructs simulated pilots** (speed, vector, hold, direct, cleared to land, go-around, divert) so every aircraft lands safely,
4. is measured on whether every aircraft is guided to a safe outcome.

The instructions come from **one reinforcement-learning agent** (PPO), trained by the group inside our simulator.

**Communication is not literal:** each instruction is a structured record plus an ICAO-style text line (e.g. `PK102, reduce speed to 170 knots`). No voice, no real pilots; simulated pilots always comply instantly (except a flight with a radio failure).

**Not an operational system.** Autonomy exists only inside the simulation.

## Architecture: same three modules + simulator as environment
```
 ┌──────────── Simulator = Gymnasium env (sky, pilots, emergencies, runway camera; truth = BTS actual arrivals) ────────────┐
 │                                                                                                                          │
 │ flights outside scene ─> [Regression ETAs P10/P50/P90] ──┐                                                               │
 │ flights inside scene  ─> observed state (pos, speed, fuel, emergency) ──┼─> observation (no truth)                       │
 │ runway frames ─> [CV: 4 segments -> CLEAR/BLOCKED/UNKNOWN] -> tracker ──┘          │                                     │
 │                                                                                    ▼                                     │
 │                             [Masks: hard rules] ──allowed actions──> [RL agent: PPO + MLP]                               │
 │                                                                                    │ one instruction per aircraft         │
 │                                                                                    ▼                                     │
 │                                [Instruction formatter] -> applied to simulated aircraft ─> reward (from truth events) ──┘
```

## Components at a glance
| Part | Type | Model | Built by |
|---|---|---|---|
| Regression | ML (tabular) | Pretrained **TabPFN** quantile regressor; baselines LinReg, RF, "sched+dep delay"; LightGBM backup | Offline, Colab/Kaggle |
| CV | ML (vision) | **Custom CNN from scratch** (~0.4 M params); baseline fine-tuned ResNet18/MobileNetV2 | Offline, PyTorch |
| **RL controller** | ML (reinforcement learning) | **PPO** (`MaskablePPO`) with a small MLP, trained from scratch in our Gymnasium environment | Group-built |
| Masks | Non-ML | Hard safety rules that remove forbidden actions | Group-built |
| Instruction formatter | Non-ML | Structured instruction + ICAO-style text line | Group-built |
| Rule-based controller | Non-ML | FCFS + priority rules; baseline and demo fallback | Group-built |
| Simulator + app (environment) | Non-ML | Python closed-loop sim as a Gymnasium env; Streamlit app with 3D replay, HUD, batch runs | Group-built |

## Project-level targets
- Arrival-time **MAE < 5 min**
- Runway not-clear **recall > 95 %**
- In the closed loop: **zero** crashes (fuel exhaustion, collisions, landings on a blocked runway, fire deadlines missed) and serious incidents (separation losses, medical deadlines missed)
- Low-fuel, fuel-emergency, engine-out, fire and medical flights never put in a holding pattern (hydraulic-failure flights may hold; `13` §5.3, M1)
- PPO better than the rule-based (FCFS + priority) controller on safety, then on total delay

## Real-world mapping
| Real ATC | Here |
|---|---|
| Arrival manager (e.g. AMAN / TBFM) predicts arrivals | Regression |
| Approach controller (TRACON) sets the landing order and meets it with speed, vectors and holds | RL agent |
| Tower issues "cleared to land" late on final; cancels it with a go-around if the runway becomes unsafe | Clearance within 3 NM + forced go-around on a late block |
| Tower eyes / surface radar watch the runway; slow vacates cause go-arounds | CV module + tracker; runway occupancy in the sim |
| MAYDAY / PAN-PAN emergencies get priority; "minimum fuel" vs "MAYDAY FUEL" | Emergency types with deadlines and urgency weights; low fuel escalates to MAYDAY FUEL by the ICAO rule |

**Left out (state in the report):** altitude assignments beyond the fixed profile, handoffs between sectors and frequency changes, readback/hearback checking, weather (wind only as a Stretch item), departures, published missed-approach procedures, multiple runways, conflicts before the final approach fix.

## Key constraints / decisions (do not re-litigate)
- Architecture stays at **three modules** (regression, CV, decision); the simulator and app are the environment.
- **The decision module is one PPO agent** (user decision, 1 Dec 2026), with hard rules as masks.
- Decision-making parts are fully group-designed and trained from scratch: **no pretrained models** there. Pretrained allowed only in regression (TabPFN) and the CV baseline.
- Regression runs **offline**; the simulator reads a pre-computed CSV. CNN predictions on the image pool are also precomputed, and PPO is trained offline, so the demo laptop does no heavy computation.
- **The controller never reads `actual_arrival`** (simulator truth only).
- All aircraft state is **synthetic** and labelled as such; instruction values (e.g. 170 kt) are meaningful only inside the simulation.
- Single runway only. US BTS data only (ATL, ORD, DFW).

## Scope history
- Source PDFs (original design docs) live outside the repo in `../my_Docs/`; these `.md` files are their distilled form.
- `ATC_Project_Scope_and_Extension.pdf` (project root) added the instruction-planning layer.
- **Scope interview, 28 Nov 2026** superseded the PDF on two points: (1) the system is **autonomous inside the simulation** (no human approval step); (2) because the simulation provides aircraft state, instructions **are quantified** (synthetic values) instead of qualitative candidates.
- **RL redesign, 1 Dec 2026:**
  - the greedy scheduler + decision tree are replaced by **one PPO agent** (Gymnasium, MLP) that controls both the landing order and the instructions;
  - complications (fuel emergencies, engine failure, fire, medical, hydraulic, radio failure, …) are added to the simulator;
  - the exact rules are in `biuld_plan/13_rl_design.md`.
