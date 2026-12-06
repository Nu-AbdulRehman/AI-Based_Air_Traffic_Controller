# Evaluation, Deployment, Limits, Priorities

**Updated 1 Dec 2026** for the RL controller (`04_decision_module.md`). Simulator, app and 3D view: `06_simulation.md`. Exact rules and numbers: `biuld_plan/13_rl_design.md`. Seeded tests: `biuld_plan/11_acceptance_tests.md`.

## Scenarios the system must handle (closed loop)
| # | Scenario | Tier |
|---|---|---|
| 1 | **Clear runway, normal arrivals:** continue / cleared to land; no failures | Must |
| 2 | **Clear runway, arrival bunching:** spacing by speed / vector / hold; no wake losses | Must |
| 3 | **Touchdown zone blocked:** no landing inside the block; hold / go-around / divert | Must |
| 4 | **Late block after landing clearance:** clearance cancelled, go-around, flight lands later | Must |
| 5 | **Far-end obstruction (reduced ops):** landings continue only if config permits, otherwise treated as closed | Must |
| 6 | **Runway status UNKNOWN:** treated conservatively, never assumed clear | Must |
| 7 | **Low-fuel arrival during a block:** never held; lands first after the block (7a), or diverts in time if the block runs long (7b) | Must |
| 8 | **Aircraft slow to vacate:** the next landing waits or goes around | Must |
| 9 | **Prediction error:** a flight enters earlier / later than its ETA; instructions absorb it | Must |
| 10 | **Engine failure on approach:** never held; lands with priority | Must |
| 11 | **Fire on board, runway clear:** on the ground within its deadline | Must |
| 12 | **Fire + long runway block:** diverts in time | Must |
| 13 | **Medical emergency in bunched traffic:** lands within its deadline | Must |
| 14 | **Hydraulic failure with close followers:** the others land first, because it closes the runway after landing | Must |
| 15 | **Communications failure (NORDO):** others sequenced around a flight that ignores instructions | Should |
| 16 | **Two emergencies at once (fire + medical):** fire first, both in time | Must |
| 17 | **Bird strike** (engine failure + debris at once) | Stretch |

## Metrics
**Safety (target zero, measured from simulator truth):**
- crashes: fuel exhaustion, runway collision, landing on an obstruction, fire not on the ground in time;
- serious incidents: wake separation loss, spacing < 3 NM on final, medical deadline missed;
- flights held against rule M1 (low fuel, fuel emergency, engine-out, fire, medical; hydraulic may hold). Zero by construction except in the no-mask ablation, where it counts M1 `RULE_VIOLATION` events.

**Emergencies:** share of emergency flights landed (or diverted) before their deadline.

**Efficiency:** total and average delay; holds, go-arounds and diverts per flight; instructions per flight.

**Learning (PPO only):** learning curves (return, crash rate, delay vs training steps) and mean return on the test seeds.

**Module targets (kept):** MAE < 5 min (regression) · not-clear recall > 95 % (CV) · 0 safety failures in the closed loop · PPO better than the rule-based controller on safety, then on delay.

**Batch runs:** N scenarios (default 100 for the app's batch tab; 500 fixed test seeds for the report). Report the mean and spread of every metric, overall and per complication type.

## Comparison and ablation (every variant on the same seeds)
| Variant | What it shows |
|---|---|
| **PPO** (full system) | The trained controller |
| **Rule-based** | FCFS order + priority rules. The hand-written alternative to learning, and the demo fallback |
| **Hold-everyone** | The naive controller (the old ablation 3, "reasoning replaced by hold everyone") |
| **Random (masked)** | What the masks alone achieve |
| **No rule masks** (PPO retrained) | What the hard rules are worth |
| **No camera** (same PPO, runway assumed clear) | The CV module's contribution: expect landings on blocked runways |
| **No predictor** (same PPO, ETA = scheduled time) | The regression module's contribution |

## Streamlit app (mandatory deliverable)
Run, replay, 3D view, HUD, sidebar config, batch tab, **RL model tab** and module-demo tab: see `06_simulation.md` §8. The app runs the simulation itself (seconds per run) with the **already trained** PPO model. Training happens offline, and regression and CNN outputs are precomputed, so the demo laptop does no heavy computation.

## Limitations (state these in the report)
- BTS data is US-centric; 5-min MAE is ambitious for schedule-level data.
- BTS actual arrivals already include delays from real ATC actions, yet are used as the "natural" arrival truth.
- FOD-A / LARD / COCO differ in angle and lighting, so the CNN may learn the source (mitigations in `03_cv_module.md`). Simulated frames are stitched from patches, not real camera video. Until the CV dev delivers, the camera is a noise model (`NoisyCV`), not the real CNN.
- All aircraft state is synthetic; path-following, not real flight dynamics. Fuel is "minutes of flying" with simple burn factors (`13` §4.2.1), not a performance model.
- Emergencies are simplified: fixed deadlines (fire 20 min, medical 30 min), a fixed 10-minute runway closure after a hydraulic landing, and no crew decision-making.
- Scenarios are made solvable on purpose (`13` §2): no block starts within 45 s of a landing, no block or camera failure starts while a low-fuel, MAYDAY FUEL, fire or medical flight is on final, and the check assumes a perfect camera. Real runways give no such guarantees; crashes from camera misses are measured, not prevented.
- Separation is checked at the threshold and on final only; conflicts before the final approach fix are not modelled.
- The hard rules are masks, so some failure types are zero by construction when the camera is right; the no-mask ablation shows their value.
- PPO is trained and tested on our simulator only; its behaviour says nothing about real airspace.
- Pilots always comply instantly (except NORDO); no readbacks, handoffs, altitude assignments or departures. Wind is a Stretch item.
- Autonomy exists only in simulation; not an operational or certified system. Single runway only.

## Priority tiers (deadline 6 Dec 2026; cut from the bottom)
| Tier | Work |
|---|---|
| Prerequisite | Regression CSV for Dec (+ `actual_arrival`, or our join); CNN patch predictions (fallback: `NoisyCV`) |
| **Must** | Closed-loop simulator with the Must complications (C1–C11), fuel model, truth/prediction boundary, failure detection |
| **Must** | Gymnasium env, masks, reward; **PPO trained and evaluated on held-out seeds** vs rule-based, hold-everyone and random; rule-based controller (also the demo fallback) |
| **Must** | Greyscale 3D replay, time slider, playback speed, HUD via dropdown; app with Run, Batch, RL model and Module-demo tabs |
| Should | NORDO (C12), pilot-initiated go-around (C13), alternate closed (C14); CV in the loop with the CV dev's patch predictions; no-mask ablation |
| Stretch | Wind (C15), bird strike (C16); click-to-select in 3D; fades; separation-gap indicators |

## Course requirement note
At least one ML model must be implemented and evaluated by the group. Met by: **the PPO controller** (trained from scratch on our simulator, evaluated on held-out seeds against baselines and ablations), TabPFN vs baselines (regression), and the custom CNN (CV). The requirement does not rest on any single module.
