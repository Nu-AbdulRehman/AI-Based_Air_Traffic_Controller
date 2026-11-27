# Evaluation, Deployment, Limits, Priorities

Simulator, app and 3D view details: `06_simulation.md`.

## Scenarios the system must handle (closed loop)
1. **Clear runway, normal arrivals:** predict, schedule, issue continue / cleared-to-land; no failures.
2. **Clear runway, arrival bunching:** scheduler resolves slot conflicts; reasoning agent issues speed / vector / hold.
3. **Touchdown zone blocked:** BLOCKED; hold / go-around / resequence / divert; no landing inside the blocked window.
4. **Late block after landing clearance:** clearance cancelled, go-around, re-sequenced.
5. **Far-end obstruction (reduced ops):** allowed only if config rules permit, otherwise treated as closed.
6. **Runway status UNKNOWN:** treated conservatively, never assumed CLEAR.
7. **Low-fuel arrival during a block:** never held; landed first after the block, or diverted if it cannot wait.
8. **Aircraft slow to vacate:** runway occupancy delays the next landing (go-around if needed).
9. **Prediction error:** a flight enters the scene earlier/later than its ETA; instructions absorb the difference.

## Metrics
**Safety (target: zero, measured from simulator truth):** separation losses, collisions (two aircraft on the runway), landings on a blocked runway, fuel exhaustions, low-fuel flights held.

**Efficiency (vs FCFS and "hold everyone"):** total and average delay, holds, go-arounds, diversions, monitor fallbacks.

**Module targets (kept):** MAE < 5 min · not-clear recall > 95 % · delay < FCFS · 0 safety failures.

**Batch runs:** N random scenarios (configurable, default 100, seeded); report mean and spread of every metric in one table.

## Ablation study (each rerun in batch vs full system)
1. Predictor replaced by scheduled times.
2. Detector removed (runway assumed clear) — expect landings on blocked runways.
3. Reasoning agent replaced by "hold everyone".
Purpose: show each component's contribution in the closed loop.

## Streamlit app (mandatory deliverable)
Run, replay, 3D view, HUD, sidebar config, batch tab and module-demo tab: see `06_simulation.md` section 6. The app runs the simulation itself (seconds per run); regression predictions and CNN outputs are precomputed, so no heavy inference on the demo laptop.

## Limitations (state these in the report)
- BTS data is US-centric; 5-min MAE is ambitious for schedule-level data (OpenSky time-to-go = fallback).
- BTS actual arrivals already include delays from real ATC actions, yet are used as the "natural" arrival truth.
- FOD-A / LARD / COCO differ in angle and lighting -> CNN may learn the source (mitigations in `03_cv_module.md`). Simulated frames are stitched from patches, not real camera video.
- All aircraft state is synthetic; path-following, not real flight dynamics (no wind, turn performance or performance tables).
- Pilots always comply instantly; no readbacks, handoffs, altitude assignments, weather or departures.
- Autonomy exists only in simulation; not an operational or certified system. Single runway only.

## Priority tiers (deadline 6 Dec 2026; cut from the bottom)
| Tier | Work |
|---|---|
| Prerequisite (already planned) | Regression CSV for Dec incl. `actual_arrival`; trained CNN + baseline; their metrics |
| **Must** | Closed-loop engine (aircraft model, truth/prediction boundary, failures); scheduler, reasoning agent with instructions, formatter, safety monitor; instruction log; simple 2-D plots if nothing else |
| **Must** | Batch-run summary vs FCFS / hold-everyone + ablation |
| Should | CV in the loop with precomputed patch predictions (fallback: inject the CV result directly with simulated noise) |
| Should | Greyscale 3D view, time slider, playback speed 1x/2x, HUD via dropdown selection |
| Stretch | Click-to-select in 3D, red/green outcome colours with fade-out, separation gap indicators |
| Stretch (cut first) | Optional PPO scheduler |

## Course requirement note
At least one ML model must be implemented and evaluated by the group. Met by: TabPFN vs baselines (regression), custom CNN (CV), and group-built decision agents (decision tree vs exhaustive search). Requirement does not rest on regression alone; LightGBM remains the TabPFN fallback.
