# Acceptance Tests and Demo Script

**Design docs (what and why):** `05_evaluation_deployment.md` (the 9 scenarios, metrics, ablation).
**This file (how):** each scenario as a seeded config with a pass condition, plus the other tests.
**Other build docs:** simulator in `08_build_simulator.md`, decision code in `09_build_decision.md`, 3D view and app in `10_build_3d_app.md`. Schedule, setup and folder layout: `07_build_plan.md`.

## 1. Acceptance tests = demo script (`config/scenarios/` + `tests/test_scenarios.py`)
Every scenario has a fixed seed and must end with **0 true failures**, plus its own condition:

| # | Scenario (from `05`) | Setup | Extra pass condition |
|---|---|---|---|
| 1 | Clear, normal | 8 planes, 20/h, no blocks | Every landing had `cleared_to_land`; no holds |
| 2 | Bunching | 10 planes in 15 min | ≥ 1 speed/vector issued; total delay < FCFS |
| 3 | Touchdown blocked | Debris on touchdown for 5 min | No landing inside the window; hold/go-around used |
| 4 | Late block after clearance | Late-block option on | Clearance `cancelled` + `go_around`; flight re-sequenced |
| 5 | Far-end obstruction | Far-end block; run twice with reduced ops on/off | Landings continue only when permitted |
| 6 | UNKNOWN | 2 min of bad frames | No clearance issued while UNKNOWN |
| 7a | Low fuel, block clears in time | Low-fuel flight with **35 min** fuel at entry. Debris on touchdown appears when it is 6 min from the threshold (fuel ≈ 29), lasts **7 min** | Never held; lands first once clear (fuel left ≈ 21 min, above the 19 min no-return line) |
| 7b | Low fuel, block runs long | Same flight and timing, but the block lasts **20 min** | Never held; **diverts** when fuel reaches 19 min (about 10 min after the block appears); reaches ALTN with ≈ 7 min left (≥ 5 min margin); 0 fuel exhaustions |
| 8 | Slow vacate | One landing occupies the runway for 120 s | Next aircraft slowed or goes around; 0 collisions |
| 9 | Prediction error | Pick flights with \|ETA − actual\| > 8 min | Instructions absorb it; 0 failures |

Other tests:
- `test_backsolve.py`: null controller → touchdown = `actual_arrival`.
- `test_boundary.py`: the decision code never reads `actual_arrival`.
- `test_scheduler.py`: the `04` example. FCFS cost is 11, and the smart order A-C-B costs 3. Check the cost **after local search**, not after greedy: greedy with low-fuel first gives C-A-B, and the local search then has to swap it into A-C-B.
- `test_safety.py`: each rule rejects a hand-made bad instruction.
