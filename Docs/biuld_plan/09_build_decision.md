# Build Guide: Decision Module ("the brain")

**Design docs (what and why):** `04_decision_module.md`, `01_interfaces.md`.
**This file (how):** the scheduler, reasoning agent, formatter, safety monitor and baselines, as code.
**Other build docs:** simulator in `08_build_simulator.md`, 3D view and app in `10_build_3d_app.md`, tests in `11_acceptance_tests.md`. Schedule, setup and folder layout: `07_build_plan.md`.

Choices that go beyond a design doc are marked **[decision]** and also listed in the table in `07_build_plan.md`. All numbers come from `config/default.json`; none are hard-coded.

`controller.step(obs)` runs **scheduler → reasoning agent → formatter → safety monitor** and returns instructions.

## 1. Scheduler (`decision/scheduler.py`)
- **Earliest time per flight.** Outside the scene this is the regression ETA (P50), clamped to be no earlier than now. Inside the scene it is the observed `time_to_threshold` at the current speed.
- **Required gap between consecutive slots:** `max(wake_gap(leader, follower), runway_occupancy) + buffer`. The wake gap is 120 s by default, and 150 s when M follows H (from config).
- **[decision] Buffer rule:** `buffer = min(0.25 × (P90 − P10), 180 s)`, applied **only to flights outside the scene**. Inside the scene the buffer is 0, because the observed state replaces the band. *Why:* with 92 % of flights flagged `uncertain`, an uncapped rule would roughly halve runway capacity (F4).
- **Blocked window:** no slot may fall inside `[confirm time, confirm time + clearance time]`. Clearance times by object class: debris 5 min, ground vehicle 3 min, aircraft 2 min. If the block is still there when the window ends, extend it 1 min at a time.
- **Frozen flights:** a flight that is cleared to land, or is past the FAF, keeps its place in the order (unless it goes around).
- **Algorithm:**
  1. Greedy insertion: low-fuel flights first, then by earliest time.
  2. Local search with "swap neighbours" and "shift one flight" moves. Keep a move only if the cost `Σ priority × delay` drops (priority is 5 for low-fuel, 1 for normal). Repeat until no move improves the cost.
- **FCFS** (the baseline) uses the same slot rules but orders flights by earliest time only.

## 2. Reasoning agent (`decision/reasoning.py` + `param_solver.py`)
This is the core of the "with the reasoning module" part. Build it in three layers, so the closed loop works before the ML part is ready.

**Layer 1: triggers and affected flights**
- **Trigger A:** the tracker says BLOCKED or UNKNOWN. Affected flights are those whose slot falls inside the blocked window, plus any flight already `cleared_to_land`.
- **Trigger B:** the runway is clear and `slot − ETA > 15 s` (bunching).
- Cap: **at most 5 affected flights per decision**, closest to the threshold first. The rest are handled in the next re-plan (≤ 30 s later).

**Layer 2: candidate actions, with exact parameters (`param_solver.py`).** For each flight, compute how many seconds each action absorbs, using the same 1-D model as the simulator:

| Action | Seconds absorbed (example: 25 NM to go at 220 kt) | Allowed when |
|---|---|---|
| continue | 0 | gap ≤ 15 s and runway clear |
| speed_adjust | `D/v_new − D/v_now` before the FAF; up to about 2.5 min at 160 kt | before the FAF |
| vector +2/+4/+6 NM | `extra / v`; about 0.5 / 1.1 / 1.6 min | before the FAF |
| hold k loops | k × 4 min, plus a speed trim | **never for low-fuel** |
| go_around | about 5 min circuit | A only; cancels a clearance |
| divert | flight leaves the sequence | A only; needs fuel ≥ trip to ALTN + margin |
| resequence | the scheduler is re-run with this flight swapped with a later one | A, B; reaches pilots as speed/vector/hold |

The solver picks the parameter that lands the flight **closest to its slot without arriving early**. Small leftover errors are fixed by the next re-plan: the loop is closed, so each decision only needs to be roughly right.

*Worked example (`04` §2):* PK102 has ETA 15:01 and slot 15:03, so it must absorb 2 min. Speed reduction can absorb up to 2.5 min, so the solver picks `speed_adjust` to 180 kt. The instruction text is `PK102, reduce speed to 180 knots`.

**Layer 3: choosing the action.**
1. **Utility score**, with weights from config:
   ```
   cost = w_delay  × priority × added_delay
        + w_fuel   × max(0, fuel_margin − fuel_left_at_landing)²
        + w_knock  × knock-on delay of the flights behind
        + action_penalty
   ```
   Action penalties: continue 0, speed 1, vector 2, hold 5, go-around 30, divert 100.
2. **Exhaustive search** over the joint choices of the ≤ 5 affected flights. Prune each flight's candidates with the safety rules first; in practice that leaves about 3–4 per flight, so roughly 1,000 combinations. This is the **working policy from Day 2**, and it is also where the tree's labels come from.
3. **Decision tree (Day 4), which covers the course ML requirement:**
   - Data: run about 300 seeded simulations with the exhaustive policy, plus a synthetic edge-case generator (late blocks, low fuel during a block, bunching). At every decision, log `features → best action type` and the cost of every action.
   - Features (from `04`): object class, blocked segment, remaining block time, time to threshold, fuel margin, low-fuel flag, cleared flag, weight class, flights behind in the window.
   - Model: scikit-learn `DecisionTreeClassifier(max_depth≈6)`. It predicts the **action type**; the parameter solver fills in the numbers.
   - Metrics: accuracy against the exhaustive labels on held-out data, and **cost regret** (cost of the tree's choice − cost of the best choice). Export the tree with `export_text` for the report, as readable yes/no rules.
   - Runtime: the tree picks an action, then the safety monitor checks it. If the monitor vetoes it, take the next-cheapest option from the utility scores. If nothing is safe, use the fallback.

**Clearance logic:** issue `cleared_to_land` at **2 NM** only if the tracker shows CLEAR (≥ 3 frames) and `on_runway` is false. If a block is confirmed after clearance, send a cancel + `go_around`. If the flight reaches 0.5 NM without a clearance, send `go_around`; this covers scenario 8, slow vacate.

**Low-fuel policy:**
- Never hold a low-fuel flight. It goes first in the order.
- It absorbs delay with speed or a short vector. **[decision]** If those can't absorb the wait, it may fly a **go-around circuit** (this is not a holding pattern), then the fuel checks below run again.
- **Fuel check 1 (expected wait):** if `fuel − (remaining block time + time to land) < margin`, divert if ALTN is reachable.
- **Fuel check 2 (point of no return, runs every re-plan):** `divert_trip = alternate_nm / alternate_speed_kt × 60` (12 min). If `fuel − divert_trip − margin < pnr_lookahead_min`, which with the defaults means **fuel under 19 min**, and the flight is not already cleared to land on a CLEAR runway, **divert now**.
  - *Why a second check:* the block time is a guess (debris = 5 min), and blocks can run longer. Check 1 alone lets a flight keep waiting for a block that keeps extending, until it can neither land nor divert. That would be a true fuel failure. Check 2 ignores the guess and just protects the escape route.
- If ALTN is not reachable (`fuel < divert_trip + margin`), log an unresolvable fuel emergency; the plane turns red if fuel hits 0.

**[decision] Avoid instruction churn (hysteresis).** Only send a new instruction to a flight if its slot moved by more than 20 s or its action type changed. The old instruction gets `status = superseded`. *Why:* re-planning every 30 s would otherwise send the same plane a stream of tiny speed changes.

## 3. Formatter (`decision/formatter.py`)
Each action has a text template:
- `{id}, continue approach`
- `{id}, reduce speed to {v} knots`
- `{id}, turn {left|right} heading {hdg}, for spacing`
- `{id}, hold at {fix}, expect further clearance {hh:mm}`
- `{id}, go around, {reason}`
- `{id}, divert to ALTN, {reason}`
- `{id}, runway 1, cleared to land`
- `{id}, cancel landing clearance, go around`

Each instruction is also filled in as a full record matching `01_interfaces.md`, including `rationale` (e.g. `absorb 2 min: slot 15:03, ETA 15:01`) and `target_slot`.

## 4. Safety monitor (`decision/safety.py`)
The five rules from `04` §4 are checked on the **plan** and on **every instruction**. On a violation: reject, re-plan, and check again (up to 3 tries). After that, use the **fallback ladder**: hold (if fuel allows and the flight isn't low-fuel) → go-around (if on final) → divert (if ALTN is reachable) → log it as unresolvable. Fallback instructions get `fallback = true` and are counted in `safety_report`.

## 5. Baselines and ablations (`atc/baselines.py`)
Each of these is a switch in config, so the batch runner just loops over them:

| Variant | What changes |
|---|---|
| `full` | Nothing |
| `fcfs` | Scheduler order = FCFS |
| `hold_everyone` | Reasoning agent replaced: every affected flight gets `hold` (this is also ablation 3) |
| `abl_no_predictor` | ETA = scheduled time, band = ±0 |
| `abl_no_detector` | Tracker always says CLEAR (expect landings on blocked runways) |
