# Decision Module — Scheduler, Reasoning Agent, Instruction Formatter, Safety Monitor ("the brain")

All learned/optimising parts are **designed and trained by the group; no pretrained models or external decision tools.**
Inputs/outputs: see `01_interfaces.md`. Acts as an **autonomous controller inside the simulation** (`06_simulation.md`): its instructions are applied directly to simulated aircraft. Not an operational system.

**Layering:** Scheduler = *when and in what order do aircraft land?* Reasoning agent = *what is each affected aircraft told to do to achieve that plan safely?* Formatter = turn that into an instruction record + ICAO-style text. Safety monitor = independent veto.

**Re-planning:** on every event (flight enters the scene, CV status changes, block clears, instruction completed, aircraft deviates from plan) and at least every 30 s.

**What it sees:** regression ETAs for flights outside the scene; observed state (position, speed, fuel) for flights inside; CV frame results. **Never `actual_arrival`.**

## 1. Scheduler agent
- **Objective:** minimise `Σ priority × delay` (priority e.g. low-fuel = 5, normal = 1).
- **Constraints:** slot ≥ ETA; wake separation (ICAO matrix, ~2–3 min, larger when small follows heavy); runway occupancy (next landing only after the previous aircraft has vacated); add buffer for wide/`uncertain` P10–P90 bands.
- **Algorithm:**
  1. Greedy insertion by earliest ETA, **low-fuel first**.
  2. Local search: swap neighbours and shift moves; keep a move if cost drops and no rule breaks; repeat to local optimum.
- **Checks:** exact **MILP** on small instances to measure gap to optimal; **FCFS** is the baseline.
- **Optional RL (stretch, cut first):** PPO (Stable-Baselines3) in custom Gymnasium `RunwayEnv` choosing the next flight to land.
- Example: 3 planes, gap 2 min, C low-fuel (priority 5). FCFS cost 11 vs smart order A-C-B cost 3.

## 2. Reasoning agent / instruction planner
**Two triggers:**
- **A. Runway BLOCKED or UNKNOWN** (from CV). Block confirmed first (>= 3 frames). `blocked_window = detection time + expected clearance time` (debris ~5 min, aircraft ~2 min; from clearance table). Affected flights = those whose slot falls in the window, plus any flight already **cleared to land** (its clearance is cancelled -> go-around). UNKNOWN is treated conservatively (never assume CLEAR).
- **B. Clear runway, slot later than ETA** (e.g. bunching: PK102 ETA 15:01, slot 15:03 -> 2 min to absorb).

For every affected flight, score each action and pick the **lowest-cost safe** one:

| Action | Trigger | Example text | Notes |
|---|---|---|---|
| continue | B (no gap) | `PK101, continue approach` | unsafe while blocked |
| speed_adjust | B | `PK102, reduce speed to 180 knots` | absorbs small gaps; 10 kt steps within limits |
| vector | B | `PK103, turn left heading 250, for spacing` | path stretch in fixed steps (+2/+4/+6 NM) |
| hold | A, B | `PK104, hold at HOLDA, expect further clearance 15:05` | ~4 min per loop; **never for low-fuel** |
| go_around | A | `PK101, go around, runway blocked` | cancels a landing clearance |
| resequence | A, B | (reaches pilots as speed/vector/hold) | swap with a later flight |
| divert | A | `PK202, divert to ALTN, runway closed` | safe but very costly |

**Landing clearance:** `cleared_to_land` is issued on **short final** (default 2 NM, configurable) only if the runway is CLEAR (>= 3 frames) and the previous aircraft has vacated. If a block is confirmed after clearance and before touchdown -> cancel and go around.

**Low-fuel policy (one level):**
1. Never put in a holding pattern; first in the order once the block clears.
2. Delay absorbed by speed reduction or a short vector, timed to arrive as the block is expected to clear.
3. **Fuel check:** if `fuel_min − (remaining block time + time to land) < fuel margin` (config), it cannot wait -> **divert**, if the alternate is reachable on its fuel.
4. If not even the alternate is reachable, the run records an unresolvable fuel emergency (the plane turns red if fuel runs out).

**Other rules:** blocked segment matters (threshold/touchdown = full closure; far end = reduced ops, allowed only if the runway rules in config permit, else treat as closed).

**Cost terms:** added delay, fuel/priority risk, knock-on delay for flights behind, action penalty (go-around and divert high). Weights in config JSON.

**Decision tree:** trained on synthetic scenarios (blocked runway, late block after clearance, clear-runway bunching, low-fuel cases) labelled by **exhaustive search** -> fast, explainable choice (yes/no splits like "is fuel low?"). Features: object class, blocked segment, remaining block time, time to threshold, fuel margin, low-fuel flag, cleared flag, weight class, flights behind in the window. To keep exhaustive search tractable: **cap affected flights per decision (e.g. ≤ 5)** and use the discrete parameter steps above. Metrics: tree accuracy vs exhaustive search, and cost regret when they differ.

## 3. Instruction formatter (non-ML)
Turns each chosen action into an instruction record (`01_interfaces.md`): `flight_id`, `action`, quantified `params`, ICAO-style `text`, `rationale`, `target_slot`, `status`. Values are synthetic and valid only inside the simulation.

## 4. Safety monitor (non-ML referee)
Hard rules, checked on every plan and every instruction **before** it is applied:
1. minimum wake separation kept at the threshold,
2. no landing slot inside the blocked window,
3. one aircraft on the runway at a time; no `cleared_to_land` unless CLEAR (>= 3 frames) and the runway is vacated,
4. no low-fuel flight put in a holding pattern,
5. every instruction within simulator limits (speed range, path steps) and fuel-feasible (does not make the aircraft run out of fuel before its planned landing).

On violation: reject, re-plan, re-check. If no safe option exists, apply the **most conservative safe action** (hold if fuel allows, otherwise go-around or divert), mark it `fallback`, log it, and count it in the metrics. Result goes into `safety_report`.

The simulator separately measures **true** failures (`06_simulation.md`); a non-zero count means the monitor or the predictions let something through.

## Datasets / environments
| Source | Use |
|---|---|
| BTS arrival streams (regression output CSV, ATL/ORD/DFW) | one airport-day window from the Dec test month = one simulation scenario (ETAs, bands, weight class, priority, actual arrival as truth) |
| OR-Library Aircraft Landing Problem (airland1–13, Beasley) | scheduler benchmark: 10–500 aircraft with time windows + separation; compare with known optima |
| Synthetic scenario generator (own) | blocked runway, late block, bunching, low-fuel cases; exhaustive search labels best action; trains the tree / optional RL |
| ICAO wake categories & separation minima | separation matrix for scheduler and safety monitor |

## Metrics
Total and average delay, holds, go-arounds, diversions, monitor fallbacks, true failures — all vs FCFS and "hold everyone"; tree accuracy and cost regret vs exhaustive search; MILP optimality gap; instruction traceability (every instruction has a logged reason).
