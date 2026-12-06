# RL Controller Design: complications, simulation, rewards, training

**Status: approved 1 Dec 2026.** This is the single home of the exact rules: complications, fuel model, rewards, observation, actions, masks, training and evaluation settings. The design docs (`04`, `05`, `06`) describe the same system at design level and point here for the numbers; the build guides (`07`–`12`) say how to build it.

**What changed (user decision, 1 Dec):** the controller is **one reinforcement-learning agent**. It learns by trial and error inside our simulator: it makes decisions, gets rewards or penalties, and improves over thousands of practice runs. The fixed-rule scheduler (greedy + local search) and the decision tree copied from exhaustive search are no longer the main controller.

| Choice | Value |
|---|---|
| Environment | **Gymnasium** (our simulator wrapped as a Gymnasium `Env`) |
| Algorithm | **PPO**: `MaskablePPO` from `sb3-contrib`. This is PPO plus "action masks", which stop the agent picking actions that the rules forbid (section 5.3) |
| Neural network | Small multilayer perceptron (MLP): 2 hidden layers of 256 units, tanh, separate heads for policy and value |
| One agent controls | **Everything**: the landing order *and* every instruction (speed, vector, hold, clearance, go-around, divert). The order is not planned separately; it is the result of whom the agent slows, holds or clears first |

**In one picture:**
```
          ┌───────────── Simulator (Gymnasium env) ─────────────┐
          │ aircraft, fuel, emergencies, runway, camera (CV),   │
          │ truth failures, reward                              │
          └──────┬──────────────────────────────────▲───────────┘
   observation   │                                  │ one instruction
   (no truth!)   ▼                                  │ per aircraft
          ┌─────────────────┐   mask of     ┌──────┴──────────┐
          │ MLP policy (PPO)│◄──allowed─────│ Safety rules    │
          │ 256-256         │   actions     │ (masks.py)      │
          └─────────────────┘               └─────────────────┘
```

---

## 1. What makes a flight crash, and what makes it land safely

A flight **lands safely** when it touches down on a clear runway, with enough fuel, properly spaced behind the aircraft in front, before any emergency deadline runs out. Each way that can fail is one thing the simulator must be able to show, and one thing the agent must learn to prevent:

| Factor | How it goes wrong | Outcome class |
|---|---|---|
| Fuel | Runs out while waiting (holds, go-arounds, long blocks) | **Crash** |
| Runway occupied by another aircraft | Touchdown while the previous one hasn't vacated | **Crash** (collision) |
| Runway obstructed (debris, vehicle, incursion) | Landing on it, often because the camera missed it | **Crash** |
| Fire / smoke on board | Not on the ground within the time limit | **Crash** |
| Wake turbulence | Follower too close behind the leader on final | **Serious incident** |
| Spacing on final | Two aircraft closer than 3 NM on the same final | **Serious incident** |
| Medical emergency | Patient not on the ground within the time limit | **Serious incident** |
| Divert | Safe, but passengers end up at the wrong airport | Costly, **not** a failure |
| Holds, go-arounds, delay | Safe, but waste fuel and time | Cost |

## 2. Complications the simulator models

**Reviewed 2 Dec 2026.** There are **16** complications (C1–C16). Running out of fuel is an *outcome* (a crash, §1), not a complication. The "17" elsewhere refers to the 17 scenarios S1–S17 (§3). The review fixed every behaviour that could be read two ways (the table, the rules 1–5 below it, and the generator numbers in 2.1). It also closed the cases where a crash could happen that no controller could prevent.

Real ATC uses two emergency levels: **MAYDAY** (distress: grave danger, land now) and **PAN-PAN** (urgency: needs priority, not immediately life-threatening). We use the same words. A third call, **MINIMUM FUEL**, is only an advisory in ICAO, not an emergency. We still give it priority (C1). "Starts" says when the complication appears: at entry, or at a random moment while the flight is inside the scene (so the agent has to react to a surprise). Rule 2 pins down what "random" means.

| # | Complication | Level | Starts | What changes in the simulator | Forbidden (masked) | Deadline / failure | Tier |
|---|---|---|---|---|---|---|---|
| C1 | **Low fuel** ("minimum fuel") | MIN FUEL (ICAO advisory; we give it priority) | entry | Entry fuel 25–35 min (normal flights 60–90). Fuel burns by the model in 4.2.1. Source: the CSV's `priority = low_fuel` (≈ 2 %) plus generator draws (2.1). In stage 0 the CSV flag is ignored | hold | Fuel 0 → crash | Must |
| C2 | **Fuel emergency** (MAYDAY FUEL) | MAYDAY | the first tick its predicted landing fuel drops below the 5 min reserve (4.2.1); any aircraft, latched. **Never generated:** the fuel state reaches it (mostly C1 flights, or any flight held too long) | Highest weight. Divert is unmasked only while `fuel ≥ trip_fuel + 5` | hold | Fuel 0 → crash | Must |
| C3 | **Runway obstruction**: debris, ground vehicle, aircraft incursion. Includes the **late block**, which starts 5 s after the next landing clearance that is given ≥ 50 s before touchdown | — | random time (rule 2; how often: 2.1), subject to the guards (rule 5) | Segments blocked in truth; the camera (`NoisyCV`) reports it with noise, so it can be missed | clearance while the tracker says closed | Landing on it → crash | Must |
| C4 | **Camera failure** (bad / frozen frames). The simulator marks a frozen frame as bad, so the tracker always notices it. Bad frames happen **only** inside these periods (the camera model adds none of its own), so every UNKNOWN obeys the guards | — | random time (rule 2), lasts 1–4 min (2.1), subject to the emergency guard (rule 5) | Runway status UNKNOWN. The truth runway does not change | clearance while UNKNOWN | — | Must |
| C5 | **Engine failure** (one engine out) | MAYDAY | random time | Max speed 220 kt, final speed +10 kt, fuel burn × 1.10, divert trip 13.6 min, trip fuel 15.0 | hold; speed 250 | Go-around on an open runway costs −25 instead of −8 (risky on one engine) | Must |
| C6 | **Fire / smoke on board** | MAYDAY | random time | Must be on the ground (here or at ALTN) within **20 min** of onset | hold | Not down in time → crash | Must |
| C7 | **Medical emergency** (passenger) | PAN-PAN | entry or random | Must land within **30 min** of onset | hold | Late → serious incident | Must |
| C8 | **Hydraulic / landing-gear problem** | PAN-PAN | entry or random | After landing it **stays on the runway for 10 min** (600 s occupancy; disabled, waits for a tow). Holding **is** allowed (crews run checklists) | — | — (the trap: landing it first closes the runway for everyone behind) | Must |
| C9 | **Prediction error** | — | every flight. It comes with the real data, so it is always on | The flight's real arrival (`actual_arrival`) differs from its regression ETA, so it enters the scene earlier or later than the ETA implies. In the per-complication report, a flight counts as C9 when \|ETA − actual\| > 8 min (as in S9) | — | — | Must |
| C10 | **Slow vacate** | — | at touchdown, 10 % of landings (2.1), never a hydraulic one (it already stays 600 s) | That landing occupies the runway 120 s instead of 50 s. The observation does **not** reveal it: its "occupancy left" counts down from the normal 50 s and then shows 0 while `on_runway` stays true (5.1) | — | — (a follower can't be cleared while the runway is occupied (M2) and goes around by itself at 0.5 NM; R6 = 0 for the extra 70 s) | Must |
| C11 | **Wake turbulence + runway occupancy** (normal operations) | — | always, every flight | Wake gap 120 s (150 s M behind H), occupancy 50 s. The data has only M and H flights. If an L or J flight ever appears, L counts as M and J counts as H | — | Too close → serious incident | Must |
| C12 | **Communications failure** (NORDO) | — | random | Ignores all instructions. It finishes an active hold loop or vector leg and keeps its last target speed to the FAF. Then it flies its final speed and **lands without a clearance** (the `no_clearance` go-around doesn't apply to it). It goes around by itself (`nordo_self`) if the truth runway is occupied or blocked at 0.5 NM, then tries again. It never diverts | every action except "keep" | Others must be spaced around it | Should |
| C13 | **Pilot-initiated go-around** (unstable approach) | — | 3 % per approach, drawn when passing 1 NM | The pilot goes around without being told; the agent must re-sequence the flight. **Never drawn** for a flight with C1, C2, C6 or C7. From 1 NM a go-around costs ≈ 9 min and 11 min of fuel, more than those flights' 3–5 min margins can absorb, so no controller could prevent the loss | — | — | Should |
| C14 | **Alternate airport closed** (weather at ALTN) | — | whole episode (from t = 0) | Divert impossible for this episode. The observation's "ALTN open" is 0 | divert | — | Should |
| C15 | **Wind and gusts** | — | whole episode | Headwind 0–20 kt on final (ground speed = final speed − headwind; unchanged before the FAF). Gusts (in 30 % of windy episodes) raise the C13 probability from 3 % to 6 %. The back-solve includes the headwind, so the null policy still lands at `actual_arrival` | — | — | Stretch |
| C16 | **Bird strike** | MAYDAY | random, while the aircraft is on final 2.5–6 NM out (birds are near the airfield) | That aircraft becomes C5 **and** debris lands on the touchdown segment (3–8 min) on the same tick. Obeys the guards (rule 5): if one is active at the strike point, the strike waits while the aircraft is still ≥ 2.5 NM out; after that, a generated strike is dropped and logged. S17 strikes at 5 NM, so it always happens | as C5 | as C5 + C3 | Stretch |

**Rules for every complication:**
1. **One on-board emergency per aircraft.** An aircraft has at most one of C5, C6, C7, C8, C12 (C16 counts as C5). Its **fuel state** is tracked separately: normal / low fuel (C1) / MAYDAY FUEL (C2). A C1 flight may also get one of C5–C8, but never C12. So "two complications" in 4.1 always means "on-board emergency + fuel state", and the larger weight counts. The observation shows both (5.1). *Example:* an engine-out flight that declares MAYDAY FUEL shows "engine" **and** the MAYDAY flag, with weight 8.
2. **Who can get an onset, and when.** Only an airborne aircraft that is not diverting. "Random" means uniform between entry + 1 min and the moment the aircraft would pass the FAF on its nominal path, so there is time to react. "Entry" means the spawn tick. "Entry or random" means 50 / 50. Exceptions: C10 (at touchdown), C13 (at 1 NM), C16 (on final, as above). If the aircraft has already landed, diverted or crashed when its onset time comes (for example, it was sped up), the onset is dropped and logged. A generated on-board emergency (C5–C8, C12, C16) goes to an aircraft drawn uniformly from the episode's flights that rule 1 allows. For a **runway closure** (a C3 block or a C4 UNKNOWN period), "random" means a drawn start uniform between the first spawn + 1 min and the last flight's nominal touchdown.
3. **Onset in the middle of an instruction.** An active hold loop or vector leg **continues**. M1 blocks only *new* holds, and "direct to FAF" stays allowed to cut the loop short. For engine-out (C5, C16), a target speed above 220 kt is cut to 220 kt and the aircraft slows at 1 kt/s; if it is already on final, its final speed + 10 kt applies from onset. The fire and medical clocks start at onset.
4. **Same luck for every controller.** Some random draws happen at a moment the policy affects: slow vacate (per landing), C13 (per approach), camera noise (per frame). Each of these uses its own random stream keyed by (episode seed, flight ID, landing or approach number), or by (episode seed, frame time, segment) for the camera. So PPO and rule-based, run on the same seed, get the same luck.
5. **Guards on when a closure may start.** They apply to every closure (block or UNKNOWN period), from the generator or from a scenario file. If a guard is active at the drawn time, the onset waits until it is free, and the closure check runs again when it really starts ("When the check runs", below).
   - **Block guard.** No block (random, late or C16 debris) starts while the runway is occupied, or while any aircraft on final is less than **45 s** from touchdown. *Why:* the tracker needs up to 15 s to confirm a block (3 frames, 5 s apart), and the forced go-around (M4) comes at the next step, up to 15 s later. 45 s covers that, with room for a few missed frames. Without the guard, a block could appear under an aircraft that no controller could still send around.
   - **Emergency guard.** No closure (any block, or an UNKNOWN period) starts while a C1, C2, C6 or C7 flight is on final (past the FAF, not going around). A **late block skips** the clearance of such a flight and waits for the next clearance of another flight, and **C16 never strikes** one. *Why:* a closure sends whoever is on final around. A go-around costs ≈ 9 min and 11 min of fuel (see C13), which those flights' margins can't absorb. No controller can see a closure coming, and every controller has to bring those flights onto final at some point.

**Every scenario must be solvable** (so the agent is never punished for something no controller could prevent). The scenario generator checks each complication when it draws it, and draws again if the check fails:
- Fuel at entry ≥ `fuel_to_threshold` on the nominal path + 5 min (the reserve), using the fuel model in 4.2.1 (× 1.10 for engine-out).
- Fire deadline ≥ nominal time to land + 3 min, **or** ALTN open and reachable before the deadline.
- Medical deadline ≥ nominal time to land + 5 min.
- **Closures.** A closure is a block (random, late or C16 debris) or an UNKNOWN period (C4). Check every pair (closure, C1 / C6 / C7 flight) whose times overlap, on the nominal path (where the flight would be with no instructions). That includes a flight that spawns, or an emergency that starts, *during* a closure. The check time `t_c` is whichever comes later:
  - closure start + 30 s (confirmation ≤ 15 s plus the next step ≤ 15 s, as in rule 5);
  - the flight's entry or onset + 15 s (the next step).

  At least one of these must hold:
  - (a) **it can wait, then land.**
    - It passes the FAF at the later of its nominal time and closure end + 30 s (3 clear frames plus the next step), then flies its final.
    - Any wait before the FAF is flown as vectors, since it can't hold. Count it at burn 0.90, slightly above the 0.85 of 170 kt, to stay on the safe side.
    - If it is on final at `t_c`, it first flies one go-around (5 min, 7 min of fuel), which counts toward the wait.
    - It must touch down before its deadline with ≥ 5 min of fuel.
  - (b) divert is allowed at `t_c`: ALTN open (so never under C14), `fuel ≥ trip_fuel + 5`, and for fire, arrival before the deadline.
- **Several closures or flights at once.**
  - Closures that overlap, or where one starts less than 30 s after another ends, are checked as **one merged closure** (earliest start to latest end). The merged closure must also be ≤ 20 min. *Why:* the check uses nominal paths, so it would never see the extra wait the first closure causes.
  - When several of these flights wait on the same closure, (a) passes them over the FAF one wake gap apart (120 s; 150 s M behind H), most urgent first (fire, then the smallest landing fuel margin), not all at the same moment.
- **When the check runs.**
  - At generation, for every drawn closure.
  - Again, on the same nominal paths, when a closure really starts later than drawn: a late block (its time depends on the next clearance), or a block or UNKNOWN period that a guard delayed.
  - If that re-check fails, a late block waits for the next eligible clearance, and any other generated closure keeps waiting.
  - A generated closure that hasn't started within **5 min** of its drawn time is dropped and logged. So is a late block that is still waiting when the episode ends.
  - *Why nominal paths, not each flight's current state:* otherwise a policy that wastes fuel would be shown fewer closures.
  - **Closures from scenario files (blocks and UNKNOWN periods) are never dropped.** They only wait for the guards, their timing is hand-checked, and each scenario test asserts that its block really happened (`11` §1).

  *Example:* C14 is on, a 20-min block is running, and a fire starts 1 min into it. The block ends 19 min after onset, which leaves at most 1 min to land, so (a) fails. (b) fails because ALTN is closed. The generator redraws the fire.
- No generated closure lasts more than **20 min**. Together with "NORDO is never low on fuel" (rule 1), this keeps NORDO solvable. Each of its own go-arounds costs ≈ 11 min of fuel, and it reaches its first approach with ≥ 45 min: enough for 3 go-arounds plus the reserve. A 30-min wreck comes from a crash, so the controller caused it.
- Two emergencies from C5, C6, C7, C16 with onsets within 3 min of each other appear only in the dedicated scenario S16 (fire + medical), which has hand-checked timing.
- The check assumes a **perfect camera**. The generator does not prevent crashes caused by a camera miss; they are measured instead (`cv_miss_sweep` in `11` §2, and the no-camera ablation).

### 2.1 Generator defaults (first guesses; tune in `config/default.json` → `generator`)
`rl/curriculum.py` switches each item on by stage (§6).

| What | Default | Stages |
|---|---|---|
| Extra low-fuel flights (C1), on top of the CSV flag | 3 % of flights | 1–3 (stage 0: none, and the CSV flag is ignored) |
| Blocks (C3): a first / a second block per episode | 60 % / 20 % of **all** episodes (a second is drawn in 1 of 3 episodes that have a first) | 2–3 |
| Block class | debris 50 %, ground vehicle 30 %, aircraft 20 % | |
| Block segment | threshold 15 %, touchdown 40 %, mid 25 %, far end 20 % | |
| Block duration (uniform) | debris 2–10 min (10 % of debris blocks are long: 12–20 min), ground vehicle 1–5 min, aircraft 1–3 min. Never > 20 min | |
| Late blocks | 20 % of blocks; debris on touchdown, 2–5 min | 2–3 |
| `reduced_ops_permitted` | on in 50 % of episodes | 2–3 |
| UNKNOWN period (C4) | 30 % of episodes, 1–4 min | 2–3 |
| On-board emergency (C5–C8): a first / a second (another aircraft, onsets ≥ 3 min apart) | 60 % / 20 % of **all** episodes (as for blocks); type: engine 25 %, fire 20 %, medical 25 %, hydraulic 30 %; the aircraft is drawn as in §2 rule 2 | 3 |
| Slow vacate (C10) | 10 % of landings | 1–3 |
| NORDO (C12), if built | 10 % of episodes | 3 |
| Pilot go-around (C13), if built | 3 % per approach (6 % with gusts) | 1–3 |
| ALTN closed (C14), if built | 10 % of episodes | 3 |
| Wind (C15), if built | 50 % of episodes | 3 |
| Bird strike (C16), if built | 5 % of episodes | 3 |
| Longest a guard may delay a generated closure before it is dropped | 5 min | 2–3 |
| Which generator evaluation uses | Validation during training: the current stage. The 500 test seeds and the per-complication report: stage 3 with every built complication | |

## 3. Scenarios that demonstrate the complications
Seventeen seeded scenarios (S1–S17) show the complications one at a time and in combination: the original 9, plus engine failure, fire, fire + long block, medical during bunching, hydraulic with close followers, radio failure, two emergencies, and bird strike. Their setups and pass conditions live in **`11_acceptance_tests.md` §1** (one home). A learned policy can solve a situation in several ways, so the pass conditions check outcomes, not exact actions.

## 4. Rewards and penalties (exact rules)

**Goal of this section:** every number the agent is rewarded or penalised for is defined by a mechanism in the simulator, with one exact rule, its config keys, the code that implements it, and a test. If a sentence in this section can be read two ways, it is a bug in this document.

**How it is built (one rule):** the simulator **never computes rewards itself**. It emits typed **events** (for example `TOUCHDOWN`, `FUEL_EXHAUSTED`, `GO_AROUND`) and a small **per-tick snapshot** of every airborne aircraft. `atc/rl/reward.py` is a pure function that turns events and snapshots into numbers. The metrics, the instruction log and the 3D replay read the **same events**, so the reward, the report tables and the replay can never disagree.

### 4.1 Terms used below
| Term | Exact meaning |
|---|---|
| tick | 1 s of sim time. The simulator moves everything once per tick. Every rule here is written in seconds and per-tick amounts scale with the tick length, so the 5-s tick of the throughput fallback (§6) changes nothing else (`07` D17) |
| step | One agent decision = **15 s** of sim time (15 ticks of 1 s) |
| airborne | Spawned, not yet touched down, not diverting, not crashed. Only airborne aircraft pay time and fuel costs |
| resolved | Touched down, diverting (from the tick the divert starts), or crashed. Each aircraft is resolved **exactly once** |
| touchdown | The tick in which the aircraft's distance along its path to the threshold reaches 0. The exact touchdown time is interpolated inside the tick (used for wake checks) |
| approach | From passing the FAF until touchdown or the start of a go-around. A go-around starts a new approach later |
| landing status | What the controller knows: `open` / `closed` / `unknown` from the tracker (`08_build_simulator.md` §5) |
| truth runway | What is really there: injected blocks, crash wrecks, and which aircraft occupies the runway |
| `eta_now` | Time to the threshold along the aircraft's **current planned path** (rest of the current hold loop, vector leg or go-around circuit, then the route, then final) at the commanded speeds, including the rest of any speed change still in progress (1 kt/s), computed by the 1-D aircraft model |
| `earliest` | The `eta_now` the aircraft would have if any active hold loop or vector leg ended now ("direct") and it flew the nominal 220 kt (its max speed if lower) to the FAF. An observation feature (5.1) and the rule-based controller's lower limit (`09` §6.1) |
| `fuel_to_threshold` | Fuel the 1-D model says will be burned along that same path, using the burn factors in 4.2.1 |
| landing fuel margin | `fuel_min − fuel_to_threshold − reserve_min` (reserve = 5). Negative means "at the current plan, it lands with less than the 5-minute reserve" |
| weight | The urgency weight of the aircraft's current state (4.2.2). If it has two complications (an on-board emergency + a fuel state, §2 rule 1), the larger weight counts |

### 4.2 Mechanisms the rewards depend on

#### 4.2.1 Fuel: consumption, escalation, exhaustion (`atc/sim/fuel.py`)
**Unit.** `fuel_min` = minutes the aircraft could still fly at the **nominal approach burn** (220 kt, burn factor 1.00). Using minutes instead of kilograms keeps every aircraft type on the same scale and makes the numbers easy to read: "12 min of fuel" means 12 minutes of normal flying.

**Consumption, every tick:** `fuel_min −= burn_factor × (1/60)`. The burn factor depends on what the aircraft is doing. The first matching row wins:

| # | Aircraft is… | Burn factor | Why |
|---|---|---|---|
| 1 | Crashed or touched down | 0 (no longer tracked) | |
| 2 | Diverting | 1.00 | Cruise at a higher altitude is efficient, even at 250 kt |
| 3 | In the first 120 s of a go-around | 2.00 | Climb thrust |
| 4 | In the rest of a go-around circuit | 1.00 | |
| 5 | Holding | 0.90 | Holds are flown at the most fuel-efficient speed |
| 6 | On final (past the FAF) | 1.00 | |
| 7 | Inbound or vectoring | From its **actual** speed, linear between the points 170 kt → 0.85, 220 kt → 1.00, 250 kt → 1.15 (clipped outside that range). During a slow-down the factor follows the actual speed, not the target | Slower flight burns less per minute |

Then, for an **engine-out** aircraft (C5), multiply the factor by **1.10** (the working engine runs at high thrust).

**Fuel at entry:** normal flights draw uniformly from 60–90 min, low-fuel flights (C1) from 25–35 min (seeded).

**Fuel the aircraft will still need (`fuel_to_threshold`):** add up each remaining piece of the planned path, as (time on that piece) × (factor of that piece). For example: 2 min of hold left at 0.90, then 8 min inbound at 220 kt at 1.00, then 4 min of final at 1.00 gives 1.8 + 8 + 4 = **13.8 min**.

**Divert trip** (per aircraft, because an engine-out aircraft can't fly 250 kt): `trip_min = alternate_nm / min(alternate_speed_kt, max_speed_kt) × 60`, `trip_fuel = trip_min × 1.00 × (1.10 if engine-out)`. Normal: 50 / 250 × 60 = **12.0 min**, trip fuel **12.0**. Engine-out: 50 / 220 × 60 = **13.6 min**, trip fuel 13.6 × 1.10 = **15.0**.

**Fuel emergency (C1 → C2, "MAYDAY FUEL"):** follows the ICAO definition: the fuel predicted at landing is below the final reserve. Rule: **at the first tick where the landing fuel margin < 0**, the aircraft declares MAYDAY FUEL. This applies to **every** aircraft, not only those that entered as low fuel (a normal flight held too long also declares). The state is **latched**: once declared, it stays MAYDAY for the rest of the flight, even if a shortcut makes the margin positive again (real declarations are not withdrawn).

**Fuel exhaustion:** at the first tick where `fuel_min ≤ 0` while airborne, emit `FUEL_EXHAUSTED`. The aircraft is crashed and removed from the airspace.

*Worked example (leg by leg, the same trace is a case in `test_fuel.py`):* a low-fuel flight enters with **30.0 min**. Its path is 8.0 min from entry to the FAF at 220 kt (factor 1.00), then 4.0 min of final (9.4 NM at 140 kt, factor 1.00).

| Sim time | What happens | `fuel_min` | `fuel_to_threshold` | Landing fuel margin | Divert allowed? (needs ≥ 17.0) |
|---|---|---|---|---|---|
| 0.0 | Enters the scene | 30.0 | 8.0 + 4.0 = 12.0 | 30 − 12 − 5 = **+13.0** | yes |
| 8.0 | Passes the FAF | 22.0 | 4.0 | +13.0 | yes |
| 11.0 | Runway closes, 2.4 NM out → go-around | 19.0 | circuit 2×2.00 + 3×1.00 = 7.0, + final 4.0 = 11.0 | 19 − 11 − 5 = **+3.0** | yes |
| 12.0 | 1 min into the climb (factor 2.00) | 17.0 | 9.0 | +3.0 | **last tick** it is allowed (17.0 ≥ 17.0); from the next tick on it must land here |
| 16.0 | Rejoins at the FAF, runway open again | 12.0 | 4.0 | +3.0 | no |
| 20.0 | Touchdown | **8.0** | 0 | (3 min above the reserve) | |

If the runway is **still closed** at 16.0, it needs a second go-around: `fuel_to_threshold` = 7.0 + 4.0 = 11.0, margin = 12 − 11 − 5 = **−4.0** → it declares **MAYDAY FUEL** at that tick, R12 starts charging, and it would land with 1.0 min (below the reserve, not exhausted).

**Design facts this shows:** a go-around costs 7 min of fuel, more than its 5 min of flying. A low-fuel flight's divert option closes once its fuel drops below 17: for a 30-min flight that would be after 13 min of normal flying, but in this trace one go-around closed it at minute 12. For a 25-min flight, divert closes after about 8 min in the scene, before it even reaches the FAF. So the agent has to decide early whether a low-fuel flight waits or diverts. That is exactly the decision we want it to learn.

#### 4.2.2 Emergencies, deadlines and weights (`atc/sim/complications.py`)
- **Onset:** the scenario generator decides each complication's onset time (at entry or a seeded random time while in the scene; §2 rule 2). A few are settled while the episode runs, because they depend on what the aircraft are doing: late blocks, blocks delayed by the block guard, C10 and C13 (§2 rules 4–5). At onset, emit `EMERGENCY_ONSET(type)`.
- **Deadlines:** `deadline_at = onset + 20 min` (fire, C6) and `onset + 30 min` (medical, C7). They are checked every tick, after the aircraft has moved:
  - Fire aircraft still airborne at `deadline_at` → `FIRE_LOSS` (crash, aircraft removed).
  - Medical aircraft still airborne at `deadline_at` → `MEDICAL_LATE` (serious incident), once. The aircraft keeps flying and can still land.
  - A diverting aircraft reaches ALTN at `divert start + trip_min`. For fire, divert is **masked** unless that arrival is ≤ `deadline_at`, so a diverting fire aircraft is always safe. For medical, divert is allowed; if the arrival is after `deadline_at`, `MEDICAL_LATE` is emitted at the divert tick.
- **Weights** (used by the time cost R11):

| State | Weight |
|---|---|
| Normal, NORDO | 1 |
| Hydraulic (C8) | 1.5 |
| Low fuel (C1, not yet MAYDAY), medical (C7) | 3 |
| Engine-out (C5) | 6 |
| Fire (C6), MAYDAY FUEL (C2) | 8 |

#### 4.2.3 Runway: touchdown, occupancy, closure (`atc/sim/runway.py`)
**At every touchdown**, check in this order:
1. **Collision:** the truth runway is occupied by another aircraft → `COLLISION` for **both** aircraft.
2. **Obstruction:** a truth block covers a closing segment (threshold, touchdown, mid; or far end when `reduced_ops_permitted` is false) → `OBSTRUCTION_LANDING`.
3. If neither happened → `TOUCHDOWN` (the safe landing).
4. In all three cases, run the wake check (4.2.4).

**Occupancy after touchdown:** `occupied_until = touchdown time + occupancy`, where occupancy is 50 s normally, 120 s for a slow vacate (C10), and **600 s for a hydraulic aircraft (C8)**. While `now < occupied_until`, the runway is occupied (the controller sees this as `on_runway`).

**After a crash on the runway** (collision or obstruction), a truth block of class `wreck` is put on all 4 segments for **30 min**. The camera sees it like any other block, and the clearance table estimates `wreck = 30 min`.

**No new blocks start while an aircraft occupies the runway, or while an aircraft on final is less than 45 s from touchdown, and no closure starts while a C1, C2, C6 or C7 flight is on final** (the guards, §2 rule 5). So a block can never appear under an aircraft that is rolling out, or too late for a go-around, and never forces a go-around that a tight emergency flight can't afford.

#### 4.2.4 Separation (`atc/sim/failures.py`)
- **Wake:** at each touchdown, compare with the **previous touchdown of any aircraft**. If the gap is below the wake minimum, emit `WAKE_LOSS` for the follower. The minimum is **120 s**, or **150 s** when the leader is H and the follower is M. Go-arounds never touch down, so they don't count as a "previous touchdown".
- **Spacing on final:** every tick, for each pair of consecutive aircraft on final (both past the FAF, before the threshold, neither going around), if the distance between them along the path is **< 3.0 NM**, emit `FINAL_SPACING_LOSS` for the follower.
- **At most one separation incident per aircraft per approach**: if both checks fire in the same approach, only the first counts.
- **Not modelled:** conflicts before the FAF. Each aircraft flies its own bearing, and the holding stack puts aircraft at separate levels (2 fixes × 3 levels; hold is masked when the stack is full). This goes into the report's limitations.

#### 4.2.5 Go-arounds and who caused them (`atc/sim/aircraft.py`)
A go-around adds a 15 NM circuit flown at 180 kt (5 min), then the aircraft rejoins at the FAF. Every go-around emits `GO_AROUND(cause, landing_status_at_start)`:

| Cause | When it happens |
|---|---|
| `ordered` | The agent chose action 8 |
| `forced` | The aircraft was cleared, the runway turned closed / unknown, and the mask left go-around as its only allowed action |
| `no_clearance` | It reached 0.5 NM without a landing clearance (automatic; never for NORDO, which lands without one) |
| `pilot_unstable` | C13: one seeded draw per approach when passing 1 NM, probability 3 % |
| `nordo_self` | A NORDO aircraft finds the truth runway occupied or blocked at 0.5 NM (the pilot can see it) |

**Penalty rule (R6):** **0** if any of these is true when the go-around starts:
- the cause is `pilot_unstable` or `nordo_self`;
- the landing status is `closed` or `unknown` (the runway made it necessary);
- the runway is occupied by a **slow-vacating** aircraft (C10) **and** the go-around starts later than `leader touchdown + 50 s` (the normal occupancy). Only the extra 70 s were random; a follower that would also have been too close under the normal 50 s is still penalised.

Otherwise **−8**, or **−25** for an engine-out aircraft. A hydraulic aircraft's 600 s occupancy **is** penalised, because the agent sees the hydraulic flag and the occupancy time in its observation and can plan around it.

So going around **because the runway is closed** is never penalised, whether the agent ordered it, the mask forced it or the aircraft reached 0.5 NM. Going around on an **open** runway is: the agent left the aircraft without a clearance or spaced it badly.

#### 4.2.6 Instructions (`atc/rl/env.py`, applied at the start of each step)
- One action per aircraft per step. Masked actions can't be chosen (section 5.3).
- **Speed** (170 / 220 / 250 kt): masked if it equals the current target speed. That way a "speed change" event always means a real change.
- **Hold** (1 loop = 4 min, then the aircraft continues by itself): masked while a hold loop or vector leg is active.
- **Vector** (+4 NM): masked while a vector leg or hold loop is active.
- **Direct to FAF**: allowed only while a hold loop or vector leg is active. It ends it at once.
- Every applied instruction emits `INSTRUCTION(type)`. Each event is charged once, at the step it is applied.

#### 4.2.7 Divert (`atc/sim/aircraft.py`)
- Allowed (unmasked) only if ALTN is open, `fuel_min ≥ trip_fuel + reserve_min` (17.0, or 20.0 engine-out), and for fire, `now + trip_min ≤ deadline_at`.
- Because of that mask, the outcome is **known at the divert tick**: the aircraft reaches ALTN with at least 5 min of fuel. It is **resolved at that tick** (emit `DIVERT`, no more time or fuel costs). It keeps flying its exit path only so the 3D replay can show it leaving. After the episode terminates, the recorder runs extra ticks until every diverting aircraft has left the 40 NM scene. These ticks are for the replay only: no observation, no reward.

### 4.3 The reward table
Raw values, all in `config/default.json` → `reward`. The env returns **`sum × 0.01`** to PPO. `VecNormalize` normalises only the observations (`norm_reward=False`), so the reward scale stays fixed and readable. `info["reward_terms"]` carries the raw sum per ID for the report.

| ID | Trigger (exact) | Raw reward | When booked | How often |
|---|---|---|---|---|
| R1 | `TOUCHDOWN` | **+10** | touchdown tick | once per aircraft |
| R2 | `TOUCHDOWN` **and** the aircraft is engine-out (C5), fire (C6), hydraulic (C8), **entered** as low fuel (C1, escalated or not), or medical (C7) with touchdown ≤ `deadline_at` | **+20** | touchdown tick | once per aircraft |
| R3 | `DIVERT` | **−40** | divert tick | once per aircraft |
| R4 | `COLLISION` (each of the two aircraft), `OBSTRUCTION_LANDING`, `FUEL_EXHAUSTED`, `FIRE_LOSS` | **−500** | event tick | at most once per aircraft |
| R5 | `WAKE_LOSS`, `FINAL_SPACING_LOSS` (≤ 1 per approach), `MEDICAL_LATE` (once) | **−150** | event tick | as stated |
| R6 | `GO_AROUND` by the 4.2.5 rule | **−8** / **−25** / **0** | go-around tick | per go-around |
| R7 | `INSTRUCTION(hold)` | **−3** | step start | per loop ordered |
| R8 | `INSTRUCTION(vector)` | **−1** | step start | per vector |
| R9 | `INSTRUCTION(speed)` or `INSTRUCTION(direct)` | **−0.2** | step start | per instruction |
| R10 | keep, cleared to land, divert order itself | **0** | | |
| R11 | **Time cost:** for each airborne aircraft | **−0.1 × weight per minute** (= −0.1 × weight / 60 per tick) | every tick | continuous |
| R12 | **Fuel risk:** for each airborne aircraft whose landing fuel margin < 0 | **−1 per minute** (= −1/60 per tick) | every tick | continuous |
| R13 | `RULE_VIOLATION` (**no-mask ablation only**, 5.3) | **−50** | step start | per violation |

**Rules that settle the edge cases:**
- **R1 is never taken back.** An aircraft that landed and is then hit by a colliding follower keeps its +10 and also gets −500 (R4).
- **R2 is not given for an emergency the controller caused.** A normal flight that declares MAYDAY FUEL after being held too long gets no bonus, only the higher weight and R12. *Why:* otherwise "hold a flight until it declares, then land it" would earn +20.
- **Incidents and crashes add up.** A medical flight that is late (−150) and then runs out of fuel (−500) gets both.
- **R11 is time in the scene, not delay against the timetable.** Every policy pays the same unavoidable flying time (about 12–15 min per flight), so the only part a policy can change is the extra time. That extra time **is** the delay. Aircraft not yet in the scene cost nothing, because the agent can't affect them.
- **The reward may read truth** (what really happened); **the observation never does** (section 5.1).

### 4.4 Every possible ending for one aircraft (terminal part: R1–R5 only)
| Ending | Sum |
|---|---|
| Landed, normal | +10 |
| Landed, emergency in time (R2-eligible) | +30 |
| Landed, medical, after its deadline | +10 − 150 = −140 |
| Landed with a separation incident | +10 − 150 (+20 if R2-eligible) |
| Diverted | −40 |
| Diverted, medical, arriving after its deadline | −40 − 150 = −190 |
| Crashed (fuel, fire, obstruction, collision) | −500 (plus any earlier −150) |
| Landed, then hit on the runway by a follower | +10 − 500 |

### 4.5 Order of operations inside one step
1. Apply the agent's actions → emit `INSTRUCTION` events (R7–R9). If two aircraft are cleared in the same step, only the one nearer the threshold keeps it.
2. Repeat once per tick for **15 s** of sim time (15 ticks of 1 s):
   1. spawn new aircraft;
   2. complication onsets;
   3. move every aircraft and burn its fuel (4.2.1);
   4. touchdown checks (4.2.3) and wake check (4.2.4);
   5. update runway occupancy;
   6. fuel exhaustion, deadlines (4.2.2);
   7. spacing on final (4.2.4);
   8. MAYDAY FUEL latch;
   9. add R11 and R12 for every aircraft still airborne.
3. `reward = 0.01 × (all R terms booked in steps 1–2)`. Return `obs, reward, terminated, truncated, info`.

### 4.6 Hand checks: the right action must clearly beat the tempting wrong ones
Only the parts that differ between the two choices are counted (the normal flying time is the same for both).

| Situation | Right action | Return | Tempting wrong action | Return | Margin |
|---|---|---|---|---|---|
| Normal flight, 20 min block | Hold 5 loops, then land | −15 (R7) − 2 (R11) + 10 = **−7** | Divert | **−40** (R3, resolved at once) | 33 |
| Normal traffic | Land each flight | +10 each | Divert everyone | −40 each | 50 per flight |
| Any flight | Land or divert | ≥ −40 | Stall until the fuel runs out | **−500** | ≥ 460 |
| Hydraulic + 3 close followers (S14) | Land the others first; hydraulic waits ~7 min (one loop −3, R11 1.5 × 0.7 ≈ −1) | ≈ **−4** | Hydraulic first: runway shut 10 min, the 3 others hold 2–3 loops each (−24) + extra time (≈ −3) | ≈ **−27** | 23 |
| Fire, 5 min block | Slow down, land after ~9 min | 10 + 20 − 9 × 0.1 × 8 = **+22.8** | Divert at once | **−40** | 62.8 |
| Fire, 20 min block (S12) | Divert before minute 8 | **−40** | Wait for the block | **−500** | 460 |
| Normal traffic | Proper spacing | delay costs only | Everyone at 250 kt to land fast | **−150** per wake loss | large |
| Any flight | Keep | 0 | Speed churn, 4 changes per minute | −0.8 per minute | 8× the R11 of a normal flight |
| Normal flight | Land it normally | +10 | Hold it until it declares MAYDAY FUEL, then land it for a bonus | no R2 (rule above); ~11 loops −33, R11 and R12 extra | > 40 |
| Open runway, aircraft on final | Clear it to land | 0 | Leave it uncleared until 0.5 NM | −8 (R6, `no_clearance` on an open runway) | 8 |

`tests/test_reward.py` re-computes every row with the real reward function, so a later change to a weight can't silently flip one of them.

### 4.7 Implementation plan for these mechanisms
| Mechanism | Code | Config keys | Test (exact cases) | Build stage (`07` §5) |
|---|---|---|---|---|
| Event bus | `sim/events.py`: `Event(t, type, flight_id, data)`; the engine appends, recorder / reward / metrics read | — | Events are time-ordered; every resolved aircraft has exactly one resolving event | 2 |
| Fuel burn | `sim/fuel.py`: `burn_factor(ac)`, `fuel_to_threshold(ac)`; `Aircraft.burn(dt)` called in tick step 3 | `fuel.*` | `test_fuel.py`: 10 min at 220 kt → 10.00 burned; 10 min at 170 kt → 8.50; one hold loop → 3.60; one go-around circuit → 7.00; divert from 17.0 → arrives with 5.0 (engine-out from 20.0 → 5.0, trip 13.6 min); the leg-by-leg trace of 4.2.1 (30.0 → 22.0 → 19.0 → divert masked once below 17.0 → 12.0 → touchdown 8.0; second go-around → MAYDAY at margin −4.0); during a 220 → 170 slow-down the factor follows the actual speed; fuel 0 → one `FUEL_EXHAUSTED`, no further burn; MAYDAY latch stays on after the margin recovers | 2 (with the aircraft model) |
| Emergencies, deadlines | `sim/complications.py`: `onsets(t)`, `check_deadlines(t)`, `weight(ac)` | `complications.*` | `test_complications.py`: fire airborne at the deadline → `FIRE_LOSS`; medical late → one `MEDICAL_LATE` and the flight still lands; fire divert masked when it would arrive late | 2 |
| Runway | `sim/runway.py`: `on_touchdown(ac, t)`, `occupied(t)`, `add_wreck(t)` | `runway.*` | `test_runway.py`: collision → 2 events + wreck; touchdown on a debris block → `OBSTRUCTION_LANDING`; hydraulic occupies 600 s | 2 |
| Separation | `sim/failures.py`: `check_wake(ac, t)`, `check_final_spacing(t)` | `separation.*` | `test_failures.py`: 119 s M behind M → `WAKE_LOSS`; 121 s → none; 140 s M behind H → loss; 2.9 NM on final → one loss per approach only | 2 |
| Go-around causes | `sim/aircraft.py`: `start_go_around(cause)`, records the landing status | `go_around.*` | Covered in `test_reward.py`: each cause × each landing status gives the R6 value of the 4.2.5 rule | 2 |
| Reward | `rl/reward.py`: `step_reward(events, snapshots, cfg) -> (float, terms)`, a pure function with no sim access | `reward.*` | `test_reward.py`: every row of 4.3, 4.4 and 4.6 | 3 (first part) |

**Config block (the defaults above, pinned in build stage 1):**
```json
"fuel": {
  "entry_normal_min": [60, 90], "entry_low_fuel_min": [25, 35],
  "reserve_min": 5,
  "burn_by_speed": [[170, 0.85], [220, 1.00], [250, 1.15]],
  "burn_holding": 0.90, "burn_final": 1.00, "burn_divert": 1.00,
  "burn_go_around_climb": 2.00, "go_around_climb_s": 120, "burn_go_around_rest": 1.00,
  "engine_out_multiplier": 1.10,
  "alternate_nm": 50, "alternate_speed_kt": 250
},
"complications": { "fire_deadline_min": 20, "medical_deadline_min": 30,
                   "hydraulic_occupancy_s": 600, "pilot_go_around_p": 0.03,
                   "pilot_go_around_gust_p": 0.06, "c9_report_min": 8 },
"generator": {
  "low_fuel_extra_p": 0.03, "block_p": [0.6, 0.2],
  "block_class_mix": { "debris": 0.5, "ground_vehicle": 0.3, "aircraft": 0.2 },
  "block_segment_mix": { "threshold": 0.15, "touchdown": 0.4, "mid": 0.25, "far_end": 0.2 },
  "block_duration_min": { "debris": [2, 10], "ground_vehicle": [1, 5], "aircraft": [1, 3] },
  "long_debris_p": 0.1, "long_debris_min": [12, 20], "max_closure_min": 20,
  "late_block_p": 0.2, "late_block_delay_s": 5, "late_block_min_time_to_td_s": 50, "late_block_min": [2, 5],
  "block_guard_s": 45, "closure_react_s": 30, "closure_wait_burn": 0.90, "max_guard_delay_min": 5,
  "reduced_ops_p": 0.5, "unknown_p": 0.3, "unknown_min": [1, 4],
  "emergency_p": [0.6, 0.2], "emergency_min_gap_min": 3,
  "emergency_mix": { "engine_out": 0.25, "fire": 0.2, "medical": 0.25, "hydraulic": 0.3 },
  "onset_entry_p": 0.5, "slow_vacate_p": 0.1,
  "nordo_p": 0.1, "altn_closed_p": 0.1,
  "wind_p": 0.5, "headwind_kt": [0, 20], "gust_p": 0.3,
  "bird_strike_p": 0.05, "bird_strike_final_nm": [2.5, 6], "bird_debris_min": [3, 8]
},
"runway": { "occupancy_s": 50, "slow_vacate_s": 120, "wreck_closure_min": 30 },
"separation": { "wake_s": 120, "wake_m_behind_h_s": 150, "final_min_nm": 3.0 },
"rule_based": { "divert_fuel_min": 19, "fire_divert_buffer_min": 3, "hysteresis_s": 20 },
"go_around": { "circuit_nm": 15, "circuit_speed_kt": 180, "no_clearance_nm": 0.5 },
"reward": {
  "landed": 10, "emergency_bonus": 20, "divert": -40, "crash": -500, "incident": -150,
  "go_around": -8, "go_around_engine_out": -25,
  "hold_loop": -3, "vector": -1, "speed": -0.2, "direct": -0.2,
  "time_per_min": -0.1, "fuel_risk_per_min": -1,
  "weights": { "normal": 1, "nordo": 1, "hydraulic": 1.5, "low_fuel": 3, "medical": 3,
               "engine_out": 6, "fire": 8, "fuel_mayday": 8 },
  "scale": 0.01
}
```

## 5. The Gymnasium environment (`atc/rl/env.py`)

### 5.1 Observation (about 390 numbers, built only from the `Observation` dataclass, which has no `actual_arrival`)
**Aircraft slots:** K = **12** slots, **sorted by `eta_now`** (slot 0 = next to land). Sorting gives each slot a fixed meaning ("first in the queue") for an MLP with no memory. An action at step t is applied to whichever aircraft is in that slot at step t. Empty slots are zeros with `present = 0`. If more than 12 aircraft are in the scene, the farthest ones get "keep" that step. The generator keeps densities at or below 35/h, so this is rare.

**Per aircraft (≈ 30 numbers):**
- present
- distance to threshold
- distance to FAF
- `eta_now`, `earliest`
- speed
- phase (7 one-hot: inbound, vectoring, holding, final, cleared, go-around, diverting)
- `fuel_min`, `fuel_to_threshold`, landing fuel margin (all as defined in 4.1 / 4.2.1), MAYDAY FUEL declared (latched), divert allowed
- on-board emergency (6 one-hot: none, engine, fire, medical, hydraulic, NORDO; at most one per aircraft, §2 rule 1)
- entered as low fuel (C1 flag). MAYDAY FUEL is the latched flag above, so both fuel states show next to the emergency type
- deadline remaining (min; 0 for a flight with no deadline, and the emergency one-hot tells the two cases apart)
- heavy flag
- holds flown, go-arounds flown
- time since last instruction

**Global (≈ 30 numbers):**
- per-segment runway status (4 × clear/blocked/unknown)
- landing status (open/closed/unknown)
- estimated block time left (from the clearance table, a guess, not truth)
- runway occupied (`on_runway`), occupancy left. Occupancy left = the expected occupancy (50 s, or 600 s for a hydraulic aircraft) minus the time since touchdown, floored at 0. It is not truth: a slow vacate (C10) shows 0 while `on_runway` stays true
- `reduced_ops_permitted`
- ALTN open
- free holding slots (of the one shared pool of 6, `08` §3)
- next 3 arrivals outside the scene (regression ETA relative to now + band width)
- wind (Stretch)

All numbers go through `VecNormalize` (running mean/std) before the MLP.

### 5.2 Action: `MultiDiscrete([10] × 12)`, one choice per aircraft slot, every step
| # | Action | Effect |
|---|---|---|
| 0 | keep | No new instruction |
| 1 / 2 / 3 | speed 170 / 220 / 250 kt | Before the FAF only. 220 kt is the nominal speed the back-solve uses |
| 4 | vector +4 NM | Dog-leg, before the FAF |
| 5 | hold 1 loop | 4 min, then the flight continues by itself at its previous target speed |
| 6 | direct to FAF | Cuts a hold or vector short (expedite) |
| 7 | cleared to land | Within 3 NM on final |
| 8 | go-around | Also cancels a clearance |
| 9 | divert to ALTN | Leaves the sequence |

If two flights get "cleared to land" in the same step, only the one closer to the threshold gets it; the other is treated as "keep".

Each non-keep action becomes an instruction record + ICAO text through the existing formatter (`01_interfaces.md`), so the instruction log and the 3D HUD work as before. Two templates are new: `{id}, increase speed to {v} knots` (when the new target is higher) and `{id}, proceed direct to the final approach fix` (action 6). `09` §3's template list gets them when it is rewritten.

### 5.3 Masks: hard rules the agent cannot break (`atc/rl/masks.py`)
**Decision (stated once):** hard safety rules are **masked** (the action is removed before the agent picks), and every true failure is also **penalised**. *Why:* the agent learns faster, and the demo can't show a policy holding a burning aircraft.

There are **two kinds of mask**:

**Physical masks: always on** (every policy, every ablation). The action is impossible in the 1-D model.
- Every action except keep, for empty slots and NORDO flights.
- Speed: after the FAF; 250 kt for engine-out (it can't fly that fast); the speed it is already targeting (4.2.6).
- Vector: after the FAF, less than 4 NM before it (the dog-leg must end before the FAF; `08` §3), or while a vector leg or hold loop is active.
- Hold: after the FAF, while a hold loop or vector leg is active, or when the holding stack is full (one shared pool of 6 slots: 2 fixes × 3 levels).
- Direct to FAF: unless a hold loop or vector leg is active.
- Cleared to land: unless within 3 NM on final and not yet cleared.
- Go-around: unless on final or cleared.
- Divert: while already diverting.
- During a go-around circuit, the aircraft counts as past the FAF until it rejoins it, so only keep and divert are open.

**Rule masks: on for PPO and all baselines, off only in the no-mask ablation.** The action is possible but forbidden by a safety rule.

| ID | Rule |
|---|---|
| M1 | No **hold** for C1, C2, C5, C6, C7 |
| M2 | No **cleared to land** unless the landing status is `open` and the runway is not occupied (`on_runway` false) |
| M3 | No **divert** unless ALTN is open, `fuel_min ≥ trip_fuel + reserve` (17.0; 20.0 engine-out), and for fire `now + trip_min ≤ deadline_at` (4.2.7) |
| M4 | A **cleared** flight whose landing status turns `closed` or `unknown`: every action except go-around is removed (the clearance is cancelled) |

**No-mask ablation: what happens when a rule-masked action is applied.** Each applied violation emits `RULE_VIOLATION(rule)` and costs **R13 = −50** (4.3). R13 can't happen in the main runs. Then the simulator plays out the result:
- **M1:** the hold is flown. Fuel, deadlines and R7 apply as usual.
- **M2:** the clearance is given. A touchdown on a truth-blocked or occupied runway is a crash through 4.2.3.
- **M3:** the outcome is still decided at the divert tick:
  - `fuel < trip_fuel` → `FUEL_EXHAUSTED` (R4);
  - `trip_fuel ≤ fuel < trip_fuel + reserve` → `DIVERT` (R3), arriving below reserve;
  - fire arriving after its deadline → `FIRE_LOSS` (R4).
- **M4:** if the flight keeps its clearance, it lands into whatever is really there (a crash if truth-blocked; safe if the camera's "blocked" was a false alarm).

**Honest note for the report:** because of the masks, some failure types read **zero by construction** when the camera is right: landing on a *detected* block and holding an emergency. A runway collision is close to zero but not impossible: M2 only checks that the runway is free when the clearance is given, so a follower cleared less than 3 NM behind its leader can still land into it. That needs a spacing loss first, which is already a serious incident. What PPO really learns is **order, spacing, timing, which emergency goes first, and when to give up and divert**. Crashes can still happen through camera misses, fuel, fire deadlines and wake spacing. The **no-mask ablation** (section 7) shows what the rule masks are worth.

### 5.4 Step, end of episode
- **Step** = 15 s of sim time. The simulator still moves in 1 s ticks inside a step. Events in between (entry, status change) show up in the next observation (≤ 15 s delay).
- **Terminated** = every aircraft of the episode is resolved (4.1: touched down, diverting or crashed). Fuel guarantees this happens: every airborne aircraft eventually lands, diverts or runs out. So no "stall until the clock runs out" penalty is needed.
- **Truncated** = a safety cap of 3 h sim time (should never trigger). PPO's value is bootstrapped there, as Gymnasium expects.
- A crash does **not** end the episode: log it, penalise it, keep running.

## 6. Training (`atc/rl/train.py`)

| Setting | Value |
|---|---|
| Parallel envs | 8 (`SubprocVecEnv`; the laptop has 12 cores) |
| `n_steps` / batch / epochs | 2048 per env / 512 / 10 |
| Learning rate | 3e-4, decayed linearly to 0 over the **whole curriculum** (by total steps, not per stage; `09` §7) |
| γ (discount) / GAE λ | **0.995** (looks about 50 min ahead, since fuel consequences come late) / 0.95 |
| Clip / entropy | 0.2 / 0.01, decayed to 0.001 |
| Network | `net_arch=dict(pi=[256,256], vf=[256,256])`, tanh |
| Budget | **3.5 M** steps by default (stage 3 = 1.5 M). Stage 3 goes to 3 M (5 M in all) only if time allows. Final model = stage 3's best on validation (`09` §7, `07` D19) |

**Curriculum** (the generator gets harder in stages). Each stage runs its step budget. At the end of a stage, evaluate on the 200 validation seeds: if the crash rate (crashed flights / all flights) is ≥ 2 %, run that stage once more with 50 % of its budget, then move on regardless (`09` §7):

| Stage | Adds | Steps |
|---|---|---|
| 0 | Clear runway, normal traffic (learn spacing and clearances) | 0.5 M |
| 1 | Low fuel, slow vacate, pilot go-arounds | 0.5 M |
| 2 | Blocks, `NoisyCV`, UNKNOWN, late blocks | 1 M |
| 3 | Emergencies C5–C8 (+ C12, C14, C15, C16 if built), combinations | 1.5 M (3 M if time) |

Prediction error (C9) is in every stage, because it comes with the real data. The probabilities per stage are in §2.1.

**Seeds, split so test data is never seen in training:** training uses random seeds 1–99,999; validation uses fixed seeds 900,001–900,200; testing uses fixed seeds 950,001–950,500. Traffic comes from BTS Dec windows (76k flights, so plenty of different days); complications come from the generator.

**Checkpoints:** save every 250k steps with the `VecNormalize` statistics, keep the best on validation, and log TensorBoard curves (return, crash rate, delay) for the report.

**Throughput gate (build stage 3, before the debug run; must be measured):** run a random agent that respects the masks and measure steps per second. Target **≥ 300 steps/s per process** (≈ 2,400/s with 8 envs, so 5 M steps ≈ 35 min). If it is lower: make the inner tick 5 s instead of 1 s (fine for 1-D motion), then profile.

## 7. Evaluation (`atc/rl/evaluate.py`, test seeds only)

**Policies compared** (all on the same 500 test seeds):

| Policy | What it is |
|---|---|
| **PPO** | The trained agent (masks on) |
| **Rule-based** | Exact algorithm in `09` §6. In short: FCFS order + priority rules: MAYDAY first, then PAN-PAN; hold normal flights when blocked; divert when the runway is closed and fuel is below `rule_based.divert_fuel_min` = 19 min (trip fuel 12 + reserve 5 + 2 min lookahead, the old point-of-no-return rule); hydraulic last. **Also the demo fallback** (below) |
| Hold-everyone | Every flight that needs to wait gets a hold; when hold is masked, it gets the rule-based controller's choice instead (exact algorithm in `09` §6) |
| Random (masked) | Picks uniformly among allowed actions: shows what the masks alone achieve |
| Ablations | **No-mask:** PPO **retrained from scratch** (same curriculum and budget) with the rule masks off (5.3), because its action space differs. **No camera:** the **same trained PPO**, but the landing status is always `open` (runway assumed clear). **No predictor:** the **same trained PPO**, but outside-scene ETAs are the scheduled times with a band of 0 |

**Metrics:**
- crashes and serious incidents per 100 flights;
- emergencies landed before their deadline (%);
- average and total delay (delay = touchdown − `actual_arrival`, landed flights only; negative when a flight is sped up; diverts and crashes are counted in their own metrics);
- holds, go-arounds and diverts per flight;
- instructions per flight;
- mean return.

Report each one overall **and per complication** (one row per C-type), plus the learning curves. Three types need a definition:
- **C2** is reported as "MAYDAY FUEL declarations per 100 flights", not as a row of flights. Each controller creates its own C2 flights, so a row would compare different sets of flights.
- **C9** = flights with \|ETA − actual\| > 8 min.
- **C11** = every flight, so its row equals the overall row.

**Fallback (D11 in `07` §2):** at the **demo-controller gate of build stage 5** (`07` §5), if PPO has **more** crashes + serious incidents (added together) than the rule-based controller on the 500 test seeds, or fails a Must scenario (`11`), the live demo runs the rule-based controller. A tie goes to PPO. The report still presents PPO: its curves, test table and where it fails. The course requirement ("one ML model implemented and evaluated") is met either way.

## 8. Code, setup and schedule
The folder layout and setup commands are in `07_build_plan.md` §3–4, the build-stage schedule and cut order in `07` §5, how to build each part in `08` (simulator) and `09` (RL controller), and the tests in `11`.

## 9. History
Until 1 Dec 2026 the controller was a greedy + local-search scheduler with a decision tree copied from exhaustive search, with PPO as an optional stretch goal. On 1 Dec the user made one PPO agent the controller and added the complications above. The parts that survived (simulator, camera adapter, tracker, formatter, 3D view, app, handoffs) are kept in `08`, `10` and `12`; the safety rules became the masks in 5.3.

On 2 Dec the complications were reviewed (`07` D14):
- every complication got one exact reading (§2 table and rules 1–5);
- the solvability check now covers every closure, including camera failures and closures that start late;
- the generator got default numbers (§2.1);
- the observation splits the on-board emergency from the fuel state (5.1);
- S7b was shortened to a 13-min block for the demo (`11`).

Later on 2 Dec, an ambiguity review of the build plan (`07` D15–D20):
- bad frames happen only inside C4 periods, so every UNKNOWN obeys the guards;
- closure start times are defined (rule 2); overlapping closures are checked as one merged closure, and flights waiting on the same closure are spaced in check (a);
- the second block / emergency probabilities are of all episodes;
- masks: no vector less than 4 NM before the FAF; only keep and divert during a go-around circuit; one shared pool of 6 holding slots;
- `earliest` is defined, and `eta_now` includes a speed change in progress;
- the fallback wording matches D11; the budget is pinned at 3.5 M; the crash rate is counted per flight; delay is defined;
- the masks note no longer claims runway collisions are impossible.
