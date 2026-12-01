# Decision Module: the RL controller ("the brain")

**Updated 1 Dec 2026** (user decision): the controller is **one reinforcement-learning agent**, trained by the group from scratch inside our simulator. The exact rules (rewards, fuel model, observation, actions, masks, training settings) live in `biuld_plan/13_rl_design.md`; this file says what the module is and why. Inputs/outputs: `01_interfaces.md`. Environment: `06_simulation.md`.

Acts as an **autonomous controller inside the simulation**: its instructions are applied directly to simulated aircraft. Not an operational system.

## 1. What it is
| Part | What it does | Learned? |
|---|---|---|
| **RL agent** | Every 15 s of sim time, looks at the traffic, the runway and every aircraft's fuel and emergencies, and picks one instruction per aircraft: keep, speed 170 / 220 / 250 kt, vector +4 NM, hold 1 loop, direct to the FAF, cleared to land, go-around, divert | **Yes**: PPO with a small MLP, trained by trial and error in the simulator |
| **Masks** (the old safety monitor) | Remove actions that are impossible or break a hard safety rule before the agent picks (never hold a low-fuel, engine-out, fire or medical flight, never clear onto a closed runway, never divert without the fuel to reach the alternate) | No (fixed rules) |
| **Formatter** | Turns each chosen action into an instruction record and an ICAO-style text line (`PK102, reduce speed to 170 knots`) | No |
| **Runway status tracker** | Turns camera frames into a per-segment runway status (≥ 3 frames to confirm), shared by every controller | No |

**There is no separate scheduler.** The landing order is not planned in advance: it is the result of whom the agent slows, holds, clears or diverts first. "Which flight lands next" is one of the things the agent learns.

## 2. Why reinforcement learning
The controller must handle situations that interact: a fire on board during a runway block, a low-fuel flight behind a hydraulic failure that will close the runway after landing, a medical emergency in bunched traffic. Writing a rule for every combination doesn't scale. In RL the agent tries actions in the simulator, is rewarded for safe, timely landings and penalised for crashes, incidents, delay and wasted fuel, and improves over thousands of practice runs.

| Choice | Value | Why |
|---|---|---|
| Environment | **Gymnasium** | The standard interface; Stable-Baselines3 trains on it directly |
| Algorithm | **PPO** (`MaskablePPO`, sb3-contrib) | Stable on discrete actions; the mask support enforces the hard rules |
| Network | **MLP**, 2 × 256 units | The observation is a fixed-length vector (12 aircraft slots + runway state); a small network trains on a CPU in about an hour |
| One agent for everything | Order **and** instructions | User decision, 1 Dec |

## 3. What it sees and decides (details in `13` §5)
- **Sees:** for up to 12 aircraft in the scene, sorted by expected landing time: position, speed, phase, fuel, the fuel it will need to land, emergency type and deadline. Also the per-segment runway status from the camera, the estimated time until a block clears, runway occupancy, and the regression ETAs of the next arrivals still outside the scene. **Never `actual_arrival`** or any other simulator truth.
- **Decides:** one of 10 actions per aircraft every 15 s.
- **Is rewarded for:** safe landings (more for emergencies landed in time). **Penalised for:** crashes, serious incidents, diverts, go-arounds on an open runway, holds, instruction churn, time in the air (weighted by urgency) and flying with too little fuel to land with the reserve. Exact table: `13` §4.3.

## 4. Hard rules (masks, `13` §5.3)
These replace the old safety monitor. They are applied **before** the agent picks, so the agent can't break them:
1. Never hold a low-fuel, fuel-emergency, engine-out, fire or medical flight.
2. No landing clearance unless the runway is open (≥ 3 clear camera frames) and vacated.
3. No divert unless the alternate is open and reachable with the 5-minute reserve (and, for fire, before its deadline).
4. A cleared flight whose runway closes must go around (its clearance is cancelled).

Physically impossible actions (speed change after the FAF, and so on) are masked too. Wake separation and spacing **are not masked**: the agent has to learn them, and violations are penalised. The simulator measures **true** failures independently (`06` §6).

## 5. Training data and evaluation
- **Training data:** only simulator runs. Traffic comes from real BTS Dec arrival windows (with regression ETAs). Complications (fuel, runway blocks, camera failure, engine failure, fire, medical, hydraulic, …) are added by our scenario generator, which only makes scenarios that some controller could solve.
- **Curriculum:** clear runway first, then fuel and prediction error, then runway blocks and camera noise, then emergencies (`13` §6).
- **Held-out test:** 500 fixed seeds never used in training.
- **Compared against:** a rule-based controller (FCFS order plus priority rules; also the demo fallback), hold-everyone, and a random agent that respects the masks. Also ablations: no rule masks (retrained), no camera, no predictor. See `05`.

## 6. Datasets / environments
| Source | Use |
|---|---|
| BTS arrival streams (regression output CSV, ATL/ORD/DFW, Dec) | Real traffic windows: ETAs, bands, weight class, priority; actual arrival as simulator truth |
| Own scenario generator | Complications C1–C16 (`13` §2), seeded, with a solvability check |
| ICAO wake categories & separation minima | Wake gaps measured at the threshold |

The OR-Library and MILP optimality checks of the previous design are dropped: there is no separate scheduler to benchmark.

## 7. Metrics
- **Safety:** crashes and serious incidents per 100 flights, by type.
- **Emergencies:** share landed before their deadline.
- **Efficiency:** average and total delay; holds, go-arounds and diverts per flight; instructions per flight.
- **Learning:** learning curves (return, crash rate, delay vs training steps) and mean test return.

All of these are reported vs rule-based, hold-everyone and random, overall and **per complication**. Every instruction has a logged reason (traceability).
