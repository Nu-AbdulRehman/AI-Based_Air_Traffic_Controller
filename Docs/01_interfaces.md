# Interfaces (data contracts)

Regression and CV feed the decision module (the RL controller, `04`); the simulator supplies observed state and applies instructions. Keep these field names stable. **Updated 1 Dec 2026** for the RL controller: the regression and CV contracts are unchanged; the decision-side fields keep their names, and some have new meanings (marked *RL:*).

## Regression -> Decision (CSV, one row per flight, sorted by ETA)
| Field | Example | Use by decision module |
|---|---|---|
| `flight_id` | PK-301 | identifier |
| `weight_class` | Medium (L/M/H/J) | sets wake-separation gap (~2–3 min) |
| `scheduled_arrival` | 14:05 | reference for delay |
| `predicted_arrival` (ETA = P50) | 14:17 | *RL:* the observation's "next arrivals outside the scene" (time until ETA); replaced by observed state once the flight enters the scene |
| `predicted_delay` | +12 min | *RL:* reported in the app; not part of the observation |
| `eta_p10`, `eta_p90` | 14:13 / 14:22 | *RL:* band width enters the observation for flights outside the scene (how sure the ETA is) |
| `priority` | normal / low_fuel | *RL:* `low_fuel` → C1, i.e. `fuel_state = low_fuel` (low entry fuel, never held; may escalate to `fuel_mayday`, `13` §4.2.1). Ignored in curriculum stage 0 |
| `flags` | `uncertain`, `low_confidence` | `uncertain`: P90−P10 > 15 min. `low_confidence`: fallback ETA used or weight class defaulted |
| `actual_arrival` | 14:19 | **simulator truth only. The decision module must never read it.** |

Guarantees: P10 ≤ ETA ≤ P90; ETA never earlier than current time.

## Simulator -> Decision (observed state, every tick, only for flights inside the scene)
| Field | Example | Notes |
|---|---|---|
| `flight_id` | PK-301 | |
| `x_nm`, `y_nm` | 12.4, −3.1 | position relative to the runway threshold (synthetic) |
| `alt_ft` | 3200 | |
| `speed_kt` | 220 | |
| `fuel_min` | 38 | minutes of endurance (synthetic) |
| `phase` | inbound / holding / vectoring / final / cleared / go_around / diverting / landed | |
| `time_to_threshold` | 06:40 | from state along the current path; replaces the regression ETA once the flight is in the scene |
| `complication` | none / engine_out / fire / medical / hydraulic / nordo | *RL:* added 1 Dec. On-board emergency type, known to the controller (pilots declare it). At most one per aircraft (`13` §2 rule 1) |
| `fuel_state` | normal / low_fuel / fuel_mayday | *RL:* added 2 Dec. Kept separate from `complication`, because an engine-out flight can also declare MAYDAY FUEL |
| `deadline_left` | 12:30 | *RL:* time left for fire / medical flights to be on the ground |
| `fuel_to_threshold` | 14 | *RL:* fuel (min) the flight will burn along its current planned path (`13` §4.2.1) |

Plus one runway-level field: `on_runway` (true while an aircraft occupies the runway; surface radar).

## Simulator -> CV -> Decision (per frame, every 5 s by default)
Simulator side: for each of the 4 segments, a patch ID from the CV held-out pool (or a bad/frozen frame for UNKNOWN). CNN predictions for the pool are precomputed and looked up.

| Field | Example | Use |
|---|---|---|
| `runway_status` | CLEAR / BLOCKED / UNKNOWN | *RL:* goes into the tracker, which gives the controller a per-segment status and a landing status (open / closed / unknown). UNKNOWN = bad/frozen frame |
| `segments[]` | `{touchdown: vehicle, 0.91}, {mid: clear, 0.97}…` | class + softmax confidence for 4 segments: threshold, touchdown, mid, far end |
| `blocked_segments` | `[touchdown]` | threshold/touchdown = full closure; far end = reduced ops |
| `object_class` | aircraft / ground vehicle / debris | expected clearance time (debris ~5 min, aircraft ~2 min) |
| `timestamp`, `frames_blocked` | 14:10:05, 3 | **>= 3 consecutive frames** confirms a block (filters false alarms) |

## Decision -> Simulator (instructions, applied immediately; pilots always comply, except NORDO)
| Field | Example | Notes |
|---|---|---|
| `time` | 14:11:20 | |
| `flight_id` | PK102 | |
| `action` | speed_adjust / vector / hold / direct / cleared_to_land / go_around / divert | *RL:* one of the agent's 10 actions (`13` §5.2); "keep" sends nothing. `direct` = proceed direct to the FAF (ends a hold or vector). There is no `resequence`: the order is the result of the instructions |
| `params` | `{target_speed_kt: 170}`, `{extra_path_nm: 4}`, `{hold_loops: 1, expect_time: "15:05"}` | quantified, synthetic, within config limits |
| `text` | `PK102, reduce speed to 170 knots` | ICAO-style line from the formatter |
| `rationale` | `spacing: 95 s behind PK101, wake gap 120 s` | *RL:* written by the formatter from the observation (the reason a controller would give), **not** the network's internal reasoning; the report says so |
| `target_slot` | 15:03 | *RL:* the expected touchdown time after this instruction (`eta_now` once it is applied) |
| `status` | issued / cancelled / superseded | `cancelled` e.g. landing clearance cancelled on a late block; `superseded` when a new instruction replaces an active one |
| `fallback` | true / false | *RL:* true if the masks left only one allowed action (e.g. the forced go-around of a cleared flight when the runway closes) |

## Decision -> App (per run)
| Field | Meaning |
|---|---|
| `landing_schedule[]` | *RL:* there is no planned schedule; per flight: actual landing order, touchdown time, delay against its natural arrival time (e.g. `PK-301, 14:19, #3, +14`). Uses truth, so app/report only |
| `instruction_log[]` | every instruction above, with its rationale (traceability) |
| `blocked_window` | the tracker's estimated closures: start + expected clearance time per block or UNKNOWN period (`blocked_windows.csv`) |
| `safety_report` | *RL:* counts of true failures by type (crashes, serious incidents) and of mask interventions (forced go-arounds; actions removed by rule masks) |

## Simulator -> App (per run)
Trajectories (one row per tick per aircraft: state above + outcome colour), events log (block start/confirm/clear, emergency onset, clearance issued/cancelled, go-around with cause, landing, divert, failure), reward terms per step, metrics (see `05_evaluation_deployment.md`). Batch runs add one summary table.

## Config inputs (JSON)
- Controller: reward values and weights, rule masks, PPO and curriculum settings (`13` §4.7, §6).
- Simulator: tick, step length, scene radius, speeds, hold loop time, vector length, glide slope, runway occupancy times, clearance distance, fuel model (entry fuel, burn factors, reserve, alternate), complications (probabilities, deadlines), CV frame interval and noise, block settings, number of planes, density, scenario window, number of runs, seed.

See `13_rl_design.md` (exact numbers) and `06_simulation.md`.

## Conflicts and failures
*RL:* there is no separate conflict-resolution step. The agent learns to avoid conflicts; the hard rules are masks (`04` §4). The simulator measures what really happened from truth (`06` §6):
- two touchdowns closer than the wake gap, or two aircraft closer than 3 NM on final → serious incident;
- a landing while another aircraft occupies the runway, or onto an obstruction → crash;
- fuel exhaustion, or a fire not on the ground in time → crash; a medical deadline missed → serious incident.
