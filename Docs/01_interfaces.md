# Interfaces (data contracts)

Regression and CV feed the decision module; the simulator supplies observed state and applies instructions. Keep these field names stable.

## Regression -> Decision (CSV, one row per flight, sorted by ETA)
| Field | Example | Use by decision module |
|---|---|---|
| `flight_id` | PK-301 | identifier |
| `weight_class` | Medium (L/M/H/J) | sets wake-separation gap (~2–3 min) |
| `scheduled_arrival` | 14:05 | reference for delay |
| `predicted_arrival` (ETA = P50) | 14:17 | earliest landing time; slot ordering (until the flight enters the scene) |
| `predicted_delay` | +12 min | cost minimised; detects bunching |
| `eta_p10`, `eta_p90` | 14:13 / 14:22 | uncertainty band; wide band => extra buffer; overlap => conflict |
| `priority` | normal / low_fuel | low-fuel: lands first, never put in a holding pattern (one level only) |
| `flags` | `uncertain`, `low_confidence` | `uncertain`: P90−P10 > 15 min. `low_confidence`: fallback ETA used or weight class defaulted |
| `actual_arrival` | 14:19 | **simulator truth only. The decision module must never read it.** |

Guarantees: P10 ≤ ETA ≤ P90; ETA never earlier than current time.

## Simulator -> Decision (observed state, every tick, only for flights inside the scene)
| Field | Example | Notes |
|---|---|---|
| `flight_id` | PK-301 | |
| `x_nm`, `y_nm` | 12.4, −3.1 | position relative to the runway threshold (synthetic) |
| `alt_ft` | 3200 | |
| `speed_kt` | 210 | |
| `fuel_min` | 38 | minutes of endurance (synthetic) |
| `phase` | inbound / holding / vectoring / final / cleared / go_around / diverting / landed | |
| `time_to_threshold` | 06:40 | from state along the current path; replaces the regression ETA once the flight is in the scene |

## Simulator -> CV -> Decision (per frame, every 5 s by default)
Simulator side: for each of the 4 segments, a patch ID from the CV held-out pool (or a bad/frozen frame for UNKNOWN). CNN predictions for the pool are precomputed and looked up.

| Field | Example | Use |
|---|---|---|
| `runway_status` | CLEAR / BLOCKED / UNKNOWN | CLEAR: follow schedule; BLOCKED/UNKNOWN: reasoning agent. UNKNOWN = bad/frozen frame |
| `segments[]` | `{touchdown: vehicle, 0.91}, {mid: clear, 0.97}…` | class + softmax confidence for 4 segments: threshold, touchdown, mid, far end |
| `blocked_segments` | `[touchdown]` | threshold/touchdown = full closure; far end = reduced ops |
| `object_class` | aircraft / ground vehicle / debris | expected clearance time (debris ~5 min, aircraft ~2 min) |
| `timestamp`, `frames_blocked` | 14:10:05, 3 | **>= 3 consecutive frames** confirms a block (filters false alarms) |

## Decision -> Simulator (instructions, applied immediately; pilots always comply)
| Field | Example | Notes |
|---|---|---|
| `time` | 14:11:20 | |
| `flight_id` | PK102 | |
| `action` | continue / speed_adjust / vector / hold / go_around / divert / cleared_to_land | `resequence` is a plan change; it reaches pilots as speed/vector/hold instructions |
| `params` | `{target_speed_kt: 180}`, `{extra_path_nm: 4}`, `{hold_loops: 1, expect_time: "15:05"}` | quantified, synthetic, within config limits |
| `text` | `PK102, reduce speed to 180 knots` | ICAO-style line from the formatter |
| `rationale` | `absorb 2 min: slot 15:03, ETA 15:01` | short reason |
| `target_slot` | 15:03 | |
| `status` | issued / cancelled / superseded | `cancelled` e.g. landing clearance cancelled on a late block |
| `fallback` | true / false | true if the safety monitor forced the most conservative safe action |

## Decision -> App (per run)
| Field | Meaning |
|---|---|
| `landing_schedule[]` | per flight: order, slot time, delay (e.g. `PK-301, 14:19, #3, +14`) |
| `instruction_log[]` | every instruction above, with its reason (traceability) |
| `blocked_window` | detection time + expected clearance time (e.g. 14:10–14:15); no slot inside |
| `safety_report` | monitor result per plan (PASS / vetoed and re-planned) + count of fallbacks |

## Simulator -> App (per run)
Trajectories (one row per tick per aircraft: state above + outcome colour), events log (block start/confirm/clear, clearance issued/cancelled, landing, divert, failure), metrics (see `05_evaluation_deployment.md`). Batch runs add one summary table.

## Config inputs (JSON)
- Decision: separation matrix (ICAO wake minima), clearance-time table per object class, action cost weights (incl. speed-adjust, vector), exhaustive-search caps.
- Simulator: tick, scene radius, speed limits and steps, hold loop time, vector steps, glide slope, runway occupancy time, short-final clearance distance, fuel ranges and margin, alternate distance, CV frame interval, block settings, number of planes, scenario window, number of runs, seed.
See `04_decision_module.md` and `06_simulation.md` for defaults.

## Conflict rules
A conflict exists when:
- two ETAs fall within the required separation gap, or their P10–P90 bands overlap, or
- a slot falls inside the blocked window, or
- an aircraft would reach the threshold while the previous one still occupies the runway.

Scheduler resolves **timing** conflicts by resequencing and assigning slots. The reasoning agent then decides what each affected flight is told:
- **runway** conflicts (CV BLOCKED/UNKNOWN): hold / go-around / resequence / divert; cancel a landing clearance already given;
- **timing** conflicts on a clear runway (slot later than ETA, e.g. bunching): speed-adjust / vector / hold so the flight meets its slot.

**Reasoning agent trigger:** CV `runway_status` is BLOCKED/UNKNOWN, **or** a flight's slot is later than its ETA.
