"""Writes the run folder (08 section 7). The app, batch runner, evaluation and report read these files only."""
import csv
import json
from pathlib import Path

import pandas as pd

from .sim import events as E

TRAJ_COLS = ["t", "flight_id", "x_nm", "y_nm", "alt_ft", "speed_kt", "fuel_min", "phase", "emergency", "fuel_state", "outcome"]


def write_run(folder, cfg, env, metrics, fmt, term_rows, scenario=None, extra=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    eng = env.engine
    if eng.trace:
        df = pd.DataFrame(eng.trace, columns=TRAJ_COLS)
        # outcome colour from the final result of each aircraft
        res = {ac.fid: (ac.resolved or "airborne") for ac in eng.all_aircraft}
        crashed = {e.flight_id for e in eng.events if e.type in E.CRASH_EVENTS}
        incident = {e.flight_id for e in eng.events if e.type in E.INCIDENT_EVENTS}
        def colour(fid):
            if fid in crashed:
                return "crash"
            if fid in incident:
                return "incident"
            return {"landed": "landed", "diverted": "diverted"}.get(res.get(fid), "normal")
        df["outcome"] = df["flight_id"].map(colour)
        df.to_parquet(folder / "trajectories.parquet", index=False)
    with open(folder / "events.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "type", "flight_id", "data"])
        for e in eng.events:
            w.writerow([f"{e.t:.1f}", e.type, e.flight_id or "", json.dumps(e.data, default=str)])
    with open(folder / "instructions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "flight_id", "action", "params", "text", "rationale", "target_slot", "status", "fallback"])
        for r in fmt.records:
            w.writerow([f"{r.time:.1f}", r.flight_id, r.action, json.dumps(r.params), r.text, r.rationale,
                        f"{r.target_slot:.0f}", r.status, r.fallback])
    land = []
    for i, (fid, t, act) in enumerate(sorted(eng.landing_log, key=lambda x: x[1]), 1):
        land.append(dict(flight_id=fid, order=i, touchdown_s=round(t, 1), natural_arrival_s=round(act, 1), delay_s=round(t - act, 1)))
    pd.DataFrame(land, columns=["flight_id", "order", "touchdown_s", "natural_arrival_s", "delay_s"]).to_csv(folder / "landings.csv", index=False)
    pd.DataFrame(eng.blocked_windows, columns=["start", "est_end", "real_end", "reason", "segments"]).to_csv(folder / "blocked_windows.csv", index=False)
    pd.DataFrame(term_rows).to_csv(folder / "reward_terms.csv", index=False)
    crash_types, inc_types = metrics["crash_types"], metrics["incident_types"]
    safety = dict(true_failures=dict(crashes=crash_types, serious_incidents=inc_types),
                  forced_go_arounds=metrics["forced_go_arounds"], rule_violations=metrics["rule_violations"],
                  mask_interventions=dict(forced_go_arounds=metrics["forced_go_arounds"]))
    with open(folder / "safety_report.json", "w") as f:
        json.dump(safety, f, indent=1)
    with open(folder / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=1, default=str)
    cfgd = dict(cfg)
    cfgd["_run"] = dict(extra or {}, scenario=getattr(scenario, "name", None), modified_truth=bool(getattr(scenario, "modified_truth", False)),
                        traffic={k: v for k, v in (getattr(scenario, "info", None) or {}).items() if k in ("airport", "day", "start_h")},
                        flights=[dict(flight_id=f.flight_id, weight=f.weight_class, spawn_s=f.spawn_s, actual_arrival_s=f.actual_arrival_s,
                                      eta_s=f.eta_s, entry_bearing_deg=f.entry_bearing_deg, entry_fuel_min=f.entry_fuel_min) for f in eng.sc.flights])
    with open(folder / "config.json", "w") as f:
        json.dump(cfgd, f, indent=1, default=str)
    return folder
