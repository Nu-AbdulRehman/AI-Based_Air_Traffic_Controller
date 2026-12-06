"""Evaluation on the held-out test seeds (09 section 8, 13 section 7).

  python -m atc.rl.evaluate [--n 500] [--workers 8]
Writes models/ppo/eval_report.json and CSV tables, prints the DEMO CONTROLLER line (D11).
"""
import argparse
import concurrent.futures as cf
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config as config_mod
from ..controllers import make
from ..scenario_checks import MUST, check
from ..sim import events as E
from .env import AtcEnv

ROOT = Path(__file__).resolve().parents[2]
SC_DIR = ROOT / "config" / "scenarios"

CONTROLLERS = {
    "ppo": dict(policy="ppo", env={}),
    "rule_based": dict(policy="rule_based", env={}),
    "hold_everyone": dict(policy="hold_everyone", env={}),
    "random": dict(policy="random", env={}),
    "fixed_path": dict(policy="fixed_path", env=dict(rule_masks=False)),   # no controller: planned route, no reactions
    "ppo_no_camera": dict(policy="ppo", env=dict(cv_source="assume_clear")),
    "ppo_godot_cnn": dict(policy="ppo", env=dict(cv_source="godot_cnn")),     # phase 6: camera = CNN fine-tuned on Godot patches
    "ppo_no_predictor": dict(policy="ppo", env=dict(eta_source="scheduled")),
    "ppo_no_mask": dict(policy="ppo", model_dir="models/ppo_nomask", env=dict(rule_masks=False)),
}
_W = {}


def _worker_init(name, cfg_over):
    import torch
    torch.set_num_threads(1)
    spec = CONTROLLERS[name]
    cfg = config_mod.load(overrides=cfg_over)
    kw = {}
    if spec.get("model_dir"):
        kw["model_dir"] = ROOT / spec["model_dir"]
    _W["pol"] = make(spec["policy"], cfg, **kw)
    _W["env"] = AtcEnv(cfg, stage=3, **spec["env"])
    _W["cfg"] = cfg


def flight_table(env, eng, cfg_c9=480.0):
    """One row per flight with its complication tags and outcome (truth)."""
    sc = env.scenario
    crashed = {e.flight_id for e in eng.events if e.type in E.CRASH_EVENTS}
    inc = defaultdict(int)
    for e in eng.events:
        if e.type in E.INCIDENT_EVENTS:
            inc[e.flight_id] += 1
    late_med = {e.flight_id for e in eng.events if e.type == E.MEDICAL_LATE}
    fire_loss = {e.flight_id for e in eng.events if e.type == E.FIRE_LOSS}
    delays = {fid: t - act for fid, t, act in eng.landing_log}
    pilot = {e.flight_id for e in eng.events if e.type == E.GO_AROUND and e.data["cause"] == "pilot_unstable"}
    slow = {e.flight_id for e in eng.events if e.type == E.GO_AROUND and e.data.get("slow_vacate_late")}
    ep_tags = set()
    if any(e.type == E.BLOCK_START for e in eng.events):
        ep_tags.add("C3")
    if any(e.type == E.UNKNOWN_START for e in eng.events):
        ep_tags.add("C4")
    if not sc.altn_open:
        ep_tags.add("C14")
    c9 = eng.c9_flights(cfg_c9)
    em_tag = {"engine_out": "C5", "fire": "C6", "medical": "C7", "hydraulic": "C8", "nordo": "C12"}
    rows = []
    for ac in eng.all_aircraft:
        spec = eng.spec_by_id[ac.fid]
        tags = {"C11"} | ep_tags
        if ac.entered_low:
            tags.add("C1")
        if ac.emergency in em_tag:
            tags.add(em_tag[ac.emergency])
        if ac.fid in c9:
            tags.add("C9")
        if ac.fid in pilot:
            tags.add("C13")
        if ac.fid in slow:
            tags.add("C10")
        is_em = ac.emergency in ("engine_out", "fire", "medical") or ac.entered_low
        rows.append(dict(flight_id=ac.fid, tags=sorted(tags), crashed=ac.fid in crashed, incidents=inc.get(ac.fid, 0),
                         outcome=ac.resolved or "airborne", gas=ac.gas, holds=ac.holds, mayday=ac.fuel_state == "fuel_mayday",
                         emergency_flight=is_em,
                         em_ok=bool(is_em and ac.resolved in ("landed", "diverted") and ac.fid not in late_med and ac.fid not in fire_loss and ac.fid not in crashed),
                         delay_min=(delays[ac.fid] / 60.0) if ac.fid in delays else None))
    return rows


def _run_chunk(seeds):
    from ..run import run_episode
    env, pol = _W["env"], _W["pol"]
    out = []
    for s in seeds:
        m, eng = run_episode(env, pol, seed=s, stage=3)
        m["flights_detail"] = flight_table(env, eng)
        out.append(m)
    return out


def run_policy(name, seeds, workers=8, cfg_over=None):
    chunks = [seeds[i::workers] for i in range(workers)]
    chunks = [c for c in chunks if c]
    if workers <= 1:
        _worker_init(name, cfg_over)
        return _run_chunk(seeds)
    res = []
    with cf.ProcessPoolExecutor(max_workers=len(chunks), initializer=_worker_init, initargs=(name, cfg_over)) as ex:
        for part in ex.map(_run_chunk, chunks):
            res.extend(part)
    return sorted(res, key=lambda m: m["seed"])


def summarize(eps):
    n = sum(m["n_flights"] for m in eps)
    crashes = sum(m["crashes"] for m in eps)
    inc = sum(m["incidents"] for m in eps)
    em = sum(m["emergencies"] for m in eps)
    em_ok = sum(m["emergencies_ok"] for m in eps)
    landed = sum(m["landed"] for m in eps)
    delay = sum(m["delay_total_min"] for m in eps)
    per100 = lambda x: 100.0 * x / max(1, n)
    return dict(episodes=len(eps), flights=n, crashes=crashes, incidents=inc,
                crashes_per_100=per100(crashes), incidents_per_100=per100(inc),
                failures=crashes + inc, emergencies=em, emergencies_in_time_pct=(100.0 * em_ok / em) if em else None,
                mean_delay_min=delay / max(1, landed), total_delay_min=delay,
                holds_per_flight=sum(m["holds"] for m in eps) / max(1, n), go_arounds_per_flight=sum(m["go_arounds"] for m in eps) / max(1, n),
                diverts_per_flight=sum(m["diverted"] for m in eps) / max(1, n),
                instructions_per_flight=sum(m["instructions"] for m in eps) / max(1, n),
                mayday_fuel_per_100=per100(sum(m["mayday_fuel"] for m in eps)),
                mean_return=float(np.mean([m["ret"] for m in eps])), rule_violations=sum(m["rule_violations"] for m in eps),
                forced_go_arounds=sum(m["forced_go_arounds"] for m in eps))


def per_complication(eps):
    rows = defaultdict(list)
    for m in eps:
        for f in m["flights_detail"]:
            for t in f["tags"]:
                rows[t].append(f)
    out = []
    for tag in sorted(rows, key=lambda x: int(x[1:])):
        fl = rows[tag]
        n = len(fl)
        em = [f for f in fl if f["emergency_flight"]]
        landed = [f for f in fl if f["delay_min"] is not None]
        out.append(dict(complication=tag, flights=n, crashes_per_100=100.0 * sum(f["crashed"] for f in fl) / n,
                        incidents_per_100=100.0 * sum(f["incidents"] for f in fl) / n,
                        emergencies_in_time_pct=(100.0 * sum(f["em_ok"] for f in em) / len(em)) if em else None,
                        mean_delay_min=float(np.mean([f["delay_min"] for f in landed])) if landed else None,
                        holds_per_flight=sum(f["holds"] for f in fl) / n, go_arounds_per_flight=sum(f["gas"] for f in fl) / n,
                        diverts_per_flight=sum(1 for f in fl if f["outcome"] == "diverted") / n))
    allf = [f for m in eps for f in m["flights_detail"]]
    out.append(dict(complication="C2 (MAYDAY FUEL per 100 flights)", flights=len(allf), mayday_per_100=100.0 * sum(f["mayday"] for f in allf) / max(1, len(allf))))
    return out


def run_scenarios(name, cfg_over=None):
    from ..run import run_episode
    _worker_init(name, cfg_over)
    env, pol, cfg = _W["env"], _W["pol"], _W["cfg"]
    res = {}
    for p in sorted(SC_DIR.glob("s*.json")):
        m, eng = run_episode(env, pol, seed=1, scenario=str(p))
        ok, notes = check(p.stem, eng, cfg)
        res[p.stem] = dict(passed=bool(ok), notes=notes, failures=m["failures"], must=p.stem in MUST)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="models/ppo")
    ap.add_argument("--only", default=None, help="comma list of controllers")
    a = ap.parse_args()
    cfg = config_mod.load()
    start = cfg["ppo"]["test_seed_start"]
    seeds = list(range(start, start + a.n))
    out = ROOT / a.out
    (out / "eval").mkdir(parents=True, exist_ok=True)
    names = a.only.split(",") if a.only else list(CONTROLLERS)
    avail = []
    for n in names:
        spec = CONTROLLERS[n]
        md = ROOT / spec.get("model_dir", "models/ppo")
        if spec["policy"] == "ppo" and not (md / "model.zip").exists():
            print(f"skip {n}: no model in {md}")
            continue
        avail.append(n)
    report = dict(test_seeds=[seeds[0], seeds[-1]], controllers={}, per_complication={}, scenarios={})
    for n in avail:
        t0 = time.time()
        eps = run_policy(n, seeds, a.workers)
        report["controllers"][n] = summarize(eps)
        report["per_complication"][n] = per_complication(eps)
        pd.DataFrame(per_complication(eps)).to_csv(out / "eval" / f"per_complication_{n}.csv", index=False)
        pd.DataFrame([{k: v for k, v in m.items() if k != "flights_detail"} for m in eps]).to_csv(out / "eval" / f"episodes_{n}.csv", index=False)
        report["scenarios"][n] = run_scenarios(n)
        s = report["controllers"][n]
        print(f"{n:18s} flights {s['flights']}  crashes/100 {s['crashes_per_100']:.2f}  incidents/100 {s['incidents_per_100']:.2f}  "
              f"delay {s['mean_delay_min']:.1f} min  return {s['mean_return']:.2f}  ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(report["controllers"]).T.to_csv(out / "eval" / "controllers.csv")
    sc_rows = {n: {k: ("PASS" if v["passed"] else "FAIL") for k, v in r.items()} for n, r in report["scenarios"].items()}
    pd.DataFrame(sc_rows).to_csv(out / "eval" / "scenarios.csv")
    # demo controller rule (D11)
    demo = "rule_based"
    if "ppo" in report["controllers"] and "rule_based" in report["controllers"]:
        p, r = report["controllers"]["ppo"], report["controllers"]["rule_based"]
        must_ok = all(v["passed"] for k, v in report["scenarios"]["ppo"].items() if v["must"])
        if p["failures"] <= r["failures"] and must_ok:
            demo = "ppo"
        report["demo_reason"] = dict(ppo_failures=p["failures"], rule_based_failures=r["failures"], ppo_passes_all_must=must_ok)
    report["demo_controller"] = demo
    with open(out / "eval_report.json", "w") as f:
        json.dump(report, f, indent=1, default=str)
    print(f"DEMO CONTROLLER: {demo}")


if __name__ == "__main__":
    main()
