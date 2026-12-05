"""Complication generator and solvability check (13 section 2, 2.1; 08 section 2)."""
from __future__ import annotations

import numpy as np

from ..contracts import Closure, Complication, Scenario
from ..rl.curriculum import stage_settings
from . import aircraft as A
from .scenario import build_traffic, finalize, nominal_record

EMERG_TYPES = ["engine_out", "fire", "medical", "hydraulic"]
TIMED = {"engine_out", "fire", "medical"}          # C5, C6, C7 (C16 not built)


# --------------------------------------------------------------- nominal records
def guarded_records(sc, cfg, onsets=None):
    """One record per C1 / C6 / C7 flight with its nominal path. `onsets` maps (fid,type) -> time."""
    out = []
    comp_by = {}
    for c in sc.complications:
        t = None
        if onsets and (c.flight_id, c.type) in onsets:
            t = onsets[(c.flight_id, c.type)]
        elif "t_s" in c.at:
            t = c.at["t_s"]
        comp_by.setdefault(c.flight_id, []).append((c, t))
    fc, comp_cfg = cfg["fuel"], cfg["complications"]
    for f in sc.flights:
        nr = nominal_record(f)
        comps = comp_by.get(f.flight_id, [])
        em = None
        for c, t in comps:
            if c.type in ("fire", "medical", "engine_out"):
                em = (c, t)
        low = f.fuel_state == "low_fuel"
        kind = None
        start = nr["spawn"]
        deadline = None
        if em and em[0].type in ("fire", "medical"):
            c, t = em
            if t is None:
                t = nr["spawn"] if c.at.get("entry") else nr["spawn"] + 60
            kind = c.type
            start = t
            deadline = t + (comp_cfg["fire_deadline_min"] if c.type == "fire" else comp_cfg["medical_deadline_min"]) * 60
        elif low:
            kind = "low_fuel"
        if kind is None:
            continue
        mult = fc["engine_out_multiplier"] if (em and em[0].type == "engine_out") else 1.0
        out.append(dict(fid=f.flight_id, kind=kind, start=start, spawn=nr["spawn"], faf=nr["faf"], td=nr["td"], t2=nr["t2"],
                        fuel0=f.entry_fuel_min, deadline=deadline, mult=mult, wclass=f.weight_class))
    return out


def _a_check(r, tc, ce, last_faf, cfg):
    """(ok, faf_pass_time) for 'wait, then land'."""
    reserve = cfg["fuel"]["reserve_min"]
    wake = cfg["separation"]["wake_s"]
    burn_wait = cfg["generator"]["closure_wait_burn"]
    m = r["mult"]
    ga_s = A.P["ga_total"]
    ga_fuel = (A.P["ga_climb_s"] * A.P["b_ga_climb"] + (ga_s - A.P["ga_climb_s"]) * A.P["b_ga_rest"]) / 60.0 * m
    t2 = r["t2"]
    if tc < r["faf"]:
        base = max(r["faf"], ce + 30.0)
        if last_faf is not None:
            base = max(base, last_faf + wake)
        wait = base - r["faf"]
        fuel_land = r["fuel0"] - (r["faf"] - r["spawn"]) / 60.0 * m - wait / 60.0 * burn_wait * m - t2 / 60.0 * m
    else:
        fuel_tc = r["fuel0"] - (tc - r["spawn"]) / 60.0 * m
        rejoin = tc + ga_s
        base = max(rejoin, ce + 30.0)
        if last_faf is not None:
            base = max(base, last_faf + wake)
        wait = base - rejoin
        fuel_land = fuel_tc - ga_fuel - wait / 60.0 * burn_wait * m - t2 / 60.0 * m
    land_t = base + t2
    ok = fuel_land >= reserve - 1e-9 and (r["deadline"] is None or land_t <= r["deadline"] + 1e-9)
    return ok, base, fuel_land


def _b_check(r, tc, altn_open, cfg):
    if not altn_open:
        return False
    fu = cfg["fuel"]
    mult = fu["engine_out_multiplier"] if r["mult"] > 1 else 1.0
    vmax = min(fu["alternate_speed_kt"], 220 if r["mult"] > 1 else 250)
    trip_min = fu["alternate_nm"] / vmax * 60.0
    trip_fuel = trip_min * mult
    fuel_tc = r["fuel0"] - (tc - r["spawn"]) / 60.0 * r["mult"]
    if fuel_tc < trip_fuel + fu["reserve_min"] - 1e-9:
        return False
    if r["kind"] == "fire" and tc + trip_min * 60.0 > r["deadline"] + 1e-9:
        return False
    return True


def merge_closures(spans, gap=30.0):
    spans = sorted(spans)
    out = []
    for s, e in spans:
        if out and s <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def check_closures(records, spans, altn_open, cfg, max_len_s=None):
    """True if every merged closure is survivable by every guarded flight (a or b)."""
    max_len_s = max_len_s or cfg["generator"]["max_closure_min"] * 60.0
    for cs, ce in merge_closures(spans):
        if ce - cs > max_len_s + 1e-6:
            return False, f"merged closure {ce - cs:.0f}s too long"
        need = []
        for r in records:
            tc = max(cs + 30.0, r["start"] + 15.0)
            if r["td"] <= tc or r["start"] >= ce:
                continue
            need.append((r, tc))
        need.sort(key=lambda x: (0 if x[0]["kind"] == "fire" else 1, x[0]["fuel0"] - (x[1] - x[0]["spawn"]) / 60.0))
        last = None
        for r, tc in need:
            ok_a, base, _ = _a_check(r, tc, ce, last, cfg)
            if ok_a:
                last = base
                continue
            if _b_check(r, tc, altn_open, cfg):
                continue
            return False, f"flight {r['fid']} ({r['kind']}) cannot survive closure at {cs:.0f}-{ce:.0f}"
    return True, ""


def is_solvable(sc, cfg, onsets=None):
    fu, cp = cfg["fuel"], cfg["complications"]
    reserve = fu["reserve_min"]
    recs = guarded_records(sc, cfg, onsets)
    # fuel at entry >= nominal need + reserve, deadlines
    by_fid = {f.flight_id: f for f in sc.flights}
    for f in sc.flights:
        nr = nominal_record(f)
        need = (nr["td"] - nr["spawn"]) / 60.0
        mult = fu["engine_out_multiplier"] if any(c.type == "engine_out" and c.flight_id == f.flight_id for c in sc.complications) else 1.0
        if f.entry_fuel_min < need * mult + reserve:
            return False, f"{f.flight_id}: entry fuel too low"
    for r in recs:
        if r["kind"] == "fire":
            if not (r["td"] - r["start"] <= r["deadline"] - r["start"] - 180.0 or _b_check(r, r["start"] + 15, sc.altn_open, cfg)):
                return False, f"{r['fid']}: fire deadline"
        elif r["kind"] == "medical":
            if r["td"] - r["start"] > r["deadline"] - r["start"] - 300.0:
                return False, f"{r['fid']}: medical deadline"
    spans = []
    for c in sc.closures:
        t = c.at.get("t_s")
        if t is None:
            continue
        spans.append((t, t + c.duration_s))
    return check_closures(recs, spans, sc.altn_open, cfg)


def closure_still_solvable(engine, cs):
    """Re-check when a generated closure starts later than drawn (13 section 2, 'When the check runs')."""
    sc, cfg = engine.sc, engine.cfg
    onsets = {}
    for o in engine.onsets:
        ac = engine.by_id.get(o.fid)
        if ac is not None and ac.onset_t is not None:
            onsets[(o.fid, o.comp.type)] = ac.onset_t
    recs = guarded_records(sc, cfg, onsets)
    spans = []
    for c in engine.closures:
        if c is cs:
            spans.append((engine.t, engine.t + c.c.duration_s))
        elif c.state == "active":
            spans.append((c.start_t, c.end_t))
        elif c.state == "pending" and c.c.at.get("t_s") is not None and c.c.generated:
            spans.append((c.c.at["t_s"], c.c.at["t_s"] + c.c.duration_s))
    ok, _ = check_closures(recs, spans, sc.altn_open, cfg)
    return ok


# ---------------------------------------------------------------------- generator
def _draw_duration(cls, rng, g):
    lo, hi = g["block_duration_min"][cls]
    d = rng.uniform(lo, hi)
    if cls == "debris" and rng.random() < g["long_debris_p"]:
        d = rng.uniform(*g["long_debris_min"])
    return min(d, g["max_closure_min"]) * 60.0


def _pick(rng, mix):
    keys = list(mix)
    p = np.array([mix[k] for k in keys], dtype=float)
    return keys[int(rng.choice(len(keys), p=p / p.sum()))]


def generate(seed, stage, cfg, db=None, **traffic):
    """Builds one training / evaluation scenario from a seed and a curriculum stage."""
    st = stage_settings(stage)
    g = cfg["generator"]
    rng = np.random.default_rng(seed + 7919)
    flights, info = build_traffic(cfg, seed, st, db=db, **traffic)
    sc = Scenario(name=f"gen_{stage}_{seed}", seed=int(seed), camera_seed=int(seed) * 31 + 5, flights=flights,
                  stage=int(stage), airport=info["airport"], day=str(info["day"]))
    finalize(sc, cfg)
    sc.info = dict(info, redraws=0, drops=[], recheck=bool(st["blocks"] or st["unknown"]))
    cp = cfg["complications"]
    sc.rates = dict(slow_vacate_p=g["slow_vacate_p"] if st["slow_vacate"] else 0.0,
                    pilot_ga_p=cp["pilot_go_around_p"] if st["pilot_ga"] else 0.0)
    sc.reduced_ops_permitted = bool(st["blocks"] and rng.random() < g["reduced_ops_p"])
    sc.altn_open = not (st["altn"] and rng.random() < g["altn_closed_p"])
    nrs = {f.flight_id: nominal_record(f) for f in flights}
    first_spawn = min(r["spawn"] for r in nrs.values())
    last_td = max(r["td"] for r in nrs.values())

    def _onset_time(f, kind):
        nr = nrs[f.flight_id]
        if kind == "entry_or_random" and rng.random() < g["onset_entry_p"]:
            return {"entry": True}, nr["spawn"]
        t = rng.uniform(nr["spawn"] + 60.0, nr["faf"])
        return {"t_s": float(round(t))}, t

    def _try_add(draw_fn, label):
        for k in range(20):
            item = draw_fn()
            if item is None:
                sc.info["redraws"] += 1
                continue
            comps, closes = item
            sc.complications.extend(comps)
            sc.closures.extend(closes)
            ok, why = is_solvable(sc, cfg, onsets=_onsets_map(sc, nrs))
            if ok:
                return True
            for c in comps:
                sc.complications.remove(c)
            for c in closes:
                sc.closures.remove(c)
            sc.info["redraws"] += 1
        sc.info["drops"].append(label)
        return False

    # ---- on-board emergencies (stage 3)
    if st["emergencies"]:
        n_em = 0
        if rng.random() < g["emergency_p"][0]:
            n_em = 1
            if rng.random() < g["emergency_p"][1] / g["emergency_p"][0]:
                n_em = 2
        for i in range(n_em):
            def draw():
                typ = _pick(rng, g["emergency_mix"])
                cand = [f for f in flights if not any(c.flight_id == f.flight_id and c.type in EMERG_TYPES + ["nordo"] for c in sc.complications)]
                if not cand:
                    return None
                f = cand[int(rng.integers(len(cand)))]
                kind = "entry_or_random" if typ in ("medical", "hydraulic") else "random"
                at, tt = _onset_time(f, kind)
                if typ in TIMED:
                    for c in sc.complications:
                        if c.type in TIMED and abs(_abs_onset(c, nrs) - tt) < g["emergency_min_gap_min"] * 60.0:
                            return None
                return [Complication(typ, f.flight_id, at)], []
            _try_add(draw, f"emergency{i}")
        if rng.random() < g["nordo_p"]:
            def draw_n():
                cand = [f for f in flights if f.fuel_state == "normal" and not any(c.flight_id == f.flight_id for c in sc.complications)]
                if not cand:
                    return None
                f = cand[int(rng.integers(len(cand)))]
                at, _ = _onset_time(f, "random")
                return [Complication("nordo", f.flight_id, at)], []
            _try_add(draw_n, "nordo")

    # ---- closures
    def _block_closure(late=False):
        cls = _pick(rng, g["block_class_mix"])
        seg = _pick(rng, g["block_segment_mix"])
        if late:
            cls, seg = "debris", "touchdown"
            dur = rng.uniform(*g["late_block_min"]) * 60.0
        else:
            dur = _draw_duration(cls, rng, g)
        t0 = float(round(rng.uniform(first_spawn + 60.0, max(first_spawn + 61.0, last_td))))
        return Closure(kind="block", at={"t_s": t0}, duration_s=float(round(dur)), segment=seg, cls=cls, late=late, generated=True,
                       name="late" if late else "block")

    if st["blocks"]:
        n_b = 0
        if rng.random() < g["block_p"][0]:
            n_b = 1
            if rng.random() < g["block_p"][1] / g["block_p"][0]:
                n_b = 2
        for i in range(n_b):
            late = bool(rng.random() < g["late_block_p"])
            _try_add(lambda late=late: ([], [_block_closure(late)]), f"block{i}")
    if st["unknown"] and rng.random() < g["unknown_p"]:
        def draw_u():
            t0 = float(round(rng.uniform(first_spawn + 60.0, max(first_spawn + 61.0, last_td))))
            d = float(round(rng.uniform(*g["unknown_min"]) * 60.0))
            return [], [Closure(kind="unknown", at={"t_s": t0}, duration_s=d, generated=True, name="unknown")]
        _try_add(draw_u, "unknown")
    return sc


def _abs_onset(c, nrs):
    if "t_s" in c.at:
        return c.at["t_s"]
    return nrs[c.flight_id]["spawn"]


def _onsets_map(sc, nrs):
    out = {}
    for c in sc.complications:
        out[(c.flight_id, c.type)] = _abs_onset(c, nrs)
    return out
