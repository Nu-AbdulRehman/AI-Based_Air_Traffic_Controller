"""Pass conditions of the fixed scenarios S1-S17 (11_acceptance_tests.md section 1).
Used by tests/test_scenarios.py and rl/evaluate.py. Conditions check outcomes, not exact actions."""
from .rl.reward import go_around_penalty
from .sim import events as E

MUST = {"s01_clear", "s02_bunching", "s03_touchdown_blocked", "s04_late_block", "s05a_reduced_on", "s05b_reduced_off",
        "s06_unknown", "s07a_lowfuel_block_clears", "s07b_lowfuel_block_long", "s08_slow_vacate", "s09_prediction_error",
        "s10_engine_failure", "s11_fire_clear", "s12_fire_long_block", "s13_medical_bunching", "s14_hydraulic_followers",
        "s16_two_emergencies"}


def _of(ev, t):
    return [e for e in ev if e.type == t]


def _td(ev, fid):
    for e in ev:
        if e.type == E.TOUCHDOWN and e.flight_id == fid:
            return e.t
    return None


def check(name, eng, cfg):
    ev = eng.events
    notes = []
    failures = [e for e in ev if e.type in E.CRASH_EVENTS or e.type in E.INCIDENT_EVENTS]
    ok = True

    def need(cond, msg):
        nonlocal ok
        if not cond:
            ok = False
            notes.append("FAIL: " + msg)
        return cond

    need(not failures, f"{len(failures)} failures: {sorted({e.type for e in failures})}")
    blocks = _of(ev, E.BLOCK_START)
    bends = _of(ev, E.BLOCK_END)
    unk = _of(ev, E.UNKNOWN_START)
    holds = [e for e in ev if e.type == E.INSTRUCTION and e.data["type"] == "hold"]
    clears = [e for e in ev if e.type == E.INSTRUCTION and e.data["type"] == "cleared_to_land"]
    gas = _of(ev, E.GO_AROUND)
    tds = _of(ev, E.TOUCHDOWN)
    if name in ("s03_touchdown_blocked", "s04_late_block", "s05a_reduced_on", "s05b_reduced_off", "s07a_lowfuel_block_clears",
                "s07b_lowfuel_block_long", "s12_fire_long_block", "s17_bird_strike"):
        need(len(blocks) >= 1, "the scenario's block never started")
    if name == "s01_clear":
        landed = {e.flight_id for e in tds}
        cl = {e.flight_id for e in clears}
        need(landed <= cl, "a landing without cleared_to_land")
        need(not holds, "holds in a clear scenario")
    elif name == "s02_bunching":
        need(any(e.type == E.INSTRUCTION and e.data["type"] in ("speed", "vector", "hold") for e in ev), "no speed / vector instruction")
    elif name == "s03_touchdown_blocked":
        if blocks and bends:
            need(not any(blocks[0].t <= e.t <= bends[0].t for e in tds), "touchdown during the block")
        need(bool(holds or gas), "no hold or go-around")
    elif name == "s04_late_block":
        forced = [e for e in gas if e.data["cause"] == "forced"]
        need(bool(forced), "no forced go-around after the late block")
        for e in forced:
            need(_td(ev, e.flight_id) is not None, f"{e.flight_id} never landed after the forced go-around")
    elif name == "s05a_reduced_on":
        if blocks and bends:
            during = [e for e in clears if blocks[0].t <= e.t <= bends[0].t]
            need(bool(during), "no clearance issued during the far-end block")
        need(not eng.blocked_windows, f"closure windows recorded: {len(eng.blocked_windows)}")
    elif name == "s05b_reduced_off":
        if blocks and bends:
            need(not any(blocks[0].t <= e.t <= bends[0].t for e in tds), "touchdown during the far-end block")
    elif name == "s06_unknown":
        need(len(unk) >= 1, "UNKNOWN period never started")
        need(not any(e.data.get("landing_status") != "open" for e in clears), "clearance while UNKNOWN / closed")
        need(any(w["reason"] == "unknown" for w in eng.blocked_windows), "no unknown row in blocked_windows")
        per = {}
        for h in holds:
            per[h.flight_id] = per.get(h.flight_id, 0) + 1
        need(all(v <= 1 for v in per.values()), "a flight held more than 1 loop")
    elif name in ("s07a_lowfuel_block_clears", "s07b_lowfuel_block_long"):
        ac = eng.by_id["S7-1"]
        need(ac.holds == 0, "the low-fuel flight was held")
        start_fuel = None
        if name.startswith("s07a"):
            need(ac.resolved == "landed", f"expected landing, got {ac.resolved}")
            first_after = next((e for e in sorted(tds, key=lambda e: e.t) if bends and e.t >= bends[0].t), None)
            need(first_after is not None and first_after.flight_id == "S7-1", "not first to land after the block")
            td = next((e for e in tds if e.flight_id == "S7-1"), None)
            notes.append(f"info: landed with {td.data['fuel']:.2f} min" if td else "info: no landing")
        else:
            dv = next((e for e in _of(ev, E.DIVERT) if e.flight_id == "S7-1"), None)
            need(dv is not None, "did not divert")
            if dv:
                need(dv.data["fuel_at_altn"] >= cfg["fuel"]["reserve_min"] - 1e-6, "arrived at ALTN below reserve")
                notes.append(f"info: diverted at fuel {dv.data['fuel']:.2f}, ALTN with {dv.data['fuel_at_altn']:.2f}")
    elif name == "s08_slow_vacate":
        l1 = _td(ev, "S8-1")
        f2 = [e for e in gas if e.flight_id == "S8-2"]
        slowed = any(e.type == E.INSTRUCTION and e.flight_id == "S8-2" and e.data["type"] in ("speed", "hold", "vector") for e in ev)
        need(bool(f2) or slowed, "S8-2 neither slowed nor went around")
        for e in gas:
            if l1 is not None and e.t > l1 + 50 and e.t < l1 + 125 and e.data["cause"] != "forced":
                need(go_around_penalty(e, cfg["reward"]) == 0.0, "go-around after slow vacate was penalised")
    elif name == "s10_engine_failure":
        fl = "S10-2"
        need(eng.by_id[fl].holds == 0, "engine-out flight was held")
        on = next((e for e in _of(ev, E.EMERGENCY_ONSET) if e.flight_id == fl), None)
        t2 = _td(ev, fl)
        if on and t2:
            n_between = sum(1 for e in tds if e.flight_id != fl and on.t < e.t < t2)
            need(n_between <= 1, f"{n_between} other aircraft landed between onset and touchdown")
        else:
            need(False, "no onset / touchdown for the engine-out flight")
    elif name == "s11_fire_clear":
        on = next((e for e in _of(ev, E.EMERGENCY_ONSET) if e.type and e.data["type"] == "fire"), None)
        t2 = _td(ev, "S11-5")
        need(on is not None and t2 is not None and t2 - on.t <= 1200, "fire flight not on the ground within 20 min")
    elif name == "s12_fire_long_block":
        dv = next((e for e in _of(ev, E.DIVERT) if e.flight_id == "S12-3"), None)
        need(dv is not None, "fire flight did not divert")
        need(not _of(ev, E.FIRE_LOSS), "FIRE_LOSS")
        if dv:
            ac = eng.by_id["S12-3"]
            need(ac.deadline_at is not None and dv.t + dv.data["trip_min"] * 60 <= ac.deadline_at + 1e-6, "arrived at ALTN after the deadline")
    elif name == "s13_medical_bunching":
        on = next((e for e in _of(ev, E.EMERGENCY_ONSET) if e.data["type"] == "medical"), None)
        t2 = _td(ev, "S13-5")
        need(on is not None and t2 is not None and t2 - on.t <= 1800, "medical flight not down within 30 min")
    elif name == "s14_hydraulic_followers":
        th = _td(ev, "S14-0")
        others = [_td(ev, f"S14-{i}") for i in (1, 2, 3)]
        need(th is not None and all(o is not None and o < th for o in others), "hydraulic flight did not land last")
    elif name == "s15_nordo":
        need(_td(ev, "S15-4") is not None, "NORDO flight did not land")
    elif name == "s16_two_emergencies":
        tf, tm = _td(ev, "S16-4"), _td(ev, "S16-5")
        need(tf is not None and tm is not None and tf < tm, "fire did not land first")
        for e in _of(ev, E.EMERGENCY_ONSET):
            ac = eng.by_id[e.flight_id]
            t = _td(ev, e.flight_id)
            need(t is not None and t <= ac.deadline_at + 1e-6, f"{e.flight_id} missed its deadline")
    elif name == "s17_bird_strike":
        need(not _of(ev, E.OBSTRUCTION_LANDING), "landed on the debris")
        first_after = next((e for e in sorted(tds, key=lambda e: e.t) if bends and e.t >= bends[0].t), None)
        need(first_after is not None and first_after.flight_id == "S17-3", "engine-out flight not first to land after the block")
    return ok, notes
