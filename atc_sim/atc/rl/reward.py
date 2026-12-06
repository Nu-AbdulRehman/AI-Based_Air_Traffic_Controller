"""Reward (13 section 4.3). A pure function: events + snapshots -> number. No sim access."""
from ..sim import events as E

TERMS = ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R11", "R12", "R13"]


def go_around_penalty(ev, rw):
    d = ev.data
    cause = d.get("cause")
    if cause in ("pilot_unstable", "nordo_self"):
        return 0.0
    if d.get("landing_status", "open") != "open":
        return 0.0
    if d.get("slow_vacate_late"):
        return 0.0
    return rw["go_around_engine_out"] if d.get("engine_out") else rw["go_around"]


def step_reward(events, snapshots, cfg):
    """snapshots: iterable of (flight_id, weight_seconds, risk_seconds) for the step.
    Returns (scaled_reward, terms) where terms maps ID -> raw sum."""
    rw = cfg["reward"]
    terms = {k: 0.0 for k in TERMS}
    for ev in events:
        ty = ev.type
        if ty == E.TOUCHDOWN:
            terms["R1"] += rw["landed"]
            if ev.data.get("r2_eligible"):
                terms["R2"] += rw["emergency_bonus"]
        elif ty == E.DIVERT:
            terms["R3"] += rw["divert"]
        elif ty in E.CRASH_EVENTS:
            terms["R4"] += rw["crash"]
        elif ty in E.INCIDENT_EVENTS:
            terms["R5"] += rw["incident"]
        elif ty == E.GO_AROUND:
            terms["R6"] += go_around_penalty(ev, rw)
        elif ty == E.INSTRUCTION:
            k = ev.data.get("type")
            if k == "hold":
                terms["R7"] += rw["hold_loop"]
            elif k == "vector":
                terms["R8"] += rw["vector"]
            elif k in ("speed", "direct"):
                terms["R9"] += rw["speed"] if k == "speed" else rw["direct"]
        elif ty == E.RULE_VIOLATION:
            terms["R13"] += -50.0
    for _fid, wsec, rsec in snapshots:
        terms["R11"] += rw["time_per_min"] * wsec / 60.0
        terms["R12"] += rw["fuel_risk_per_min"] * rsec / 60.0
    total = sum(terms.values())
    return rw["scale"] * total, terms
