"""Metrics of 05_evaluation_deployment.md, computed from the event list (truth)."""
from .sim import events as E


def episode_metrics(events, n_flights, outcomes, ret=0.0, instr=0):
    ev = events
    crashed = {e.flight_id for e in ev if e.type in E.CRASH_EVENTS}
    crash_types = {}
    for e in ev:
        if e.type in E.CRASH_EVENTS:
            crash_types[e.type] = crash_types.get(e.type, 0) + 1
    inc_types = {}
    for e in ev:
        if e.type in E.INCIDENT_EVENTS:
            inc_types[e.type] = inc_types.get(e.type, 0) + 1
    landed = [e for e in ev if e.type == E.TOUCHDOWN]
    diverts = [e for e in ev if e.type == E.DIVERT]
    gas = [e for e in ev if e.type == E.GO_AROUND]
    holds = sum(1 for e in ev if e.type == E.INSTRUCTION and e.data.get("type") == "hold")
    delays = [e.data["delay_s"] / 60.0 for e in landed]
    emerg = [e for e in landed if e.data.get("emergency") in ("engine_out", "fire", "medical", "hydraulic") or e.data.get("entered_low")]
    onsets = [e for e in ev if e.type == E.EMERGENCY_ONSET]
    late_med = {e.flight_id for e in ev if e.type == E.MEDICAL_LATE}
    fire_loss = {e.flight_id for e in ev if e.type == E.FIRE_LOSS}
    n_em = sum(1 for o in outcomes.values() if o["emergency"] in ("engine_out", "fire", "medical") or o["entered_low"])
    em_ok = sum(1 for o in outcomes.items() if (o[1]["emergency"] in ("engine_out", "fire", "medical") or o[1]["entered_low"])
                and o[1]["outcome"] in ("landed", "diverted") and o[0] not in late_med and o[0] not in fire_loss)
    return dict(
        n_flights=n_flights, crashes=len(crashed), incidents=sum(inc_types.values()), crash_types=crash_types,
        incident_types=inc_types, landed=len(landed), diverted=len(diverts), go_arounds=len(gas), holds=holds,
        mayday_fuel=sum(1 for e in ev if e.type == E.FUEL_MAYDAY),
        delay_total_min=float(sum(delays)), delay_mean_min=float(sum(delays) / len(delays)) if delays else 0.0,
        instructions=instr, emergencies=n_em, emergencies_ok=em_ok, ret=ret,
        failures=len(crashed) + sum(inc_types.values()),
        rule_violations=sum(1 for e in ev if e.type == E.RULE_VIOLATION),
        forced_go_arounds=sum(1 for e in gas if e.data.get("cause") == "forced"))
