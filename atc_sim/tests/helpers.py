from atc import config
from atc.sim import aircraft as A
from atc.sim.engine import Engine
from atc.sim.scenario import load_scenario

CFG = config.load()


def fl(fid, arr, wc="M", bearing=0, fuel=75.0, state="normal"):
    return {"flight_id": fid, "weight_class": wc, "actual_arrival_s": arr, "entry_bearing_deg": bearing,
            "entry_fuel_min": fuel, "fuel_state": state}


def scen(flights, comps=None, closures=None, **kw):
    d = {"name": "t", "seed": 1, "camera_seed": 3, "flights": flights, "complications": comps or [], "closures": closures or []}
    d.update(kw)
    return d


def make_engine(d, **reset_kw):
    eng = Engine(CFG)
    eng.reset(load_scenario(d, CFG), **reset_kw)
    return eng


def run_until_done(eng, actions_fn=None, limit=400):
    n = 0
    while not eng.done() and n < limit:
        eng.begin_step()
        if actions_fn:
            eng.apply(actions_fn(eng))
        eng.advance(15)
        n += 1
    return eng


def clear_when_possible(eng):
    """Null-like policy that ignores the masks' landing status (clears any aircraft within 3 NM on final)."""
    out = {}
    for ac in eng.airborne:
        if ac.on_final and ac.rem <= 3.0 and not ac.cleared:
            out[ac.fid] = 7
    return out


def types(eng, t):
    return [e for e in eng.events if e.type == t]
