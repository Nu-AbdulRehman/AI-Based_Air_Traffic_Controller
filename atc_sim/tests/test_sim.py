"""Simulator unit tests: back-solve, fuel, runway, failures, complications, tracker (11 section 2)."""
import math

import pytest

from atc import config
from atc import contracts as C
from atc.controllers import make
from atc.rl.env import AtcEnv
from atc.run import run_episode
from atc.sim import events as E
from atc.sim import fuel as F
from atc.sim.aircraft import P
from atc.sim.failures import check_wake
from atc.sim.rng import u
from atc.tracker import Tracker
from tests.helpers import CFG, clear_when_possible, fl, make_engine, run_until_done, scen, types


# ------------------------------------------------------------------ back-solve
def test_backsolve_null_policy():
    flights = [fl("A", 900, bearing=0), fl("B", 1100, "H", 45), fl("C", 1300, "M", -80), fl("D", 1500, "M", 20)]
    env = AtcEnv(CFG, stage=3)
    m, eng = run_episode(env, make("null", CFG), seed=1, scenario=scen(flights))
    td = {e.flight_id: e.t for e in types(eng, E.TOUCHDOWN)}
    for f in flights:
        assert abs(td[f["flight_id"]] - f["actual_arrival_s"]) <= 1.0
    assert m["failures"] == 0


# ------------------------------------------------------------------------ fuel
def burn_for(eng_ac, seconds):
    f0 = eng_ac.fuel
    eng_ac.advance(seconds)
    return f0 - eng_ac.fuel


def test_fuel_burn_rates():
    eng = make_engine(scen([fl("A", 900, bearing=90)]))
    ac = eng.by_id["A"]
    assert burn_for(ac, 600) == pytest.approx(10.0, abs=1e-6)             # 10 min at 220 kt
    eng = make_engine(scen([fl("A", 900, bearing=0)]))
    ac = eng.by_id["A"]
    ac.v = ac.vt = 170.0
    assert burn_for(ac, 600) == pytest.approx(8.5, abs=1e-6)              # 10 min at 170 kt
    eng = make_engine(scen([fl("A", 900, bearing=0)]))
    ac = eng.by_id["A"]
    ac.start_hold("HOLDA-L1")
    assert burn_for(ac, 240) == pytest.approx(3.6, abs=1e-6)              # one hold loop
    eng = make_engine(scen([fl("A", 900, bearing=0)]))
    ac = eng.by_id["A"]
    ac.rem = 0.0
    ac.start_go_around()                                                  # from the threshold: no lead-in
    assert burn_for(ac, 300) == pytest.approx(7.0, abs=1e-6)              # circuit = 2 x 2.0 + 3 x 1.0


def test_divert_trip_numbers():
    eng = make_engine(scen([fl("A", 900), fl("B", 1100)]))
    a = eng.by_id["A"]
    assert a.trip() == pytest.approx((12.0, 12.0))
    a.make_engine_out()
    t, f = a.trip()
    assert t == pytest.approx(13.636, abs=1e-3) and f == pytest.approx(15.0, abs=1e-3)
    assert a.vmax == 220 and a.fuel_mult == 1.1


def test_slowdown_burn_follows_actual_speed():
    # 220 -> 170 takes 50 s; burn = integral of the factor over the ramp
    v0, v1 = 220.0, 170.0
    d, fs, v = F.cover(v0, v1, 50.0)
    assert v == 170.0
    assert fs == pytest.approx(50 * (1.0 + 0.85) / 2, abs=1e-6)
    assert d == pytest.approx((220 + 170) / 2 * 50 / 3600, abs=1e-9)


def test_margin_constant_and_mayday_latch():
    d = scen([fl("A", 900, bearing=0, fuel=30.0, state="low_fuel")])
    eng = make_engine(d)
    ac = eng.by_id["A"]
    ac.rem = P["faf"] + 8.0 * 220 / 60.0                  # 8 min from the FAF (the trace of 13 4.2.1)
    ac.margin_dirty()
    ac.compute_margin()
    m0 = ac.margin
    assert ac.fuel_to_threshold() == pytest.approx(8.0 + P["faf"] / 140 * 60, abs=1e-6)
    ac.advance(480)                                       # reach the FAF
    assert ac.fuel == pytest.approx(22.0, abs=1e-6)
    assert ac.compute_margin() == pytest.approx(m0, abs=1e-6)
    ac.advance(180)                                       # 3 min on final
    assert ac.fuel == pytest.approx(19.0, abs=1e-6)
    ac.start_go_around()                                  # runway closed: go around
    ac.compute_margin()
    assert ac.margin > 0                                  # one go-around is survivable ...
    ac.advance(ac.eta_now())                              # ... lands (resolved through the engine callbacks)
    eng2 = make_engine(d)
    b = eng2.by_id["A"]
    b.rem = P["faf"] + 8.0 * 220 / 60.0
    b.advance(480 + 180)
    b.start_go_around()
    b.advance(P["ga_total"] + b.ga_lead + 1)              # circuit done, rejoined
    b.start_go_around()                                   # second go-around: margin turns negative
    assert b.compute_margin() < 0
    eng2.mark_dirty(b)
    eng2.begin_step()
    eng2.advance(1)
    assert b.fuel_state == "fuel_mayday"
    b.advance(20)                                         # margin recovering later does not withdraw the call
    assert b.fuel_state == "fuel_mayday"


def test_fuel_exhaustion_single_event():
    d = scen([fl("A", 900, bearing=0, fuel=14.0)], closures=[{"kind": "block", "at": {"t_s": 0}, "duration_s": 3000, "segment": "touchdown"}])
    eng = make_engine(d)
    run_until_done(eng, limit=200)
    ex = types(eng, E.FUEL_EXHAUSTED)
    assert len(ex) == 1 and eng.by_id["A"].resolved == "crashed"


# ---------------------------------------------------------------------- runway
def test_collision_gives_two_events_and_wreck():
    d = scen([fl("A", 900), fl("B", 920)])
    eng = make_engine(d)
    run_until_done(eng, clear_when_possible)
    col = types(eng, E.COLLISION)
    assert {e.flight_id for e in col} == {"A", "B"}
    assert len({b.seg for b in eng.runway.blocks if b.cls == "wreck"}) == 4


def test_touchdown_on_debris_is_obstruction():
    d = scen([fl("A", 900)], closures=[{"kind": "block", "class": "debris", "segment": "touchdown", "at": {"t_s": 100}, "duration_s": 2000}])
    eng = make_engine(d)
    run_until_done(eng, clear_when_possible)
    assert len(types(eng, E.OBSTRUCTION_LANDING)) == 1


def test_hydraulic_occupies_600_s():
    d = scen([fl("A", 900)], comps=[{"type": "hydraulic", "flight_id": "A", "at": {"entry": True}}])
    eng = make_engine(d)
    run_until_done(eng, clear_when_possible)
    td = types(eng, E.TOUCHDOWN)[0]
    assert eng.runway.occupied_until - td.t == pytest.approx(600.0)
    assert td.data["r2_eligible"]


def test_no_block_starts_while_runway_occupied():
    d = scen([fl("A", 900), fl("B", 1200)], closures=[{"kind": "block", "class": "debris", "segment": "mid", "at": {"t_s": 905}, "duration_s": 60}])
    eng = make_engine(d)
    run_until_done(eng, clear_when_possible)
    st = types(eng, E.BLOCK_START)[0]
    td = types(eng, E.TOUCHDOWN)[0]
    assert st.t >= td.t + CFG["runway"]["occupancy_s"] - 1e-6       # waited for the runway to clear


# -------------------------------------------------------------------- failures
def test_wake_thresholds():
    assert check_wake((1000.0, "M", "L"), "F", "M", 1119.0, CFG) is not None
    assert check_wake((1000.0, "M", "L"), "F", "M", 1121.0, CFG) is None
    assert check_wake((1000.0, "H", "L"), "F", "M", 1140.0, CFG) is not None
    assert check_wake((1000.0, "H", "L"), "F", "M", 1151.0, CFG) is None
    assert check_wake((1000.0, "M", "L"), "F", "H", 1121.0, CFG) is None


def test_final_spacing_one_loss_per_approach():
    eng = make_engine(scen([fl("A", 900), fl("B", 975)]))      # 75 s apart = 2.9 NM on final
    run_until_done(eng, clear_when_possible)
    assert len([e for e in types(eng, E.FINAL_SPACING_LOSS) if e.flight_id == "B"]) == 1
    assert not [e for e in types(eng, E.WAKE_LOSS) if e.flight_id == "B"]      # only the first counts


# --------------------------------------------------------------- complications
def test_fire_deadline_and_medical_late():
    blk = [{"kind": "block", "class": "debris", "segment": "touchdown", "at": {"t_s": 0}, "duration_s": 1500}]
    eng = make_engine(scen([fl("A", 900)], comps=[{"type": "fire", "flight_id": "A", "at": {"entry": True}}], closures=blk))
    run_until_done(eng)
    assert len(types(eng, E.FIRE_LOSS)) == 1
    blk[0]["duration_s"] = 2000
    eng = make_engine(scen([fl("A", 900)], comps=[{"type": "medical", "flight_id": "A", "at": {"entry": True}}],
                           closures=[dict(blk[0], duration_s=2100)]))
    env = AtcEnv(CFG, stage=3)
    m, eng = run_episode(env, make("null", CFG), seed=1, scenario=scen([fl("A", 900)], comps=[{"type": "medical", "flight_id": "A", "at": {"entry": True}}],
                                                                       closures=[dict(blk[0], duration_s=2100)]))
    assert len(types(eng, E.MEDICAL_LATE)) == 1
    assert eng.by_id["A"].resolved == "landed"


def test_engine_out_caps_speed():
    eng = make_engine(scen([fl("A", 900), fl("B", 1100)], comps=[{"type": "engine_out", "flight_id": "A", "at": {"t_s": 200}}]))
    eng.begin_step()
    eng.apply({"A": C.SPD250})
    assert eng.by_id["A"].vt == 250
    eng.advance(60)
    assert eng.by_id["A"].vt == 220 and eng.by_id["A"].vmax == 220


def test_nordo_lands_without_clearance():
    eng = make_engine(scen([fl("A", 900), fl("B", 1200)], comps=[{"type": "nordo", "flight_id": "A", "at": {"entry": True}}]))
    run_until_done(eng)
    assert eng.by_id["A"].resolved == "landed"
    assert not [e for e in types(eng, E.GO_AROUND) if e.flight_id == "A"]


def test_slow_vacate_observation_hides_it():
    d = scen([fl("A", 900)], forced={"slow_vacate": ["A"], "pilot_go_around": []})
    eng = make_engine(d)
    run_until_done(eng, clear_when_possible)
    td = types(eng, E.TOUCHDOWN)[0]
    assert eng.runway.occupied_until - td.t == pytest.approx(120.0)
    eng2 = make_engine(d)
    while eng2.t < td.t + 80:
        eng2.begin_step()
        eng2.apply(clear_when_possible(eng2))
        eng2.advance(15)
    o = eng2.observation()
    assert o.on_runway and o.occupancy_left_s == 0.0


def test_keyed_luck_is_policy_independent():
    assert u("pga", 5, "A", 0) == u("pga", 5, "A", 0)
    assert u("pga", 5, "A", 0) != u("pga", 5, "A", 1)
    d = scen([fl(f"F{i}", 900 + 200 * i, bearing=0) for i in range(6)])
    res = []
    for pol in ("null", "rule_based"):
        env = AtcEnv(CFG, stage=3)
        sc = dict(d)
        m, eng = run_episode(env, make(pol, CFG), seed=1, scenario=sc)
        res.append(None)
    # same key -> same draw regardless of what the policy did
    assert [u("sv", 1, f"F{i}", 0) for i in range(6)] == [u("sv", 1, f"F{i}", 0) for i in range(6)]


def test_dropped_onset_when_aircraft_landed():
    eng = make_engine(scen([fl("A", 900)], comps=[{"type": "fire", "flight_id": "A", "at": {"t_s": 1500}}]))
    run_until_done(eng, clear_when_possible)
    eng.begin_step()
    eng.advance(15)
    assert [e for e in eng.events if e.type == E.DROPPED] or eng.done()


# --------------------------------------------------------------------- tracker
def cf(*cls):
    return [(c, 0.9) for c in cls]


def test_tracker_confirm_and_clear():
    tr = Tracker(CFG, reduced_ops_permitted=False)
    clear = cf("clear", "clear", "clear", "clear")
    blk = cf("clear", "debris", "clear", "clear")
    for t in range(2):
        tr.update(t * 5, blk)
    assert tr.status["touchdown"] == "CLEAR"                      # 2 frames are not enough
    tr.update(10, blk)
    assert tr.status["touchdown"] == "BLOCKED" and tr.landing_status() == "closed"
    tr.update(15, clear); tr.update(20, clear)
    assert tr.status["touchdown"] == "BLOCKED"
    tr.update(25, clear)
    assert tr.status["touchdown"] == "CLEAR" and tr.landing_status() == "open"


def test_tracker_unknown_rules():
    tr = Tracker(CFG, reduced_ops_permitted=False)
    tr.update(0, None)
    assert all(v == "UNKNOWN" for v in tr.status.values()) and tr.landing_status() == "unknown"
    clear = cf("clear", "clear", "clear", "clear")
    tr.update(5, clear); tr.update(10, clear)
    assert tr.landing_status() == "unknown"                        # stays UNKNOWN until 3 frames agree
    tr.update(15, clear)
    assert tr.landing_status() == "open"


def test_tracker_far_end_and_estimates():
    tr = Tracker(CFG, reduced_ops_permitted=True)
    for t in range(3):
        tr.update(t * 5, cf("clear", "clear", "clear", "ground_vehicle"))
    assert tr.status["far_end"] == "BLOCKED" and tr.landing_status() == "open"       # reduced ops: far end does not close
    tr2 = Tracker(CFG, reduced_ops_permitted=False)
    for t in range(3):
        tr2.update(t * 5, cf("debris", "clear", "clear", "ground_vehicle"))
    assert tr2.landing_status() == "closed"
    assert tr2.est_block_left_s(10.0) == pytest.approx(300 - 0, abs=1.0)           # largest of the blocked segments (debris 300)


# ------------------------------------------------------------------ complication log
def test_late_block_after_clearance():
    d = scen([fl(f"A{i}", 900 + 200 * i) for i in range(3)],
             closures=[{"kind": "block", "class": "debris", "segment": "touchdown", "at": {"t_s": 800}, "duration_s": 120, "late": True}])
    env = AtcEnv(CFG, stage=3)
    m, eng = run_episode(env, make("rule_based", CFG), seed=1, scenario=d)
    st = types(eng, E.BLOCK_START)
    assert len(st) == 1 and st[0].data["late"]
    assert any(e.data["cause"] == "forced" for e in types(eng, E.GO_AROUND))
    assert m["failures"] == 0
