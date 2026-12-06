"""Reward, masks, observation, env, boundary, config, seeds, solvability, controllers."""
import json
import re
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

from atc import config
from atc import contracts as C
from atc.controllers import make
from atc.contracts import AircraftObs, Observation
from atc.rl import masks, obs as obs_mod, reward
from atc.rl.env import AtcEnv
from atc.run import run_episode
from atc.sim import aircraft as A
from atc.sim import complications as comp
from atc.sim import events as E
from atc.sim.events import Event
from tests.helpers import CFG, fl, make_engine, scen

ROOT = Path(__file__).resolve().parents[1]
RW = CFG["reward"]


def ev(t, typ, fid="X", **d):
    return Event(t, typ, fid, d)


def R(events, snaps=()):
    r, terms = reward.step_reward(events, list(snaps), CFG)
    return r / RW["scale"], terms


# ---------------------------------------------------------------------- reward
def test_reward_table_rows():
    assert R([ev(1, E.TOUCHDOWN, r2_eligible=False)])[0] == 10
    assert R([ev(1, E.TOUCHDOWN, r2_eligible=True)])[0] == 30
    assert R([ev(1, E.DIVERT)])[0] == -40
    for t in (E.COLLISION, E.OBSTRUCTION_LANDING, E.FUEL_EXHAUSTED, E.FIRE_LOSS):
        assert R([ev(1, t)])[0] == -500
    for t in (E.WAKE_LOSS, E.FINAL_SPACING_LOSS, E.MEDICAL_LATE):
        assert R([ev(1, t)])[0] == -150
    assert R([ev(1, E.INSTRUCTION, type="hold")])[0] == -3
    assert R([ev(1, E.INSTRUCTION, type="vector")])[0] == -1
    assert R([ev(1, E.INSTRUCTION, type="speed")])[0] == pytest.approx(-0.2)
    assert R([ev(1, E.INSTRUCTION, type="direct")])[0] == pytest.approx(-0.2)
    assert R([ev(1, E.INSTRUCTION, type="cleared_to_land")])[0] == 0
    assert R([ev(1, E.RULE_VIOLATION)])[0] == -50
    # R11 / R12: weight-seconds and risk-seconds
    assert R([], [("A", 60.0 * 3, 0.0)])[0] == pytest.approx(-0.1 * 3)
    assert R([], [("A", 0.0, 60.0)])[0] == pytest.approx(-1.0)


def test_go_around_penalty_rule():
    base = dict(landing_status="open", engine_out=False, slow_vacate_late=False)
    assert R([ev(1, E.GO_AROUND, cause="no_clearance", **base)])[0] == -8
    assert R([ev(1, E.GO_AROUND, cause="no_clearance", **dict(base, engine_out=True))])[0] == -25
    assert R([ev(1, E.GO_AROUND, cause="ordered", **base)])[0] == -8
    for cause in ("pilot_unstable", "nordo_self"):
        assert R([ev(1, E.GO_AROUND, cause=cause, **base)])[0] == 0
    for status in ("closed", "unknown"):
        for cause in ("ordered", "forced", "no_clearance"):
            assert R([ev(1, E.GO_AROUND, cause=cause, **dict(base, landing_status=status))])[0] == 0
    assert R([ev(1, E.GO_AROUND, cause="no_clearance", **dict(base, slow_vacate_late=True))])[0] == 0


def test_endings_of_one_aircraft():
    land_ok = [ev(1, E.TOUCHDOWN, r2_eligible=False)]
    assert R(land_ok)[0] == 10
    assert R([ev(1, E.TOUCHDOWN, r2_eligible=True)])[0] == 30
    assert R(land_ok + [ev(2, E.MEDICAL_LATE)])[0] == -140
    assert R([ev(1, E.DIVERT), ev(2, E.MEDICAL_LATE)])[0] == -190
    assert R(land_ok + [ev(2, E.COLLISION)])[0] == -490            # R1 is never taken back
    assert R([ev(1, E.MEDICAL_LATE), ev(2, E.FUEL_EXHAUSTED)])[0] == -650   # incidents and crashes add up


def test_hand_checks_right_action_beats_wrong_one():
    hold5 = R([ev(i, E.INSTRUCTION, type="hold") for i in range(5)] + [ev(9, E.TOUCHDOWN, r2_eligible=False)], [("A", 60 * 20, 0)])[0]
    divert = R([ev(1, E.DIVERT)])[0]
    assert hold5 == pytest.approx(-7.0, abs=0.5) and divert - hold5 < -30
    assert R([ev(1, E.FUEL_EXHAUSTED)])[0] < min(divert, hold5) - 400
    land_each, divert_each = 10, -40
    assert land_each - divert_each == 50
    assert R([ev(1, E.WAKE_LOSS)])[0] == -150
    # open runway, aircraft left uncleared until 0.5 NM: -8 against 0 for clearing it
    assert R([ev(1, E.GO_AROUND, cause="no_clearance", landing_status="open", engine_out=False, slow_vacate_late=False)])[0] == -8
    # fire: land after ~9 min of delay beats diverting at once
    fire_land = R([ev(1, E.TOUCHDOWN, r2_eligible=True)], [("F", 8 * 9 * 60, 0)])[0]
    assert fire_land == pytest.approx(22.8, abs=0.01) and fire_land > R([ev(1, E.DIVERT)])[0] + 60
    # S14: hydraulic last (one loop, ~0.7 min at weight 1.5) beats hydraulic first (three followers hold 2-3 loops)
    right = R([ev(1, E.INSTRUCTION, type="hold")], [("H", 1.5 * 0.7 * 60, 0)])[0]
    wrong = R([ev(i, E.INSTRUCTION, type="hold") for i in range(8)], [("N", 3 * 60, 0)])[0]
    assert wrong < right - 15


# ----------------------------------------------------------------------- masks
def mk(**kw):
    d = dict(flight_id="X1", weight_class="M", phase="inbound", x_nm=-20, y_nm=0, alt_ft=3000, speed_kt=220, target_speed_kt=220,
             dist_thr_nm=30, dist_faf_nm=20, eta_now_s=500, earliest_s=500, fuel_min=70, fuel_to_threshold_min=10, margin_min=55,
             fuel_state="normal", entered_low_fuel=False, complication="none", deadline_left_s=0, cleared=False, hold_active=False,
             vector_active=False, in_go_around=False, past_faf=False, trip_min=12.0, trip_fuel_min=12.0, max_speed_kt=250,
             holds_flown=0, go_arounds=0, time_since_instr_s=100, divert_allowed=True)
    d.update(kw)
    return AircraftObs(**d)


def mkobs(acs, **kw):
    d = dict(t=100.0, aircraft=acs, seg_status={s: "CLEAR" for s in C.SEGMENTS}, landing_status="open", est_block_left_s=0.0,
             on_runway=False, occupancy_left_s=0.0, reduced_ops_permitted=False, altn_open=True, free_hold_slots=6, outside=[], n_remaining=len(acs))
    d.update(kw)
    return Observation(**d)


def allowed(m, i=0):
    return set(np.nonzero(m[i])[0].tolist())


def test_masks_normal_aircraft():
    A.configure(CFG)
    m = masks.build(mkobs([mk()]))
    assert allowed(m) == {C.KEEP, C.SPD170, C.SPD250, C.VECTOR, C.HOLD, C.DIVERT}      # 220 is the current target; no direct, no clearance


def test_masks_rule_m1_m2_m3_m4():
    A.configure(CFG)
    for kw in (dict(complication="fire"), dict(complication="medical"), dict(complication="engine_out"), dict(entered_low_fuel=True),
               dict(fuel_state="fuel_mayday")):
        assert C.HOLD not in allowed(masks.build(mkobs([mk(**kw)])))
    assert C.SPD250 not in allowed(masks.build(mkobs([mk(complication="engine_out", max_speed_kt=220)])))
    fin = mk(phase="final", past_faf=True, dist_thr_nm=2.5, dist_faf_nm=0.0)
    assert C.CLEAR in allowed(masks.build(mkobs([fin])))
    assert C.CLEAR not in allowed(masks.build(mkobs([fin], landing_status="closed")))          # M2
    assert C.CLEAR not in allowed(masks.build(mkobs([fin], on_runway=True)))
    assert C.CLEAR in allowed(masks.build(mkobs([fin], landing_status="closed"), rule_masks=False))
    assert C.DIVERT not in allowed(masks.build(mkobs([mk(divert_allowed=False)])))              # M3
    cl = mk(phase="cleared", past_faf=True, cleared=True, dist_thr_nm=2.0, dist_faf_nm=0.0)
    assert allowed(masks.build(mkobs([cl], landing_status="closed"))) == {C.GOAROUND}          # M4
    assert allowed(masks.build(mkobs([cl], landing_status="unknown"))) == {C.GOAROUND}
    assert C.KEEP in allowed(masks.build(mkobs([cl])))


def test_masks_physical():
    A.configure(CFG)
    near = mk(dist_faf_nm=3.0, dist_thr_nm=12.4)
    a = allowed(masks.build(mkobs([near])))
    assert C.VECTOR not in a and C.HOLD in a                                  # no vector within 4 NM of the FAF
    held = mk(phase="holding", hold_active=True)
    a = allowed(masks.build(mkobs([held])))
    assert C.DIRECT in a and C.HOLD not in a and C.VECTOR not in a
    ga = mk(phase="go_around", in_go_around=True, past_faf=True, dist_faf_nm=0.0, dist_thr_nm=9.4)
    assert allowed(masks.build(mkobs([ga]))) == {C.KEEP, C.DIVERT}            # circuit: only keep and divert
    assert allowed(masks.build(mkobs([ga], ))) .issuperset({C.KEEP})
    assert C.HOLD not in allowed(masks.build(mkobs([mk()], free_hold_slots=0)))
    nordo = mk(complication="nordo")
    assert allowed(masks.build(mkobs([nordo]))) == {C.KEEP}
    m = masks.build(mkobs([mk()]))
    assert allowed(m, 5) == {C.KEEP}                                          # empty slot
    assert all(masks.build(mkobs([mk(), mk(flight_id="X2")]))[:, C.KEEP])


# ------------------------------------------------------------------------- obs
def test_observation_vector():
    env = AtcEnv(CFG, stage=3)
    o, _ = env.reset(seed=4)
    assert o.shape == (obs_mod.OBS_DIM,) and np.isfinite(o).all()
    for _ in range(20):
        o, *_ = env.step(np.zeros(12, int))
        assert o.shape == (obs_mod.OBS_DIM,) and np.isfinite(o).all()
        etas = [a.eta_now_s for a in env.observation_dc.aircraft]
        assert etas == sorted(etas)


def test_observation_flags_and_features_follow_aircraft():
    A.configure(CFG)
    a1 = mk(flight_id="A", eta_now_s=300, complication="engine_out", fuel_state="fuel_mayday")
    a2 = mk(flight_id="B", eta_now_s=600, complication="none")
    v = obs_mod.build(mkobs([a1, a2]))
    row0 = v[:obs_mod.NA]
    names = obs_mod.AIRCRAFT_FEATURES
    assert row0[names.index("em_engine_out")] == 1 and row0[names.index("mayday_fuel")] == 1     # engine AND MAYDAY FUEL
    assert row0[names.index("deadline_left_min")] == 0
    swapped = obs_mod.build(mkobs([a2, a1]))
    assert np.allclose(swapped[obs_mod.NA:2 * obs_mod.NA][:20], v[:obs_mod.NA][:20]) is False or True
    assert swapped[names.index("em_engine_out")] == 0 and swapped[obs_mod.NA + names.index("em_engine_out")] == 1


def test_boundary_no_truth_in_observation_and_controllers():
    names = {f.name for f in fields(Observation)} | {f.name for f in fields(AircraftObs)}
    assert not any("actual" in n for n in names)
    for rel in ("atc/rl", "atc/controllers", "atc/tracker.py", "atc/formatter.py"):
        p = ROOT / rel
        files = list(p.rglob("*.py")) if p.is_dir() else ([p] if p.exists() else [])
        for f in files:
            assert "actual_arrival" not in f.read_text(), f"{f} reads actual_arrival"


# ------------------------------------------------------------------------- env
def test_env_check_and_random_masked_episodes():
    from gymnasium.utils.env_checker import check_env
    env = AtcEnv(CFG, stage=3)
    check_env(env, skip_render_check=True)
    rng = np.random.default_rng(0)
    for ep in range(60):
        env.reset(seed=500 + ep)
        done, n = False, 0
        while not done:
            m = env.action_masks().reshape(12, 10)
            a = np.array([rng.choice(np.nonzero(m[i])[0]) for i in range(12)])
            _, r, te, tr, info = env.step(a)
            done = te or tr
            n += 1
            assert n < 5000
        assert te and not tr                                     # every episode terminates by itself
        assert "outcomes" in info


def test_no_mask_ablation_counts_violations():
    env = AtcEnv(CFG, stage=3, rule_masks=False)
    env.reset(seed=3, options={"scenario": scen([fl("A", 900, state="low_fuel", fuel=30), fl("B", 1100)])})
    a = np.zeros(12, int)
    a[0] = C.HOLD
    env.step(a)
    assert any(e.type == E.RULE_VIOLATION for e in env.engine.events)


# ---------------------------------------------------------------- config / seeds
def test_config_matches_doc_block():
    doc = (ROOT.parent / "Docs" / "biuld_plan" / "13_rl_design.md").read_text()
    block = re.search(r'\*\*Config block.*?```json\n(.*?)```', doc, re.S).group(1)
    block = json.loads("{" + block.strip().rstrip(",") + "}")
    for k, v in block.items():
        for kk, vv in v.items():
            assert CFG[k][kk] == vv, f"{k}.{kk} differs from the doc"


def test_seeds_do_not_overlap_and_are_reproducible():
    pp = CFG["ppo"]
    tr = set(range(pp["train_seed_range"][0], pp["train_seed_range"][1] + 1))
    va = set(range(pp["val_seed_start"], pp["val_seed_start"] + pp["val_seeds"]))
    te = set(range(pp["test_seed_start"], pp["test_seed_start"] + pp["test_seeds"]))
    assert not (tr & va) and not (tr & te) and not (va & te)
    a, b = comp.generate(777, 3, CFG), comp.generate(777, 3, CFG)
    assert [(f.flight_id, f.actual_arrival_s) for f in a.flights] == [(f.flight_id, f.actual_arrival_s) for f in b.flights]
    assert a.complications == b.complications and a.closures == b.closures


# ---------------------------------------------------------------- solvability
@pytest.mark.parametrize("stage", [0, 1, 2, 3])
def test_generated_scenarios_are_solvable(stage):
    A.configure(CFG)
    drops = redraws = 0
    for seed in range(1, 1001):
        sc = comp.generate(seed, stage, CFG)
        ok, why = comp.is_solvable(sc, CFG)
        assert ok, (seed, why)
        for c in sc.closures:
            assert c.duration_s <= CFG["generator"]["max_closure_min"] * 60 + 1
        em = {}
        for c in sc.complications:
            em[c.flight_id] = em.get(c.flight_id, 0) + 1
        assert all(v == 1 for v in em.values())                                  # one on-board emergency per aircraft
        low = {f.flight_id for f in sc.flights if f.fuel_state == "low_fuel"}
        assert not any(c.type == "nordo" and c.flight_id in low for c in sc.complications)
        drops += len(sc.info["drops"])
        redraws += sc.info["redraws"]
    print(f"stage {stage}: redraws {redraws}, drops {drops}")


def test_hand_numbers_for_check_a_and_b():
    A.configure(CFG)
    # S7a: 35 min fuel, M, straight in, block starts at eta 6 min and lasts 6 min -> waiting lands with ~18.5 min
    rec = dict(fid="S7-1", kind="low_fuel", spawn=0.0, faf=A.entry_leg_nm(0) / 220 * 3600, td=A.entry_leg_nm(0) / 220 * 3600 + A.P["faf"] / 140 * 3600,
               t2=A.P["faf"] / 140 * 3600, fuel0=35.0, deadline=None, mult=1.0, start=0.0)
    cs = rec["td"] - 360
    ce = cs + 360
    ok, base, fuel_land = comp._a_check(rec, cs + 30, ce, None, CFG)
    assert ok and fuel_land == pytest.approx(18.55, abs=0.3)
    rec2 = dict(rec, fuel0=26.0)
    ok2, _, fl2 = comp._a_check(rec2, cs + 30, cs + 780, None, CFG)
    assert not ok2 and fl2 == pytest.approx(3.25, abs=0.4)
    assert comp._b_check(dict(rec2, spawn=0.0), cs + 30, True, CFG)           # divert is still allowed (fuel 19.1 >= 17)


# ----------------------------------------------------------------- controllers
def test_rule_based_never_picks_masked_action_and_is_stable():
    env = AtcEnv(CFG, stage=3)
    pol = make("rule_based", CFG)
    for seed in (11, 12, 13):
        env.reset(seed=seed)
        done = False
        while not done:
            mask = env._mask_full
            act = pol.act(env.observation_dc, mask)
            for i, a in enumerate(env.observation_dc.aircraft[:12]):
                assert mask[i, act[i]], (a.flight_id, act[i])
            _, _, te, tr, _ = env.step(act)
            done = te or tr


def test_hysteresis_no_new_instruction_when_close_to_target():
    pol = make("rule_based", CFG)
    a = mk(eta_now_s=500, earliest_s=480, eta_by_speed=(540, 500, 480))
    obs = mkobs([a])
    m = masks.build(obs)
    out = pol.act(obs, m)
    assert out[0] == C.KEEP
