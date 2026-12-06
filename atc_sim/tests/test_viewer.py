"""Desktop viewer logic (14 section 6): Episode refactor, shared display maths, live and replay sources,
interventions. Pure Python (the Godot window itself is not opened here)."""
import math

import pytest

from atc.controllers import make
from atc.episode import Episode
from atc.rl.env import AtcEnv
from atc.run import run_episode
from atc.view3d import common as CM
from atc.viewer.setup import build_scenario
from atc.viewer.source import LiveSource, ReplaySource
from tests.helpers import CFG

ARGS = dict(policy="rule_based", mode="random", seed=950001)
KEYS = ["landed", "diverted", "crashes", "incidents", "go_arounds", "holds", "delay_mean_min", "steps"]


def _play(src, speed=30.0, fps=60.0, until=None):
    t = src.data.t0
    while not src.data.finished and (until is None or t < until):
        t += speed / fps
        src.advance_to(t)
    return t


# ------------------------------------------------------------------ Episode
def test_episode_matches_run_episode():
    sc, _, _ = build_scenario(ARGS, CFG)
    m_old, _ = run_episode(AtcEnv(CFG, stage=3), make("rule_based", CFG), seed=950001, scenario=sc)
    sc, _, _ = build_scenario(ARGS, CFG)
    ep = Episode(AtcEnv(CFG, stage=3), make("rule_based", CFG), seed=950001, scenario=sc, record=False)
    n = 0
    while not ep.step():
        n += 1
    m_new = ep.metrics()
    assert {k: m_old[k] for k in KEYS} == {k: m_new[k] for k in KEYS}
    assert ep.step() is True               # stepping a finished episode is a no-op


# ------------------------------------------------------------------ shared display maths
def test_warp_true_scale_near_runway_and_compressed_far():
    x, y, h = CM.warp(-1.0, 0.0, 0.0)
    assert (x, y, h) == pytest.approx((-1.0, 0.0, 0.0))
    x, y, _ = CM.warp(-40.0, 0.0)
    assert -12 < x < -5                     # 40 NM is drawn much closer
    x2, _, _ = CM.warp(-20.0, 0.0)
    assert x < x2                           # but order is kept
    _, _, h_near = CM.warp(-1.0, 0.0, 3000)
    _, _, h_far = CM.warp(-30.0, 0.0, 3000)
    assert h_far < h_near                   # altitude shrinks with the distance warp


def test_tags_and_resolution_crash_wins():
    assert CM.tag("final", "none", "low_fuel") == "MIN FUEL"
    assert CM.tag("final", "nordo", "fuel_mayday") == "NORDO MAYDAY"
    assert CM.tag("crashed", "fire", "normal") == "CRASH"
    rows = [(100.0, "TOUCHDOWN", "A", {}), (140.0, "TOUCHDOWN", "B", {}), (140.0, "COLLISION", "B", {}),
            (140.0, "COLLISION", "A", {"role": "leader"})]
    res, td = CM.resolutions(rows)
    assert res["A"] == (140.0, "COLLISION") and td["A"] == 100.0
    assert res["B"] == (140.0, "COLLISION") and td["B"] == 140.0   # landed into an occupied runway
    res2, _ = CM.resolutions([(90.0, "DIVERT", "C", {}), (95.0, "TOUCHDOWN", "C", {})])
    assert res2["C"][1] == "DIVERT"                                 # otherwise the first end event stands


def test_track_interpolation_go_around_jump_and_hold_loop():
    tr = CM.FlightTrack("X")
    tr.append(0, -6.0, 0.0, 3000, 180, 40, "inbound", "none", "normal")
    tr.append(5, -5.75, 0.0, 3000, 180, 40, "inbound", "none", "normal")
    tr.append(10, -9.2, 0.0, 3500, 180, 40, "go_around", "none", "normal")     # simulator teleport
    s = tr.state(2.5)
    assert s.pos[0] == pytest.approx((CM.warp(-6, 0)[0] + CM.warp(-5.75, 0)[0]) / 2, abs=1e-6)
    assert tr.J[1] and not tr.J[0]
    assert tr.state(7.5).opacity < 0.05                                       # faded out mid-jump
    h = CM.FlightTrack("H")
    for t in range(0, 100, 5):
        h.append(t, -8.0, 2.0, 5000, 170, 40, "holding", "none", "normal")
    p = [h.state(t).pos for t in (0.0, 20.0, 45.0)]
    assert p[0][:2] == pytest.approx(CM.warp(-8, 2)[:2])                     # loop starts at the fix
    assert math.dist(p[0][:2], p[1][:2]) > 0.05 and math.dist(p[0][:2], p[2][:2]) > 0.05


def test_landing_roll_and_fade():
    tr = CM.FlightTrack("L")
    tr.append(0, -0.5, 0, 150, 140, 30, "final", "none", "normal")
    tr.append(5, 0.0, 0, 0, 0, 30, "landed", "none", "normal")
    tr.res, tr.td = (5.0, "TOUCHDOWN"), 5.0
    a, b = tr.state(10.0), tr.state(20.0)
    assert a.rolling and b.pos[0] > a.pos[0] > 0 and a.color == "landed"
    assert tr.state(5 + CM.VIEW["FADE_S"] + 1) is None


# ------------------------------------------------------------------ sources
def test_live_source_same_result_as_headless():
    src = LiveSource(ARGS, CFG)
    _play(src)
    sc, _, _ = build_scenario(ARGS, CFG)
    m, _ = run_episode(AtcEnv(CFG, stage=3), make("rule_based", CFG), seed=950001, scenario=sc)
    assert {k: src.data.metrics[k] for k in KEYS} == {k: m[k] for k in KEYS}
    assert len(src.data.res) == len(src.data.flights) == m["n_flights"] if "n_flights" in m else True
    assert src.data.instr and src.data.ticker


def test_live_source_stays_ahead_of_view_clock():
    src = LiveSource(ARGS, CFG)
    t = src.data.t0 + 200
    src.advance_to(t)                        # one frame never runs more than MAX_STEPS_PER_FRAME steps ...
    assert src.engine.t < t
    src.advance_to(t)                        # ... the next frames catch up
    assert src.engine.t >= t                 # data exists for the time being drawn
    for tr in src.data.flights.values():     # live trace is 1 s
        if len(tr) > 3:
            assert tr.t[1] - tr.t[0] == pytest.approx(1.0)
            break


def test_live_run_folder_replays(tmp_path):
    src = LiveSource(ARGS, CFG, out=tmp_path / "run")
    _play(src, speed=120)
    assert (tmp_path / "run" / "trajectories.parquet").exists()
    rep = ReplaySource(tmp_path / "run")
    assert set(rep.data.flights) == set(src.data.flights)
    assert rep.data.metrics["landed"] == src.data.metrics["landed"]


# ------------------------------------------------------------------ interventions
def test_intervention_block_and_emergency_recorded(tmp_path):
    import json
    src = LiveSource(ARGS, CFG, out=tmp_path / "run")
    _play(src, until=src.data.t0 + 600)
    fid = src.airborne_ids()[0]
    assert src.inject_emergency(fid, "fire") is not None
    src.inject_block("touchdown", "debris", 3)
    src.advance_to(src.engine.t + 30)
    types = [e[1] for e in src.data.events]
    assert "BLOCK_START" in types
    assert any(e[1] == "EMERGENCY_ONSET" and e[2] == fid for e in src.data.events)
    src.close()
    cfg = json.loads((tmp_path / "run" / "config.json").read_text())
    assert cfg["_run"]["modified_truth"] is True
    assert [i["what"] for i in cfg["_run"]["interventions"]] == ["fire", "runway_block"]


def test_low_fuel_intervention():
    src = LiveSource(ARGS, CFG)
    _play(src, until=src.data.t0 + 400)
    fid = src.airborne_ids()[0]
    src.inject_emergency(fid, "low_fuel")
    ac = src.engine.by_id[fid]
    assert ac.fuel_state in ("low_fuel", "fuel_mayday") and ac.fuel <= 22.0


def test_loop_source_starts_the_next_episode(tmp_path):
    """Live runs never end: a finished episode is saved to out/ep001 and the next one starts on the next seed."""
    from atc.viewer.source import LoopSource
    src = LoopSource(dict(policy="rule_based", mode="random", seed=950001, n=3), out=tmp_path)
    while not src.data.finished:
        src.advance_to(src.engine.t + 600)
    first = src.data
    src.next_episode()
    assert (tmp_path / "ep001" / "metrics.json").exists()
    assert src.args["seed"] == 950002 and src.data is not first and not src.data.finished
    assert "episode 2" in src.data.title and src.engine.t < first.t_end
    src.close()
    assert (tmp_path / "ep002" / "metrics.json").exists()


def test_live_source_simulates_in_the_background_for_the_godot_window():
    """wait=False returns at once; a worker thread keeps the engine ahead of the view clock."""
    import time
    src = LiveSource(ARGS, CFG)
    t = src.data.t0 + 200
    c0 = time.perf_counter()
    src.advance_to(t, wait=False)
    assert time.perf_counter() - c0 < 0.05
    while src.engine.t < t and time.perf_counter() - c0 < 60:
        time.sleep(0.05)
    with src.data.lock:
        assert src.engine.t >= t and src.data.t_end >= t - 15
    src._stop = True
    src._worker.join()
