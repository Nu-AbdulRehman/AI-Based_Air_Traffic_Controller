"""Godot link: sim frame -> runway 27L metres, model choice, local clock (atc/godot_link.py)."""
from types import SimpleNamespace

import numpy as np

from atc import godot_link as G


def test_sim_frame_maps_onto_27L():
    # 1 NM down the landing direction is 1,852 m west of the 27L threshold; north stays north (z = -north)
    assert G.to_world(1.0, 0.0, 1000.0) == (-1852.0, 304.8, 0.0)
    x, y, z = G.to_world(-3.0, 0.5, -50.0)
    assert x == 3 * 1852.0 and y == 0.0 and z == 0.5 * 1852.0


def test_model_and_clock():
    assert G.aircraft_type("AA1", "H") == "B777"
    assert G.aircraft_type("AA1", "M") == G.aircraft_type("AA1", "M") in ("A320", "E175")
    src = SimpleNamespace(scenario=SimpleNamespace(info={"day": 20, "start_h": 23.5}), data=SimpleNamespace(out_dir=None))
    clock = G.clock_fn(src)
    assert clock(0) == "2024-12-20 23:30" and clock(3600) == "2024-12-21 00:30"


def test_godot_cnn_source_matches_conditions():
    from atc import config as config_mod
    from atc.sim.camera import make_cv
    cfg = config_mod.load()
    cfg["cv"] = dict(cfg["cv"], cv_source="godot_cnn")
    sc = SimpleNamespace(info={"day": 15, "start_h": 12.0})
    cv = make_cv(cfg, 7, scenario=sc)
    assert cv.condition(0)[0] == "day" and cv.condition(6 * 3600)[0] == "dusk" and cv.condition(10 * 3600)[0] == "night"
    truth = {"threshold": "clear", "touchdown": "debris", "mid": "ground_vehicle", "far_end": "wreck"}
    out = cv.frame(100.0, truth)
    assert len(out) == 4 and all(c in ("clear", "debris", "ground_vehicle", "aircraft") and 0 < p <= 1 for c, p in out)
    assert cv.frame(100.0, truth, bad=True) is None


def test_live_camera_keeps_one_object_per_incident(monkeypatch):
    """godot_cnn_live without Godot: same obstruction -> same key every frame, new one -> new key; wreck is drawn as an
    aircraft; the CNN's 'vehicle' comes back as the tracker's 'ground_vehicle'; live regression matches the stored ETAs."""
    from atc import godot_camera
    from atc.sim.camera import LiveCNNCV
    sent = []
    cam = SimpleNamespace(render=lambda clock, segs, seed: sent.append((clock, segs)) or np.zeros((4, 256, 256, 3), np.uint8),
                          classify=lambda img: [("clear", 0.9), ("vehicle", 0.8), ("debris", 0.7), ("aircraft", 0.6)])
    monkeypatch.setattr(godot_camera, "get", lambda: cam)
    cv = LiveCNNCV({}, 5, SimpleNamespace(info={"day": 20, "start_h": 23.5}))
    truth = {"threshold": "clear", "touchdown": "debris", "mid": "ground_vehicle", "far_end": "wreck"}
    out = cv.frame(0, truth)
    cv.frame(5, truth)
    cv.frame(3600, dict(truth, touchdown="clear"))
    cv.frame(3605, truth)
    assert out == [("clear", 0.9), ("ground_vehicle", 0.8), ("debris", 0.7), ("aircraft", 0.6)]
    assert cv.frame(10, truth, bad=True) is None
    (c0, a), (_, b), (c2, c), (_, d) = sent
    assert c0 == "2024-12-20 23:30" and c2 == "2024-12-21 00:30"
    assert a == b and a[0] == ("", "clear") and a[3][1] == "aircraft" and a[2][1] == "vehicle"
    assert c[1] == ("", "clear") and d[1][0] not in ("", a[1][0]) and d[2] == a[2]
    # Live Demo log: one row per zone per frame, a sample image per true class, saved with the run
    assert len(cv.rows) == 16 and cv.rows[1][2:4] == ("debris", "vehicle") and set(cv.samples) == {"clear", "debris", "vehicle", "aircraft"}
    assert cv.last[2] == ["clear", "debris", "vehicle", "aircraft"]


def test_live_regression_matches_saved_predictions():
    from atc import config as config_mod
    from atc.sim import scenario as S
    fl, info = S.build_traffic(config_mod.load(), 123, dict(extra_low=False, csv_low=True))
    d, _ = S.TrafficDB.get().window(info["airport"], info["day"], 0, 1)
    assert d["feats"] is not None
    row = {str(x): i for i, x in enumerate(d["fid"])}
    origin = info["start_h"] * 3600
    for f in fl:
        i = row[f.flight_id.rstrip("b")]
        assert abs(f.eta_s - (d["eta"][i] - origin)) < 0.01 and abs(f.eta_p90_s - (d["p90"][i] - origin)) < 0.01


def test_hud_log_feed_sends_each_line_once_in_time_order():
    clock = lambda t: f"2024-12-20 00:{int(t) // 60:02d}"          # noqa: E731
    data = SimpleNamespace(instr=[(60.0, "DL1", "DL1, descend", 0, "")], ticker=[(30.0, "DL1 entered the sector", "ok", "DL1")])
    feed = G.Feed()
    first = feed.take(data, 100.0, clock)
    assert [e["kind"] for e in first] == ["event", "instr"] and first[1]["at"] == "00:01"
    assert feed.take(data, 200.0, clock) == [] and feed.episode == 1
    feed.take(SimpleNamespace(instr=[], ticker=[]), 0.0, clock)                     # next episode: Godot clears its logs
    assert feed.episode == 2


def test_hud_speed_command():
    assert G.new_speed({"cmd": "speed", "value": 60}, 30) == 60
    assert G.new_speed({"cmd": "speed", "value": 0}, 30) == 0                       # pause
    assert G.new_speed({"cmd": "speed", "value": 99999}, 30) == G.MAX_SPEED
    assert G.new_speed({"cmd": "speed", "value": -5}, 30) == 0
    assert G.new_speed({"cmd": "speed", "value": "fast"}, 30) == 30                 # bad value: unchanged
    assert G.new_speed({"cmd": "debris"}, 30) == 30                                 # other commands: unchanged
