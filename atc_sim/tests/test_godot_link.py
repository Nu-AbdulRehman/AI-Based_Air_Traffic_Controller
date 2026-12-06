"""Godot link: sim frame -> runway 27L metres, model choice, local clock (atc/godot_link.py)."""
from types import SimpleNamespace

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
