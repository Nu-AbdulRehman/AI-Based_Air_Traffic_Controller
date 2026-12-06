"""Ground movements in the Godot view (atc/ground.py): sequences instead of objects popping in and out."""
import math
from types import SimpleNamespace

from atc import ground as G


def test_landed_aircraft_rolls_out_then_taxis_to_a_gate_or_takes_off():
    _, gates = G.graph()
    park = G.Landed("DL1", 1000.0, gates[0])
    end_roll = park.pose(1000.0 + park.t_roll - 0.01)
    start_taxi = park.pose(1000.0 + park.t_roll + 0.01)
    assert math.dist((end_roll[0], end_roll[2]), (start_taxi[0], start_taxi[2])) < 2.0      # no jump at the exit
    x, y, z, *_ = park.pose(1e6)
    assert (x, z) == gates[0] and y == 0.0                                                 # parked at its gate for good
    dep = G.Landed("DL2", 1000.0, None)
    assert dep.pose(dep.t_lift + 30)[1] > 100                                              # climbing out from 27R
    assert dep.pose(dep.t_gone) is None


def test_runway_vehicle_drives_in_stays_and_leaves():
    data = SimpleNamespace(wins=[[3, 1200.0, 1500.0, "block", "ground_vehicle"]], td={})
    gr = G.Ground()
    at = lambda t: gr.runway(data, t)          # noqa: E731
    spot = G.spot("far_end:1200.0", "far_end")
    at(0.0)
    m = gr.blocks["far_end:1200.0"]
    assert 1200 - G.LEAD_MAX_S <= m.t_start < 1200
    static, veh, _ = at(1200.0)
    assert (veh[0]["x"], veh[0]["z"]) == spot and static[0]["draw"] is False
    assert at(m.t_start - 1)[1] == [] and at(1600.0)[1] and at(m.outp.t1 + 1)[1] == []


def test_debris_is_dropped_by_a_vehicle_unless_a_landing_just_rolled_over_it():
    wins = [[1, 1200.0, 1500.0, "block", "debris"]]
    alone = G.Ground().runway(SimpleNamespace(wins=wins, td={}), 1199.0)
    assert alone[1] and alone[0] == []                       # the dropping vehicle arrives; no debris yet
    after_landing = G.Ground().runway(SimpleNamespace(wins=wins, td={"DL1": 1100.0}), 1199.0)
    assert after_landing[1] == []
