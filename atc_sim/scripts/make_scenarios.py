"""Writes config/scenarios/s01 ... s17 (11_acceptance_tests.md section 1).
Run from atc_sim/:  python scripts/make_scenarios.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atc import config
from atc.sim import aircraft as A

cfg = config.load()
A.configure(cfg)
OUT = ROOT / "config" / "scenarios"
OUT.mkdir(parents=True, exist_ok=True)
BEAR = [0, 35, -50, 70, -20, 55, -75, 15, -35, 80, -10, 45]


def flight(name, arr, wc="M", bearing=0, fuel=None, state="normal", eta=None):
    f = {"flight_id": name, "weight_class": wc, "actual_arrival_s": arr, "entry_bearing_deg": bearing,
         "eta_s": arr if eta is None else eta, "fuel_state": state}
    if fuel is not None:
        f["entry_fuel_min"] = fuel
    return f


def seq(prefix, n, start, gap, **kw):
    return [flight(f"{prefix}-{i + 1}", start + gap * i, bearing=BEAR[i % len(BEAR)], **kw) for i in range(n)]


def time_at_nm(arr, bearing, nm, wc="M"):
    """Time when a flight (nominal profile) is `nm` NM from the threshold (pre-FAF)."""
    t1, t2 = A.nominal_times(wc, bearing)
    spawn = round(arr - t1 - t2)
    flown = (A.entry_leg_nm(bearing) + A.P["faf"]) - nm
    return spawn + flown / A.P["nominal"] * 3600.0


def write(name, flights, comps=None, closures=None, forced=None, reduced=False, altn=True, seed=1, cam=7, info=None):
    d = {"name": name, "seed": seed, "camera_seed": cam, "reduced_ops_permitted": reduced, "altn_open": altn,
         "flights": flights, "complications": comps or [], "closures": closures or [],
         "forced": forced or {"slow_vacate": [], "pilot_go_around": []}, "info": info or {}}
    with open(OUT / f"{name}.json", "w") as f:
        json.dump(d, f, indent=1)


write("s01_clear", seq("S1", 8, 900, 180))
write("s02_bunching", seq("S2", 10, 900, 90))
write("s03_touchdown_blocked", seq("S3", 8, 900, 180),
      closures=[{"kind": "block", "class": "debris", "segment": "touchdown", "at": {"t_s": 1200}, "duration_s": 300}])
write("s04_late_block", seq("S4", 8, 900, 180),
      closures=[{"kind": "block", "class": "debris", "segment": "touchdown", "at": {"t_s": 1100}, "duration_s": 180, "late": True}])
for tag, red in (("a_reduced_on", True), ("b_reduced_off", False)):
    write(f"s05{tag}", seq("S5", 8, 900, 180), reduced=red,
          closures=[{"kind": "block", "class": "ground_vehicle", "segment": "far_end", "at": {"t_s": 1200}, "duration_s": 300}])
write("s06_unknown", seq("S6", 8, 900, 180),
      closures=[{"kind": "unknown", "at": {"t_s": 1250}, "duration_s": 120}])
# S7: low-fuel M flight, straight-in; block when the flight is 6 min from the threshold
f7 = [flight("S7-1", 1200, bearing=0, fuel=35, state="low_fuel")] + [flight(f"S7-{i}", 1200 + 150 * (i - 1) + 60, bearing=BEAR[i]) for i in (2, 3)]
write("s07a_lowfuel_block_clears", f7,
      closures=[{"kind": "block", "class": "debris", "segment": "touchdown", "at": {"flight_id": "S7-1", "eta_s": 360}, "duration_s": 270}])
f7b = [dict(f7[0], entry_fuel_min=26)] + f7[1:]
write("s07b_lowfuel_block_long", f7b,
      closures=[{"kind": "block", "class": "debris", "segment": "touchdown", "at": {"flight_id": "S7-1", "eta_s": 360}, "duration_s": 780}])
f8 = seq("S8", 6, 900, 180)
f8[1]["actual_arrival_s"] = f8[0]["actual_arrival_s"] + 130
f8[1]["eta_s"] = f8[1]["actual_arrival_s"]
f8[2]["actual_arrival_s"] = 1300; f8[2]["eta_s"] = 1300
write("s08_slow_vacate", f8, forced={"slow_vacate": ["S8-1"], "pilot_go_around": []})
f9 = seq("S9", 8, 900, 170)
for i in (1, 3, 4, 6):
    f9[i]["eta_s"] = f9[i]["actual_arrival_s"] + (600 if i % 2 else -540)
write("s09_prediction_error", f9)
f10 = seq("S10", 8, 900, 150)
write("s10_engine_failure", f10, comps=[{"type": "engine_out", "flight_id": "S10-2", "at": {"flight_id": "S10-2", "nm": 25}}])
f11 = seq("S11", 10, 900, 144)
write("s11_fire_clear", f11, comps=[{"type": "fire", "flight_id": "S11-5", "at": {"flight_id": "S11-5", "nm": 30}}])
f12 = seq("S12", 6, 900, 200)
onset = time_at_nm(f12[2]["actual_arrival_s"], f12[2]["entry_bearing_deg"], 30)
write("s12_fire_long_block", f12, comps=[{"type": "fire", "flight_id": "S12-3", "at": {"flight_id": "S12-3", "nm": 30}}],
      closures=[{"kind": "block", "class": "debris", "segment": "touchdown", "at": {"t_s": round(onset + 60)}, "duration_s": 1200}])
f13 = seq("S13", 10, 900, 90)
write("s13_medical_bunching", f13, comps=[{"type": "medical", "flight_id": "S13-5", "at": {"entry": True}}])
f14 = [flight("S14-0", 1200, bearing=0), flight("S14-1", 1260, bearing=40), flight("S14-2", 1380, bearing=-40), flight("S14-3", 1500, bearing=60)]
write("s14_hydraulic_followers", f14, comps=[{"type": "hydraulic", "flight_id": "S14-0", "at": {"entry": True}}])
f15 = seq("S15", 8, 900, 160)
write("s15_nordo", f15, comps=[{"type": "nordo", "flight_id": "S15-4", "at": {"entry": True}}])
f16 = seq("S16", 8, 900, 150)
write("s16_two_emergencies", f16, comps=[{"type": "fire", "flight_id": "S16-4", "at": {"flight_id": "S16-4", "nm": 30}},
                                         {"type": "medical", "flight_id": "S16-5", "at": {"flight_id": "S16-4", "nm": 24}}])
f17 = seq("S17", 6, 900, 200)
write("s17_bird_strike", f17, comps=[{"type": "engine_out", "flight_id": "S17-3", "at": {"flight_id": "S17-3", "nm": 5}}],
      closures=[{"kind": "block", "class": "debris", "segment": "touchdown", "at": {"flight_id": "S17-3", "nm": 5}, "duration_s": 300}],
      info={"note": "emulates C16: engine failure and debris at the same moment (C16 itself is not built)"})
print("wrote", len(list(OUT.glob('*.json'))), "scenario files")
