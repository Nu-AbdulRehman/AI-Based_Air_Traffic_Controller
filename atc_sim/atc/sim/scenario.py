"""Scenario building (08 section 2): fixed scenario files and generated traffic."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..contracts import Closure, Complication, FlightSpec, Scenario
from ..regression import FEATS, Predictor
from . import aircraft as A

ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------- shifting
def shift_scenario(sc, delta):
    for f in sc.flights:
        f.actual_arrival_s += delta
        f.scheduled_s += delta
        f.eta_s += delta
        f.eta_p10_s += delta
        f.eta_p90_s += delta
        if f.spawn_s is not None:
            f.spawn_s += delta
    for c in sc.complications:
        if "t_s" in c.at:
            c.at["t_s"] += delta
    for c in sc.closures:
        if "t_s" in c.at:
            c.at["t_s"] += delta
    return sc


def finalize(sc, cfg):
    """Back-solve spawn times (08 section 3): spawn = actual_arrival - nominal time."""
    if not A.P:
        A.configure(cfg)
    tick = float(cfg["sim"]["tick_s"])
    todo = [f for f in sc.flights if f.spawn_s is None]
    if not todo:
        return sc
    for f in todo:
        t1, t2 = A.nominal_times(f.weight_class, f.entry_bearing_deg)
        f.spawn_s = round((f.actual_arrival_s - t1 - t2) / tick) * tick
    mn = min(f.spawn_s for f in sc.flights)
    if mn < -1e-9:
        shift_scenario(sc, -mn)
    return sc


def nominal_record(f):
    """Nominal (no-instruction) times of a flight."""
    t1, t2 = A.nominal_times(f.weight_class, f.entry_bearing_deg)
    return dict(spawn=f.spawn_s, faf=f.spawn_s + t1, td=f.spawn_s + t1 + t2, t2=t2)


# ------------------------------------------------------------------ traffic db
class TrafficDB:
    """Arrivals from data/arrivals_dec.parquet, indexed by airport and day."""
    _cache = {}

    def __init__(self, path=None):
        path = Path(path) if path else ROOT / "data" / "arrivals_dec.parquet"
        df = pd.read_parquet(path)
        df = df.sort_values("actual_arrival")
        self.days = {}
        t0 = pd.Timestamp("2024-12-01")
        for (dest, day), g in df.groupby([df["Dest"], df["actual_arrival"].dt.normalize()]):
            base = day
            def sec(col):
                return (g[col] - base).dt.total_seconds().to_numpy()
            self.days[(dest, int((day - t0).days) + 1)] = dict(
                actual=sec("actual_arrival"), sched=sec("scheduled_arrival"), eta=sec("predicted_arrival"),
                p10=sec("eta_p10"), p90=sec("eta_p90"), wclass=g["weight_class"].to_numpy(),
                prio=g["priority"].to_numpy(), fid=g["flight_id"].to_numpy(),
                feats=g.reindex(columns=FEATS) if FEATS[0] in g else None)
        self.airports = sorted({k[0] for k in self.days})

    @classmethod
    def get(cls, path=None):
        key = str(path)
        if key not in cls._cache:
            cls._cache[key] = cls(path)
        return cls._cache[key]

    def window(self, airport, day, start_s, end_s):
        d = self.days.get((airport, day))
        if d is None:
            return None, np.array([], dtype=int)
        idx = np.nonzero((d["actual"] >= start_s) & (d["actual"] < end_s))[0]
        return d, idx


_predictor = None


def live_eta(d, pick):
    """{row: (eta, p10, p90) in day seconds} from the regression model (atc/regression.py), run on the picked flights'
    inputs (BTS schedule, departure delay, weather). None when the traffic table has no model inputs."""
    global _predictor
    if d is None or d.get("feats") is None or not len(pick):
        return None
    if _predictor is None:
        _predictor = Predictor(device="cpu")             # a dozen rows: the GPU start-up costs more than it saves
    p10, p50, p90 = _predictor.predict(d["feats"].iloc[pick])
    return {i: (d["sched"][i] + 60 * b, d["sched"][i] + 60 * a, d["sched"][i] + 60 * c) for i, a, b, c in zip(pick, p10, p50, p90)}


def make_flight(d, i, origin_s, rng, cfg, low_fuel):
    wc = str(d["wclass"][i])
    fuel_cfg = cfg["fuel"]
    lo, hi = fuel_cfg["entry_low_fuel_min"] if low_fuel else fuel_cfg["entry_normal_min"]
    return FlightSpec(
        flight_id=str(d["fid"][i]), weight_class="H" if wc in ("H", "J") else "M",
        actual_arrival_s=float(d["actual"][i] - origin_s), scheduled_s=float(d["sched"][i] - origin_s),
        eta_s=float(d["eta"][i] - origin_s), eta_p10_s=float(d["p10"][i] - origin_s), eta_p90_s=float(d["p90"][i] - origin_s),
        entry_bearing_deg=float(rng.uniform(-cfg["scenario"]["entry_sector_deg"], cfg["scenario"]["entry_sector_deg"])),
        entry_fuel_min=float(rng.uniform(lo, hi)), fuel_state="low_fuel" if low_fuel else "normal",
        csv_low_fuel=str(d["prio"][i]) == "low_fuel")


def build_traffic(cfg, seed, stage_cfg, airport=None, day=None, start_h=None, n=None, density=None, db=None):
    """Draws a traffic mix (D15). Returns (flights, info)."""
    db = db or TrafficDB.get()
    sc_cfg = cfg["scenario"]
    rng = np.random.default_rng(seed)
    fixed = dict(airport=airport, day=day, start_h=start_h, n=n, density=density)
    for _day_try in range(50):
        ap = airport or sc_cfg["airports"][int(rng.integers(len(sc_cfg["airports"])))]
        dy = day or int(rng.integers(1, 32))
        nn = n or int(rng.integers(sc_cfg["n_range"][0], sc_cfg["n_range"][1] + 1))
        dens = density or float(rng.uniform(*sc_cfg["density_range"]))
        window_s = nn / dens * 3600.0
        for _try in range(sc_cfg["redraw_tries"]):
            sh = start_h if start_h is not None else float(rng.uniform(*sc_cfg["window_start_hours"]))
            d, idx = db.window(ap, dy, sh * 3600.0, sh * 3600.0 + window_s)
            if len(idx) >= nn:
                break
            if start_h is not None:
                break
        else:
            idx = idx if d is not None else np.array([], dtype=int)
        use_n = min(nn, len(idx))
        if len(idx) >= nn or (use_n >= sc_cfg["min_flights"]) or (fixed["start_h"] is not None and use_n >= 1):
            break
    pick = np.sort(rng.choice(idx, size=use_n, replace=False)) if use_n else idx
    live = live_eta(d, pick)
    origin = sh * 3600.0
    low_extra = stage_cfg["extra_low"]
    flights, seen = [], set()
    for i in pick:
        lf = (stage_cfg["csv_low"] and str(d["prio"][i]) == "low_fuel")
        if low_extra and not lf and rng.random() < cfg["generator"]["low_fuel_extra_p"]:
            lf = True
        f = make_flight(d, i, origin, rng, cfg, lf)
        if live is not None:                 # regression module run now, on this flight's inputs
            f.eta_s, f.eta_p10_s, f.eta_p90_s = (float(v) - origin for v in live[i])
        if f.flight_id in seen:
            f.flight_id += "b"
        seen.add(f.flight_id)
        flights.append(f)
    info = dict(airport=ap, day=dy, start_h=sh, n=use_n, n_asked=nn, density=dens)
    return flights, info


# ---------------------------------------------------------------- scenario files
def load_scenario(path_or_dict, cfg):
    d = path_or_dict
    if not isinstance(d, dict):
        with open(d) as f:
            d = json.load(f)
    rng = np.random.default_rng(d.get("seed", 0))
    sc = Scenario(name=d.get("name", "scenario"), seed=int(d.get("seed", 0)), camera_seed=int(d.get("camera_seed", 0)),
                  reduced_ops_permitted=bool(d.get("reduced_ops_permitted", False)), altn_open=bool(d.get("altn_open", True)),
                  stage=3)
    fuel_cfg = cfg["fuel"]
    for fd in d["flights"]:
        st = fd.get("fuel_state", "normal")
        lo, hi = fuel_cfg["entry_low_fuel_min"] if st == "low_fuel" else fuel_cfg["entry_normal_min"]
        act = float(fd["actual_arrival_s"])
        eta = float(fd.get("eta_s", act))
        f = FlightSpec(
            flight_id=fd["flight_id"], weight_class=fd.get("weight_class", "M"), actual_arrival_s=act,
            scheduled_s=float(fd.get("scheduled_s", eta)), eta_s=eta,
            eta_p10_s=float(fd.get("eta_p10_s", eta - 120)), eta_p90_s=float(fd.get("eta_p90_s", eta + 120)),
            entry_bearing_deg=float(fd.get("entry_bearing_deg", rng.uniform(-90, 90))),
            entry_fuel_min=float(fd.get("entry_fuel_min", rng.uniform(lo, hi))), fuel_state=st)
        sc.flights.append(f)
    for c in d.get("complications", []):
        sc.complications.append(Complication(c["type"], c["flight_id"], dict(c.get("at", {"entry": True})), dict(c.get("params", {}))))
    for c in d.get("closures", []):
        sc.closures.append(Closure(kind=c.get("kind", "block"), at=dict(c.get("at", {})), duration_s=float(c.get("duration_s", 300)),
                                   segment=c.get("segment", "touchdown"), cls=c.get("class", "debris"), late=bool(c.get("late", False)),
                                   generated=False, name=c.get("name", "")))
    forced = d.get("forced", {})
    sc.forced_slow_vacate = list(forced.get("slow_vacate", []))
    sc.forced_pilot_go_around = list(forced.get("pilot_go_around", []))
    sc.rates = dict(slow_vacate_p=0.0, pilot_ga_p=0.0)
    sc.info = dict(d.get("info", {}))
    return finalize(sc, cfg)
