"""Run settings -> scenario. Shared by the Streamlit Run tab and the desktop viewer, so a run started from either
place is the same run. `args` is the dict the Run tab builds:

    {"policy": "rule_based", "mode": "scenario", "scenario": "s03_touchdown_blocked", "seed": 1}
    {"policy": "ppo", "mode": "random", "seed": 950001, "airport": "ATL", "day": 15, "start_h": 12.0, "n": 10, "density": 25.0}
    optional: "stage": 0-3 (curriculum stage of a random scenario, default 3), "block": {...}, "force": {...}, "fuel_override": {...}  (these mark the run as modified truth)
"""
from pathlib import Path

from ..contracts import Closure, Complication
from ..sim.complications import generate
from ..sim.scenario import load_scenario

ROOT = Path(__file__).resolve().parents[2]
SCEN_DIR = ROOT / "config" / "scenarios"


def scenario_names():
    return sorted(p.stem for p in SCEN_DIR.glob("s*.json"))


def build_scenario(args, cfg):
    """Returns (scenario, modified?, flight ids)."""
    if args["mode"] == "scenario":
        sc = load_scenario(SCEN_DIR / (args["scenario"] + ".json"), cfg)
    else:
        sc = generate(args["seed"], args.get("stage", 3), cfg, airport=args.get("airport"), day=args.get("day"), start_h=args.get("start_h"),
                      n=args.get("n"), density=args.get("density"))
    mod = False
    if args.get("block"):
        b = args["block"]
        sc.closures.append(Closure(kind="block", at={"t_s": b["start_s"]}, duration_s=b["minutes"] * 60.0, segment=b["segment"],
                                   cls=b["cls"], late=b["late"]))
        mod = True
    if args.get("force"):
        fo = args["force"]
        sc.complications = [c for c in sc.complications if c.flight_id != fo["flight"]]
        if fo["type"] == "low_fuel":
            for f in sc.flights:
                if f.flight_id == fo["flight"]:
                    f.fuel_state = "low_fuel"
                    f.entry_fuel_min = min(f.entry_fuel_min, 30.0)
        else:
            sc.complications.append(Complication(fo["type"], fo["flight"], {"entry": True} if fo["onset_s"] <= 0 else {"t_s": fo["onset_s"]}))
        mod = True
    if args.get("fuel_override"):
        fo = args["fuel_override"]
        for f in sc.flights:
            if f.flight_id == fo["flight"]:
                f.entry_fuel_min = fo["fuel"]
        mod = True
    sc.modified_truth = mod
    return sc, mod, [f.flight_id for f in sc.flights]
