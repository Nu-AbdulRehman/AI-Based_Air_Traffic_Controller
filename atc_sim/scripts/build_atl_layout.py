"""ATL airport layout for the Godot renderer (Docs/biuld_plan/15_build_godot_sim.md, phase 1).

Run from atc_sim/:  python scripts/build_atl_layout.py
Reads OpenStreetMap data (cached in data/inputs/atl_osm.json, downloaded from Overpass if missing) and writes
../atc_godot/data/atl_layout.json in local metres: origin at the runway 27L threshold (east end of 09R/27L),
e = east, n = north. Map data (c) OpenStreetMap contributors, ODbL.
"""
import json
import math
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "inputs" / "atl_osm.json"
OUT = ROOT.parent / "atc_godot" / "data" / "atl_layout.json"
BBOX = (33.615, -84.47, 33.665, -84.395)                  # south, west, north, east
R_EARTH = 6371008.8
QUERY = """[out:json][timeout:90];(
way["aeroway"~"runway|taxiway|apron|terminal|hangar|taxilane|holding_position|control_tower|parking_position"]({b});
way["building"]({b});
relation["aeroway"~"apron|terminal"]({b});
node["aeroway"~"gate|control_tower|navigationaid|windsock"]({b}););out body geom;"""
# default heights (m) when OSM has no height / building:levels
HEIGHT = {"terminal": 22.0, "hangar": 24.0, "house": 7.0, "apartments": 14.0, "warehouse": 12.0, "industrial": 12.0,
          "hotel": 30.0, "parking": 14.0, "retail": 8.0, "commercial": 12.0, "office": 20.0, "roof": 9.0}


def fetch():
    if not CACHE.exists():
        b = ",".join(map(str, BBOX))
        r = requests.post("https://overpass-api.de/api/interpreter", data={"data": QUERY.format(b=b)},
                          headers={"User-Agent": "atc-sim-student-project"}, timeout=200)
        r.raise_for_status()
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(r.text)
    return json.loads(CACHE.read_text())["elements"]


def num(v, default):
    """OSM number in metres; handles '150 ft'."""
    try:
        parts = str(v).split()
        x = float(parts[0])
        return x * 0.3048 if len(parts) > 1 and parts[1] in ("ft", "feet", "'") else x
    except (TypeError, ValueError):
        return default


def main():
    els = fetch()
    rwy = next(e for e in els if e.get("tags", {}).get("aeroway") == "runway" and e["tags"].get("ref") == "09R/27L"
               and len(e["geometry"]) > 3)
    thr = max(rwy["geometry"], key=lambda p: p["lon"])     # 27L lands westbound: threshold is the east end
    lat0, lon0 = thr["lat"], thr["lon"]
    kx = math.radians(1) * R_EARTH * math.cos(math.radians(lat0))
    ky = math.radians(1) * R_EARTH

    def en(p):
        return [round((p["lon"] - lon0) * kx, 2), round((p["lat"] - lat0) * ky, 2)]

    out = dict(source="OpenStreetMap contributors, ODbL", origin=dict(lat=lat0, lon=lon0, name="RWY 27L threshold"),
               runways=[], taxiways=[], aprons=[], buildings=[], holding=[], gates=[], windsocks=[], tower=None)
    for e in els:
        t = e.get("tags", {})
        a = t.get("aeroway")
        if e["type"] == "node":
            p = en(e)
            if a == "gate":
                out["gates"].append(dict(p=p, ref=t.get("ref", "")))
            elif a == "windsock":
                out["windsocks"].append(p)
            continue
        if e["type"] == "relation":                        # multipolygon apron / terminal: keep outer rings
            rings = [[en(q) for q in m["geometry"]] for m in e["members"] if m.get("role") == "outer" and m.get("geometry")]
        else:
            rings = [[en(q) for q in e.get("geometry", [])]]
        for pts in rings:
            if len(pts) < 2:
                continue
            if a == "runway":
                if len(pts) <= 3:                          # short stub (blast pad piece), skip
                    continue
                ends = sorted([pts[0], pts[-1]])
                out["runways"].append(dict(ref=t.get("ref", ""), a=ends[0], b=ends[1], width=num(t.get("width"), 45.72)))
            elif a in ("taxiway", "taxilane"):
                out["taxiways"].append(dict(pts=pts, width=num(t.get("width"), 23.0 if a == "taxiway" else 15.0), ref=t.get("ref", "")))
            elif a == "apron":
                out["aprons"].append(pts[:-1] if pts[0] == pts[-1] else pts)     # closed way repeats its first point
            elif a == "holding_position":
                out["holding"].append(pts)
            elif a in ("terminal", "hangar", "tower", "control_tower") or "building" in t:
                kind = a or t.get("building", "yes")
                h = num(t.get("height"), 0) or num(t.get("building:levels"), 0) * 3.5 or HEIGHT.get(kind, HEIGHT.get(t.get("building"), 8.0))
                if a in ("tower", "control_tower"):
                    out["tower"] = dict(pts=pts, h=num(t.get("height"), 121.0))
                    continue
                if pts[0] == pts[-1] and len(pts) >= 4:
                    out["buildings"].append(dict(pts=pts[:-1], h=round(h, 1), kind=kind))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    r27 = next(r for r in out["runways"] if r["ref"] == "09R/27L")
    print(f"runways {len(out['runways'])}, taxiways {len(out['taxiways'])}, aprons {len(out['aprons'])}, "
          f"buildings {len(out['buildings'])}, gates {len(out['gates'])}, tower {'yes' if out['tower'] else 'no'}")
    print(f"27L: a={r27['a']} b={r27['b']} length {math.dist(r27['a'], r27['b']):.0f} m")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    sys.exit(main())
