"""Real terrain around ATL for the Godot renderer, with the airfield graded flat.

Run from atc_sim/ after build_atl_layout.py:  python scripts/build_atl_terrain.py
Elevation: AWS Terrain Tiles (terrarium, zoom 13, about 16 m), cached in data/inputs/terrain_tiles/.
  Sources: SRTM, USGS NED / 3DEP and others, see https://github.com/tilezen/joerd/blob/master/docs/attribution.md
Writes to ../atc_godot/data/:
  terrain.bin   float32 heights (metres, 0 = runway 27L threshold), row-major, rows south -> north, cols west -> east
  treemask.png  8-bit, same extent: 255 = trees may grow, 0 = keep clear (airfield, buildings)
  terrain.json  grid size, spacing and extent
and adds a base height "y" to every building in atl_layout.json.
"""
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
TILES = ROOT / "data" / "inputs" / "terrain_tiles"
OUT = ROOT.parent / "atc_godot" / "data"
LAYOUT = OUT / "atl_layout.json"
Z = 13
SIZE_M = 24000.0                    # square side
CENTER = (-1400.0, 300.0)           # middle of the airfield (e, n), metres from the 27L threshold
N_GRID = 1025                       # height samples per side (23.4 m)
N_MASK = 4097                       # tree / clearance mask per side (5.9 m)
FLAT_BLEND_M = 450.0                # graded airfield blends into real terrain over this distance
R = 6378137.0


def tile(x, y):
    f = TILES / f"{Z}_{x}_{y}.png"
    if not f.exists():
        r = requests.get(f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{Z}/{x}/{y}.png", timeout=60)
        r.raise_for_status()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(r.content)
    a = np.asarray(Image.open(f).convert("RGB"), dtype=np.float64)
    return a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768


def merc_px(lat, lon):
    """global pixel coordinates at zoom Z"""
    n = 2 ** Z * 256
    x = (lon + 180) / 360 * n
    y = (1 - np.log(np.tan(np.radians(lat)) + 1 / np.cos(np.radians(lat))) / math.pi) / 2 * n
    return x, y


def main():
    lay = json.loads(LAYOUT.read_text())
    lat0, lon0 = lay["origin"]["lat"], lay["origin"]["lon"]
    kx = math.radians(1) * 6371008.8 * math.cos(math.radians(lat0))
    ky = math.radians(1) * 6371008.8
    e0, n0 = CENTER[0] - SIZE_M / 2, CENTER[1] - SIZE_M / 2
    step = SIZE_M / (N_GRID - 1)

    # ---- elevation grid
    es = e0 + np.arange(N_GRID) * step
    ns = n0 + np.arange(N_GRID) * step
    E, N = np.meshgrid(es, ns)
    px, py = merc_px(lat0 + N / ky, lon0 + E / kx)
    tx0, ty0 = int(px.min() // 256), int(py.min() // 256)
    tx1, ty1 = int(px.max() // 256), int(py.max() // 256)
    big = np.vstack([np.hstack([tile(x, y) for x in range(tx0, tx1 + 1)]) for y in range(ty0, ty1 + 1)])
    print(f"tiles {tx1 - tx0 + 1} x {ty1 - ty0 + 1}")
    h = ndimage.map_coordinates(big, [py - ty0 * 256, px - tx0 * 256], order=1)
    px_o, py_o = merc_px(np.array([lat0]), np.array([lon0]))
    h0 = float(ndimage.map_coordinates(big, [py_o - ty0 * 256, px_o - tx0 * 256], order=1)[0])
    h -= h0
    h = np.maximum(h, np.percentile(h, 0.2))                    # two quarry / no-data pits would show as holes
    print(f"27L threshold elevation {h0:.1f} m (published: 313 m / 1026 ft); terrain {h.min():+.0f} .. {h.max():+.0f} m relative")

    # ---- airfield clearance mask on a finer raster
    ms = SIZE_M / (N_MASK - 1)

    def px_of(p):
        return ((p[0] - e0) / ms, (N_MASK - 1) - (p[1] - n0) / ms)     # image rows go north -> south

    field = Image.new("L", (N_MASK, N_MASK), 0)
    blds = Image.new("L", (N_MASK, N_MASK), 0)
    df, db = ImageDraw.Draw(field), ImageDraw.Draw(blds)
    for r in lay["runways"]:
        a, b = np.array(r["a"]), np.array(r["b"])
        d = (b - a) / np.linalg.norm(b - a)
        s = np.array([-d[1], d[0]]) * (r["width"] / 2 + 140)
        a2, b2 = a - d * 300, b + d * 300
        df.polygon([px_of(a2 - s), px_of(b2 - s), px_of(b2 + s), px_of(a2 + s)], fill=255)
    thr = np.array([0.0, 0.0])                                   # 27L approach light area, 1 km east
    df.polygon([px_of(thr + [0, -70]), px_of(thr + [1000, -70]), px_of(thr + [1000, 70]), px_of(thr + [0, 70])], fill=255)
    for t in lay["taxiways"]:
        df.line([px_of(p) for p in t["pts"]], fill=255, width=int((t["width"] + 80) / ms))
    for poly in lay["aprons"]:
        df.polygon([px_of(p) for p in poly], fill=255)
    for bd in lay["buildings"]:
        target = df if bd["kind"] in ("terminal", "hangar") else db
        target.polygon([px_of(p) for p in bd["pts"]], fill=255)
    field = np.asarray(field)[::-1] > 0                          # flip to rows south -> north
    blds = np.asarray(blds)[::-1] > 0
    dist_field = ndimage.distance_transform_edt(~field) * ms
    dist_bld = ndimage.distance_transform_edt(~blds) * ms

    # ---- grade the airfield flat (y = 0) and blend out
    idx = np.linspace(0, N_MASK - 1, N_GRID)
    d_grid = ndimage.map_coordinates(dist_field, np.meshgrid(idx, idx, indexing="ij"), order=1)
    w = np.clip(d_grid / FLAT_BLEND_M, 0, 1)
    w = w * w * (3 - 2 * w)
    h = (h * w).astype(np.float32)

    trees = ((dist_field > 220) & (dist_bld > 18)).astype(np.uint8) * 255
    OUT.mkdir(parents=True, exist_ok=True)
    h.tofile(OUT / "terrain.bin")
    Image.fromarray(trees[::-1]).save(OUT / "treemask.png", optimize=True)   # image rows north -> south
    meta = dict(e0=e0, n0=n0, size_m=SIZE_M, n=N_GRID, step=step, mask_n=N_MASK, threshold_elev_m=round(h0, 1),
                source="AWS Terrain Tiles (terrarium z13): SRTM, USGS 3DEP and others")
    (OUT / "terrain.json").write_text(json.dumps(meta, indent=1))

    # ---- building base heights (lowest terrain under the footprint)
    def h_at(e, n):
        return float(ndimage.map_coordinates(h, [[(n - n0) / step], [(e - e0) / step]], order=1)[0])
    for bd in lay["buildings"]:
        bd["y"] = round(min(h_at(p[0], p[1]) for p in bd["pts"]), 2)
    if lay.get("tower"):
        lay["tower"]["y"] = round(h_at(*np.mean(lay["tower"]["pts"], axis=0)), 2)
    LAYOUT.write_text(json.dumps(lay, separators=(",", ":")))
    print(f"wrote terrain.bin ({N_GRID}x{N_GRID}, {step:.1f} m), treemask.png ({N_MASK}x{N_MASK}, {ms:.1f} m, "
          f"{trees.mean() / 255:.0%} may grow trees), building heights")


if __name__ == "__main__":
    sys.exit(main())
