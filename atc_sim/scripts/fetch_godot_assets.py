"""Download the CC0 Poly Haven models used as runway debris (FOD) into ../atc_godot/assets/debris/.

Run from atc_sim/:  python scripts/fetch_godot_assets.py
Every model is CC0 (https://polyhaven.com/license); they are listed in atc_godot/CREDITS.md.
"""
import sys
from pathlib import Path

import requests

OUT = Path(__file__).resolve().parents[2] / "atc_godot" / "assets" / "debris"
UA = {"User-Agent": "atc-sim-student-project"}
DEBRIS = ["old_tyre", "rusted_wheel_rim_01", "vintage_suitcase", "metal_toolbox", "metal_tool_chest", "metal_jerrycan",
          "wooden_crate_01", "cardboard_box_01", "trashbag", "cement_bag", "Barrel_01", "rock_07"]


def get(url, path):
    if path.exists():
        return
    r = requests.get(url, headers=UA, timeout=300)
    r.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(r.content)


def main():
    for name in DEBRIS:
        files = requests.get(f"https://api.polyhaven.com/files/{name}", headers=UA, timeout=60).json()
        g = files["gltf"]["1k"]["gltf"]
        d = OUT / name
        get(g["url"], d / Path(g["url"]).name)
        for rel, inc in g["include"].items():
            get(inc["url"], d / rel)
        size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e6
        print(f"{name:22s} {size:5.1f} MB")


if __name__ == "__main__":
    sys.exit(main())
