"""Showcase screenshots: hand-written scenarios drawn in the Godot renderer, each in a real 2024 ATL weather report.

Run from atc_sim/:  python scripts/showcase_godot.py [--only NAME ...]
Each shot: run the scenario headless (trained PPO controller) into runs/showcase/<name>, replay it through
atc/godot_link.py from a chosen moment, save one frame to Docs/biuld_plan/img/showcase/<name>.png, then a contact sheet.
"""
import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atc import godot_link  # noqa: E402
from atc.viewer.source import LiveSource, ReplaySource  # noqa: E402

OUT = ROOT.parent / "Docs" / "biuld_plan" / "img" / "showcase"
RUNS = ROOT / "runs" / "showcase"
GODOT = godot_link.GODOT.with_name("Godot_v4.7.2-stable_win64_console.exe")

# name: scenario, extra args, METAR time, moment (event, offset s), camera args, caption
SHOTS = {
    "storm_debris_touchdown": ("s03_touchdown_blocked", {}, "2024-07-28T13:52", ("BLOCK_START", 20), ["--look-block"],
                               "S3 debris on the touchdown zone, thunderstorm (+TSRA)"),
    "rain_vehicle_far_end": ("s05a_reduced_on", {}, "2024-03-22T12:52", ("BLOCK_START", 20), ["--look-block"],
                             "S5a vehicle on the far end, rain (RA)"),
    "clear_disabled_aircraft": ("s01_clear", {"block": dict(start_s=900, minutes=10, segment="touchdown", cls="aircraft", late=False)},
                                "2024-01-01T12:52", ("BLOCK_START", 20), ["--look-block"], "Disabled aircraft on the runway, scattered clouds"),
    "sunset_final_chase": ("s02_bunching", {}, "2024-11-15T17:40", ("TOUCHDOWN", -60), ["--follow=@td"], "S2 bunching: chase on final at dusk, clear sky"),
    "fog_engine_failure": ("s10_engine_failure", {}, "2024-12-28T12:52", ("TOUCHDOWN", -25), ["--follow=@td"],
                           "S10 engine failure landing in fog (FG, 800 m)"),
    "night_rain_landing": ("s15_nordo", {}, "2024-01-06T04:52", ("TOUCHDOWN", -20), ["--follow=@td"], "S15 NORDO: landing at night in light rain"),
    "mist_camera_unknown": ("s06_unknown", {}, "2024-01-06T09:52", ("UNKNOWN_START", 10), ["--view=touchdown"],
                            "S6 runway camera status unknown, mist (BR)"),
    "drizzle_bird_strike": ("s17_bird_strike", {}, "2024-12-15T11:52", ("BLOCK_START", 20), ["--look-block"],
                            "S17 bird strike remains on the runway, drizzle"),
}


def run_scenario(name, scenario, extra):
    out = RUNS / name
    if not (out / "metrics.json").exists():
        src = LiveSource(dict(policy="ppo", mode="scenario", scenario=scenario, seed=1, **extra), out=out)
        src.close()                                   # runs the whole episode and writes the run folder
    return ReplaySource(out)


def shoot(name):
    scenario, extra, wx, (event, offset), cam, caption = SHOTS[name]
    src = run_scenario(name, scenario, extra)
    ev = [e for e in src.data.events if e[1] == event]
    if not ev:
        print(f"{name}: no {event} event, skipped")
        return None
    t = float(ev[0][0]) + offset
    cam = [c.replace("@td", str(ev[0][2])) for c in cam]
    png = OUT / f"{name}.png"
    godot_link.run(src, speed=1, start_t=t, godot=GODOT,
                   godot_args=[f"--wx={wx}", f"--snap={png}", "--snap-after=5", *cam])
    print(f"{name}: {png.name} at t = {t:.0f} s")
    return png, caption


def sheet(items):
    w, h = 640, 360
    img = Image.new("RGB", (w * 2, h * ((len(items) + 1) // 2)), "black")
    for i, (png, cap) in enumerate(items):
        tile = Image.open(png).convert("RGB").resize((w, h))
        d = ImageDraw.Draw(tile)
        d.rectangle([0, h - 26, w, h], fill=(0, 0, 0))
        d.text((8, h - 20), cap, fill=(255, 230, 120))
        img.paste(tile, ((i % 2) * w, (i // 2) * h))
    img.save(OUT / "showcase_sheet.png", optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(SHOTS))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    done = [r for r in (shoot(n) for n in a.only) if r]
    all_pngs = [(OUT / f"{n}.png", SHOTS[n][5]) for n in SHOTS if (OUT / f"{n}.png").exists()]
    sheet(all_pngs)
    print(f"{len(done)} shots, sheet: {OUT / 'showcase_sheet.png'}")


if __name__ == "__main__":
    main()
