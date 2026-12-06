"""CV training data from the Godot renderer (Docs/biuld_plan/15_build_godot_sim.md section 5).

Run from atc_sim/:
    python scripts/make_cv_dataset.py --groups 5000          # 5,000 scene setups = 20,000 patches (about 1 h)
    python scripts/make_cv_dataset.py --report-only          # balance report and sample grid for what exists
    python scripts/make_cv_dataset.py --groups 1250 --hard-debris   # + 5,000 debris / clear patches of the hard debris

Writes CNN/data/sim/: patches/<group>_<segment>.png (256 x 256), labels.csv (columns compatible with the CNN index:
path, label, split, source, ...), report.md, sample_grid.png. Resumable: it continues after the last group in
labels.csv. Godot runs in batches (a fresh process every --batch groups keeps memory flat).
"""
import argparse
import subprocess
import time
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
GODOT = ROOT / "tools" / "godot" / "Godot_v4.7.2-stable_win64_console.exe"
OUT = ROOT / "CNN" / "data" / "sim"
CLASSES = ["clear", "debris", "aircraft", "vehicle"]


def next_group(out):
    p = out / "labels.csv"
    return int(pd.read_csv(p, dtype={"id": str})["id"].astype(int).max()) + 1 if p.exists() else 0


def generate(out, groups, batch, extra=()):
    first = next_group(out)
    end = first + groups
    while first < end:
        n = min(batch, end - first)
        t0 = time.time()
        r = subprocess.run([str(GODOT), "--path", str(ROOT / "atc_godot"), "--resolution", "256x256", "--",
                            f"--dataset={out.as_posix()}", f"--groups={n}", f"--first={first}", *extra], capture_output=True, text=True)
        if next_group(out) < first + n:
            raise RuntimeError(f"Godot stopped early (exit {r.returncode}):\n{(r.stdout + r.stderr)[-2000:]}")
        first += n
        print(f"groups {first - n}..{first - 1} done in {time.time() - t0:.0f} s", flush=True)


def report(out):
    df = pd.read_csv(out / "labels.csv", dtype={"id": str})
    lines = [f"# Godot CV dataset: {len(df):,} patches, {df['group'].nunique():,} scene setups", ""]
    for title, tab in [("Class by split", pd.crosstab(df["label"], df["split"], margins=True)),
                       ("Class by time of day", pd.crosstab(df["label"], df["time_of_day"], margins=True)),
                       ("Class by weather", pd.crosstab(df["label"], df["weather"], margins=True)),
                       ("Time of day by weather (patches)", pd.crosstab(df["time_of_day"], df["weather"], margins=True)),
                       ("Objects", df[df["label"] != "clear"].groupby(["label", "object_model"]).size().rename("patches").reset_index())]:
        lines += [f"## {title}", "", "```", tab.to_string(), "```", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    # sample grid: one row per class, one column per (time of day, weather)
    cols = [(t, w) for t in ["day", "dusk", "night"] for w in ["clear", "rain", "fog"]]
    W = 192
    img = Image.new("RGB", (W * len(cols), W * len(CLASSES) + 20), "black")
    d = ImageDraw.Draw(img)
    for j, (t, w) in enumerate(cols):
        d.text((j * W + 6, 4), f"{t} / {w}", fill=(255, 230, 120))
        for i, c in enumerate(CLASSES):
            pick = df[(df["label"] == c) & (df["time_of_day"] == t) & (df["weather"] == w)]
            if len(pick):
                r = pick.sample(1, random_state=i * 10 + j).iloc[0]
                tile = Image.open(out / "patches" / Path(r["path"]).name).convert("RGB").resize((W, W))
                ImageDraw.Draw(tile).text((4, W - 14), f"{c}: {r['object_model']}", fill=(255, 255, 0))
                img.paste(tile, (j * W, 20 + i * W))
    img.save(out / "sample_grid.png", optimize=True)
    print("\n".join(lines[:12]))
    print(f"report: {out / 'report.md'}, grid: {out / 'sample_grid.png'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", type=int, default=5000, help="scene setups to add (4 patches each)")
    ap.add_argument("--batch", type=int, default=500, help="groups per Godot process")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--hard-debris", action="store_true", help="only debris / clear zones, tighter zoom, hard debris 3x")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.report_only:
        generate(a.out, a.groups, a.batch, ["--hard-debris"] if a.hard_debris else [])
    report(a.out)


if __name__ == "__main__":
    main()
