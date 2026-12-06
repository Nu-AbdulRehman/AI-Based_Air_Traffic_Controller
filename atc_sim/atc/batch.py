"""Batch runs for the app's Batch tab (D18: test seeds, stage-3 generator).
  python -m atc.batch --runs 100 --seed 950001 --policy rule_based"""
import argparse
from pathlib import Path

import pandas as pd

from . import config as config_mod
from .rl.evaluate import run_policy, summarize

ROOT = Path(__file__).resolve().parents[1]


def main():
    cfg = config_mod.load()
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=cfg["ppo"]["test_seed_start"])
    ap.add_argument("--policy", default="rule_based")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    eps = run_policy(a.policy, list(range(a.seed, a.seed + a.runs)), a.workers)
    df = pd.DataFrame([{k: v for k, v in m.items() if k not in ("flights_detail", "crash_types", "incident_types")} for m in eps])
    out = ROOT / "runs" / f"batch_{a.policy}"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "summary.csv", index=False)
    s = summarize(eps)
    pd.Series(s).to_csv(out / "totals.csv")
    print(pd.Series(s).to_string())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
