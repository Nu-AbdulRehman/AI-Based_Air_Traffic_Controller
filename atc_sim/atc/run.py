"""One headless run: python -m atc.run --seed N --policy P [--stage K] [--scenario file]"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import config as config_mod
from .controllers import make
from .episode import Episode
from .rl.env import AtcEnv
from .sim import events as E

ROOT = Path(__file__).resolve().parents[1]


def run_episode(env, policy, seed=None, scenario=None, stage=None, max_steps=100000, record=False, out=None):
    """Run one episode to the end (the step-by-step version is atc.episode.Episode)."""
    ep = Episode(env, policy, seed=seed, scenario=scenario, stage=stage, record=bool(record or out), max_steps=max_steps,
                 live_dir=out).run()
    m = ep.write(out) if out is not None else ep.metrics()
    if record:
        return m, ep.engine, ep.fmt
    return m, ep.engine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--policy", default="rule_based")
    ap.add_argument("--stage", type=int, default=3)
    ap.add_argument("--scenario", default=None)
    ap.add_argument("--events", action="store_true")
    ap.add_argument("--out", default=None, help="write a run folder (trajectories, events, instructions...)")
    a = ap.parse_args()
    cfg = config_mod.load()
    pol = make(a.policy, cfg)
    env = AtcEnv(cfg, stage=a.stage, trace_s=5 if a.out else 0, rule_masks=getattr(pol, "rule_masks", True))
    m, eng = run_episode(env, pol, seed=a.seed, scenario=a.scenario, stage=a.stage, out=a.out)
    if a.events:
        for e in eng.events:
            if e.type != E.INSTRUCTION:
                print(e)
    print(json.dumps(m, indent=1, default=str))


if __name__ == "__main__":
    main()
