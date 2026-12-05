from pathlib import Path

import pytest

from atc import config
from atc.controllers import make
from atc.rl.env import AtcEnv
from atc.run import run_episode
from atc.scenario_checks import MUST, check

SC = sorted((Path(__file__).resolve().parents[1] / "config" / "scenarios").glob("s*.json"))


def run_scenario(path, policy="rule_based"):
    cfg = config.load()
    env = AtcEnv(cfg, stage=3)
    m, eng = run_episode(env, make(policy, cfg), seed=1, scenario=str(path))
    return check(path.stem, eng, cfg), eng, m


@pytest.mark.parametrize("path", SC, ids=[p.stem for p in SC])
def test_rule_based_passes(path):
    (ok, notes), eng, m = run_scenario(path)
    if path.stem not in MUST:
        pytest.skip("not a Must scenario")
    assert ok, notes
