import json
from pathlib import Path

import pytest

P = Path(__file__).resolve().parents[1] / "models" / "ppo" / "eval_report.json"


@pytest.mark.skipif(not P.exists(), reason="evaluation has not been run")
def test_eval_report_structure():
    r = json.loads(P.read_text())
    for c in ("rule_based", "hold_everyone", "random"):
        assert c in r["controllers"]
    assert r["demo_controller"] in ("ppo", "rule_based")
    assert r["per_complication"] and r["scenarios"]
    for ctl, sc in r["scenarios"].items():
        assert any(k.startswith("s12") for k in sc)
