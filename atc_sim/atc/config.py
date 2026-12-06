"""Load and check config/default.json. Every tunable number lives there."""
import copy
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "config" / "default.json"

REQUIRED = ["fuel", "complications", "generator", "runway", "separation", "rule_based",
            "go_around", "reward", "sim", "cv", "scenario", "ppo"]


def load(path=None, overrides=None):
    path = Path(path) if path else DEFAULT_PATH
    with open(path) as f:
        cfg = json.load(f)
    for k in REQUIRED:
        if k not in cfg:
            raise KeyError(f"config is missing section '{k}'")
    if os.environ.get("ATC_CV_SOURCE"):      # e.g. ATC_CV_SOURCE=godot_cnn: replayed CNN answers instead of the live Godot camera
        cfg["cv"]["cv_source"] = os.environ["ATC_CV_SOURCE"]
    if overrides:
        cfg = merge(cfg, overrides)
    sim = cfg["sim"]
    for key in ("step_s", "camera_s"):
        if sim[key] % sim["tick_s"] != 0:
            raise ValueError(f"sim.{key} must be a multiple of sim.tick_s")
    return cfg


def merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = v
    return out


def config_hash(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
