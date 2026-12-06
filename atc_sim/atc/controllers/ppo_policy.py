"""Loads models/ppo/ and acts (09 section 6.5)."""
import pickle
from pathlib import Path

import numpy as np

from ..rl import obs as obs_mod
from .base import Controller

ROOT = Path(__file__).resolve().parents[2]


class PPOPolicy(Controller):
    name = "ppo"

    def __init__(self, cfg=None, model_dir=None, deterministic=True):
        from sb3_contrib import MaskablePPO
        d = Path(model_dir) if model_dir else ROOT / "models" / "ppo"
        self.model = MaskablePPO.load(d / "model.zip", device="cpu")
        with open(d / "vecnormalize.pkl", "rb") as f:
            vn = pickle.load(f)
        self.mean = vn.obs_rms.mean.astype(np.float32)
        self.var = vn.obs_rms.var.astype(np.float32)
        self.eps = vn.epsilon
        self.clip = vn.clip_obs
        self.det = deterministic

    def normalise(self, v):
        return np.clip((v - self.mean) / np.sqrt(self.var + self.eps), -self.clip, self.clip).astype(np.float32)

    def act(self, obs, mask):
        v = self.normalise(obs_mod.build(obs))
        a, _ = self.model.predict(v[None], action_masks=mask.reshape(1, -1), deterministic=self.det)
        return np.asarray(a).reshape(-1)
