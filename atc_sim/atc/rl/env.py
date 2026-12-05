"""Gymnasium environment (09 section 2). Every controller runs through this class [D7]."""
from __future__ import annotations

import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .. import config as config_mod
from .. import contracts as C
from ..sim import events as E
from ..sim.complications import generate
from ..sim.engine import Engine
from ..sim.scenario import load_scenario
from . import masks, obs as obs_mod, reward as reward_mod


class AtcEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg=None, stage=3, rule_masks=True, cv_source=None, eta_source="regression",
                 seed_range=None, trace_s=0):
        super().__init__()
        self.cfg = cfg or config_mod.load()
        self.stage = stage
        self.rule_masks = rule_masks
        self.cv_source = cv_source
        self.eta_source = eta_source
        self.trace_s = trace_s
        self.engine = Engine(self.cfg, trace_s=trace_s)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_mod.OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete([masks.NACT] * masks.K)
        lo, hi = seed_range or self.cfg["ppo"]["train_seed_range"]
        self._seed_range = (lo, hi)
        self._rng = np.random.default_rng()
        self._slots = [None] * masks.K
        self._obs = None
        self._mask_full = np.zeros((masks.K, masks.NACT), bool)
        self._mask_phys = np.zeros((masks.K, masks.NACT), bool)
        self.last_info = {}
        self.applied_eta = {}
        self.pre_obs = None
        self.episode_terms = {k: 0.0 for k in reward_mod.TERMS}
        self.episode_return = 0.0
        self.scenario_seed = None

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        stage = options.get("stage", self.stage)
        if "scenario" in options:
            sc = options["scenario"]
            sc = load_scenario(sc, self.cfg) if isinstance(sc, (str, Path, dict)) else sc
            self.scenario_seed = sc.seed
        else:
            if seed is None:
                seed = int(self._rng.integers(self._seed_range[0], self._seed_range[1] + 1))
            self.scenario_seed = seed
            sc = generate(seed, stage, self.cfg, **options.get("traffic", {}))
        self.scenario = sc
        self.engine.reset(sc, rule_masks=self.rule_masks, cv_source=self.cv_source, eta_source=self.eta_source)
        self.engine.begin_step()
        # run until the first aircraft is in the scene
        while not self.engine.airborne and self.engine.pending:
            self.engine.advance(self.cfg["sim"]["step_s"])
        self.episode_terms = {k: 0.0 for k in reward_mod.TERMS}
        self.episode_return = 0.0
        self.n_steps = 0
        return self._observe(), {"scenario": sc.name}

    def _observe(self):
        self._obs = self.engine.observation()
        self._slots = [None] * masks.K
        for i, a in enumerate(self._obs.aircraft[:masks.K]):
            self._slots[i] = a.flight_id
        self._mask_phys = masks.build(self._obs, rule_masks=False)
        self._mask_full = masks.build(self._obs, rule_masks=True)
        return obs_mod.build(self._obs)

    @property
    def observation_dc(self):
        return self._obs

    def action_masks(self):
        m = self._mask_full if self.rule_masks else self._mask_phys
        return masks.flat(m).copy()

    # ------------------------------------------------------------------- step
    def step(self, action):
        action = np.asarray(action).reshape(-1)
        eng = self.engine
        eng.begin_step()
        full, phys = self._mask_full, self._mask_phys
        chosen = {}
        forced = []
        slot_actions = {}
        for i, fid in enumerate(self._slots):
            if fid is None:
                continue
            a = int(action[i])
            if self.rule_masks:
                if not full[i, a]:
                    a = C.KEEP if full[i, C.KEEP] else C.GOAROUND
            else:
                if not phys[i, a]:
                    a = C.KEEP
            if a == C.GOAROUND and full[i].sum() == 1:
                forced.append(fid)
            slot_actions[i] = a
        # two clearances in one step: only the one nearer the threshold keeps it
        clr = [i for i, a in slot_actions.items() if a == C.CLEAR]
        if len(clr) > 1:
            best = min(clr, key=lambda i: self._obs.aircraft[i].dist_thr_nm)
            for i in clr:
                if i != best:
                    slot_actions[i] = C.KEEP
        violations = []
        if not self.rule_masks:
            violations = masks.violations(self._obs, slot_actions)
        for i, a in slot_actions.items():
            chosen[self._slots[i]] = a
        eng.apply(chosen, forced_ids=forced, violations=violations)
        self.applied_eta = {fid: eng.by_id[fid].eta_now() for fid, a in chosen.items() if a != C.KEEP and fid in eng.by_id}
        self.pre_obs = self._obs
        eng.advance(self.cfg["sim"]["step_s"])
        r, terms = reward_mod.step_reward(eng.step_events, eng.snapshots(), self.cfg)
        for k, v in terms.items():
            self.episode_terms[k] += v
        self.episode_return += r
        self.n_steps += 1
        terminated = eng.done()
        truncated = (not terminated) and eng.t > self.cfg["sim"]["episode_cap_s"]
        obs = self._observe()
        info = {"reward_terms": terms}
        if terminated or truncated:
            info["outcomes"] = eng.outcomes_summary()
            info["episode_terms"] = dict(self.episode_terms)
            info["episode_return"] = self.episode_return
            info["crashes"] = len({e.flight_id for e in eng.events if e.type in E.CRASH_EVENTS})
            info["incidents"] = sum(1 for e in eng.events if e.type in E.INCIDENT_EVENTS)
            info["n_flights"] = eng.n_flights
        return obs, float(r), terminated, truncated, info
