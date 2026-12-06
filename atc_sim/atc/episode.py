"""One episode that can be run step by step (14 section 3, decision 1).

`run_episode` (atc/run.py) runs it to the end in one go; the desktop viewer calls `step()` from its frame loop
so the simulation plays live. Both paths produce the same metrics and the same run folder.
"""
import time

from . import live
from .formatter import Formatter
from .metrics import episode_metrics
from .recorder import write_run


class Episode:
    def __init__(self, env, policy, seed=None, scenario=None, stage=None, record=True, max_steps=100000, live_dir=None):
        opts = {}
        if stage is not None:
            opts["stage"] = stage
        if scenario is not None:
            opts["scenario"] = scenario
        self.env, self.policy, self.seed = env, policy, seed
        self.max_steps = max_steps
        env.reset(seed=seed, options=opts)
        policy.reset(seed)
        self.fmt = Formatter() if record else None
        self.term_rows = []
        self.steps = 0
        self.done = False
        self.interventions = []          # filled by the viewer's live interventions (recorded in config.json)
        self.live_dir, self._live_wall = live_dir, 0.0     # Streamlit Live Demo files (atc/live.py), once a second

    @property
    def engine(self):
        return self.env.engine

    def step(self):
        """One decision step (cfg sim.step_s of sim time). Returns True when the episode is over."""
        if self.done:
            return True
        env = self.env
        mask = env._mask_full if env.rule_masks else env._mask_phys
        before = env.observation_dc
        act = self.policy.act(before, mask)
        _, r, term, trunc, info = env.step(act)
        self.steps += 1
        if self.fmt is not None:
            self.fmt.add(before, [e for e in env.engine.step_events if e.type == "INSTRUCTION"], env.applied_eta)
            self.term_rows.append(dict(t=before.t, reward=r, **info["reward_terms"]))
        self.done = bool(term or trunc) or self.steps >= self.max_steps
        if self.live_dir is not None and (self.done or time.monotonic() - self._live_wall >= 1.0):
            live.write(self, self.live_dir)
            self._live_wall = time.monotonic()
        return self.done

    def run(self):
        while not self.step():
            pass
        return self

    def metrics(self):
        eng = self.engine
        m = episode_metrics(eng.events, eng.n_flights, eng.outcomes_summary(), self.env.episode_return, eng.instr_count)
        m["steps"] = self.steps
        m["seed"] = self.seed
        m["sim_end_s"] = eng.t
        return m

    def write(self, out, extra=None):
        """Write the run folder (needs record=True)."""
        extra = dict(extra or {}, policy=self.policy.name, seed=self.seed)
        if self.interventions:
            extra["interventions"] = list(self.interventions)
        m = self.metrics()
        write_run(out, self.env.cfg, self.env, m, self.fmt, self.term_rows, scenario=self.env.scenario, extra=extra)
        if hasattr(self.engine.cv, "save"):          # live camera: every answer and a sample of its images
            self.engine.cv.save(out)
        return m
