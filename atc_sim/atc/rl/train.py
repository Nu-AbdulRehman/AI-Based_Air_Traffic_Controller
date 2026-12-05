"""MaskablePPO training (09 section 7, 13 section 6).

  python -m atc.rl.train --stage 0 --steps 100000     # debug run
  python -m atc.rl.train --all-stages                 # full curriculum
Stage by stage: each stage loads the previous stage's LAST model and VecNormalize statistics [D9, D19].
"""
import argparse
import json
import os
import pickle
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from .. import config as config_mod
from .env import AtcEnv

ROOT = Path(__file__).resolve().parents[2]


class SeedStreamEnv(AtcEnv):
    """Training env: each reset draws a fresh seed from its own stream (1-99,999)."""
    pass


class FixedSeedEnv(AtcEnv):
    """Validation env: cycles through fixed seeds."""

    def __init__(self, seeds, **kw):
        super().__init__(**kw)
        self._seeds = list(seeds)
        self._i = 0

    def reset(self, seed=None, options=None):
        s = self._seeds[self._i % len(self._seeds)]
        self._i += 1
        return super().reset(seed=s, options=options)


def make_train_env(cfg, stage, n_envs, base_seed, rule_masks=True):
    def mk(i):
        def f():
            e = SeedStreamEnv(cfg, stage=stage, rule_masks=rule_masks)
            e._rng = np.random.default_rng(base_seed * 1000 + i)
            return e
        return f
    cls = SubprocVecEnv if n_envs > 1 else DummyVecEnv
    return cls([mk(i) for i in range(n_envs)])


def make_val_env(cfg, stage, seeds, rule_masks=True):
    return DummyVecEnv([lambda: FixedSeedEnv(seeds, cfg=cfg, stage=stage, rule_masks=rule_masks)])


class ScheduleCallback(BaseCallback):
    """Entropy 0.01 -> 0.001 and learning rate 3e-4 -> 0 over the whole curriculum (by total steps)."""

    def __init__(self, total_budget_fn, ent, lr0):
        super().__init__()
        self.total = total_budget_fn
        self.ent = ent
        self.lr0 = lr0

    def _on_rollout_start(self):
        prog = min(1.0, self.model.num_timesteps / max(1, self.total()))
        self.model.ent_coef = self.ent[0] + (self.ent[1] - self.ent[0]) * prog
        lr = self.lr0 * (1 - prog)
        self.model.lr_schedule = lambda _p, lr=lr: lr

    def _on_step(self):
        return True


class SaveStatsOnBest(BaseCallback):
    """callback_on_new_best: saves VecNormalize statistics next to best_model.zip."""

    def __init__(self, train_env, path):
        super().__init__()
        self.train_env = train_env
        self.path = Path(path)

    def _on_step(self):
        with open(self.path / "best_vecnormalize.pkl", "wb") as f:
            pickle.dump(self.train_env, f)
        return True


class TermLogger(BaseCallback):
    """Logs mean crashes / incidents / return of finished training episodes to TensorBoard."""

    def __init__(self):
        super().__init__()
        self.cr, self.inc, self.fl, self.ret = [], [], [], []

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done and "crashes" in info:
                self.cr.append(info["crashes"])
                self.inc.append(info["incidents"])
                self.fl.append(info["n_flights"])
                self.ret.append(info["episode_return"])
        if len(self.fl) >= 50:
            n = sum(self.fl)
            self.logger.record("atc/crash_rate", sum(self.cr) / n)
            self.logger.record("atc/incident_rate", sum(self.inc) / n)
            self.logger.record("atc/episode_return", float(np.mean(self.ret)))
            self.cr, self.inc, self.fl, self.ret = [], [], [], []
        return True


class LiveSnapshot(BaseCallback):
    """Publishes the policy for the desktop viewer's "watch training" mode (python -m atc.viewer --train).

    After every rollout (n_steps x n_envs env steps) it writes <dir>/model.zip + vecnormalize.pkl (the files
    PPOPolicy loads) and <dir>/progress.json: steps done, stage, snapshot number and a history of the mean
    episode return and outcome rates of the training episodes finished since the last snapshot. Files are
    written to a temporary name and renamed, so the viewer never reads a half-written file."""

    def __init__(self, path, vn, stage, total_fn, state):
        super().__init__()
        self.path, self.vn, self.stage, self.total_fn = Path(path), vn, stage, total_fn
        self.state = state            # shared across stages: snapshot counter, history
        self.ret, self.out = [], dict(landed=0, diverted=0, crashed=0, flights=0)

    def _publish(self):
        st = self.state
        st["n"] += 1
        tmp = self.path / "model.tmp.zip"
        self.model.save(tmp)
        os.replace(tmp, self.path / "model.zip")
        with open(self.path / "vecnormalize.tmp", "wb") as f:
            pickle.dump(self.vn, f)
        os.replace(self.path / "vecnormalize.tmp", self.path / "vecnormalize.pkl")
        o = self.out
        if self.ret:
            st["history"].append(dict(step=int(self.model.num_timesteps), stage=self.stage, ret=float(np.mean(self.ret)),
                                      episodes=len(self.ret), **{k: o[k] / max(1, o["flights"]) for k in ("landed", "diverted", "crashed")}))
            st["history"] = st["history"][-400:]
        self.ret, self.out = [], dict(landed=0, diverted=0, crashed=0, flights=0)
        prog = dict(snapshot=st["n"], step=int(self.model.num_timesteps), total=int(self.total_fn()), stage=self.stage,
                    stages=st["stages"], time=time.time(), started=st["started"], done=False, history=st["history"])
        with open(self.path / "progress.tmp", "w") as f:
            json.dump(prog, f)
        os.replace(self.path / "progress.tmp", self.path / "progress.json")

    def _on_training_start(self):
        self.path.mkdir(parents=True, exist_ok=True)
        if self.state["n"] == 0:
            self._publish()           # snapshot 0 = the untrained network, so there is something to watch at once

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done and "outcomes" in info:
                self.ret.append(info["episode_return"])
                for r in info["outcomes"].values():
                    k = {"landed": "landed", "diverted": "diverted", "crashed": "crashed"}.get(r["outcome"])
                    if k:
                        self.out[k] += 1
                self.out["flights"] += info["n_flights"]
        return True

    def _on_rollout_end(self):
        self._publish()


def finish_live(path):
    p = Path(path) / "progress.json"
    if p.exists():
        d = json.loads(p.read_text())
        d["done"] = True
        p.write_text(json.dumps(d))


def save_vn(vn, path):
    with open(path, "wb") as f:
        pickle.dump(vn, f)


def load_vn(path, venv):
    with open(path, "rb") as f:
        old = pickle.load(f)
    vn = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0)
    vn.obs_rms = old.obs_rms
    return vn


def evaluate_val(model, vn, cfg, stage, seeds, rule_masks=True):
    """Crash rate (crashed flights / all flights) on the validation seeds."""
    venv = DummyVecEnv([lambda: FixedSeedEnv(seeds, cfg=cfg, stage=stage, rule_masks=rule_masks)])
    ev = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0, training=False)
    ev.obs_rms = vn.obs_rms
    crashes = flights = incidents = 0
    rets = []
    obs = ev.reset()
    n = len(seeds)
    done_eps = 0
    while done_eps < n:
        masks = np.array(ev.env_method("action_masks"))
        act, _ = model.predict(obs, action_masks=masks, deterministic=True)
        obs, r, d, infos = ev.step(act)
        if d[0]:
            i = infos[0]
            crashes += i["crashes"]
            incidents += i["incidents"]
            flights += i["n_flights"]
            rets.append(i["episode_return"])
            done_eps += 1
    return dict(crash_rate=crashes / max(1, flights), incident_rate=incidents / max(1, flights),
                mean_return=float(np.mean(rets)), flights=flights)


def train(args):
    torch.set_num_threads(args.torch_threads)
    rm = not args.no_rule_masks
    cfg = config_mod.load(args.config) if args.config else config_mod.load()
    pp = cfg["ppo"]
    if args.lr:
        pp = dict(pp, learning_rate=args.lr)
    if args.ent:
        pp = dict(pp, ent_coef=[float(x) for x in args.ent.split(',')])
    if args.stage_steps:
        pp = dict(pp, stage_steps=[int(x) for x in args.stage_steps.split(',')])
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    (ROOT / "models" / "checkpoints").mkdir(parents=True, exist_ok=True)
    stages = list(range(4)) if args.all_stages else [args.stage]
    budgets = list(pp["stage_steps"])
    if args.steps:
        budgets[stages[0]] = args.steps
    total_budget = [sum(budgets[s] for s in stages)]
    n_envs = args.n_envs or pp["n_envs"]
    val_small = list(range(pp["val_seed_start"], pp["val_seed_start"] + pp["val_seeds_small"]))
    val_full = list(range(pp["val_seed_start"], pp["val_seed_start"] + pp["val_seeds"]))
    prev_model, prev_vn = None, None
    if args.resume_from:
        prev_model, prev_vn = Path(args.resume_from) / "last_model.zip", Path(args.resume_from) / "last_vecnormalize.pkl"
    report = []
    t_start = time.time()
    live_state = dict(n=0, history=[], stages=stages, started=t_start)
    for stage in stages:
        sdir = out / f"stage{stage}"
        sdir.mkdir(parents=True, exist_ok=True)
        venv = make_train_env(cfg, stage, n_envs, base_seed=args.seed + stage, rule_masks=rm)
        if prev_vn is not None:
            vn = load_vn(prev_vn, venv)
        else:
            vn = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0)
        if prev_model is not None:
            model = MaskablePPO.load(prev_model, env=vn, device="cpu", tensorboard_log=str(ROOT / "runs" / "tb"))
        else:
            model = MaskablePPO(
                "MlpPolicy", vn, n_steps=pp["n_steps"], batch_size=pp["batch_size"], n_epochs=pp["n_epochs"],
                learning_rate=pp["learning_rate"], gamma=pp["gamma"], gae_lambda=pp["gae_lambda"],
                clip_range=pp["clip_range"], ent_coef=pp["ent_coef"][0], seed=args.seed, device="cpu",
                policy_kwargs=dict(net_arch=dict(pi=list(pp["net_arch"]), vf=list(pp["net_arch"])), activation_fn=nn.Tanh),
                tensorboard_log=str(ROOT / "runs" / "tb"), verbose=0)
        if prev_model is None:
            # exploration fix: start with a policy that mostly keeps. With a uniform start 1 action in 6 is a
            # divert, flights divert before they reach final, PPO never sees a landing and settles on
            # "divert everyone" (observed: validation return -4.2 after 400k steps).
            with torch.no_grad():
                b = model.policy.action_net.bias
                for slot in range(12):
                    b[slot * 10 + 0] += args.keep_bias
                    b[slot * 10 + 7] += args.clear_bias
                    b[slot * 10 + 9] += args.divert_bias
        val_env = VecNormalize(make_val_env(cfg, stage, val_small, rm), norm_obs=True, norm_reward=False, clip_obs=10.0, training=False)
        val_env.obs_rms = vn.obs_rms
        best_cb = SaveStatsOnBest(vn, sdir)
        eval_cb = MaskableEvalCallback(val_env, callback_on_new_best=best_cb, n_eval_episodes=len(val_small),
                                       eval_freq=max(1, pp["eval_every"] // n_envs), best_model_save_path=str(sdir),
                                       log_path=str(sdir), deterministic=True, verbose=0)
        ckpt_dir = out / "checkpoints" if args.live else ROOT / "models" / "checkpoints"
        callbacks = [CheckpointCallback(max(1, pp["checkpoint_every"] // n_envs), str(ckpt_dir),
                                        name_prefix=f"stage{stage}"),
                     eval_cb, TermLogger(),
                     ScheduleCallback(lambda: total_budget[0], pp["ent_coef"], pp["learning_rate"])]
        if args.live:
            callbacks.append(LiveSnapshot(ROOT / args.live, vn, stage, lambda: total_budget[0], live_state))
        steps = budgets[stage]
        print(f"[stage {stage}] {steps} steps, {n_envs} envs", flush=True)
        t0 = time.time()
        model.learn(steps, reset_num_timesteps=False, callback=callbacks, tb_log_name=f"stage{stage}",
                    progress_bar=False)
        print(f"[stage {stage}] done in {time.time() - t0:.0f}s", flush=True)
        model.save(sdir / "last_model.zip")
        save_vn(vn, sdir / "last_vecnormalize.pkl")
        res = evaluate_val(model, vn, cfg, stage, val_full, rm)
        print(f"[stage {stage}] validation (200 seeds): {res}", flush=True)
        report.append(dict(stage=stage, steps=steps, **res))
        if res["crash_rate"] >= pp["crash_rate_rerun"] and args.all_stages:
            extra = steps // 2
            total_budget[0] += extra
            print(f"[stage {stage}] crash rate {res['crash_rate']:.3%} >= 2 %: rerun with {extra} steps", flush=True)
            model.learn(extra, reset_num_timesteps=False, callback=callbacks, tb_log_name=f"stage{stage}b", progress_bar=False)
            model.save(sdir / "last_model.zip")
            save_vn(vn, sdir / "last_vecnormalize.pkl")
            res = evaluate_val(model, vn, cfg, stage, val_full, rm)
            print(f"[stage {stage}] validation after rerun: {res}", flush=True)
            report.append(dict(stage=stage, steps=extra, rerun=True, **res))
        prev_model, prev_vn = sdir / "last_model.zip", sdir / "last_vecnormalize.pkl"
        venv.close()
        with open(out / "train_report.json", "w") as f:
            json.dump(report, f, indent=1)
    if args.live:
        finish_live(ROOT / args.live)
    # final model = last stage's best on validation (D19); falls back to the last model
    last = out / f"stage{stages[-1]}"
    dst = ROOT / args.install_dir
    dst.mkdir(parents=True, exist_ok=True)
    best, best_vn = last / "best_model.zip", last / "best_vecnormalize.pkl"
    if args.install:
        if best.exists() and best_vn.exists():
            shutil.copy(best, dst / "model.zip")
            shutil.copy(best_vn, dst / "vecnormalize.pkl")
            src = "best on validation"
        else:
            shutil.copy(last / "last_model.zip", dst / "model.zip")
            shutil.copy(last / "last_vecnormalize.pkl", dst / "vecnormalize.pkl")
            src = "last model (no best saved)"
        import importlib.metadata as md
        meta = dict(source=src, config_hash=config_mod.config_hash(cfg), seed=args.seed, total_seconds=time.time() - t_start,
                    versions={p: md.version(p) for p in ("stable-baselines3", "sb3-contrib", "gymnasium", "torch", "numpy")},
                    stages=stages, budgets=[budgets[s] for s in stages])
        with open(dst / "train_meta.json", "w") as f:
            json.dump(meta, f, indent=1)
        print("installed model:", src, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=0)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--all-stages", action="store_true")
    ap.add_argument("--n-envs", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--torch-threads", type=int, default=4)
    ap.add_argument("--out", default="runs/train")
    ap.add_argument("--config", default=None)
    ap.add_argument("--resume-from", default=None)
    ap.add_argument("--install", action="store_true", help="copy the final model to models/ppo/")
    ap.add_argument("--no-rule-masks", action="store_true", help="no-mask ablation: rule masks M1-M4 off (13 5.3)")
    ap.add_argument("--install-dir", default="models/ppo")
    ap.add_argument("--lr", type=float, default=0.0, help="override ppo.learning_rate (fine-tuning from a cloned start)")
    ap.add_argument("--ent", default="", help="override entropy schedule, e.g. 0.002,0.0005")
    ap.add_argument("--stage-steps", default="", help="override the four stage budgets, e.g. 300000,300000,600000,800000")
    ap.add_argument("--live", default="", help="folder for live snapshots watched by the desktop viewer (python -m atc.viewer --watch-training)")
    ap.add_argument("--keep-bias", type=float, default=2.0)
    ap.add_argument("--clear-bias", type=float, default=1.5)
    ap.add_argument("--divert-bias", type=float, default=-4.0)
    train(ap.parse_args())


if __name__ == "__main__":
    main()
