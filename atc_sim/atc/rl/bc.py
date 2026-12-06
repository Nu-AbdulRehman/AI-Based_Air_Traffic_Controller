"""Warm start: clone the rule-based controller into the PPO network, then let PPO improve it.

  python -m atc.rl.bc --out runs/bc --episodes 1500
  python -m atc.rl.train --all-stages --resume-from runs/bc/stage --install
The cloned model is a normal MaskablePPO model (same network), so PPO continues from it.
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sb3_contrib import MaskablePPO
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from .. import config as config_mod
from ..controllers import make
from .env import AtcEnv

ROOT = Path(__file__).resolve().parents[2]


def collect(cfg, episodes, seed0=1):
    pol = make("rule_based", cfg)
    obs_l, mask_l, act_l, ret_l = [], [], [], []
    gamma = cfg["ppo"]["gamma"]
    for ep in range(episodes):
        stage = ep % 4
        env = AtcEnv(cfg, stage=stage) if ep < 4 else env
        if env.stage != stage:
            env.stage = stage
        o, _ = env.reset(seed=seed0 + ep, options={"stage": stage})
        done = False
        o_ep, m_ep, a_ep, r_ep = [], [], [], []
        while not done:
            mask = env._mask_full
            act = pol.act(env.observation_dc, mask)
            o_ep.append(o.copy()); m_ep.append(env.action_masks()); a_ep.append(act.copy())
            o, r, te, tr, _ = env.step(act)
            r_ep.append(r)
            done = te or tr
        g, rets = 0.0, []
        for r in reversed(r_ep):
            g = r + gamma * g
            rets.append(g)
        obs_l += o_ep; mask_l += m_ep; act_l += a_ep; ret_l += rets[::-1]
    return (np.array(obs_l, np.float32), np.array(mask_l, bool), np.array(act_l, np.int64), np.array(ret_l, np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=1500)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--out", default="runs/bc")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(4)
    cfg = config_mod.load()
    pp = cfg["ppo"]
    O, M, A, R = collect(cfg, a.episodes)
    print(f"collected {len(O)} steps from {a.episodes} rule-based episodes", flush=True)
    venv = DummyVecEnv([lambda: AtcEnv(cfg, stage=0)])
    vn = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0)
    vn.obs_rms = RunningMeanStd(shape=O.shape[1:])
    vn.obs_rms.update(O.astype(np.float64))
    model = MaskablePPO("MlpPolicy", vn, n_steps=pp["n_steps"], batch_size=pp["batch_size"], n_epochs=pp["n_epochs"],
                        learning_rate=pp["learning_rate"], gamma=pp["gamma"], gae_lambda=pp["gae_lambda"], clip_range=pp["clip_range"],
                        ent_coef=pp["ent_coef"][0], seed=a.seed, device="cpu",
                        policy_kwargs=dict(net_arch=dict(pi=list(pp["net_arch"]), vf=list(pp["net_arch"])), activation_fn=nn.Tanh))
    On = np.clip((O - vn.obs_rms.mean.astype(np.float32)) / np.sqrt(vn.obs_rms.var.astype(np.float32) + 1e-8), -10, 10).astype(np.float32)
    ret_scale = float(R.std() + 1e-6)
    opt = torch.optim.Adam(model.policy.parameters(), lr=1e-3)
    n = len(On)
    idx = np.arange(n)
    rng = np.random.default_rng(a.seed)
    tO, tM, tA, tR = torch.tensor(On), torch.tensor(M.reshape(n, -1)), torch.tensor(A), torch.tensor(R)
    for ep in range(a.epochs):
        rng.shuffle(idx)
        tot_pi = tot_v = 0.0
        for i in range(0, n, 512):
            b = torch.tensor(idx[i:i + 512])
            dist = model.policy.get_distribution(tO[b], action_masks=tM[b].numpy())
            logp = dist.log_prob(tA[b])
            values = model.policy.predict_values(tO[b]).flatten()
            loss_pi = -logp.mean()
            loss_v = nn.functional.mse_loss(values, tR[b])
            loss = loss_pi + 0.5 * loss_v
            opt.zero_grad(); loss.backward(); opt.step()
            tot_pi += loss_pi.item() * len(b); tot_v += loss_v.item() * len(b)
        print(f"epoch {ep}: policy NLL {tot_pi / n:.4f}  value MSE {tot_v / n:.4f}", flush=True)
    out = ROOT / a.out / "stage"
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "last_model.zip")
    with open(out / "last_vecnormalize.pkl", "wb") as f:
        pickle.dump(vn, f)
    print("saved", out)


if __name__ == "__main__":
    main()
