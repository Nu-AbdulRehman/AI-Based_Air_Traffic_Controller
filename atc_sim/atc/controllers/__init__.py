from .rule_based import HoldEveryone, RuleBased
from .simple import FixedPath, NullPolicy, RandomMasked

# Controllers offered in the viewer and the Streamlit app. The others stay for tests, evaluation and BC training.
UI_POLICIES = ["ppo", "fixed_path"]


def make(name, cfg, **kw):
    if name == "fixed_path":
        return FixedPath(cfg)
    if name == "rule_based":
        return RuleBased(cfg)
    if name == "hold_everyone":
        return HoldEveryone(cfg)
    if name == "random":
        return RandomMasked(cfg, seed=kw.get("seed", 0))
    if name == "null":
        return NullPolicy(cfg)
    if name == "ppo":
        from .ppo_policy import PPOPolicy
        return PPOPolicy(cfg, model_dir=kw.get("model_dir"))
    raise ValueError(f"unknown policy {name}")
