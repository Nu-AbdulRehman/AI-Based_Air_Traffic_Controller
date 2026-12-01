# Build Guide: RL Controller ("the brain")

**Design docs (what and why):** `04_decision_module.md`, `01_interfaces.md`. **Exact rules:** `13_rl_design.md`: rewards §4, observation, actions and masks §5, training §6, evaluation §7.
**This file (how):** the Gymnasium env, observation builder, masks, reward, the baseline controllers, training, evaluation and the formatter, as code. (The filename is kept from the earlier plan because other docs link to it.)
**Other build docs:** simulator in `08_build_simulator.md`, 3D view and app in `10_build_3d_app.md`, tests in `11_acceptance_tests.md`. Schedule, setup and folder layout: `07_build_plan.md`.

All numbers come from `config/default.json`; none are hard-coded. Build-level choices are marked **[D#]** (`07` §2).

## 1. How the pieces connect [D7]
```
policy (PPO / rule-based / hold-everyone / random / null)
   │  action: 12 numbers, one per aircraft slot (each 0–9)
   ▼
AtcEnv.step(action) ── decode slots → flight_ids ── engine.apply() ── engine.advance(15 s)
   │                                                               │
   │  obs = obs.build(engine.observation())          events + snapshots
   │  mask = masks.build(engine.observation())                     │
   ▼                                                               ▼
(obs, reward, terminated, truncated, info)  ◄────── reward.step_reward(events, snapshots)
```
Every policy talks to the same `AtcEnv`, so PPO and the baselines are compared under identical rules and code. `python -m atc.run --policy <name>` and `atc.rl.evaluate` use the env too.

## 2. The environment (`rl/env.py`)
```python
class AtcEnv(gymnasium.Env):
    observation_space = Box(-inf, inf, shape=(OBS_DIM,), dtype=float32)
    action_space      = MultiDiscrete([10] * 12)
    def reset(self, seed=None, options=None): ...   # options: {"stage": k} or {"scenario": "config/scenarios/s12_fire_long_block.json"}
    def step(self, action): ...                     # 13 §4.5
    def action_masks(self) -> np.ndarray: ...       # shape (120,), dtype bool; MaskablePPO calls this
```
- **`reset`:** builds a scenario (`08` §2) from the seed and stage, or loads a fixed scenario file. It runs the engine until the first aircraft is in the scene, and returns the first observation.
- **`step`:**
  1. Map each slot to the `flight_id` it held in the **last returned** observation (stored in `self._slots`).
  2. Apply the actions. If two clearances are given in one step, keep only the one nearer the threshold (`13` §4.5).
  3. Advance 15 s of sim time and compute the reward.
  4. Build the new observation and slot map.
  5. `terminated = engine.done()`; `truncated = sim time > 3 h` (`13` §5.4).
- **`info`:** `reward_terms` (raw R1–R13 sums for this step) and, at the end, `outcomes` (per flight: landed / diverted / crashed, incidents).
- **Env options for ablations:**
  - `rule_masks=False` (no-mask);
  - `cv_source="assume_clear"` (no camera: the landing status is always `open`);
  - `eta_source="scheduled"` (no predictor: outside-scene ETAs = scheduled times, band 0).
- **Check:** `gymnasium.utils.env_checker.check_env(AtcEnv())` passes. A random masked agent runs 1,000 episodes without an exception.

## 3. Observation (`rl/obs.py`)
- Layout exactly as `13` §5.1. Keep the order in two constants, `AIRCRAFT_FEATURES` (one name per number) and `GLOBAL_FEATURES`; `OBS_DIM = 12 × len(AIRCRAFT_FEATURES) + len(GLOBAL_FEATURES)`. The report's feature list is printed from these constants, so it can't go stale.
- **Slots:** aircraft in the scene, sorted by `eta_now`; diverting, landed and crashed aircraft are left out; empty slots are all zeros with `present = 0`.
- **Units:** times in minutes, distances in NM, speeds in kt / 250, fuel in minutes. One-hot vectors for phase and complication. `VecNormalize` does the rest.
- **Source:** only the `Observation` dataclass from the engine (no truth; `test_boundary.py`).
- **Test (`test_obs.py`):** length = `OBS_DIM`; no NaN; slot 0 has the smallest `eta_now`; an aircraft's features move with it when the order changes.

## 4. Masks (`rl/masks.py`)
`build(observation, rule_masks=True) -> bool[12, 10]`, flattened to 120 for MaskablePPO.
- **Physical masks** (always): the list in `13` §5.3.
- **Rule masks M1–M4** (when `rule_masks=True`): the table in `13` §5.3.
- **Keep (action 0)** is always allowed, except where M4 forces a go-around. So every slot has at least one legal action.
- With `rule_masks=False`, an applied action that M1–M4 would have removed emits `RULE_VIOLATION` and plays out as `13` §5.3 describes.
- **Test (`test_masks.py`):** one hand-made observation per rule, checking that exactly the expected actions are removed (e.g. a fire flight before the FAF: hold removed, speed 170 / 220 / 250, vector and divert (if fuel allows) present).

## 5. Reward (`rl/reward.py`)
`step_reward(events, snapshots, cfg) -> (float, dict)`. A pure function: it never touches the engine.
- Loop over the step's events and add R1–R10 and R13 by the rules in `13` §4.3. Then add R11 and R12 from the 15 per-tick snapshots.
- Return `(0.01 × total, terms)`, where `terms` maps each ID to its raw sum.
- **Test (`test_reward.py`):** every row of `13` §4.3, §4.4 and §4.6 is a test case built from hand-made events. For example, a `GO_AROUND(cause=no_clearance, landing_status=open)` for an engine-out aircraft must give exactly −25.

## 6. Baseline controllers (`controllers/`)
Each is a class with `act(observation, mask) -> action[12]`, and each only picks unmasked actions.

### 6.1 Rule-based (`rule_based.py`): baseline and demo fallback
Runs every step:
1. **Priority classes:**
   - **P0** = MAYDAY (fire, engine-out, fuel MAYDAY);
   - **P1** = low fuel, medical;
   - **P2** = normal, NORDO;
   - **P3** = hydraulic.

   A hydraulic flight whose landing fuel margin is below 5 min moves up to P1.
2. **Target touchdown times** (priority-first insertion). Take flights in class order, and within a class by `eta_now` (first come, first served). Give each the earliest time that satisfies all of these:
   - ≥ its `earliest` (`13` §4.1: nominal speed, any active hold or vector cut short);
   - ≥ `now + est_block_left` while the landing status is closed / unknown;
   - at least the wake gap (120 s; 150 s M behind H) from every time already given;
   - for a P3 flight: no other flight's time in `[t, t + 600 s + wake gap]`.

   Flights that can't or shouldn't be moved get their `eta_now` **first**, before the class order: NORDO flights; flights already cleared; and flights past the FAF while the landing status is open. Otherwise priority insertion could send an on-final flight around to make room for an emergency just behind it.
3. **Needed delay** `d = target − eta_now` for each flight.
4. **Action per flight** (skip NORDO; only act when `|d| > 20 s` or the action type must change; first allowed choice wins):

   | Situation | Action |
   |---|---|
   | Cleared, landing status not open | go-around (forced by M4 anyway) |
   | Landing status closed / unknown **and** fuel < `rule_based.divert_fuel_min` (19) | divert |
   | Fire, landing status closed / unknown, `deadline_left < trip_min + rule_based.fire_divert_buffer_min` (3) | divert |
   | On final, first in order, within 3 NM, clearance allowed | cleared to land |
   | On final, landing status closed / unknown, and `eta_now < now + est_block_left` (it would arrive before the estimated reopening) | go-around |
   | On final, landing status closed / unknown, otherwise | keep (if the runway is still closed at 0.5 NM, the automatic go-around happens, penalty-free under closure) |
   | On final, `d > 60 s` (would arrive far too early behind the leader) | go-around |
   | Before the FAF, `d ≥ 220 s`, hold allowed | hold |
   | Before the FAF, `d ≥ 45 s`, vector allowed | vector |
   | Before the FAF, `d > 20 s`, not yet at 170 kt | speed 170 |
   | `d < −20 s`, hold or vector active | direct to FAF |
   | `d < −20 s`, before the FAF | speed 250 (220 if 250 is masked) |
   | otherwise | keep |

   Re-planned every step, so a flight that needs 2 min gets a vector in one step and a slow-down in the next. A flight whose hold is masked (emergencies) gets slowed and vectored; if it still arrives too early on a closed runway, it goes around on final. That is the low-fuel policy of `13` §2.
5. Any choice that the mask has removed becomes keep.

Config keys: `rule_based.divert_fuel_min`, `rule_based.fire_divert_buffer_min`, `rule_based.hysteresis_s` (values in the `13` §4.7 config block; the table above shows the defaults).

### 6.2 Hold-everyone (`hold_everyone.py`)
Same as rule-based, but with **no priority classes** (step 1 puts every flight in one class, ordered by `eta_now`), and step 4 replaces "vector" and "speed 170" with **hold** whenever `d > 20 s` and hold is allowed. When hold is masked (emergencies, after the FAF, stack full), it uses the rule-based action from the table.

### 6.3 Random (`random_masked.py`)
Picks uniformly among the allowed actions of each slot (seeded). Shows what the masks alone achieve.

### 6.4 Null (`null_policy.py`, tests only)
Keep everything, but clear to land whenever allowed. Used by `test_backsolve.py`.

### 6.5 PPO (`ppo_policy.py`)
Loads `models/ppo/model.zip` and `models/ppo/vecnormalize.pkl` (with `training=False`, `norm_reward=False`), normalises the observation with the saved statistics, and calls `model.predict(obs, action_masks=mask, deterministic=True)`.

## 7. Training (`rl/train.py`) [D9]
Settings exactly as `13` §6. Steps:
1. For each stage 0 → 3: create 8 envs with `SubprocVecEnv`, each `AtcEnv` with `options={"stage": k}` and its own training-seed stream (random seeds in 1–99,999). Wrap them in `VecNormalize(norm_obs=True, norm_reward=False, clip_obs=10)`. Stage budgets **[D19]**: 0.5 M, 0.5 M, 1 M, 1.5 M steps (`ppo.stage_steps` in config; 3.5 M in all, `13` §6).
2. **Stage 0:** `MaskablePPO("MlpPolicy", env, n_steps=2048, batch_size=512, n_epochs=10, learning_rate=3e-4, gamma=0.995, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01, policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), activation_fn=nn.Tanh), tensorboard_log="runs/tb")`.
   **Later stages:** `MaskablePPO.load(<previous stage's last model>, env=env)`, and load that model's `VecNormalize` statistics. The **last** model, not the best: "best" was judged on the previous stage's easier generator.
3. `model.learn(stage_steps, reset_num_timesteps=False, callback=[...])` with these callbacks:
   - `CheckpointCallback` every 250k steps → `models/checkpoints/`;
   - `MaskableEvalCallback` on **50** validation seeds every 100k steps, keeping the best model. Make a **new** one for each stage, so its best score starts over (returns from different stages' generators can't be compared). A rerun of a stage (step 4) reuses that stage's callback, so its best covers both runs;
   - a small **schedule callback** that, before each rollout, sets `model.ent_coef` (0.01 → 0.001) and `model.lr_schedule = constant_fn(lr)` (3e-4 → 0) linearly by `progress = min(1, model.num_timesteps / total_budget)`. `total_budget` starts as the sum of the planned stage budgets; a rerun adds its steps when it is decided, so the decay stretches over them. The `min(1, …)` keeps the learning rate from going below 0.

   *Why not SB3's built-in linear schedule:* with `reset_num_timesteps=False`, SB3 computes progress against each `learn()` call's own end (its `_setup_learn` adds the new steps to the old count), so a linear schedule would drop to 0 at the end of **every** stage. Check this once in the installed SB3 source in build stage 1.
   - The validation env is its own `VecNormalize(training=False, norm_reward=False)`. `MaskableEvalCallback` syncs its statistics from the training env before each evaluation. On a new best model, a `callback_on_new_best` also saves the current `VecNormalize` statistics next to `best_model.zip`, so the best model is never loaded with mismatched statistics.
4. **End of each stage:** evaluate on all **200** validation seeds. If the crash rate (crashed flights / all flights in those 200 episodes, the same unit as "crashes per 100 flights") is ≥ 2 %, run that stage once more with 50 % of its budget, then move on regardless. Print the per-term reward totals.
5. The **final model** is stage 3's best model on validation (`best_model.zip` plus the `VecNormalize` statistics saved next to it). Copy both to `models/ppo/`, together with the config hash, the package versions and the training seed.

**Commands:**
- `python -m atc.rl.train --stage 0 --steps 100000`: debug run (build stage 3).
- `python -m atc.rl.train --all-stages`: the real run.
- `tensorboard --logdir runs/tb`: curves.

**If the curves are flat** (`07` §6, risk "PPO doesn't learn"):
- check that clearance isn't masked by mistake;
- print `info["reward_terms"]` for 5 episodes;
- watch the replay of one episode;
- only then change hyperparameters.

## 8. Evaluation (`rl/evaluate.py`)
1. Run every controller of `13` §7 on the **500 test seeds** (950,001–950,500), using the stage-3 generator with every built complication (`13` §2.1), and on scenarios S1–S17. The recorder writes events + metrics only (no trajectories) to save disk space.
2. Write `models/ppo/eval_report.json` and CSVs with the metrics of `05`:
   - overall, per controller;
   - per complication type;
   - per scenario (pass / fail per controller, using the conditions in `11`).
3. **The demo controller rule [D11]**, printed at the end: `DEMO CONTROLLER: ppo` only if PPO has no more crashes + serious incidents than rule-based on the test seeds **and** passes every Must scenario; otherwise `rule_based`. The app reads this line from the report.
4. Ablations:
   - **no-mask:** a separately trained model, `models/ppo_nomask/`, same curriculum and budget;
   - **no camera, no predictor:** the main model with the env options from §2.

## 9. Formatter (`formatter.py`) [D13]
Turns each non-keep action into an instruction record (`01_interfaces.md`) with ICAO-style text:
- `{id}, reduce speed to {v} knots` / `{id}, increase speed to {v} knots`
- `{id}, turn {left|right} heading {hdg}, for spacing`
- `{id}, hold at {fix}, expect further clearance {hh:mm}` (expect = now + 4 min)
- `{id}, proceed direct to the final approach fix`
- `{id}, runway 1, cleared to land`
- `{id}, go around, {reason}`; forced by M4: `{id}, cancel landing clearance, go around, runway {blocked|status unknown}`
- `{id}, divert to ALTN, {reason}`

**Rationale** (written from the observation; the network gives no reasons, and the report says so). The first matching rule wins:
1. Landing status closed / unknown → `runway closed ({class}, ~{est} min left)` or `runway status unknown`.
2. Divert → `fuel {f} min, below divert limit` or `fire: {m} min to deadline`.
3. Gap to the aircraft ahead (difference in `eta_now`) below the wake gap → `spacing: {gap} s behind {leader}, needs {wake} s`.
4. An emergency aircraft is ahead → `priority to {leader} ({type})`.
5. Otherwise `sequencing`.

`target_slot` = the aircraft's `eta_now` after the instruction is applied. `status = superseded` is set on the previous record when a new instruction of another type replaces an active one (for example "direct" ending a hold).
