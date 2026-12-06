# atc_sim: simulator + RL decision module

Everything of ours lives in this folder (see `Docs/biuld_plan/07_build_plan.md`). Python 3.13, venv in `.venv/`.

## Quick start (from `atc_sim/`)
```bash
source .venv/bin/activate
python scripts/train_regression.py                     # regression module: download ATL data, train on GPU -> data/arrivals_dec.parquet
python scripts/make_scenarios.py                       # writes config/scenarios/s01..s17
python -m atc.run --seed 950001 --policy rule_based --out runs/demo   # one run + run folder
pytest tests/                                          # unit tests + the 17 scenarios
python -m atc.rl.train --stage 0 --steps 100000        # debug training run
python -m atc.rl.train --all-stages --install          # full curriculum (3.5 M steps), copies the model to models/ppo/
python -m atc.rl.evaluate                              # 500 test seeds, every controller -> models/ppo/eval_report.json
python -m atc.batch --runs 100 --policy rule_based     # batch table for the app
streamlit run app/streamlit_app.py                     # the app (dashboard)
python -m atc.viewer                                   # desktop 3D simulator, live run (see below)
```

## Desktop 3D simulator (`python -m atc.viewer`)
A Panda3D window that runs the real simulator and controller live, at 60 fps. The Streamlit app is the dashboard.
```bash
python -m atc.viewer                                     # random scenario seed 950001, trained PPO controller
python -m atc.viewer --policy fixed_path                 # no controller: planes fly their planned route, react to nothing
python -m atc.viewer --scenario s03_touchdown_blocked    # one of the 17 hand-written scenarios
python -m atc.viewer --replay runs/demo_rb               # replay any finished run folder
python -m atc.viewer --godot                             # same run in the realistic Godot renderer (real ATL, real weather; add --replay RUN)
python -m atc.viewer --help                              # all options (speed, window size, --out, --no-save)
```
Live runs never stop on their own: each finished episode is saved (`runs/viewer_<time>/ep001`, `ep002`, ...) and
the next starts (random traffic: next seed; a scenario: again). Add `--once` for a single episode.
Camera source: `"cv_source"` in `config/default.json` is `godot_cnn_live` (default: Godot renders the runway camera
views every 5 s and the CNN in `models/godot_cnn/` classifies them; opens a small Godot window), `godot_cnn` (the same
CNN's saved test answers, fast), `noisy` (simulated camera), `patch_pool` or `assume_clear`. Override for one command
with `ATC_CV_SOURCE`, e.g. `ATC_CV_SOURCE=godot_cnn python -m atc.rl.evaluate` (the tests use `noisy`).
ETA predictions: generated traffic runs the regression model (`models/regression/`) on each flight's inputs when the
scenario is built (`data/arrivals_dec.parquet` carries the inputs; rebuild it with `python scripts/train_regression.py --no-train`).
- **Controls:** space = play / pause, keys 1-5 or the buttons = 5 / 10 / 30 / 60 / 120×, click a plane / label / traffic row
  to select it, Esc clears, left / right = 30 s (replay only).
- **Intervene (live runs):** block a runway segment, set the camera to "unknown", or give the selected plane an
  emergency or low fuel. The controller reacts at its next 15 s decision. Every intervention is written to
  `config.json` (`_run.interventions`) and the run is marked **modified truth**. The simulator runs up to 20 s ahead of
  what you see, so an intervention lands at the simulator's time (a few seconds "early" at slow speeds), and an
  emergency button does nothing for a plane that has already landed in the simulator but is still drawn on short final.
- **Saving:** a live run is written as a normal run folder when the episode ends, when you press "Finish run and save",
  or when you close the window (the rest of the episode is then simulated without drawing). Default folder
  `runs/viewer_<date>_<time>`, or `--out DIR`, or `--no-save`.
- **Watch the AI learn (train from scratch):** `python -m atc.viewer --train` starts PPO training from zero in the
  background (all 4 curriculum stages, about 1-1.5 h) and opens the window. Every ~12,000 training steps (~20-30 s) training saves a
  snapshot of the network; the window flies one episode at a time with the newest snapshot, sampling actions at random
  from the network's probabilities exactly like training does (trial and error). The bottom-right panel shows the stage,
  steps, a learning curve (episode return) and the landed / diverted / crashed share of recent training episodes.
  Closing the window stops training; its files stay in `runs/train_live_<time>/` (`train.log`, `checkpoints/`, `stage*/`).
  Options: `--greedy` (show the most likely action instead), `--train-envs 4` (lighter on the laptop),
  `--train-args "--stage 0 --steps 300000"` (only the easiest stage), `--keep-training`, and
  `--watch-training runs/train_live_<time>/live` to watch a training started with `python -m atc.rl.train --all-stages --live <dir>`.
  It never touches the installed model in `models/ppo/`.
- **From the dashboard:** Run tab → "Open in 3D simulator" starts the window with the same setup; when you close it,
  "Show this run below" loads its results. Under a browser replay, "Open this replay in the desktop simulator" opens it in the window.
  The window opens on the computer that runs Streamlit (fine for local use).

## What exists
| Part | Where |
|---|---|
| Regression module (XGBoost P10/P50/P90, ATL only, GPU train, GPU-or-CPU inference) | `atc/regression.py`, `scripts/train_regression.py`, `models/regression/` |
| Simulator (1-D aircraft, fuel, runway, camera, tracker, events, tick loop) | `atc/sim/`, `atc/tracker.py` |
| Complications C1-C14 + generator + solvability check | `atc/sim/complications.py`, `atc/sim/scenario.py` |
| Gymnasium env, observation, masks, reward, curriculum | `atc/rl/` |
| PPO training / evaluation | `atc/rl/train.py`, `atc/rl/evaluate.py` |
| Controllers: PPO, rule-based, hold-everyone, random, null | `atc/controllers/` |
| Formatter (ICAO text + rationale), run recorder | `atc/formatter.py`, `atc/recorder.py` |
| 3D replay in the browser (three.js) + Streamlit app | `atc/view3d/`, `app/streamlit_app.py` |
| Desktop 3D simulator (Panda3D + Dear ImGui), shared display logic | `atc/viewer/`, `atc/view3d/common.py`, `atc/episode.py` |
| 17 scenarios + pass conditions | `config/scenarios/`, `atc/scenario_checks.py` |

## Results (500 test seeds, stage-3 generator, 4,917 flights)
| Controller | crashes / 100 flights | serious incidents / 100 | emergencies in time | mean delay (min) |
|---|---|---|---|---|
| rule-based (**demo controller**, rule D11) | 0.24 | 1.28 | 98.2 % | 8.4 |
| PPO (behaviour-cloning start + PPO fine-tune, 2.0 M steps) | 0.31 | 2.05 | 98.0 % | 7.7 |
| hold-everyone | 0.83 | 2.20 | 92.6 % | 8.3 |
| random (masked) | 10.07 | 14.03 | 80.7 % | 2.0 |
| PPO, no camera (landing status always open) | 28.05 | 1.87 | 77.8 % | 5.0 |
| PPO, no predictor (scheduled ETAs) | 0.28 | 2.18 | 97.8 % | 8.0 |

PPO passes 16 of the 19 scenario files and fails three Must scenarios (S7b, S10, S16), so rule D11 keeps the rule-based controller as the
live demo controller. Training from scratch did not work (the agent learned to divert everyone); see `Docs/biuld_plan/07_build_plan.md` D26.

**Controller menu (viewer and Streamlit):** only `ppo` and `fixed_path` are offered for now. `fixed_path` means no
controller: every plane flies its planned route and takes its landing clearance at the clearance point, with no
holds, vectors, speed changes, go-arounds or diversions, and with the safety rule masks M1-M4 turned off. It never
reacts to a complication, so it shows what the AI is solving. The other controllers stay in `atc/controllers/` for tests,
evaluation and behaviour cloning, and still work with `python -m atc.run --policy rule_based`.

Not built (cut order): wind (C15), bird strike (C16; S17 is emulated), the no-mask ablation model (`python -m atc.rl.train --all-stages --no-rule-masks --install-dir models/ppo_nomask`, not run), swapping in the other devs' real files (nothing delivered).

See `Docs/biuld_plan/07_build_plan.md` section 2 (D21-D25) for the build decisions that go beyond the design docs.
