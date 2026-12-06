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
# web version (no Godot): docker build -f atc_sim/Dockerfile -t atc-app .  (from the repo root), see Docs/biuld_plan/16_deploy.md
python -m atc.viewer                                   # 3D simulator (Godot), live run (see below)
```

## 3D simulator (`python -m atc.viewer`, Godot)
The real simulator and controller run live and are drawn at the real ATL airfield in Godot (`atc_godot/`): real
terrain, aircraft, runway obstructions, and the real weather and daylight of that December 2024 day. A small second
window is the live runway camera the CNN looks at. The Streamlit app is the dashboard.
```bash
python -m atc.viewer                                     # random scenario seed 950001, trained PPO controller
python -m atc.viewer --policy fixed_path                 # no controller: planes fly their planned route, react to nothing
python -m atc.viewer --scenario s03_touchdown_blocked    # one of the hand-written scenarios
python -m atc.viewer --replay runs/demo_rb               # replay any finished run folder
python -m atc.viewer --help                              # all options (speed, --out, --no-save, --once)
```
Live runs never stop on their own: each finished episode is saved (`runs/viewer_<time>/ep001`, `ep002`, ...) and
the next starts (random traffic: next seed; a scenario: again). Add `--once` for a single episode. Closing the window
simulates the rest of the current episode without drawing and saves it.
Camera source: `"cv_source"` in `config/default.json` is `godot_cnn_live` (default: Godot renders the runway camera
views every 5 s and the CNN in `models/godot_cnn/` classifies them; opens a small Godot window), `godot_cnn` (the same
CNN's saved test answers, fast), `noisy` (simulated camera), `patch_pool` or `assume_clear`. Override for one command
with `ATC_CV_SOURCE`, e.g. `ATC_CV_SOURCE=godot_cnn python -m atc.rl.evaluate` (the tests use `noisy`).
ETA predictions: generated traffic runs the regression model (`models/regression/`) on each flight's inputs when the
scenario is built (`data/arrivals_dec.parquet` carries the inputs; rebuild it with `python scripts/train_regression.py --no-train`).
- **Controls (Godot window):** F = chase the next aircraft still flying or on its landing roll (F on the last one =
  free camera; the camera lets go once a plane turns off the runway and moves on to the next one), H = help panel,
  Esc = close a HUD form, 1-6 = views (1 = **Far end**, the default: low behind the far end of 27L, looking east, so
  arrivals come straight at the camera; 2 = Runway, high beyond the far end; 3 = Overview; 4 = Terminal; 5 = Approach;
  6 = Threshold), WASD / QE = move (Shift = fast), right-drag = look. `-` / `+` = slower / faster, Space = pause / resume.
- **View and speed bar (top centre of the Godot window):** buttons for the 6 views and **Chase** (same as F), and
  the playback speed: Pause, 5x, 10x, 30x, 60x, 120x (simulated seconds per real second; `--speed` only sets the
  start value). Works for live runs and replays; the buttons and keys are hidden while a video is being recorded.
- **On-screen panels (Godot window, `atc_godot/scripts/hud.gd`):** `?` top left (hover, or press H) shows the run
  information and the keys. Bottom left: the log of ATC instructions, each with a tag in the flight's tail colour
  (scrollable, 3-4 lines; the -/+ button top right of the box shrinks it to the newest line). Bottom right (live runs): **Vehicle** (a vehicle crosses the runway), **Debris**, **Create** (add an arrival: weight class,
  entry bearing, fuel, emergency) and **Update** (set an airborne flight's fuel or give it an emergency). A button
  is disabled while its last event is still going on. When chasing an aircraft (F) the log shows only that flight's
  instructions and events, and its tag is top right. Every button press is an intervention: the run is marked modified.
- **Smooth live view:** a live run simulates in a worker thread (`LiveSource.advance_to(t, wait=False)`), so a slow
  decision step (PPO, the live CNN camera, about 0.4 s) never holds up the 30 frames a second sent to Godot. Tests and
  Streamlit's Run button still step in the calling thread.
- **Ground movements (`atc/ground.py`):** nothing pops in or out. Landed aircraft roll out, exit and taxi on the real
  ATL taxiways to a gate (70 %) or to 27R, where they take off and climb away. A vehicle or aircraft blocking the runway
  drives in from the airfield, arrives as the block starts and drives back when it ends. Debris is dropped by a
  vehicle, or was left by a landing that rolled over the spot just before. Live runs simulate 180 s ahead of the view
  so a vehicle can set off before its block starts. View logic only: the simulator's blocks and times are unchanged.
- **Lights:** always on: aircraft navigation lights (red / green wing tips, white tail) and anti-collision beacons,
  vehicle warning beacons, the tower (red obstruction lights, lit cab), runway guard lights at the holding points, 27L
  threshold / end bars and approach lights. The rest (runway edge and centre line, taxiway lights, apron floodlights,
  office windows, aircraft landing lights) come on at night and in bad weather (rain, drizzle, snow, storms, fog or mist,
  visibility under 8 km, overcast). The CV camera window keeps the lighting the CNN was trained with.
- **Events:** set them up before the run (Streamlit "Block settings" and "Per-plane overrides"); generated traffic also
  brings its own (runway blocks, emergencies, low fuel, NORDO, camera unknown).
- **Watch the AI learn:** `python -m atc.viewer --train` starts PPO training from zero in the background and flies one
  episode at a time with the newest snapshot (`--watch-training DIR` for a training started with
  `python -m atc.rl.train --all-stages --live DIR`). It never touches the installed model in `models/ppo/`.
- **From the dashboard:** Simulation tab → set up the run → "Run" simulates one episode and shows it as a video
  rendered in Godot (60×; a Godot window opens and closes by itself while it renders, about a minute). The video is
  temporary: only the latest one is kept, in the browser session's memory, and nothing is written to the run folder. "Open in 3D simulator (Godot)" starts the endless live run with that setup; "Show this run below"
  loads the latest saved episode (and renders its video). "Close 3D simulator" closes the Godot windows (it creates the
  stop file named in `ATC_VIEWER_STOP`); like closing the window, the current episode still finishes headless and is saved. "Open this replay in the 3D simulator (Godot)" plays a run
  in the Godot window, which closes at the end. The windows open on the computer that runs Streamlit.
  The video needs ffmpeg from `imageio-ffmpeg` (`requirements.txt`).
- **Module demos tab:** a toggle at the top switches between "Model Stats" and "Live Demo".
  Live Demo (needs a run: the Run button's, or a Godot live run): while it runs, the page reads `<run>/live.json`
  and `live_cam.png` once a second (written by `atc/live.py` from `Episode.step`) and shows the live runway camera
  with the CNN's answers, the regression predicted-vs-actual chart and the RL return / crash rate / incident rate.
  After the run: the same charts for the whole run, plus the CV confusion matrix, accuracy by condition and a 4 x 4
  sheet of the run's own camera images (`cv_frames.csv`, `cv_samples/`; live camera source only). The Run button's
  simulation now runs in a background thread so the page stays live.
  Model Stats shows fixed results: the regression ETA chart, the CV sheet (16 held-out test images in
  `models/godot_cnn/demo/` and the same images labelled by the CNN) with the whole-test-set confusion matrix and
  accuracy by condition, and the RL evaluation and training curves.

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
| Streamlit app (Godot replay video, results tables) | `app/streamlit_app.py`, `atc/godot_link.py` (`record`) |
| 3D simulator (Godot renderer, live camera), shared display logic | `atc/viewer/`, `atc/godot_link.py`, `atc/godot_camera.py`, `atc_godot/`, `atc/view3d/common.py`, `atc/episode.py` |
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
