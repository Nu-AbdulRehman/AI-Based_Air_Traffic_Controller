# Handoff: AI-Based Air Traffic Controller (branch `dev-Asad`, 6 Dec 2026)

This note sums up the work on `dev-Asad` up to now: what exists, how to run it, what was measured, and what is still open.
Detailed design notes live in `Docs/biuld_plan/` (07 to 15). The Godot work is in `15_build_godot_sim.md`.

## 1. The system in one paragraph

A Python simulator (`atc_sim/`) flies real December 2024 arrivals into Atlanta (ATL, runway 27L). Three modules work
together, all running live inside the simulator:
- **Regression module:** an XGBoost model that predicts each flight's arrival time (P10 / P50 / P90).
- **CV module:** a runway camera CNN that sees debris, vehicles and aircraft on the runway.
- **RL module:** a PPO controller that gives the instructions (speed, hold, vector, go-around, divert).

A Godot 4 renderer (`atc_godot/`) draws the scene realistically (real terrain, real METAR weather, day and night). It is
also the runway camera that the CNN looks at.

```
real BTS flights + ASOS weather --> XGBoost ETA (live) ----------------------+
generated events (blocks, emergencies, low fuel, NORDO, unknown camera) --> simulator --> PPO decides
true runway state --> Godot renders 4 camera zones --> CNN (GPU) --> tracker -----+
```

## 2. What was built, by commit

| Commit | What |
|---|---|
| `15bdd34b` | Godot renderer phases 0-1: ATL airfield, sky, sun / moon, day / night |
| `34324bd0` | Phase 2: real terrain, forest, aircraft / vehicle / debris assets |
| `afc6d46e` | Phase 3: real ATL METAR weather (rain, fog, storms, cloud deck) |
| `6c2590a7` | Phase 4: Python simulator streams to Godot (`python -m atc.viewer --godot`) |
| `a54cf0d1` | Phase 5: CV dataset generator in Godot (`scripts/make_cv_dataset.py`) |
| `bb2dff42` | Phase 6: CNN fine-tuned on Godot patches; CV source `godot_cnn` |
| `d059b86f` | Both predictors live in the simulator; Godot live camera (`godot_cnn_live`) is the default |
| `2a7f613c` | Live runs loop forever; CNN on the GPU; this handoff |
| `ea4ad852` | Panda3D desktop simulator removed: Godot is the only 3D simulator (CLI and Streamlit) |
| `bb466f7c` | Streamlit Run: one episode, buttons disabled while running; replay is a Godot-rendered video (temporary); Godot replay window closes at the end |
| `af23389a` | Module demos: Model Stats / Live Demo toggle; CV sheets; Live Demo streams the live camera, regression and RL curves |
| `97a315ba` | Godot view 2 = whole runway from high; ground sequences (taxi to gate or 27R take-off, vehicles drive in and out, debris dropped); cloud deck hidden above its base; always-on lights (aircraft nav, vehicle beacons, tower, guard, threshold / approach), the rest at night or in bad weather |
| `33b6a654` | Godot HUD (help ?, ATC log with flight tags and minimize, Vehicle / Debris / Create / Update buttons with cooldowns, follow view); Streamlit Close 3D simulator button; chase camera lets go after the landing roll; live simulation in a worker thread so Godot gets steady 30 fps frames |
| `2727b8d4` | HUD: event buttons panel at the bottom right, same 12 px gap from the bottom edge as the ATC log |

Also pushed to `origin/dev-Abdul` (`ee948fe4`): `CNN/model.py` takes `pool="avg"` (default) or `pool="max"`. The
fine-tuned `best.pt` needs `pool="max"`. Max pooling has no weights, so loading it with the wrong pooling gives no error,
only wrong answers.

## 3. How to run (PowerShell, from `atc_sim/`)

```powershell
venv\Scripts\Activate.ps1
python -m atc.viewer                                      # live run in Godot, loops forever (close the window to stop)
python -m atc.viewer --scenario s03_touchdown_blocked
python -m atc.viewer --once                               # a single episode
python -m atc.run --policy ppo --seed 950001 --out runs/demo   # no window, one run folder
streamlit run app/streamlit_app.py                        # dashboard, http://localhost:8501
pytest tests/                                             # tests use the fast "noisy" camera automatically
```

Two Godot windows open in a Godot live run. The large one is the 3D view. The small 256 x 256 one is the runway camera,
and it restarts itself if it is closed.

For long jobs, use saved CNN answers instead of the live camera:
`$env:ATC_CV_SOURCE = "godot_cnn"` (or `noisy`). Remove it with `Remove-Item Env:ATC_CV_SOURCE`.

## 4. Camera sources (`cv_source` in `config/default.json`)

| Source | What it is |
|---|---|
| `godot_cnn_live` (default) | Godot renders the 4 watch zones every 5 s of sim time (real weather, sun, persistent objects); the CNN classifies them |
| `godot_cnn` | Replays the CNN's saved test answers, matched on class, time of day and weather (fast) |
| `noisy` | Simulated camera with fixed miss / false-alarm rates (what PPO was trained with) |
| `patch_pool`, `assume_clear` | The CV dev's real-photo predictions; no camera |

## 5. Results

**CNN (dataset v2, 25,000 Godot patches, 256 px, max pooling), held-out test set:**
- accuracy 94.0 %; not-clear recall 92.7 %; not-clear precision 99.7 %
- recall by class: clear 99.3 %, aircraft 97.8 %, vehicle 90.7 %, debris 88.5 %
- by time: day 93.9 %, dusk 94.7 %, night 93.6 %. By weather: clear 95.1 %, fog 91.6 %, rain 95.5 %.
- The CV dev's model before fine-tuning scored 30.2 % on Godot images.

**PPO on the 19 hand-written scenarios:** 16 / 19 pass with `godot_cnn`, the same as with `noisy`. Both fail s07b, s10
and s16, which were failing before. With the **live** Godot camera and the GPU CNN it is also 16 / 19, with the
same 3 failures. All 19 took about 13 minutes (22-54 s each). Details are in `atc_sim/runs/phase6_scenarios.json`.

**Live mode timing (RTX 3050 laptop):** about 9 s to start the camera window once. Then per camera frame: render 81 ms
and CNN 19 ms on the GPU (315 ms on one CPU thread). That keeps up with about 50x real time. Scenario s03 with PPO: the
block was confirmed after 3 frames, and 8 / 8 flights landed.

**Live regression:** gives the same ETAs as the saved predictions (difference < 0.001 s).

**Events in live runs:** these are generated, because flight databases do not record them. In 100 generated episodes:
- debris 37 %, vehicle 20 %, aircraft on runway 14 %, camera unknown 31 %
- low fuel 36 %, hydraulic 21 %, medical 24 %, engine out 20 %, fire 14 %, NORDO 9 %
- 97 % of episodes have at least one event

More can be set up before a run in Streamlit (Block settings, Per-plane overrides).

## 6. Important lessons

- **Out-of-memory crash when training the CNN.** Loading all 20,000 patches with `np.stack` plus a float copy (about
  12 GB) froze the 12 GB laptop. A memory map also grew without limit. The fix is plain file reads from a `.npy` cache
  (`Patches` in `scripts/train_godot_cnn.py`), which use about 1.5 GB of RAM.
- **Debris recall of 50 % in dataset v1.** 26 % of debris lay outside the zoomed view, so those images were labelled
  wrong. The camera now re-aims at an object that is out of view. Hard debris types were also drawn more often.
- **Average vs max pooling.** Averaging over the whole image dilutes a 15 px piece of debris to almost nothing; max
  pooling keeps it.

## 7. Open items

- **Security:** an API key is exposed in `origin/dev-Saliha:arrival-time-predictor.ipynb` (cell 9). The key owner must
  revoke it and remove it from the notebook history.
- PPO was trained with the `noisy` camera and was not retrained with the CNN (decision: training is done).
- `tests/test_rl.py::test_config_matches_doc_block` fails on Windows with a `UnicodeDecodeError`. It reads the doc
  without `encoding="utf-8"`. This failure was there before this work.
- Local `dev-Abdul` has one commit that was never pushed (`Added Requirements.txt`). Push it only if the CV dev wants it.
- Disk C: is about 95 % full. The CNN cache `CNN/data/sim/cache_*_256.npy` (about 4.9 GB) can be deleted; training
  rebuilds it.
- The `CNN/` folder (datasets, CV dev's venv) is not tracked on this branch. Do not commit it.
- The full 500-seed evaluation with the live camera would take many hours. Use `ATC_CV_SOURCE=godot_cnn` for it.

## 8. Where things are

| Path | What |
|---|---|
| `atc_sim/atc/sim/engine.py` | Simulator core |
| `atc_sim/atc/sim/camera.py` | Camera sources (`LiveCNNCV`, `GodotCNNCV`, `NoisyCV`, ...) |
| `atc_sim/atc/godot_camera.py` | Starts the Godot camera window; renders and classifies frames |
| `atc_sim/atc/cnn.py` | `RunwayCNN` and the model loader (`models/godot_cnn/`) |
| `atc_sim/atc/regression.py`, `atc/sim/scenario.py` | XGBoost predictor; live ETA in `build_traffic` |
| `atc_sim/atc/sim/complications.py` | Event generator |
| `atc_sim/atc/viewer/source.py` | `LiveSource`, `LoopSource` (looping), `ReplaySource`, `TrainingSource` |
| `atc_sim/atc/godot_link.py` | Streams the simulation to the Godot 3D view |
| `atc_godot/scripts/dataset.gd` | Dataset generator and the live camera server (`serve`) |
| `atc_sim/scripts/` | `train_regression.py` (`--no-train`), `make_cv_dataset.py`, `train_godot_cnn.py` |
| `atc_sim/models/` | `ppo/`, `regression/`, `godot_cnn/` |
