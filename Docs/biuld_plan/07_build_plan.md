# Build Plan: Master (facts, decisions, layout, setup, schedule, risks)

**Rewritten 1 Dec 2026 for the RL controller. Deadline 6 Dec 2026.** This plan covers **our part only**: the simulator (as a Gymnasium environment) and the decision module, which is **one PPO agent trained in that simulator**. Both are built on git branch `dev-Asad`. The regression and CV modules are built by the other two devs; how we connect to their work is in `12_handoffs.md`.

## 0. Who builds what, and how the docs are separated

### Who builds what
| Part | Built by | Lives in | Design doc |
|---|---|---|---|
| Simulator + Gymnasium env, complications, RL controller (PPO), rule-based baseline, 3D view, app, batch evaluation | **us, branch `dev-Asad`** | `atc_sim/` and `Docs/biuld_plan/` | `01`, `04`, `05`, `06`, `13` |
| Regression module (arrival-time predictor) | the regression dev | their own branch and folder | `02` |
| CV module (runway obstruction detector) | the CV dev (branch `dev-Abdul` already has a `CNN/` folder) | `CNN/` | `03` |

**Our simulator and controller do not wait for the other two modules.** Today they use the regression CSV that already exists and a simulated camera (`NoisyCV`). When the other devs deliver, we swap their files in through config, with no code changes (`12_handoffs.md`).

**Branch rules** (so our merge never conflicts with theirs):
1. Work on `dev-Asad`. Everything we add goes in **`atc_sim/`** and **`Docs/`**.
2. Don't create or edit a root `.gitignore` or root `requirements.txt`. `dev-Abdul` already has a root `.gitignore` and a `CNN/requirements.txt`, and a second file with the same name would conflict when the branches merge. Ours are `atc_sim/.gitignore` and `atc_sim/requirements.txt`.
3. **Only files cross the boundary**, in the formats of `12_handoffs.md`. Our code never imports the other devs' code. The one exception: the app's "Module demos" tab may call their code, wrapped so the app still runs when it is missing.
4. When and how `dev-Asad` merges into `dev` or `main` is for the team to agree. This plan only makes sure our changes sit in their own folder.

### How the docs are separated
| Kind | Files | Answers |
|---|---|---|
| **Design** (what and why) | `00`–`06` | What each part does, data contracts, what counts as success. Updated 1 Dec for the RL controller |
| **RL spec** (exact rules) | `13_rl_design.md` | Complications, fuel model, rewards, observation, actions, masks, training and evaluation settings. **The only home of these numbers** |
| **Build plan** (this file) | `07_build_plan.md` | Facts found in the data, build-level decisions, folder layout, setup, schedule, risks |
| **Build guides** (how) | `08_build_simulator.md`, `09_build_decision.md`, `10_build_3d_app.md` | How each part is built, file by file |
| **Tests** | `11_acceptance_tests.md` | Scenarios S1–S17 and the other tests |
| **Handoffs** | `12_handoffs.md` | What we need from the regression and CV devs, in which file format, by when |

Rules:
1. **One concern per file.** Open only the file for the part you are touching.
2. **Link, don't copy.** A number lives in one place (usually `13`); the others point to it.
3. **Design docs and `13` win** on scope and rules. Anything the build docs decide beyond them is listed once, in section 2 below.
4. **Code parts talk only through** `atc/contracts.py` (the tables in `01_interfaces.md`) and the event types in `13` §4.

## 1. Facts found while planning (read before coding)
| # | Finding | Effect on the plan |
|---|---|---|
| F1 | `Regression Module/results/arrival_table_dec.csv` (a local file next to the repo folder, **not in git**; 76,403 rows) has **no `actual_arrival` column**. Its columns are `flight_id, weight_class, scheduled_arrival, predicted_arrival, predicted_delay, eta_p10, eta_p90, priority, flags, Dest`. | The data join with `bts_clean.parquet` (`ArrDelay`, `FlightDate`, `Reporting_Airline`, `Flight_Number_Reporting_Airline`, `Dest`, `CRSArrTime`, `CRSDepTime`) fills it in (`08` §1). We ask the regression dev to add the column (`12`). If it appears, the join is skipped |
| F2 | Each `flight_id` ends in a float suffix, e.g. `AA2548.0` | Strip `.0` → `AA2548` |
| F3 | Real hub traffic runs at 60–107 arrivals per hour (ATL, 15 Dec), spread over several runways. One runway with a 2–2.5 min wake gap handles **about 20–30 per hour** | The scenario builder **samples N flights** at a chosen density instead of replaying a whole airport-day (`08` §2) |
| F4 | **92 %** of flights carry the `uncertain` flag (P90 − P10 > 15 min). Weight classes are 98.8 % M and 1.2 % H; there is no L or J | The band width goes into the observation for outside-scene arrivals; the wake matrix only needs M/H entries |
| F5 | Priority is already in the CSV (1,476 `low_fuel`, about 2 %) | Those flights get complication C1 (low entry fuel; curriculum stages 1–3). The generator adds more C1 flights and the other complications (`13` §2.1) |
| F6 | The CV dev's work is not finished: `dev-Abdul` has patch-making scripts and a patch index (`CNN/data/patches/index.csv`), but no trained CNN and no predictions yet | The camera is `NoisyCV` by default, behind the same interface the real patch lookup (`PatchPoolCV`) will use (`08` §5) |
| F7 | System Python 3.13 has no pandas, pyarrow, scikit-learn, streamlit, plotly, torch or the RL libraries | Create a venv in build stage 1 (section 4) |
| F8 | **The 3D view is a core requirement** (user, 1 Dec): a greyscale 3D world with **minimal surface models** (low-poly meshes) | 3D replay is Must; polish (fades, gap indicators, click-to-select) is Stretch |
| F9 | Checked 1 Dec: torch 2.15, gymnasium 1.4, stable-baselines3 2.9.2 and sb3-contrib 2.9.2 are published for Python 3.13 | `MaskablePPO` is available; build stage 1 runs a smoke test with a `MultiDiscrete` action and masks |
| F10 | The laptop has **12 CPU cores** and 30 GB RAM, no GPU needed | Train with **8 parallel envs** on CPU; one full curriculum run ≈ 1 h if the throughput gate passes (`13` §6) |
| F11 | Checked 2 Dec: the CSV holds only **ATL (28,897), DFW (25,025) and ORD (22,481)** arrivals, dates 1–31 Dec 2024 | Training draws one of these three airports and a day (D15). At night a window can hold fewer than N flights |

## 2. Build-level decisions
The design docs and `13` define the system. The choices below are made at build level; if a row is wrong, change the row **and** the doc it points to.

| # | Decision | Why | Explained in |
|---|---|---|---|
| D1 | Sample N flights (default 12) at a chosen density from a BTS Dec window | One runway can't take a hub's flow (F3) | `08` §2 |
| D2 | Aircraft move in 1-D along a path; x/y/altitude are computed for drawing only | Separation and fuel are measured along the path; makes `eta_now` and `fuel_to_threshold` exact | `08` §3 |
| D3 | Alternate airport 50 NM away (`06` said "e.g. 100 NM" before 1 Dec) | At 100 NM the trip alone is 24 min, longer than most low-fuel flights can fly | `13` §4.2.1 |
| D4 | Landings are tracked by an `on_runway` flag (surface radar), not by the camera | Otherwise every landing would look like a block | `08` §5 |
| D5 | Camera = `NoisyCV` until the CV dev delivers; `PatchPoolCV` behind the same interface | Nothing waits for other devs (F6) | `08` §5 |
| D6 | Runway status tracked **per segment**; threshold / touchdown / mid close the runway; far end only if `reduced_ops_permitted` is false; UNKNOWN uses a rolling 60 s estimate | Scenario 5 needs landings to continue with a far-end block; `04`/`03` don't define mid | `08` §5 |
| D7 | **Every controller runs through the same Gymnasium env and the same action format** (PPO, rule-based, hold-everyone, random) | One code path; identical rules for every comparison | `09` §1 |
| D8 | The simulator emits **events**; reward, metrics, log and replay all read them | Reward, tables and replay can't disagree | `13` §4, `08` §6 |
| D9 | Training: stage by stage (`learn()` per stage), each stage loading the previous model and `VecNormalize` statistics | Simple curriculum without inter-process signalling | `09` §7 |
| D10 | Scenario 7 is run as two cases, 7a (lands) and 7b (diverts) | Shows both endings of the low-fuel policy | `11` |
| D11 | **Demo controller rule:** PPO is the live demo controller only if, on the test seeds, it has no more crashes + serious incidents than the rule-based controller **and** passes every Must scenario. Otherwise the rule-based controller runs the demo, and PPO is presented through its results | A safe demo is guaranteed either way | `09` §8, `11` |
| D12 | The app gets an **RL model** tab (learning curves, test results per controller, complication and scenario) | Shows the trained model, the course's ML requirement | `10` §2 |
| D13 | Formatter rationales are written from the observation, not from the network | The network has no readable reasons; the report says so | `09` §9 |
| D14 | **Complication review (2 Dec):** 16 complications with fixed onset rules; at most one on-board emergency per aircraft, with fuel state as a separate field (`fuel_state`); block guard (45 s) and emergency guard; closure check with re-check when a closure starts late; generator defaults per stage; S7b = 26 min fuel + 13-min block | Closes every case where a crash could happen that no controller could prevent, and leaves no rule that can be read two ways | `13` §2, `11` §1–2 |
| D15 | **Training traffic:** each seed draws an airport (ATL / DFW / ORD), a day, a window start (06:00–22:00 local), N and density. Too few flights in the window → redraw the start (20 tries), then lower N; below 6 flights, redraw the day | Only three airports are in the CSV (F11); night windows are too thin | `08` §2 |
| D16 | **Vector** = two 4-NM legs at 60° off track (+4 NM), active until the aircraft rejoins the route, masked less than 4 NM before the FAF. "Direct" in the middle of a vector saves only the unflown share. **Holds** are flown and drawn where the aircraft is (`06` §3 said "at a holding fix"); the 6 holding slots are one shared pool | At ±30° a +4 NM dog-leg needs ≈ 30 NM of track, longer than the whole route to the FAF; how long a vector was "active" (which drives the masks) was not defined | `08` §3, `13` §5.3 |
| D17 | Every simulator interval is written in **seconds**; per-tick amounts (fuel burn, R11, R12) are multiplied by the tick length | The 5-s tick fallback (§6) must not change the camera, the guards or the rewards | `08` §4 |
| D18 | **Batch runs** use the test seeds (950,001 onward) with the stage-3 generator. The report's tables come from `atc.rl.evaluate` | The old default `--seed 1` ran on training seeds | `10` §2 |
| D19 | **Training budget and schedule:** stages 0.5 / 0.5 / 1 / 1.5 M steps (3.5 M); a rerun adds its steps to the schedule's total; progress capped at 1; each stage starts from the previous stage's **last** model; the final model is stage 3's **best** on validation; the crash-rate gate counts crashed **flights** | Stage 3's "1.5–3 M" left the schedule's total undefined, a rerun pushed the learning rate below 0, and returns from different stages can't be compared | `09` §7, `13` §6 |
| D20 | **Scenario files** write every flight out in full (synthetic rows, times in seconds); onsets are set by time or by a flight's distance or time to the threshold | S7, S10 and S14 need exact, hand-set flights and onsets | `08` §2 |
| D21 | **Go-around lead-in:** a go-around first flies on to the threshold at final speed (`rem / final speed`), then the 5-min circuit (fuel exactly as `13` §4.2.1), then rejoins at the FAF | Without it, two aircraft that go around together rejoin the FAF at the same moment (gap 0, `FINAL_SPACING_LOSS`), and repeat it forever. The lead-in keeps their order and spacing | `08` §3 |
| D22 | **Observation extras** (derived from observed state, no truth): gap to the aircraft ahead, wake time needed, what-if ETA at 170 / 250 kt (`eta_slow`, `eta_fast`), seconds since the last touchdown and its class | Spacing is the core skill and the MLP has no memory; `13` §5.1 says "about" 30 per aircraft | `09` §3 |
| D23 | **Rule-based refinements:** order by class then `earliest` (stable under our own instructions); wake gap + 30 s buffer; speed chosen from the what-if ETAs with a ±20 s band (no flip-flop); vector whenever slowing is not enough; closure cushion 120 s after the estimated reopening; go-around on final if the gap behind the leader or last touchdown is below the wake gap; go-around flights are fixed in the plan | The first literal version churned instructions and produced wake losses | `09` §6.1 |
| D24 | **Scenario tuning (allowed by `11` §1):** S7a's block lasts 270 s (not 360 s) because the debris estimate is 300 s and a longer block makes any flight already on final go around; S10's engine failure is on the 2nd flight (at 25 NM three flights are ahead otherwise); S17 is emulated with an engine failure and a block at the same moment | Pass conditions stay as written | `11` |
| D25 | The engine clock jumps to the first spawn at reset; wind (C15) and bird strike (C16) are **not built** (first two items of the cut order) | Time budget | `13` §2 |
| D26 | **PPO training deviates from `09` §7:** trained from scratch, PPO collapsed to "divert everyone" (validation return −4.2 after 400k steps; with a keep / clear / divert bias in the starting policy it still diverted 64 of 102 flights at 200k; the cause is **not confirmed**: the diagnostic runs showed no wake losses, spacing losses or collisions, so a "diverting is safer than risking an incident" explanation is only a guess). The final model is therefore **initialised by behaviour cloning of the rule-based controller** (`atc/rl/bc.py`, 1,200 episodes over stages 0–3, masked cross-entropy plus a value fit) and then **fine-tuned by MaskablePPO** (`atc.rl.train --resume-from`, learning rate 1e-4, entropy 0.002 → 0.0005) with stage budgets 0.3 / 0.3 / 0.6 / 0.8 M = **2.0 M** steps instead of 3.5 M (≈ 59 min). The report must say "imitation start, RL fine-tune" | The pure-RL start did not learn; the time box was one prior fix plus one warm start | `09` §7 |
| D27 | **Desktop 3D simulator + Streamlit dashboard:** the live simulation runs in a Panda3D 1.10.16 window (`python -m atc.viewer`) with a Dear ImGui overlay (panda3d-imgui 1.2.0); Streamlit stays the dashboard and launches the window. The three.js browser replay is kept. `Episode` (`atc/episode.py`) runs one decision step at a time and `run_episode` wraps it (identical output, checked file by file). Display constants and motion rules live in `atc/view3d/common.py`, shared by both views. Live interventions mark the run as modified truth | The browser replay can only show a finished run; a desktop window can run the controller live at 60 fps and take interventions. Panda3D: pip wheels for Python 3.13, fixed camera and text overlay built in, offscreen rendering for tests | `14` |

## 3. Folder layout (create in build stage 1)
Everything of ours is inside **`atc_sim/`**. The other devs' folders sit next to it and are not touched.

```
AI-Based_Air_Traffic_Controller/        (git repo, our branch: dev-Asad)
├── CNN/ …                              # CV dev's folder: do not touch
├── (regression dev's folder)           # do not touch
├── Docs/                               # design docs 00–06; build docs + RL spec in Docs/biuld_plan/
└── atc_sim/                            # ALL of our code
    ├── .gitignore                      # .venv/, runs/, data/inputs/, models/checkpoints/, __pycache__/
    ├── requirements.txt
    ├── config/
    │   ├── default.json                # every tunable number (13 §4.7 block + simulator + PPO)
    │   └── scenarios/s01_clear.json … s17_bird_strike.json
    ├── data/
    │   ├── inputs/                     # copies of the other devs' files (git-ignored), see 12_handoffs.md
    │   └── arrivals_dec.parquet        # output of the join (small, commit it)
    ├── scripts/build_arrivals.py       # F1/F2 join, prints match report
    ├── atc/
    │   ├── contracts.py                # dataclasses = the tables in 01_interfaces.md
    │   ├── config.py                   # load/validate JSON
    │   ├── run.py                      # `python -m atc.run --seed N --policy P`: one headless run, prints metrics
    │   ├── tracker.py                  # camera frames -> per-segment + landing status (all controllers use it)
    │   ├── formatter.py                # action -> instruction record + ICAO text + rationale
    │   ├── sim/
    │   │   ├── scenario.py             # pick N flights, back-solve start state
    │   │   ├── complications.py        # generator (C1–C16), onsets, deadlines, weights, solvability check
    │   │   ├── aircraft.py             # 1-D path model: speed, vector, hold, go-around, divert
    │   │   ├── fuel.py                 # burn factors, fuel_to_threshold, MAYDAY latch, exhaustion
    │   │   ├── runway.py               # truth blocks, occupancy, touchdown checks, wrecks
    │   │   ├── camera.py               # NoisyCV, PatchPoolCV
    │   │   ├── failures.py             # wake + final-spacing checks
    │   │   ├── events.py               # Event(t, type, flight_id, data)
    │   │   ├── engine.py               # the tick loop (13 §4.5)
    │   │   └── recorder.py             # writes the run folder
    │   ├── rl/
    │   │   ├── env.py                  # Gymnasium Env: reset, step, action_masks
    │   │   ├── obs.py                  # Observation dataclass -> fixed vector (no truth)
    │   │   ├── masks.py                # physical + rule masks (13 §5.3)
    │   │   ├── reward.py               # pure function: events + snapshots -> reward
    │   │   ├── curriculum.py           # stage settings for the generator
    │   │   ├── train.py                # MaskablePPO + VecNormalize + checkpoints
    │   │   └── evaluate.py             # test seeds, tables, per-complication / per-scenario rows
    │   ├── controllers/
    │   │   ├── ppo_policy.py           # loads models/ppo/ and acts
    │   │   ├── rule_based.py           # baseline + demo fallback (09 §6)
    │   │   ├── hold_everyone.py
    │   │   ├── random_masked.py
    │   │   └── null_policy.py          # tests only: keep + clear when allowed
    │   ├── metrics.py
    │   ├── batch.py
    │   └── view3d/
    │       ├── meshes.py               # low-poly aircraft, runway slab, ground plane
    │       └── scene.py                # run folder → Plotly figure with frames
    ├── app/streamlit_app.py
    ├── models/ppo/                     # final model.zip, vecnormalize.pkl, eval_report.json (commit; small)
    ├── models/checkpoints/             # training checkpoints (git-ignored)
    ├── runs/                           # run outputs + TensorBoard logs (git-ignored)
    └── tests/
```

## 4. Setup (manual steps, do these in build stage 1)
```bash
# 0. Make sure you are on our branch (`git branch --show-current` should print dev-Asad)
cd /home/asad/uni/ai_atc/AI-Based_Air_Traffic_Controller
git switch dev-Asad

# 1. Create our folder and a virtual environment inside it (a private set of Python packages)
mkdir -p atc_sim && cd atc_sim
python3 -m venv .venv
source .venv/bin/activate

# 2. Install the packages. torch from the CPU-only index (about 200 MB instead of several GB with GPU support)
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install pandas numpy pyarrow streamlit plotly gymnasium stable-baselines3 sb3-contrib tensorboard pytest

# 3. Record exactly what was installed, so teammates get the same versions
pip freeze > requirements.txt

# 4. Our own .gitignore, inside atc_sim (NOT the root one, which dev-Abdul owns)
printf '.venv/\nruns/\ndata/inputs/\nmodels/checkpoints/\n__pycache__/\n' > .gitignore

# 5. Copy the other devs' current files into data/inputs/ (read-only copies; git-ignored)
mkdir -p data/inputs
cp "../../Regression Module/results/arrival_table_dec.csv" data/inputs/
cp "../../Regression Module/results/data/bts_clean.parquet" data/inputs/
```
Teammates then only need: `cd atc_sim && python3 -m venv .venv && source .venv/bin/activate && pip install --index-url https://download.pytorch.org/whl/cpu torch && pip install -r requirements.txt`.

**First commands to run, in order (all from `atc_sim/`):**
```bash
python scripts/build_arrivals.py                     # the join: prints a match rate; check it before going on
python -m atc.run --seed 1 --policy null             # headless run, no instructions; prints metrics (back-solve check)
python -m atc.run --seed 1 --policy rule_based       # headless run with the rule-based controller
pytest tests/                                        # unit tests, scenarios, input-file checks
python -m atc.rl.train --stage 0 --steps 100000      # short debug run first
python -m atc.rl.train --all-stages                  # full curriculum (13 §6), ~1 h at the target throughput
tensorboard --logdir runs/tb                         # learning curves in the browser
python -m atc.rl.evaluate                            # 500 test seeds, every controller -> models/ppo/eval_report.json
python -m atc.batch --runs 100 --seed 950001         # batch table for the app (test seeds, D18)
streamlit run app/streamlit_app.py                   # the app (opens in the browser)
```

**Config and data steps:**
1. Freeze `config/default.json` (including the whole `13` §4.7 block) and `atc/contracts.py` at the **end of build stage 1**.
2. `data/arrivals_dec.parquet` is built from the two files copied in step 5. If the regression dev exports a new CSV, drop it into `data/inputs/` and run `scripts/build_arrivals.py` again.
3. No Hugging Face token, GPU or internet access is needed after setup.
4. No database, environment variables or deployment steps. The app runs locally on the demo laptop with the trained model in `models/ppo/`.
5. CV: until the CV dev delivers `patch_predictions.csv`, keep `"cv_source": "noisy"`. When it arrives, put it in `data/inputs/` and set `"cv_source": "patch_pool"` (`12`).
6. Before every commit run `git status` and check that only files inside `atc_sim/` and `Docs/` changed.

## 5. Build-stage schedule
The work is split into **six build stages**, done in order. A stage ends when its check passes, not at the end of a calendar day. They are called *build* stages so they aren't confused with the curriculum stages 0–3 of training (`13` §6). The hard deadline is still **Sun 6 Dec 2026**; the original pace was about one build stage per day.

Tracks if there are three people: **S** (simulator, 3D), **R** (RL: env, masks, reward, training, evaluation), **E** (data, scenarios, rule-based controller, app, report numbers). With fewer people, do the rows in order.

| Build stage | S track | R track | E track | End-of-stage check |
|---|---|---|---|---|
| **1. Setup** | venv + packages; `contracts.py`; `config/default.json` | `MaskablePPO` smoke test on a toy env with `MultiDiscrete` + masks | `build_arrivals.py` join + match report | Smoke test runs; match rate printed; config frozen |
| **2. Simulator core** | Event bus; 1-D aircraft model with **fuel** (`fuel.py`); runway (incl. the two guards, `13` §2 rule 5); engine with the null controller; tracker + `NoisyCV` | Complications C1–C11 (onsets, deadlines, weights, `13` §2 rules 1–4); failures (wake, final spacing) | Scenario builder + generator (§2.1 defaults) with solvability check (closure check + re-check); scenario configs S1–S14, S16; **send the handoff requests** (`12`) | `test_backsolve`, `test_fuel`, `test_runway`, `test_failures`, `test_complications`, `test_tracker` pass |
| **3. Env + training** | Should complications (C12–C14) if on track | First: `obs.py`, `masks.py`, `reward.py`, `env.py`, `check_env`, `test_reward`, `test_masks`. **Gate: throughput check.** Then: 100k-step debug run, fix reward bugs. **Last: full curriculum run** | Rule-based, hold-everyone, random controllers; rule-based passes the Must scenarios | `check_env` passes; steps/s measured; rule-based passes the Must scenarios; full training started |
| **4. Evaluation + app** | 3D spike (2 h) → meshes + frames + speed buttons + HUD | Evaluate on the test seeds; per-complication and per-scenario tables; if PPO is behind: fix and retrain (≈ 1 h per run) | Streamlit app: Run tab (with 3D), Batch, RL model, Module demos (shell) | App runs end to end; first evaluation table |
| **5. Final results** | 3D polish: racetracks, dog-legs, emergency tags; fades if time | Final training + evaluation. **Gate: demo controller rule (D11).** No-mask ablation run; no-camera / no-predictor evaluations | Final batch; report figures + tables; swap in the other devs' files **only if delivered** (`12`), then rerun the evaluation | Report numbers frozen |
| **6. Freeze + submit** | Code freeze, demo rehearsal, submit (by the 6 Dec deadline) | | | |

**Status, 2 Dec (end of the first build session):** build stages 1–4 are done in substance, stage 5 is partly done.
- **Done and tested (62 tests):** data join (100 % of 76,403 rows matched), simulator with C1–C14, scenario generator with the solvability check (1,000 seeds per stage), 17 scenarios (S5 in two files) that the rule-based controller passes, Gymnasium env, masks, reward, observation, four baseline controllers, formatter, run recorder, training / evaluation / batch scripts, 3D replay, Streamlit app. Throughput ≈ 4,000 steps/s per process (gate: 300), so the 1-s tick stays.
- **PPO result on the 500 test seeds (4,917 flights), `models/ppo/eval_report.json`:** crashes per 100 flights PPO 0.31 / rule-based 0.24 / hold-everyone 0.83 / random 10.07; serious incidents per 100 flights 2.05 / 1.28 / 2.20 / 14.03. PPO fails three Must scenarios (S7b, S10, S16). **Rule D11 therefore makes the rule-based controller the demo controller**; PPO is presented through its results (D26).
- **Ablations:** no camera (`landing status always open`): crashes 28.05 per 100; no predictor: no change (0.28 / 2.18). The no-mask model is **not trained** (cut order).
- **Not done:** wind (C15), bird strike (C16), no-mask ablation, swapping in the other devs' files (nothing delivered; send the `12` requests), visual check of the 3D replay in a browser (the figure builds and the app runs headless, but nobody has looked at it).

**Cut order if behind** (cut from the top first):
1. Wind (C15)
2. Bird strike (C16), S17
3. Click-to-select, fades, gap indicators
4. Second training seed
5. No-mask ablation run
6. NORDO (C12), S15; pilot go-around (C13); alternate closed (C14)
7. Swapping in the other devs' real files (stay on the current CSV and `NoisyCV`; the report says so)

**Never cut:**
- the env with the Must complications (C1–C11), the fuel model, masks and reward;
- **PPO trained and evaluated on the held-out test seeds** against rule-based, hold-everyone and random;
- the rule-based controller (it is the fallback);
- a 3D replay with the HUD dropdown;
- the app.

## 6. Risks
| Risk | Early sign | Response |
|---|---|---|
| Join match rate low (F1) | Report < 95 % | Inspect unmatched rows (time zones, red-eyes); fall back to `synthetic_truth` (`08` §1) |
| Simulator too slow to train on | Throughput gate (build stage 3) < 300 steps/s per process | Inner tick 5 s instead of 1 s; profile the tick loop; fewer aircraft slots in early stages |
| Reward bug / reward hacking | Return rises but crashes or holds rise too; one action dominates | Check `info["reward_terms"]` per term; rerun `test_reward.py`; look at 5 replays of the worst episodes |
| PPO doesn't learn | Return flat after 300k steps in stage 0 | Check masks aren't removing clearance; check `VecNormalize` stats; raise the entropy coefficient; shorten the episode (fewer flights) |
| PPO worse than rule-based | Evaluation in build stage 4: more crashes or incidents | Retrain with more steps in the failing curriculum stage, or add that complication's scenarios to the generator; if still worse at the build-stage-5 gate, D11 makes rule-based the demo controller |
| Rare complications under-trained | Per-complication table: a type with few episodes or many failures | Raise its probability in stage 3 of `curriculum.py` |
| Overloaded scenarios cause fuel crashes for every controller | Rule-based also crashes on generator seeds | Solvability check too loose; lower the density; check N / window ≤ 30 per hour |
| Guards or solvability check too strict | Generator log shows many redraws or dropped closures; blocks rare in stage 2–3 episodes | Print redraws and drops per stage in `test_solvability.py`; raise `generator.max_guard_delay_min` or lower the density. Never remove a guard |
| Plotly replay too heavy | Page > 10 MB or choppy | Coarser frames → three.js component (`10`) |
| Other devs' files late | Nothing new in `data/inputs/` by the end of build stage 4 (asked for by Fri 4 Dec, noon) | Stay on the current CSV and `NoisyCV`; say so in the report |
| Scenario 7 doesn't give both endings | 7a diverts, or 7b runs out of fuel | Adjust the **block durations** (or S7b's entry fuel) first (`11` §1). Don't loosen the divert mask (`13` §5.3, M3) |
| Instruction churn | Same flight gets > 4 instructions per minute | Check R9 is applied; raise it to −0.5 in `13` §4.3 (one place) |
