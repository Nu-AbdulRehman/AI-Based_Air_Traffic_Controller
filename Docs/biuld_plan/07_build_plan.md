# Build Plan: Master (facts, decisions, layout, setup, schedule, risks)

**Written 1 Dec 2026. Deadline 6 Dec 2026, so 5 working days.** This plan turns `01`, `04`, `05` and `06` into code, in order.

## 0. How the docs are separated

| Kind | Files | Answers |
|---|---|---|
| **Design** (what and why; content **not edited** by this plan, `00` only gained an index of the build docs) | `00`–`06` | What does each part do, what are the data contracts, what counts as success |
| **Build plan** (this file) | `07_build_plan.md` | Facts found in the data, decisions, folder layout, setup, schedule, risks |
| **Build guides** (how) | `08_build_simulator.md`, `09_build_decision.md`, `10_build_3d_app.md` | How each part is built, file by file |
| **Tests** | `11_acceptance_tests.md` | How each scenario is checked |

Rules:
1. **One concern per file.** Open only the file for the part you are touching.
2. **Link, don't copy.** A build guide points to its design doc instead of repeating it.
3. **Design docs win** on scope and contracts. Anything the build docs decide beyond them is listed once, in section 2 below.
4. **Code parts talk only through** `atc/contracts.py` (the tables in `01_interfaces.md`), so the guides stay independent.

## 1. Facts found while planning (read before coding)

| # | Finding | Effect on the plan |
|---|---|---|
| F1 | `../Regression Module/results/arrival_table_dec.csv` (76,403 rows) has **no `actual_arrival` column**. Its columns are `flight_id, weight_class, scheduled_arrival, predicted_arrival, predicted_delay, eta_p10, eta_p90, priority, flags, Dest`. | The first task (Day 1) is a join with `bts_clean.parquet`, which has `ArrDelay`, `FlightDate`, `Reporting_Airline`, `Flight_Number_Reporting_Airline`, `Dest`, `CRSArrTime` and `CRSDepTime` for all of 2024. |
| F2 | Each `flight_id` ends in a float suffix, e.g. `AA2548.0`. | Strip `.0` → `AA2548`. |
| F3 | Real hub traffic runs at 60–107 arrivals per hour (ATL, 15 Dec), spread over several runways. One runway with a 2–3 min wake gap handles **about 20–30 per hour**. | You can't replay a raw airport-day window: it would turn into endless holds and fuel exhaustions. The scenario builder **samples N flights** at a chosen density (`08_build_simulator.md`, Scenario builder). |
| F4 | **92 %** of flights carry the `uncertain` flag (P90 − P10 > 15 min). Weight classes are 98.8 % M and 1.2 % H; there is no L or J. | "Band overlap ⇒ conflict" would flag almost every pair, so the buffer rule has to be capped (`09_build_decision.md`, Scheduler). The separation matrix effectively only needs M/H entries. |
| F5 | Priority is already in the CSV (1,476 `low_fuel`, about 2 %). | Use it as given. The sidebar can also force a flight to low fuel. |
| F6 | None of the CV pieces are on disk yet: no trained CNN, no patch pool, no precomputed predictions. | The CV result is **injected with noise** by default, behind the same interface the real patch lookup will use later (`08_build_simulator.md`, Runway camera and CV adapter). |
| F7 | System Python 3.13 has no pandas, pyarrow, scikit-learn, streamlit or plotly. | Create a venv on Day 1 (exact commands in the Setup section below). |
| F8 | **The 3D view is a core requirement** (user, 1 Dec): a greyscale 3D world with **minimal surface models** (low-poly meshes). | The 3D replay moves from "Should" to "Must". Polish items (fades, gap indicators, click-to-select) stay "Stretch". |

## 2. Implementation decisions that go beyond the design docs

The design docs (`00`–`06`) are **not edited** by this plan. Where the build docs make a choice the design docs don't, or differ from one, it is listed here once, with the file that explains it. If a row is wrong, change the row **and** the build doc it points to.

| # | Decision | Differs from / extends | Explained in |
|---|---|---|---|
| D1 | Sample N flights (default 12) from a window instead of replaying the whole airport-day | `06` §1 says "N flights from a BTS Dec window"; this fixes how they are picked | `08` Scenario builder |
| D2 | Aircraft move in 1-D along a path; x/y/altitude are computed for drawing only | Extends `06` §3 | `08` Aircraft model |
| D3 | Alternate airport 50 NM away, not the 100 NM example | `06` §3 says "e.g. 100 NM" | `08` Aircraft model |
| D4 | Landings are tracked by an `on_runway` flag (surface radar), not by the CV | Extends `06` §4 | `08` Engine |
| D5 | CV is simulated with a noise model by default; the patch-pool lookup is a drop-in later | `06` §4 / `05` tier "Should" (fallback already allowed there) | `08` Runway camera and CV adapter |
| D6 | Buffer for uncertain ETAs is capped: `min(0.25 × band, 180 s)`, outside the scene only | Concretises `04` §1 "add buffer" | `09` Scheduler |
| D7 | Low-fuel flights may fly a go-around circuit (not a hold) and get a **point-of-no-return divert rule** (fuel under 19 min) | Extends `04` §2 low-fuel policy | `09` Reasoning agent |
| D8 | Instruction hysteresis: a new instruction only if the slot moved > 20 s or the action type changed | Extends `04` §2 | `09` Reasoning agent |
| D9 | Decision tree predicts the **action type**; a solver fills in the numbers | Concretises `04` §2 | `09` Reasoning agent |
| D10 | The 3D view is **Must**, not "Should" | `05` priority tiers (user request, 1 Dec) | `10` 3D view |
| D11 | Scenario 7 is run as two cases, 7a (lands) and 7b (diverts) | Splits `05` scenario 7 | `11` Acceptance tests |

## 3. Folder layout (create on Day 1)

```
AI-Based_Air_Traffic_Controller/
├── requirements.txt
├── config/
│   ├── default.json              # every tunable number (sim + decision)
│   └── scenarios/s1_clear.json … s9_prediction_error.json
├── data/arrivals_dec.parquet     # output of the join (small, commit it)
├── scripts/build_arrivals.py     # F1/F2 join, prints match report
├── atc/
│   ├── contracts.py              # dataclasses = the tables in 01_interfaces.md
│   ├── config.py                 # load/validate JSON
│   ├── sim/
│   │   ├── scenario.py           # pick N flights, back-solve start state
│   │   ├── aircraft.py           # path-following aircraft model
│   │   ├── runway.py             # occupancy + injected blocks (truth)
│   │   ├── camera.py             # CV sources: NoisyCV, PatchPoolCV
│   │   ├── failures.py           # truth-side failure detection
│   │   ├── engine.py             # the tick loop
│   │   └── recorder.py           # writes the run folder
│   ├── decision/
│   │   ├── controller.py         # re-plan triggers, glues the parts below
│   │   ├── separation.py         # wake matrix + buffer rule
│   │   ├── scheduler.py          # greedy + local search; FCFS
│   │   ├── reasoning.py          # triggers, candidates, utility, exhaustive search
│   │   ├── param_solver.py       # "how many seconds does this action absorb?"
│   │   ├── tree_policy.py        # trained decision tree wrapper
│   │   ├── formatter.py          # record + ICAO-style text
│   │   ├── safety.py             # veto + fallback
│   │   └── milp.py               # optional optimality check
│   ├── baselines.py              # FCFS, hold-everyone, ablation switches
│   ├── metrics.py
│   ├── batch.py
│   └── view3d/
│       ├── meshes.py             # low-poly aircraft, runway slab, ground plane
│       └── scene.py              # run folder → Plotly figure with frames
├── app/streamlit_app.py
├── models/tree.pkl
├── runs/                          # outputs (git-ignored)
└── tests/
```

**One rule that keeps the group unblocked:** freeze `atc/contracts.py` and `config/default.json` by **Day 1 midday**. After that, the simulator, decision and app tracks only talk through those dataclasses.

## 4. Setup (manual steps, do these on Day 1)

Run everything from the repo folder.

```bash
cd /home/asad/uni/ai_atc/AI-Based_Air_Traffic_Controller

# 1. Create and activate a virtual environment (a private set of Python packages for this project)
python3 -m venv .venv
source .venv/bin/activate

# 2. Install the packages
pip install pandas numpy pyarrow scikit-learn streamlit plotly
#   Optional, only for the MILP optimality check (cut-list item 2):
#   pip install pulp

# 3. Record exactly what was installed, so teammates get the same versions
pip freeze > requirements.txt

# 4. Keep the environment and the run outputs out of git
printf '.venv/\nruns/\n__pycache__/\n' >> .gitignore
```

Teammates then only need: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.

**First commands to run, in order:**
```bash
python scripts/build_arrivals.py        # the join: must print a match rate; check it before going on
python -m atc.run --seed 1              # headless run; prints metrics (end-of-Day-1 goal)
pytest tests/                           # scenarios 1–9, boundary test, scheduler test, safety test
python -m atc.batch --runs 100 --seed 1 # batch table for the report
streamlit run app/streamlit_app.py      # the app (opens in the browser)
```

**Config and data steps:**
1. Freeze `config/default.json` and `atc/contracts.py` by **Day 1 midday** (the fuel keys in `08_build_simulator.md`, Aircraft model are part of this).
2. `data/arrivals_dec.parquet` is built from `../Regression Module/results/arrival_table_dec.csv` and `../Regression Module/results/data/bts_clean.parquet`. Both already exist; nothing to download.
3. No Hugging Face token or internet access is needed for the simulator, because the regression predictions are already exported.
4. No database, environment variables or deployment steps. The app runs locally on the demo laptop.
5. When the CNN team has a patch pool and `patch_predictions.csv`, set `"cv_source": "patch_pool"` in the config. Until then the default `"noisy"` is used.

## 5. Day-by-day schedule
If you have three people, split into tracks after Day 1 midday:
- **S** (simulator + 3D)
- **D** (decision)
- **E** (data, batch, tree, report numbers)

With fewer people, do the rows in order.

| Day | S track | D track | E track | End-of-day check |
|---|---|---|---|---|
| **Tue 1 Dec** | venv; `contracts.py`; `config/default.json`; aircraft model; engine with null controller; failure detector | (with S) contracts; separation matrix; scheduler greedy + FCFS | `build_arrivals.py` join + match report; scenario builder | `python -m atc.run --seed 1` finishes and prints metrics; back-solve test passes |
| **Wed 2 Dec** | Recorder; instruction application (speed, vector, hold, go-around, divert); clearance at 2 NM | Local search; param solver; utility + exhaustive search; trigger B; formatter; safety rules 1, 3, 4, 5 | Metrics module; scenario configs 1, 2, 9 | **Scenarios 1, 2, 9 pass** |
| **Thu 3 Dec** | Block injection; `NoisyCV` + tracker; UNKNOWN; slow vacate | Trigger A; blocked window; cancel clearance; low-fuel policy + fuel check; far-end rule; safety rule 2 + fallback ladder; hysteresis | Batch runner (multiprocessing) + baselines + ablations; summary table | **All 9 scenarios pass; first 100-run batch table exists** |
| **Fri 4 Dec** | 3D spike (2 h) → meshes + frames + speed buttons + HUD annotation | Tree: label generation, training, accuracy/regret; switch runtime to tree + fallback | Streamlit app: Run tab (with 3D), Batch tab, Module-demo tab | App runs end to end on the demo laptop |
| **Sat 5 Dec** | 3D polish: racetracks, dog-legs, fades; click-select only if time allows | MILP checker on small instances (optional) | Final batch (100 runs × 5 variants); report figures + tables; swap in `PatchPoolCV` if the CNN pool has arrived | Report numbers frozen |
| **Sun 6 Dec** | Code freeze at noon, demo rehearsal, submit | | | |

**Cut order if behind** (from `05`, cut from the top of this list first):
1. PPO
2. MILP / OR-Library check
3. Click-to-select
4. Separation-gap indicators
5. Green/grey fades
6. `PatchPoolCV` (stay on `NoisyCV`)
7. Tree at runtime: keep the tree as an offline evaluation and run exhaustive search live

**Never cut:** engine + failures, scheduler, reasoning agent, formatter, safety monitor, batch vs FCFS/hold-everyone + ablation, a 3D replay with the HUD dropdown.

## 6. Risks
| Risk | Early sign | Response |
|---|---|---|
| Join match rate low (F1) | Day 1 report < 95 % | Inspect the unmatched rows (time zones, red-eyes); fall back to `synthetic_truth` |
| Exhaustive search too slow in batch | A run takes > 5 s | Use the tree in batch runs; tighten candidate pruning; cap at 4 flights |
| Overloaded scenarios cause fuel failures for every variant | Holds stacking > 3 loops | Lower the default density; check that N / window stays under 30 per hour |
| Plotly replay too heavy | Page > 10 MB or choppy | Coarser frames → three.js component (`10_build_3d_app.md`) |
| CNN not ready | No pool by Sat 5 Dec | Stay on `NoisyCV`; say so in the report |
| Instruction churn | Same flight gets > 5 instructions per minute | Raise the hysteresis threshold |
| Scenario 7 doesn't give both endings on the first try | 7a diverts, or 7b exhausts fuel | Adjust the **block durations** first. Don't loosen the 19 min no-return rule |
