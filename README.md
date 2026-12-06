# AI-Based Air Traffic Controller

**Live demo:** https://aiatcapp-deployment-n54j34qhjfdxawzw8enamf.streamlit.app/

A simulated, autonomous **arrival controller** for runway 27L at Atlanta (ATL). Three machine-learning models work
together, the way a human approach controller would:

| Module | Job | Model |
|---|---|---|
| **Regression** ("the clock") | predicts when each inbound flight will land, with an uncertainty band (P10 / P50 / P90) | XGBoost quantile regression on 2024 BTS arrivals (schedule, route, departure delay, taxi-out, ATL weather) |
| **Computer vision** ("the eyes") | looks at the runway through a camera and says whether each part of it is clear or blocked by an aircraft, a vehicle or debris | custom CNN trained from scratch, then fine-tuned on runway images rendered in Godot |
| **Reinforcement learning** ("the brain") | gives every aircraft one instruction at a time (speed, vector, hold, direct, cleared to land, go-around, divert) so all of them land safely, including during emergencies and runway blocks | PPO (MaskablePPO) with hard safety rules as action masks, trained in our simulator |

The controller works inside a simulation only: traffic times come from real December 2024 ATL arrivals, but the
aircraft, pilots, fuel and emergencies are simulated. It is a course project (AI2002 Artificial Intelligence,
Fall 2026), not an operational system.

![Showcase: the simulator in different real ATL weather reports](Docs/biuld_plan/img/showcase/showcase_sheet.png)

## How the parts fit together

```
 real BTS arrivals ──> Regression ──> predicted ETAs (P10/P50/P90) ──┐
 runway camera ──────> CNN ─────────> clear / blocked per runway zone ─┼──> observation ──> PPO + safety masks ──> instruction
 simulator ──────────> aircraft state (position, speed, fuel, emergency) ┘                                            │
      ▲                                                                                                               │
      └──────────────────────────── simulated pilots follow the instruction; reward from what really happens ─────────┘
```

Every 15 simulated seconds the controller reads the predictions, the camera's answer and the state of each aircraft,
and gives each aircraft one instruction, written as an ICAO-style line (e.g. `DL123, reduce speed to 170 knots`).

## Results

| Model | Test result |
|---|---|
| Regression | December 2024 test month: MAE **6.2 min**, R² **0.97** (departure-delay baseline: MAE 12.3 min) |
| CNN | held-out Godot test images: accuracy **94.0%**; a blocked runway is caught **92.7%** of the time, and **99.7%** of its alarms are real |
| RL controller (PPO) | 500 test episodes, 5,043 flights: **0.30 crashes** and **2.4 serious incidents per 100 flights**, **97.7%** of emergencies landed in time; passes **16 of 19** hand-written scenarios |

For comparison on the same test episodes: no controller (every plane flies its planned path) gives 77 crashes per 100
flights; PPO without the runway camera gives 27. A hand-written rule-based controller is still slightly safer than PPO
(0.20 crashes, 1.0 incidents per 100 flights, 19 of 19 scenarios). The full tables are in
`atc_sim/models/ppo/eval_report.json` and in the app.

## What is in the repo

| Folder | What |
|---|---|
| `atc_sim/` | the simulator, the RL environment and controller, the regression and CNN code, the Streamlit app, tests and training scripts. Start with [`atc_sim/README.md`](atc_sim/README.md) |
| `atc_godot/` | the 3D simulator in Godot 4: the real ATL airfield (OpenStreetMap layout, real terrain and trees), aircraft, ground vehicles, debris, real 2024 weather and daylight, airport lighting, and the runway camera the CNN looks at. See [`atc_godot/README.md`](atc_godot/README.md) |
| `Docs/` | design documents for each module (`00_overview.md` first) and the build plans with screenshots (`biuld_plan/`) |
| `handoff.md` | status of the work and the list of commits |

## Running it

Set up once (Python 3.14, from `atc_sim/`):
```bash
python -m venv venv
venv/Scripts/activate              # Windows (Linux / macOS: source venv/bin/activate)
pip install -r requirements.txt
```
The 3D simulator also needs Godot 4.7.2 in `tools/godot/` (see `atc_godot/README.md`).

Then:
```bash
streamlit run app/streamlit_app.py      # the app: run scenarios, replay videos, model stats, live demo
python -m atc.viewer                    # the 3D simulator, live (F: follow a plane, H: help)
pytest tests/                           # tests, including the 17 hand-written scenarios
```

**The app** has two tabs:
- **Simulation:** pick a controller and a scenario (or random traffic), press Run, and watch the replay video rendered
  in Godot with the results, the instruction log and the events. "Open in 3D simulator" opens the live Godot window.
- **Module demos:** Model Stats (the results of each model) and Live Demo (the three models' outputs while a run is
  going on and after it).

**The 3D simulator** shows the run live at ATL. On-screen panels show the ATC instruction log and let you add events:
a vehicle crossing the runway, debris, a new arrival with your own settings, or an emergency for a flight in the air.

**Online version:** [aiatcapp-deployment-n54j34qhjfdxawzw8enamf.streamlit.app](https://aiatcapp-deployment-n54j34qhjfdxawzw8enamf.streamlit.app/),
a Streamlit Community Cloud copy of the app that runs without Godot: the Simulation tab shows
pre-recorded runs and their videos, and "Try the models" lets you give each model your own input (a flight, a runway
photo, an emergency) and see its real output.

## Team

AI2002 Artificial Intelligence, Fall 2026.

| Member | Part |
|---|---|
| Asad | reinforcement learning controller |
| Saliha | regression (arrival-time predictor) |
| Abdul Rehman | computer vision (runway CNN) |
| all three | the simulator (Python simulation, Godot 3D world, Streamlit app) |

Branches: `dev` (integrated work), `dev-Asad`, `dev-Saliha` and `dev-Abdul` (each member's own work).

## License

See [LICENSE](LICENSE).
