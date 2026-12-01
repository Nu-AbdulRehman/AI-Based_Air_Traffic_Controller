# Build Guide: 3D View and Streamlit App

**Design docs (what and why):** `06_simulation.md` §8 (app and 3D view), `05_evaluation_deployment.md` (priority tiers).
**This file (how):** the greyscale low-poly 3D replay, HUD, and the app's tabs.
**Reads only:** the run folder written by the simulator (`08_build_simulator.md` §7), the evaluation report in `models/ppo/`, and the TensorBoard logs. It never calls the engine or the controllers directly, except the Run tab, which starts a run and then reads the files.
**Other build docs:** RL controller in `09_build_decision.md`, tests in `11_acceptance_tests.md`. Schedule, setup and folder layout: `07_build_plan.md`.

## 1. 3D view (greyscale, minimal surface models)
**Library:** Plotly 3D inside Streamlit. The animation frames play **in the browser**, so play / pause / speed don't cause Streamlit reruns.

**Scene, all greyscale (shapes in `view3d/meshes.py`):**
| Object | Surface model |
|---|---|
| Ground | One large flat `Mesh3d` quad, mid-grey |
| Runway | A thin slab split into **4 segment quads** (threshold, touchdown, mid, far end), shaded by the tracker's segment status: light grey = clear, near-black = blocked, hatched mid-grey = unknown. A hydraulic aircraft waiting for its tow stays drawn on the runway. Drawn wider than true scale so it is visible |
| Aircraft | Low-poly mesh, about 12 vertices: diamond fuselage, swept wing pair, tail fin. Rotated by path heading and glide slope pitch. Scaled up about 50× so it can be seen at 40 NM |
| Paths | Thin grey `Scatter3d` lines: centreline + glide slope, holding racetracks (drawn where the aircraft holds, `08` §3), vector dog-legs, go-around circuits, divert exit paths |
| Labels | Flight ID above each aircraft, plus `MAYDAY`, `PAN` or `MIN FUEL` (low fuel, C1) for emergencies and `NORDO` for radio failure (text, not colour) |

Altitude is exaggerated about 5× so the glide slope is visible; the axis label says so.

**Colour, used only for status (from `06`):** red = crash; green on a safe landing, then fading out; diverted = grey fade. A "fade" blends the colour toward the ground grey over 30 s, then hides the aircraft. This avoids per-aircraft transparency, which Plotly meshes handle poorly.

**Replay mechanics:**
- One frame every 5 s of sim time, at most about 1,000 frames per replay (use a coarser interval for long runs). Each frame updates only x/y/z and colour; the triangle indices stay in the base trace.
- **Speed buttons** are `updatemenus` with `frame duration = 5000 / speed` ms for 1×, 2×, 5×, 10× and 30×. The built-in animation slider is the time slider.
- **HUD:** a Streamlit dropdown selects a plane. The HUD text is **baked into each frame as an annotation**, because playback runs in the browser:
  - fuel and fuel needed to land;
  - speed, x/y, altitude;
  - phase;
  - emergency and deadline left;
  - current instruction;
  - expected touchdown.

  The last 3 instructions are also shown per frame. The full instruction log (time, flight, text, rationale) is a Streamlit table beside the view.

**Spike (start of build stage 4, max 2 h):** render 20 aircraft × 720 frames in Streamlit, then check smoothness and page size (target under 10 MB).
- If it's too heavy: coarser frames first.
- Last resort: a three.js page inside `st.components.v1.html` reading the same run files. This also allows click-to-select. Keep `view3d/scene.py` reading only the run folder, so swapping renderers stays cheap.
- Click-to-select in Plotly 3D is **not assumed to work**: the dropdown is the plan, click is a Stretch goal.

## 2. App (`app/streamlit_app.py`)
| Tab | Contents |
|---|---|
| **Run** | **Sidebar:** controller (PPO / rule-based / hold-everyone / random; the default is the demo controller from `eval_report.json`); scenario (S1–S17 or a random seed with airport, date, window, N planes, density); complications to include; block settings (class, segment, duration, late block); per-plane overrides (speed, distance, fuel, forced complication + onset time); seed. Press **Run**: the env runs that controller (cached by config hash with `st.cache_data`), then the 3D replay + HUD dropdown + instruction log + run metrics + reward terms are shown. If an override was used, show a "modified truth" label (`08` §3) |
| **Batch** | Number of runs (default 100), taken from the test seeds (950,001 onward) with the stage-3 generator, as in `09` §8 **[D18]**. The report's tables come from `atc.rl.evaluate`, not from this tab. Summary table (mean ± std per metric per controller), bar charts, and per-complication rows |
| **RL model** | Learning curves from `runs/tb` (return, crash rate, delay vs steps, with stage boundaries marked); the test-seed table from `eval_report.json` (PPO vs rule-based vs hold-everyone vs random, plus the ablations); per-complication and per-scenario pass / fail tables; the demo controller line and why (D11). A short note: PPO was trained offline; the app only runs it |
| **Module demos** | Shows the other devs' work, read-only: the ETA table with a P10–P90 band chart from the regression CSV, and a runway-image upload → segment classes that calls the CV dev's classify function if it exists (`12_handoffs.md`). Until then it shows "CV model not delivered yet". The call is wrapped so the app never fails when their code is missing |
