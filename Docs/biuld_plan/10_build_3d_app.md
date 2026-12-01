# Build Guide: 3D View and Streamlit App

**Design docs (what and why):** `06_simulation.md` (section 6, app and 3D view), `05_evaluation_deployment.md` (priority tiers).
**This file (how):** the greyscale low-poly 3D replay, HUD, and the app's tabs.
**Reads only:** the run folder written by the simulator (`08_build_simulator.md`, section 7). It never calls the engine or the decision code directly, except the Run tab, which starts a run and then reads the files.
**Other build docs:** decision code in `09_build_decision.md`, tests in `11_acceptance_tests.md`. Schedule, setup and folder layout: `07_build_plan.md`.

## 1. 3D view (greyscale, minimal surface models)

**Library:** Plotly 3D inside Streamlit. The animation frames play **in the browser**, so play/pause/speed don't cause Streamlit reruns. (`06` lists Plotly as the first candidate; this plan keeps it.)

**Scene, all greyscale (shapes in `view3d/meshes.py`):**
| Object | Surface model |
|---|---|
| Ground | One large flat `Mesh3d` quad, mid-grey |
| Runway | A thin slab split into **4 segment quads** (threshold, touchdown, mid, far end). Shade by tracker status: light grey = clear, near-black = blocked, hatched mid-grey = unknown. Draw it wider than true scale so it is visible |
| Aircraft | Low-poly mesh, about 12 vertices: diamond fuselage, swept wing pair, tail fin. Rotated by path heading and glide slope pitch. Scaled up about 50× so it can be seen at 40 NM |
| Paths | Thin grey `Scatter3d` lines: centreline + glide slope, holding racetracks, vector dog-legs |
| Labels | Flight ID text above each aircraft |

Altitude is exaggerated about 5× so the glide slope is visible; the axis label says so.

**Colour, used only for status (from `06`):** red = collision or fuel exhausted; green on landing, then fading out; diverted = grey fade. A "fade" blends the colour toward the ground grey over 30 s and then hides the aircraft. This avoids per-aircraft transparency, which Plotly meshes handle poorly.

**Replay mechanics:**
- One frame every 5 s of sim time, at most about 1,000 frames per replay (use a coarser interval for long runs). Each frame updates only x/y/z and colour; the triangle indices stay in the base trace.
- Speed buttons are `updatemenus` with `frame duration = 5000 / speed` ms for 1×, 2×, 5×, 10× and 30×. The built-in animation slider is the time slider.
- **HUD:** a Streamlit dropdown selects a plane. The HUD text (fuel, speed, x/y, altitude, status, current instruction, slot) is **baked into each frame as an annotation**, because playback runs in the browser. The last 3 instructions are also shown per frame. The full instruction log is a Streamlit table beside the view.

**Spike (Day 4 morning, max 2 h):** render 20 aircraft × 720 frames in Streamlit, then check smoothness and page size (target under 10 MB).
- If it's too heavy: coarser frames first.
- Last resort: a three.js page inside `st.components.v1.html` reading the same run files. This also allows click-to-select. Keep `view3d/scene.py` reading only the run folder, so swapping renderers stays cheap.
- Click-to-select in Plotly 3D is **not assumed to work**: the dropdown is the plan, click is a stretch goal.

## 2. App (`app/streamlit_app.py`)
| Tab | Contents |
|---|---|
| **Run** | Sidebar: airport, date, window start, N planes, density, block settings (probability, class, segment, duration, late block), per-plane overrides (speed, x/y, fuel), policy variant, seed. Press **Run**: the engine runs (cached by config hash with `st.cache_data`), then the 3D replay + HUD dropdown + instruction log + run metrics |
| **Batch** | Number of runs (default 100) + seed. Shows a summary table (mean ± std per metric per variant) and bar charts against FCFS / hold-everyone, plus the ablation rows |
| **Module demos** | ETA table with a P10–P90 band chart from the CSV; runway image upload → segment classes. Until the CNN weights exist, this shows "CNN weights pending" |
