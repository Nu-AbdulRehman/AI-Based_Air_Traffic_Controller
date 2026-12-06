# Build Guide: Desktop 3D Simulator + Streamlit Dashboard

**Status: approved and built 2 Dec 2026 (decision D27 in `07_build_plan.md`).** See section 7 for what was built and how it differs from the plan.
**Related docs:** `10_build_3d_app.md` (current browser replay and the app), `08_build_simulator.md` (engine and run folder), `09_build_decision.md` (controllers).

## 1. The idea
Split the app into two programs that share the **run folder** (the files the simulator already writes):

| Program | Job | Runs as |
|---|---|---|
| **Simulator window** (`python -m atc.viewer`) | Runs the simulation **live** with a controller and draws the airport in 3D. Supports play / pause / speed and live interventions (add a runway block, force an emergency). Writes a normal run folder when it ends | Desktop window, no browser |
| **Streamlit dashboard** (`app/streamlit_app.py`) | Setup, metrics, instruction log, landings, events, batch results, RL charts, module demos. An **Open 3D simulator** button starts the window; after it closes, the dashboard reads the run folder | Browser, as now |

The current three.js replay stays in the dashboard as the **replay** option for any finished run, because it needs no install.

## 2. Library choice
**Chosen: Panda3D 1.10.16, used directly.** Panda3D is a 3D engine written in C++ with a Python API, maintained since 2002 (Disney, then Carnegie Mellon).

Checked on our machine (2 Dec):
- A ready-made wheel exists for Python 3.13 on Linux.
- It rendered on the Intel Iris Xe through the Mesa OpenGL 4.6 driver.
- Offscreen rendering and screenshots work, which is what the automated tests need.

Why it fits us:
- **One `pip install`, offline after that:** no system packages, no game-engine editor, no second language.
- **Built in:** scene graph, fog, lights, textures, 3D text, mouse picking, and a frame loop ("tasks") we can step the simulator from.
- **Testable:** `window-type offscreen` renders without a window, so pytest can screenshot the scene.
- **Normal Python:** our engine, controllers and data code are imported directly.

Rejected:

| Option | Why not |
|---|---|
| Ursina | Panda3D underneath, but its global "magic" API hides control and is harder to test. We'd still debug Panda3D |
| pyglet + moderngl | Full control, but we'd hand-write shaders, text rendering and picking: about 2× the work |
| raylib (`pip install raylib`) | Simple and fast, but fewer built-ins (no scene graph, basic UI). **Fallback** if Panda3D fails Phase 0 |
| PyVista / VTK, VisPy | Made for scientific plots, not a styled, game-like scene with a HUD |
| Godot / Unity | Not Python; the simulator would have to talk to it over a socket |
| pygame / Arcade | 2D only |

**2D overlay (traffic list, flight HUD, ticker, controls):**
- **First choice: `panda3d-imgui`**, which uses `imgui-bundle` (Dear ImGui) for clean, dockable tool panels. It resolves on Python 3.13 but has **not been run yet**, so Phase 0 checks it.
- **Fallback: Panda3D's own DirectGUI**, styled as flat dark cards with a bundled font. JetBrains Mono (open font licence) is used for numbers and callsigns.

**Environment:**
- The same project venv (`atc_sim/.venv`, Python 3.13.5).
- Add `panda3d==1.10.16` to `requirements.txt` (about 60 MB), plus `panda3d-imgui` / `imgui-bundle` if Phase 0 passes.
- No system packages: Mesa libGL / libEGL are already installed.
- Panda3D opens an X11 window. On your Wayland desktop that runs through XWayland, which is on (`DISPLAY=:0`).

## 3. Architecture
```
atc/
  episode.py           NEW  Episode: run_episode split into reset() / step() / finish(); run_episode() wraps it
  view3d/
    common.py          NEW  display constants + warp, interpolation, landing roll, status colours (pure Python, tested)
    web.py                  reads the constants from common.py into the JS payload, so both views match
  viewer/              NEW
    __main__.py             CLI: --scenario / --seed / --policy / --speed / --out, or --replay <run folder>
    app.py                  ShowBase window, fixed camera, frame loop
    source.py               LiveSource (drives Episode) and ReplaySource (reads a run folder), one interface
    scene.py                ground, runway texture (made with Pillow), lights, buildings, range rings, fog
    aircraft.py             aircraft model, labels, trails, drop lines, holding racetrack
    hud.py                  traffic list, flight panel, ticker, runway chip, play / pause / speed, intervention buttons
    inject.py               mid-run interventions (runway block, emergency, low fuel)
```

**Decisions:**
1. **The `Episode` class becomes the only simulation loop.** `run_episode` becomes a thin wrapper, so metrics, formatter rows and `write_run` output stay byte-identical. The existing 63 tests guard this.
2. **The simulation runs on the render thread, with no extra threads.** A 15 s decision step costs milliseconds, so the frame loop steps the engine whenever the view clock needs more data. torch is imported only when the policy is `ppo`, because the import is slow.
3. **Live mode runs one decision step (15 s of sim time) ahead** and interpolates 1 s samples, so motion is smooth at any speed.
   - Positions come from `ac.geometry()` every tick.
   - The viewer keeps its own record of resolved and diverted aircraft so they can fade out. The engine's `_trace` skips them.
   - **Interventions take effect at the next decision step:** at most 15 s of sim time, under a second of real time at 30×.
4. **Scope cut:** live mode has play / pause / speed (5–120×) only. Scrubbing backwards is for replay mode, where the whole run is known.
5. **Interventions are recorded:**
   - Each is stored with its time in the run folder's `config.json` (`_run.interventions`), and the run is marked `modified_truth`, as the Run tab already does for overrides.
   - `inject.py` adds an armed `ClosureState` to `engine.closures`, or an `Onset` to both `engine.onsets` and `engine.onsets_by_fid`.
6. **One source of truth for the look:**
   - Warp constants, runway width, fade times and status colours live in `view3d/common.py`.
   - The three.js page receives them in its data payload instead of hard-coding them.
7. **Holding aircraft:** the 1-D simulator keeps a holding aircraft at one point, so the viewer draws a small racetrack loop around it while `phase == holding`. Otherwise the planes look frozen.
8. **The Streamlit launch button:**
   - It starts `python -m atc.viewer ... --out runs/app/<key>` with `subprocess.Popen`.
   - The handle is stored in `st.session_state`, so a rerun doesn't open a second window.
   - The dashboard reads the run folder when the window closes. Optionally, the viewer writes `live.json` every 2 s and the dashboard shows live metrics with `st.fragment(run_every=2)`.
   - This only works when Streamlit runs on the same computer, which is our case.

## 4. Phases (each ends with a check)
| Phase | Work | Done when | Estimate |
|---|---|---|---|
| **0. Spike** | Install Panda3D (+ panda3d-imgui) in the venv. Open a **real window** with the runway and 20 moving boxes, and one ImGui panel | You see the window. It holds 60 fps with vsync and isn't blurry on your screen, and it also opens when started from Streamlit. If not: switch the overlay to DirectGUI, or the engine to raylib | 0.5 day |
| **1. Core logic** | `Episode` refactor; `common.py`; `LiveSource` / `ReplaySource` | All 63 existing tests pass. New tests: an `Episode` loop gives the same metrics as `run_episode`, and `ReplaySource` positions match `web.py` | 1 day |
| **2. Scene** | Ground, runway texture, markings, lights, buildings, rings, fog, fixed camera: a port of `replay.html` | An offscreen screenshot looks like the browser replay | 1 day |
| **3. Aircraft** | Model, labels with declutter, trails, drop lines, landing roll, go-around fade, crash / divert colours, holding loop | Screenshots of a landing, a crash, a divert and a hold all look right | 1 day |
| **4. HUD and controls** | Traffic list, flight panel, ticker, runway chip, play / pause / speed, click to select | A live run can be followed and paused, and a plane selected by click | 1 day |
| **5. Interventions + recording** | Block / emergency / low-fuel buttons; writing the run folder at the end | An injected block makes the controller react. The run folder opens in the dashboard, with interventions listed and marked modified truth | 0.5 day |
| **6. Dashboard + docs** | Open 3D simulator button, optional live metrics, README, docs `07` (D27) and `10` | Full flow works: dashboard → window → close → results in the dashboard | 0.5 day |

**Total: about 5–6 working days.** My earlier "about a day" covered only porting the scene. It didn't count the episode refactor, interventions, recording and tests.

## 5. Testing
- **Pure Python, no window:**
  - warp and interpolation;
  - the `Episode` stepper matching `run_episode`;
  - `ReplaySource` and `LiveSource` returning the same states for the same seed;
  - interventions recorded in `config.json`.
- **One render smoke test:**
  - it renders the scene offscreen for 60 frames and saves a screenshot;
  - it is skipped automatically when `panda3d` is missing or there's no display.
- **By hand, each phase:** run the window and check the fps counter on screen.

## 6. Risks
| Risk | What we do |
|---|---|
| XWayland window is blurry on a HiDPI screen, or vsync is off | Phase 0 checks both; Panda3D settings `win-size`, `sync-video` |
| panda3d-imgui doesn't work on 3.13 | Use DirectGUI with a flat dark style (decided in Phase 0) |
| The window can't open from the Streamlit server process (no display variables) | Phase 0 checks it. The fix is to pass `DISPLAY` / `WAYLAND_DISPLAY` to the subprocess |
| The two 3D views drift apart | Shared constants in `common.py` (decision 6) |

## 7. Outcome (built 2 Dec 2026)
**Files:**

| File | What it does |
|---|---|
| `atc/episode.py` | `Episode`: `step()` = one 15 s decision, `metrics()`, `write(out)`. `run_episode` is now a 6-line wrapper. Checked: old and new code write byte-identical run folders for 4 runs (rule-based, random, hold-everyone, S3) |
| `atc/view3d/common.py` | Display constants (`VIEW`), `warp`, status tags, `resolutions` (a crash wins over an earlier touchdown), runway windows, ticker text, and `FlightTrack` (interpolation, go-around fade, landing roll, fades, holding loop). `web.py` sends `VIEW` into the browser page, so both views use the same numbers |
| `atc/viewer/setup.py` | Run settings → scenario. Used by the Streamlit Run tab and by the viewer, so both build the same run |
| `atc/viewer/source.py` | `LiveSource` (drives an `Episode` 20 s ahead of the view clock, at most 12 decisions per frame, 1 s trace; interventions) and `ReplaySource` (reads a run folder) |
| `atc/viewer/scene.py`, `aircraft.py`, `hud.py`, `app.py`, `__main__.py` | Airport scene, aircraft and trails, ImGui overlay, window and frame loop, command line |
| `atc/viewer/fonts/` | DejaVu Sans and JetBrains Mono, with licences, so text looks the same on any computer |
| `tests/test_viewer.py` | 13 tests: `Episode` = `run_episode`, warp, tags, crash-wins rule, interpolation / go-around jump / holding loop, landing roll, live = headless metrics, look-ahead, live run folder replays, interventions recorded, low fuel, plus 2 offscreen render tests and a close-the-window-early test that checks the whole episode is saved (these 3 are skipped without a GPU) |

**Measured (offscreen, Intel Iris Xe, 1600×900, paced to 60 fps):** live run at 120×: median frame 4.6 ms, 99th percentile 13 ms, 3 frames of 900 above 16 ms (including the first one). The first version spent up to 10 ms in the frames where a decision ran, rebuilding every flight's trail array; the trail cache now only copies new samples. With the **PPO controller** each decision runs the network: at first a decision took up to 40 ms (PyTorch spreading one tiny inference over 10 threads), giving 35 frames over 16 ms per 900 at 120×. With `torch.set_num_threads(1)` in the viewer, inference is about 3× faster (p99 2.1 ms): at 120× now p99 18 ms, 14 of 900 frames over 16 ms (max 23 ms); at 30× 1 of 900. So PPO at 120× shows an occasional small hitch; rule-based does not. Full live episodes at 120× with interventions (rule-based, random with 7 crashes, hold-everyone) ran without errors and wrote their run folders.

**Differences from the plan:**
- **Labels** are drawn with ImGui draw lists (not 3D text), with the same declutter rule as the browser page. Off-screen aircraft get a label pinned to the window edge.
- **Holding:** the simulator keeps a holding aircraft on one point, so `FlightTrack` draws a 90 s oval loop that starts at the fix.
- **Live metrics in Streamlit** (`live.json`) were not built. The dashboard polls the window's process every 2 s (`st.fragment`) and shows the run's results after the window closes.
- **Bug worked around in panda3d-imgui 1.2.0:** it stores (x, y, u, v) as a 4-component vertex. Panda3D divides by the 4th value when it computes bounds, so a glyph on the font atlas's top row (v = 0) caused a NaN assertion, which only appeared for some window sizes and label sets. `app._patch_imgui_bounds` gives the overlay nodes fixed infinite bounds.
- **Old Streamlit servers:** a server started before this change keeps the old `web.py` in memory. The browser page now falls back to built-in display constants, so it still works, but restart Streamlit to get the new buttons.
- **Offscreen ImGui:** an offscreen buffer has no mouse pointer, so `app._OffscreenWin` gives the backend one that is never in the window (used by the screenshot mode and the tests).

