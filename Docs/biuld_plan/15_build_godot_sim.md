# Build Guide: Realistic ATL Simulator in Godot 4 + CV Dataset from Simulator Frames

**Status: approved direction 5 Dec 2026. Phases 0, 1 and 2 done (5 Dec 2026), plus real terrain and forest; phases 3 (weather), 4 (Python link), 5 (dataset generator) and 6 (CNN trained on Godot data, CV source `godot_cnn`) done, and both predictors run live in the simulator (6 Dec 2026).**
**Related docs:** `14_build_desktop_sim.md` (current Panda3D viewer, replaced by this), `12_handoffs.md` (CV contract), `08_build_simulator.md` (engine and run folder).

## 1. Why
The current viewer (Panda3D, flat colours, one generic runway) is too low quality. We also need it to **produce the CV training data**: the CV model will be trained on frames rendered by our own simulator, from 2 cameras pointed at the runway. So the scene must look like a real airport, with real-looking planes, vehicles, debris, weather and day/night light.

## 2. Decisions (5 Dec 2026)
| Topic | Decision | Reason |
|---|---|---|
| Engine | **Godot 4.7 (stable)**, free and open source | Real sky with day/night, volumetric fog, GPU particles for rain, PBR materials, glTF models, frame export. Runs well on an RTX 3050 6 GB |
| Who simulates | **Python engine stays the only simulator.** Godot only draws | Physics, controllers, RL and tests stay as they are. No logic is duplicated in two languages |
| Airport | **ATL (Hartsfield-Jackson)**, runway **27L / 9R** as the arrival runway | Same airport as the regression data; 27L is the main west-flow arrival runway, in the middle of the field |
| Cameras | **2 cameras**. Camera 1 sees threshold + touchdown, camera 2 sees mid + far end. Each frame is cut into 2 segment crops | RL input stays 4 segments, so the kept PPO model works unchanged |
| CV classes | `clear`, `debris`, `aircraft`, `vehicle` | Same as the current contract (`12_handoffs.md`); the simulator maps `vehicle` to `ground_vehicle` |
| Assets | Free licences only (CC0 / CC-BY). Credits in `atc_godot/CREDITS.md` | Legal to ship in a student project |
| Airport layout | OpenStreetMap (ODbL, attribution required) | Real runway, taxiway, apron and terminal shapes |

## 3. Architecture
```
Python (atc_sim)                                     Godot (atc_godot)
LiveSource / ReplaySource  --state JSON over TCP-->  World: airport, planes, vehicles, debris,
  engine, controller, RL                              sky, sun, rain, fog
                           <--camera frames (PNG)--  Camera 1, Camera 2 (only when asked)
CV source "godot_cnn": crops -> CNN -> 4 classes -> RL observation
```
- **One link:** a local TCP socket (`127.0.0.1`), one JSON message per frame: sim time, local time of day, weather, aircraft (id, type, position in metres, heading, pitch, gear, phase), runway objects (segment, class, model, position). Godot answers a `capture` request with 2 PNG frames.
- **Coordinates:** origin at the 27L threshold, x east, y north, metres. One Python function converts the simulator's along-track distance and bearing to world metres, so Godot needs no ATC logic.
- The run folder format does not change. Replays are streamed by the same Python side, so live runs and replays look the same.
- The Panda3D viewer and the three.js replay stay until the Godot viewer covers the same features, then the Panda3D viewer is removed.

## 4. The world
| Part | How |
|---|---|
| Airfield | OSM `aeroway=runway / taxiway / apron / terminal` around ATL, converted to local metres, built as meshes in Godot. Buildings extruded to their OSM height (or a default) |
| Runway 27L | Real length (9,000 ft = 2,743 m) and width (150 ft = 46 m). FAA markings drawn into a texture: threshold bars, "27L", touchdown zone, aiming point, centre line, edge lines. Edge and centre lights at night |
| Ground | Grass and asphalt PBR textures (Poly Haven, CC0) |
| Sky | Procedural physical sky driven by the sun angle; sun and moon position from ATL latitude / longitude and the simulated local time; stars at night |
| Day / night | Sun light intensity and colour follow the sun angle; runway, approach and apron lights switch on at dusk |
| Weather | From the **real ATL METAR** at the simulated time (IEM ASOS `wxcodes`, plus visibility and cloud base already downloaded): rain (`RA`, `SHRA`, `TSRA`) gives GPU rain particles, wet ground (lower roughness, puddle reflections), darker overcast sky; fog / mist (`FG`, `BR`) gives volumetric fog with density from visibility; thunderstorm adds lightning flashes |
| Aircraft | glTF models of narrow-body (A320 / 737 class) and wide-body (777 / 787 class) jets, chosen by weight class `M` / `H`, with airline-neutral liveries |
| Vehicles | Follow-me car, ARFF fire truck, fuel truck, baggage tug, runway sweeper, pickup. Fire trucks drive to the runway for fire emergencies |
| Debris (FOD) | Tyre pieces, metal panels, luggage, cones, pallet, rocks, dead bird. Random pose, size and position inside a segment |

## 5. CV dataset generator
A Godot scene runs without a visible window and writes:
```
CNN/data/sim/
  images/<id>_cam1.png, <id>_cam2.png
  patches/<id>_<segment>.png         # the 4 segment crops (model input)
  labels.csv                         # id, segment, label, camera, time_of_day, weather, object_model, split, group
```
- For each sample it picks: time of day, weather, and per segment a class (`clear` / `debris` / `aircraft` / `vehicle`) with a random object, pose and position, plus small camera shake.
- **Balanced** over classes and over day / dusk / night and clear / rain / fog.
- `split` (train / val / test) is by `group` (one scene setup), so near-identical frames never land in both train and test.
- Target size: about 20,000 patches first; more if the CV model needs it.
- **As built (phase 5):** the 2 cameras are pan-tilt-zoom cameras on 8 m masts 38 m south of the centre line
  (camera 1 at the threshold / touchdown boundary, camera 2 at the mid / far-end boundary). Each turns to one watch zone
  per segment (60 m either side of its mast) and zooms to about an 8 m wide view, so a 0.5 m object is still about
  15 pixels in a 160 px CNN input. A floodlight on each camera switches on after sunset (real FOD cameras carry one).
  One zone view is one 256 x 256 patch with one label, so there is no separate wide `images/` folder.
- Conditions: weather from a real ATL METAR of the drawn kind (clear: no weather and 9 km+ visibility; rain: RA / DZ / TS;
  fog: FG / BR under 5 km); time of day drawn on that METAR's date from the sun height (day > 15 deg, dusk -6..6 deg,
  night < -12 deg). Classes and conditions come from shuffled bags, so they are balanced exactly.
- Split by group hash: 80 % train, 10 % val, 10 % test. `labels.csv` columns: path, label, split, source (`godot_sim`),
  id, segment, camera, time_of_day, local_time, weather, metar_time, metar_wx, sun_alt, object_model, group.
- Run: `cd atc_sim && python scripts/make_cv_dataset.py --groups 5000` (resumable; `--report-only` for the report).
- **Dataset v2 (phase 6, 6 Dec 2026):** the first CNN caught only 50 % of debris. The sample patches showed why: debris
  could lie up to about 8 m to the side of the aim point, outside the 8 m view, so many "debris" patches had no debris
  in them (26 % in a 100-scene check). The generator now checks that the debris is inside the camera view and re-aims at
  it when it is not (`reaimed` column). Plus `--hard-debris`: 1,250 extra scenes with only debris and clear zones, a
  6 m view, and the debris the first CNN missed most (metal panel, toolbox, bird, tyre, rock, rim) 3 times as often
  (`source` = `godot_sim_hard`). Now 25,000 patches: 7,500 clear, 7,500 debris, 5,000 aircraft, 5,000 vehicle
  (20,160 train / 2,408 val / 2,432 test). The first dataset is kept in `CNN/data/sim_v1/`.

## 6. Phases
| Phase | Result | Check |
|---|---|---|
| 0 ✅ | Godot 4 installed (portable, in `tools/`, not in git), project `atc_godot/` opens, test scene renders on the RTX 3050 | Vulkan Forward+, about 143 FPS |
| 1 ✅ | ATL airfield from OSM, runway 27L with markings, PBR ground, sky with sun / moon, day-night cycle, airport lights | screenshots at 4 times of day; sun and moon match real 15 Dec 2024 values (sunrise about 07:35, noon sun 32.5°, full moon) |
| 2 ✅ | Real terrain (AWS Terrain Tiles) with about 546k trees (procedural pines and bare hardwoods, billboards far away); procedural airliners (E175, A320, B777, 6 neutral liveries, lights, gear), 6 ground vehicles (ARFF, follow-me, ops pickup, fuel truck, tug with carts, sweeper), 15 debris types (12 Poly Haven CC0 scans + panel, cone, bird); `CREDITS.md` updated | `img/phase2_*.png`; 69 to 125 FPS; run with `-- --props --views=fleet,jets,fod,forest` |
| 3 ✅ | Weather from the real 2024 ATL METARs (8,777 reports): cloud deck at the reported base and cover, fog from the reported visibility, rain streaks (intensity from `-` / `+`, slanted by wind), wet runway, terrain and aircraft, darker storm light, lightning flashes; real date and time also drive sun, moon and EST / EDT | `img/phase3_weather.png`, `img/phase3_lightning.png`; about 118 FPS in heavy rain; run with `-- --metars=2024-07-28T13:52 [--flash]`, R key = random real METAR |
| 4 ✅ | `python -m atc.viewer --godot` (all viewer options, live or `--replay`): Python streams one JSON line per frame over 127.0.0.1 (`atc/godot_link.py`), Godot draws it (`scripts/link.gd`): aircraft (heavy = B777, medium = A320 / E175), runway blocks per segment (debris, vehicle, disabled aircraft, wreck), the run's real December 2024 day and hour with that hour's METAR; F = chase camera. Run folders now store the traffic day and start hour. Streamlit: "Open in realistic 3D (Godot)" for live runs and replays. Camera capture moves to phase 5 | `img/phase4_*.png`; live run saved and read back (12 / 12 landed); `tests/test_godot_link.py` |
| 5 ✅ | Dataset generator (`atc_godot/scripts/dataset.gd`, `atc_sim/scripts/make_cv_dataset.py`): 2 PTZ mast cameras, 4 segment patches per scene, real METAR weather, balanced classes, times of day and weather | `CNN/data/sim/report.md`, `CNN/data/sim/sample_grid.png`, copy in `img/phase5_sample_grid.png` |
| 6 ✅ | `RunwayCNN` (the CV dev's network and weights from real photos) fine-tuned on the Godot patches (`atc_sim/scripts/train_godot_cnn.py`, 256 px, max pooling); CV source `godot_cnn`: each camera frame, per segment, takes a held-out test patch of the true class in the same time of day (from the sun height at the run's local time) and weather (from that hour's real METAR) and returns the CNN's class and confidence; controller `ppo_godot_cnn` | test accuracy 94.0 %, debris recall 88.5 % (was 50 % on dataset v1), not-clear precision 99.7 %; PPO with `godot_cnn` passes 16 / 19 scenarios, the same as with the `noisy` camera (both fail s07b, s10, s16) |

**As built (phase 6):**
- The CV dev's model (trained on real photos) scores 30 % on the Godot test patches before fine-tuning (4 classes, so
  about chance): real-photo training does not carry over to these camera views, which is why fine-tuning is needed.
- Max pooling instead of average pooling at the end of the network: a 10 to 15 px piece of debris still fires;
  averaging over the whole patch dilutes it. Max pooling has no weights, so `best.pt` still loads into `CNN/model.py`
  (set its pool to `AdaptiveMaxPool2d(1)`).
- Memory: 25,000 patches at 256 px are about 4.9 GB, too much for a 12 GB laptop (the first attempt froze the PC by
  swapping). The script writes each split once to `CNN/data/sim/cache_<split>_256.npy` and reads one batch at a time with
  plain file reads (about 1.5 GB RAM while training, 1.9 GB GPU at batch 64; 25 epochs in about 40 minutes).
- Test accuracy by condition: day 93.9 %, dusk 94.7 %, night 93.6 %; clear 95.1 %, rain 95.5 %, fog 91.6 %. Recall:
  clear 99.3 %, aircraft 97.8 %, vehicle 90.7 %, debris 88.5 %.
- Scenarios: with dataset v1 (debris recall 50 %) PPO passed only 11 / 19: missed debris meant landings on obstructions
  (s03, s04, s07a, s12, s17). With dataset v2 it passes 16 / 19, the same as the `noisy` camera. Results in
  `atc_sim/runs/phase6_scenarios.json`.
- Limit: frames are drawn independently, so a miss in one frame is not repeated in the next. A real camera looking at
  the same object would miss it in many frames in a row.
- Train: `CNN/venv/Scripts/python atc_sim/scripts/train_godot_cnn.py` (needs the CUDA PyTorch in `CNN/venv`). Use:
  `"cv_source": "godot_cnn"` in the config, or `python -m atc.rl.evaluate --only ppo_godot_cnn --out models/ppo_godot_eval`.

**As built (live predictors, 6 Dec 2026):** the simulator now runs both models itself instead of reading saved answers.
- Camera: `cv_source` `godot_cnn_live` is the default. One Godot window (256 x 256) starts on first use and stays for
  the whole Python process (`atc_sim/atc/godot_camera.py`). Every camera frame (5 s) Python sends the local time and the
  true class of each segment; Godot (`dataset.gd` `serve`) sets that hour's real METAR and the sun, places the objects
  in the watch zones, renders the 4 views like the dataset, and sends the pixels back; `atc/cnn.py` classifies them.
  An object keeps its model and spot while the incident lasts, so a miss can repeat frame after frame (the phase 6
  limit is gone). The camera turns to an object that is outside its view (debris in the dataset; now all classes,
  because a parked aircraft could end up off-frame). About 0.16 s per frame on the RTX 3050; s03 with PPO: 93 s,
  block confirmed after 3 frames, 8 / 8 landed.
- Regression: `build_traffic` runs `Predictor` (CPU) on the picked flights' model inputs (BTS schedule, departure
  delay, taxi-out, ASOS weather), which `train_regression.py` now writes into `data/arrivals_dec.parquet`. Same numbers
  as the saved columns (difference < 0.001 s). Scenario files s01-s19 keep their hand-set ETAs.
- PPO was not retrained (trained with `noisy`). Tests and long evaluations: `ATC_CV_SOURCE=noisy` or `godot_cnn`.
- GPU: the `atc_sim` venv now has CUDA PyTorch (`torch==2.15.0+cu132`, `requirements.txt`). The CNN takes 19 ms
  per frame on the RTX 3050 instead of 315 ms on one CPU thread; a whole camera frame (render + CNN) takes 100 ms, so
  the live camera keeps up to about 50x. Godot rendering (81 ms) is now the slow part.
- PPO with the live camera on the 19 scenarios: 16 / 19, the same as `noisy` and `godot_cnn` (fails s07b, s10, s16
  as before; all obstruction scenarios pass). 22-54 s per scenario, 13 min in all.
- The Panda3D desktop simulator (`14_build_desktop_sim.md`) is removed: `python -m atc.viewer` and the Streamlit
  "Open in 3D simulator (Godot)" button always use Godot. Live interventions (the Panda3D Intervene panel) are gone;
  set events up before the run instead.
- The three.js browser replay is removed too. The Streamlit replay is a video rendered in Godot (`godot_link.record`):
  Python writes one frame of the run per line, Godot draws line k on frame k in Movie Maker mode (`--write-movie`,
  fixed 30 fps, chase camera), ffmpeg (`imageio-ffmpeg`) turns the MJPEG AVI into an H.264 MP4. s03 at 60x: 1,173
  frames, rendered in 44 s. The video is temporary: Streamlit keeps only the latest one in the session's memory
  and deletes the file at once. A Godot replay window (`--replay`) closes itself at the end.
- Live runs loop (`LoopSource`, `atc/viewer/source.py`): next seed or same scenario, one run folder per episode;
  `--once` for a single episode. The camera window restarts itself if it is closed.

## 7. Risks
- **Free assets vary in quality and licence.** Each asset's source and licence goes into `CREDITS.md` before it is used. CC-BY needs attribution; no "editorial only" or non-commercial assets.
- **GPU memory (6 GB).** Keep textures at 2K or less, use LOD for buildings far away.
- **Dataset realism vs a real camera.** Frames come only from our simulator, so the CV model is good inside the simulator. That is the goal of this project, but say so in the report.
