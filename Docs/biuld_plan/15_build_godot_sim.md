# Build Guide: Realistic ATL Simulator in Godot 4 + CV Dataset from Simulator Frames

**Status: approved direction 5 Dec 2026. Phases 0, 1 and 2 done (5 Dec 2026), plus real terrain and forest; phases 3 (weather), 4 (Python link) and 5 (dataset generator) done; phase 6 (CV integration) after the CNN is trained.**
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

## 6. Phases
| Phase | Result | Check |
|---|---|---|
| 0 ✅ | Godot 4 installed (portable, in `tools/`, not in git), project `atc_godot/` opens, test scene renders on the RTX 3050 | Vulkan Forward+, about 143 FPS |
| 1 ✅ | ATL airfield from OSM, runway 27L with markings, PBR ground, sky with sun / moon, day-night cycle, airport lights | screenshots at 4 times of day; sun and moon match real 15 Dec 2024 values (sunrise about 07:35, noon sun 32.5°, full moon) |
| 2 ✅ | Real terrain (AWS Terrain Tiles) with about 546k trees (procedural pines and bare hardwoods, billboards far away); procedural airliners (E175, A320, B777, 6 neutral liveries, lights, gear), 6 ground vehicles (ARFF, follow-me, ops pickup, fuel truck, tug with carts, sweeper), 15 debris types (12 Poly Haven CC0 scans + panel, cone, bird); `CREDITS.md` updated | `img/phase2_*.png`; 69 to 125 FPS; run with `-- --props --views=fleet,jets,fod,forest` |
| 3 ✅ | Weather from the real 2024 ATL METARs (8,777 reports): cloud deck at the reported base and cover, fog from the reported visibility, rain streaks (intensity from `-` / `+`, slanted by wind), wet runway, terrain and aircraft, darker storm light, lightning flashes; real date and time also drive sun, moon and EST / EDT | `img/phase3_weather.png`, `img/phase3_lightning.png`; about 118 FPS in heavy rain; run with `-- --metars=2024-07-28T13:52 [--flash]`, R key = random real METAR |
| 4 ✅ | `python -m atc.viewer --godot` (all viewer options, live or `--replay`): Python streams one JSON line per frame over 127.0.0.1 (`atc/godot_link.py`), Godot draws it (`scripts/link.gd`): aircraft (heavy = B777, medium = A320 / E175), runway blocks per segment (debris, vehicle, disabled aircraft, wreck), the run's real December 2024 day and hour with that hour's METAR; F = chase camera. Run folders now store the traffic day and start hour. Streamlit: "Open in realistic 3D (Godot)" for live runs and replays. Camera capture moves to phase 5 | `img/phase4_*.png`; live run saved and read back (12 / 12 landed); `tests/test_godot_link.py` |
| 5 ✅ | Dataset generator (`atc_godot/scripts/dataset.gd`, `atc_sim/scripts/make_cv_dataset.py`): 2 PTZ mast cameras, 4 segment patches per scene, real METAR weather, balanced classes, times of day and weather | `CNN/data/sim/report.md`, `CNN/data/sim/sample_grid.png`, copy in `img/phase5_sample_grid.png` |
| 6 | After the CV model is trained: CV source `godot_cnn` (camera frames to CNN to RL) | scenario tests S1-S17 pass with the real CV |

## 7. Risks
- **Free assets vary in quality and licence.** Each asset's source and licence goes into `CREDITS.md` before it is used. CC-BY needs attribution; no "editorial only" or non-commercial assets.
- **GPU memory (6 GB).** Keep textures at 2K or less, use LOD for buildings far away.
- **Dataset realism vs a real camera.** Frames come only from our simulator, so the CV model is good inside the simulator. That is the goal of this project, but say so in the report.
