# atc_godot: realistic ATL renderer for the ATC simulator

Godot 4.7 project. The Python simulator (`../atc_sim`) stays the only simulator; this project only draws.
Plan and decisions: `../Docs/biuld_plan/15_build_godot_sim.md`.

## Run (from the repo root)
```bash
tools/godot/Godot_v4.7.2-stable_win64.exe --path atc_godot          # interactive window
```
Keys: `[` `]` time -/+ 30 min, `T` run the clock (1 s = 15 min), `1`-`6` views (`1` = far end of 27L looking at the arrivals, the default), `WASD` / `QE` move (Shift = fast), right mouse drag = look.

Screenshots without touching the window:
```bash
tools/godot/Godot_v4.7.2-stable_win64_console.exe --path atc_godot -- --shots=<dir> --times=07:40,12:00,17:40,21:00 --views=approach,markings,terminal,overview,top
```

## Driven by the simulator
```bash
cd atc_sim && python -m atc.viewer --godot [--replay runs/<run>] [--speed 60]
```
Python starts Godot with `-- --link=<port>` and streams aircraft, runway blocks, clock and weather (`atc_sim/atc/godot_link.py`,
`scripts/link.gd`). Keys: `F` chase the next aircraft, `H` help, `1`-`6` views, `-` `+` `Space` speed and pause (also buttons at the top). Streamlit has the same as "Open in 3D
simulator (Godot)". On screen (`scripts/hud.gd`): help behind `?`, the ATC instruction log (bottom left, -/+ to
minimize), Vehicle / Debris / Create / Update buttons (bottom right, live runs; presses go back to Python with
`link.send()`), and the chased flight's own log and tag.

## Rebuild the airport layout
```bash
cd atc_sim && python scripts/build_atl_layout.py      # OpenStreetMap -> atc_godot/data/atl_layout.json
```

## What is in it (phase 1)
| File | Job |
|---|---|
| `scripts/world.gd` | main scene: environment, camera, views, screenshot mode |
| `scripts/hud.gd` | on-screen panels: help, ATC log, event buttons and forms, chased flight tag |
| `scripts/airport.gd` | builds the airfield from the layout: ground, aprons, taxiways (yellow centre lines, green lights), 5 runways, buildings, tower, airfield and approach lights |
| `scripts/sky_time.gd` | sun and moon position for ATL at the local date and time, physical sky, stars, twilight light, night switch for airport lights |
| `shaders/runway.gdshader` | FAA precision-runway markings (threshold bars, touchdown zone, aiming point, centre line, edges), tyre rubber, wetness input for rain |
| `shaders/building.gdshader` | building facades with window bands, lit windows at night |
| `shaders/lights.gdshader` | light fixtures: dull by day, bright with bloom at night |

World axes: x = east, y = up, z = -north, metres; origin = runway 27L threshold.
