# Credits and licences

Every third-party asset used by the simulator is listed here before it is used (`Docs/biuld_plan/15_build_godot_sim.md`, section 7).

| Asset | Used for | Source | Licence |
|---|---|---|---|
| ATL airport layout (runways, taxiways, aprons, buildings, tower) | `data/atl_layout.json` | © OpenStreetMap contributors, https://www.openstreetmap.org/copyright | ODbL 1.0 (attribution required) |
| Asphalt 02 (2K) | runways | Poly Haven, https://polyhaven.com/a/asphalt_02 | CC0 |
| Brushed Concrete (2K) | aprons, taxiways, buildings | Poly Haven, https://polyhaven.com/a/brushed_concrete | CC0 |
| Grass Ground (2K) | infield and surroundings | Poly Haven, https://polyhaven.com/a/grass_ground | CC0 |
| Terrain heights around ATL (24 km square) | `data/terrain.bin` | AWS Terrain Tiles (Mapzen terrarium), https://registry.opendata.aws/terrain-tiles/ ; built mainly from USGS 3DEP / NED | public domain (USGS); attribution: "Mapzen, USGS" |
| Brown Mud Leaves 01 (1K) | forest floor, clay banks | Poly Haven, https://polyhaven.com/a/brown_mud_leaves_01 | CC0 |
| Pine Tree 01: twig and bark textures only (1K) | procedural loblolly pines and bare hardwoods | Poly Haven, https://polyhaven.com/a/pine_tree_01 | CC0 |
| Debris scans (1K glTF): old_tyre, rusted_wheel_rim_01, vintage_suitcase, metal_toolbox, metal_tool_chest, metal_jerrycan, wooden_crate_01, cardboard_box_01, trashbag, cement_bag, Barrel_01, rock_07 | runway debris (FOD) | Poly Haven, https://polyhaven.com/models (fetched by `atc_sim/scripts/fetch_godot_assets.py`) | CC0 |
| Aircraft, ground vehicles, metal panel, traffic cone, bird | `scripts/aircraft.gd`, `vehicles.gd`, `debris.gd` | built in code for this project (no third-party models, no airline branding) | project licence |
| ATL METAR reports 2024 (present weather, visibility, clouds, wind) | `data/metar_atl_2024.json` | Iowa Environmental Mesonet ASOS archive, https://mesonet.agron.iastate.edu/request/download.phtml (built by `atc_sim/scripts/build_atl_metar.py`) | free public data (NOAA / FAA ASOS); attribution: "Iowa Environmental Mesonet" |
| Godot Engine 4.7 | renderer | https://godotengine.org | MIT |
