# Main scene: ATL airfield, sky / time of day, free camera, screenshot mode.
# Interactive:  WASD / QE move (Shift = fast), right mouse drag = look, [ ] = -/+ 30 min, T = run the clock, 1-6 = views,
#               - / + / Space = slower / faster / pause (simulator link).
#               R = a random real METAR (storm, rain, fog, clear).
# Weather:      -- --metars=2024-07-28T13:52,... renders real date + time + weather (add --flash for lightning).
# Screenshots:  Godot --path atc_godot -- --shots=<dir> --times=07:00,12:00,17:40,21:00 [--views=approach,threshold]
extends Node3D

const VIEWS := {
	"farend": [Vector3(-2800, 9, 24), Vector3(2200, 60, 0)],           # view 1: low behind the far end of 27L, looking east: the whole runway and the arrivals coming straight at you
	"approach": [Vector3(700, 40, 0), Vector3(-900, 0, 0)],             # short final for 27L, 700 m out, 40 m up
	"threshold": [Vector3(80, 14, 60), Vector3(-500, 0, 0)],            # beside the 27L threshold looking down the runway
	"runway": [Vector3(-3300, 520, 280), Vector3(-1000, 0, 30)],       # view 2: whole 27L and its approach, from high beyond the far end (south-west)
	"overview": [Vector3(-1300, 900, 1700), Vector3(-1300, 0, -800)],   # whole airfield from the south
	"top": [Vector3(-60, 160, 0.1), Vector3(-60, 0, 0)],                 # straight down on the 27L threshold
	"markings": [Vector3(40, 9, 18), Vector3(-260, 0, 0)],              # low over the 27L threshold: bars, "27L", touchdown zone
	"forest": [Vector3(2600, 60, 900), Vector3(400, 0, -300)],           # east of the field: real terrain and woods
	"debris": [Vector3(-50, 2.5, 14), Vector3(-110, 0, -2)],             # runway camera height over the FOD test strip
	"fleet": [Vector3(-230, 9, 70), Vector3(-330, 0, 25)],  
	"fod": [Vector3(-64, 1.4, 4), Vector3(-80, 0.2, 0)],                  # close-up of the first debris pieces
	"touchdown": [Vector3(-650, 30, 160), Vector3(-1050, 0, 0)],          # the touchdown segment of 27L from the south side
	"jets": [Vector3(-480, 14, 55), Vector3(-640, 4, 0)],               # aircraft and vehicles on 27L
	"terminal": [Vector3(-900, 60, -400), Vector3(-1300, 10, -1300)],   # concourses from the 27L side
}

const VIEW_KEYS := ["farend", "runway", "overview", "terminal", "approach", "threshold"]     # keys 1-6 (the HUD buttons use the same order)
const VIEW_NAMES := {"farend": "Far end", "runway": "Runway", "overview": "Overview", "terminal": "Terminal", "approach": "Approach", "threshold": "Threshold"}

var env: Environment
var sky: Node3D
var airport: Node3D
var terrain: Node3D
var weather: Node3D
var link: Node                         # link.gd when started by Python (-- --link=<port>)
var follow := ""                        # id of the aircraft the camera chases (F key)
var view_name := ""                     # the fixed view last chosen (keys 1-6, HUD buttons); "" while chasing an aircraft
var cam: Camera3D
var hud: Control
var clock_running := false
var look := Vector2.ZERO


func _ready() -> void:
	env = Environment.new()
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	env.glow_enabled = true
	env.glow_intensity = 0.9
	env.glow_hdr_threshold = 1.2
	env.ssao_enabled = true
	env.fog_enabled = true
	env.fog_mode = Environment.FOG_MODE_EXPONENTIAL
	env.fog_density = 0.00011
	env.fog_aerial_perspective = 0.6
	env.fog_sky_affect = 0.35
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)

	terrain = Node3D.new()
	terrain.set_script(load("res://scripts/terrain.gd"))
	add_child(terrain)
	airport = Node3D.new()
	airport.set_script(load("res://scripts/airport.gd"))
	add_child(airport)
	if cli_args().has("props"):
		place_props()
	sky = Node3D.new()
	sky.set_script(load("res://scripts/sky_time.gd"))
	add_child(sky)
	sky.setup(env, airport)
	weather = Node3D.new()
	weather.set_script(load("res://scripts/weather.gd"))
	add_child(weather)
	weather.setup(env, sky, airport)

	cam = Camera3D.new()
	cam.far = 40000.0
	cam.near = 0.2
	cam.fov = 60.0
	add_child(cam)
	var args := cli_args()
	set_view("farend" if args.has("link") or args.has("play") else "threshold")   # simulator: look at the arrivals; stand-alone scene as before

	if args.has("link") or args.has("play"):
		link = Node.new()
		link.set_script(load("res://scripts/link.gd"))
		link.world = self
		link.process_priority = -1             # planes move before the chase camera, so it is not one frame behind
		add_child(link)
	hud = Control.new()                        # scripts/hud.gd: help, logs, event buttons
	hud.set_script(load("res://scripts/hud.gd"))
	hud.world = self
	hud.link = link
	var layer := CanvasLayer.new()
	layer.add_child(hud)
	add_child(layer)
	if link != null:
		while not terrain.ready_done:
			await get_tree().process_frame
		if args.has("wx"):
			link.pinned_wx = String(args["wx"]).replace("T", " ")
		if args.has("play"):                   # video of a finished run (atc/godot_link.py record, --write-movie)
			link.play_file(String(args["play"]))
		else:
			link.connect_to(int(args["link"]))
		if args.has("view"):
			set_view(args["view"])
		if args.has("follow"):                 # chase this aircraft (or the first one) once it exists
			var want := String(args["follow"])
			while not link.planes.has(want) and (want != "" or link.plane_ids().is_empty()):
				await get_tree().process_frame
			follow = want if want != "" else link.plane_ids()[0]
		if args.has("look-block"):             # frame the first runway obstruction from close by, at runway camera height
			while link.blocks.is_empty():
				await get_tree().process_frame
			var b: Node3D = link.blocks.values()[0]
			var d: float = {"debris": 6.0, "ground_vehicle": 40.0, "aircraft": 85.0, "wreck": 55.0}.get(b.get_meta("cls"), 30.0)
			cam.position = b.position + Vector3(d, d * 0.22 + 1.5, d * 0.45)
			cam.look_at(b.position + Vector3(0, 0.5, 0))
			look = Vector2(cam.rotation.y, cam.rotation.x)
		if args.has("snap"):                   # testing: save one frame after N seconds, then quit
			await get_tree().create_timer(float(args.get("snap-after", "15"))).timeout
			get_viewport().get_texture().get_image().save_png(args["snap"])
			print("snap ", args["snap"], "  ", link.hud_text().replace("\n", " | "))
			get_tree().quit()
	if args.has("dataset") or args.has("camera"):     # CNN images: lighting as in the training set
		airport.always_on = false
		sky.apply()
	if args.has("dataset"):                    # CV dataset generator (scripts/dataset.gd)
		hud.visible = false
		while not terrain.ready_done:
			await get_tree().process_frame
		var ds := Node.new()
		ds.set_script(load("res://scripts/dataset.gd"))
		ds.world = self
		ds.out_dir = args["dataset"]
		ds.n_groups = int(args.get("groups", "10"))
		ds.first_id = int(args.get("first", "0"))
		ds.hard_debris = args.has("hard-debris")
		add_child(ds)
		ds.run()
		return
	if args.has("camera"):                     # live runway camera for the simulator (dataset.gd serve)
		hud.visible = false
		while not terrain.ready_done:
			await get_tree().process_frame
		var cs := Node.new()
		cs.set_script(load("res://scripts/dataset.gd"))
		cs.world = self
		add_child(cs)
		cs.serve(int(args["camera"]))
		return
	if args.has("shots"):
		hud.visible = false
		shots(args)


func place_props() -> void:
	"""Phase 2 showcase on 27L: aircraft, ground vehicles and every debris type (runway runs west, -x)."""
	var rng := RandomNumberGenerator.new()
	rng.seed = 5
	var west := Basis(Vector3.UP, PI / 2)                 # model forward (-z) to runway heading 270 (-x)
	var ac_script: Script = load("res://scripts/aircraft.gd")
	for spec in [["A320", -560.0, 0.0, 0], ["B777", -760.0, 0.0, 1], ["E175", -380.0, 70.0, 2]]:
		var ac: Node3D = ac_script.new()
		ac.build(spec[0], spec[3])
		ac.transform = Transform3D(west, Vector3(spec[1], ac.ground_offset, spec[2]))
		ac.add_to_group("aircraft")
		airport.add_child(ac)
	var veh: Script = load("res://scripts/vehicles.gd")
	var x := -260.0
	for k in veh.KINDS:
		var v: Node3D = veh.make(k, rng)
		v.transform = Transform3D(west, Vector3(x, 0, 32))
		airport.add_child(v)
		x -= 22.0
	var deb: Script = load("res://scripts/debris.gd")
	var i := 0
	for n in deb.names():
		var d: Node3D = deb.make(n, rng)
		d.position = Vector3(-70 - 6.0 * i, 0, rng.randf_range(-12, 12))
		d.rotation.y = rng.randf() * TAU
		airport.add_child(d)
		i += 1


func cli_args() -> Dictionary:
	var out := {}
	for a in OS.get_cmdline_user_args():
		var kv := a.trim_prefix("--").split("=", true, 1)
		out[kv[0]] = kv[1] if kv.size() > 1 else ""
	return out


func pick_view(name: String) -> void:
	"""A fixed view chosen by the user: stop chasing the aircraft, then move the camera there."""
	follow = ""
	set_view(name)


func chase_next() -> void:
	if link != null:
		var ids: Array = link.plane_ids()
		var i := ids.find(follow)
		follow = ids[i + 1] if i + 1 < ids.size() else ""


func set_view(name: String) -> void:
	view_name = name
	var v: Array = VIEWS[name]
	cam.position = v[0]
	cam.look_at(v[1])
	look = Vector2(cam.rotation.y, cam.rotation.x)


func shots(args: Dictionary) -> void:
	while not terrain.ready_done:
		await get_tree().process_frame
	var dir: String = args["shots"]
	DirAccess.make_dir_recursive_absolute(dir)
	var times: PackedStringArray = String(args.get("times", "12:00")).split(",")
	if args.has("metars"):                 # --metars=2024-07-28T13:52,... : real date, time and weather
		times = String(args["metars"]).split(",")
	var views: PackedStringArray = String(args.get("views", "threshold")).split(",")
	for v in views:
		set_view(v)
		for t in times:
			if t.contains("T"):
				weather.set_metar(t.replace("T", " "))
			else:
				var hm := t.split(":")
				sky.set_time(float(hm[0]) + float(hm[1]) / 60.0)
			for i in 30:                     # let auto exposure, SSAO and shadows settle
				await get_tree().process_frame
			var t0 := Time.get_ticks_usec()
			for i in 60:
				await RenderingServer.frame_post_draw
			var fps := 60.0e6 / float(Time.get_ticks_usec() - t0)
			if weather.thunder and args.has("flash"):
				weather.strike()
				await RenderingServer.frame_post_draw
			var path := "%s/%s_%s.png" % [dir, v, t.replace(":", "").replace("-", "")]
			get_viewport().get_texture().get_image().save_png(path)
			print("saved ", path, "  ", sky.clock_text(), "  fps %.0f" % fps)
	get_tree().quit()


func _unhandled_input(e: InputEvent) -> void:
	if e is InputEventMouseMotion and Input.is_mouse_button_pressed(MOUSE_BUTTON_RIGHT):
		look += Vector2(-e.relative.x, -e.relative.y) * 0.004
		look.y = clampf(look.y, -1.5, 1.5)
		cam.rotation = Vector3(look.y, look.x, 0)
	elif e is InputEventKey and e.pressed and not e.echo:
		match e.keycode:
			KEY_BRACKETLEFT: sky.set_time(sky.hour - 0.5)
			KEY_BRACKETRIGHT: sky.set_time(sky.hour + 0.5)
			KEY_T: clock_running = not clock_running
			KEY_H: hud.toggle_help()
			KEY_ESCAPE: hud.close_dialog()
			KEY_1, KEY_2, KEY_3, KEY_4, KEY_5, KEY_6: pick_view(VIEW_KEYS[e.keycode - KEY_1])
			KEY_F: chase_next()                       # chase the next aircraft; F on the last one = free camera
			KEY_MINUS, KEY_KP_SUBTRACT: hud.step_speed(-1)       # slower / faster / pause (HUD speed buttons)
			KEY_EQUAL, KEY_KP_ADD: hud.step_speed(1)
			KEY_SPACE: hud.toggle_pause()
			KEY_R: weather.set_metar(["2024-07-28 13:52", "2024-03-22 12:52", "2024-12-28 12:52", "2024-01-01 12:52"][randi() % 4])


func _process(dt: float) -> void:
	# above the cloud base (view 2, chasing a climbing aircraft) the deck would hide the airfield: leave it out
	if weather != null and weather.deck != null:
		weather.deck.visible = weather.deck_on and cam.global_position.y < weather.deck.position.y
	var v := Vector3(
		float(Input.is_key_pressed(KEY_D)) - float(Input.is_key_pressed(KEY_A)),
		float(Input.is_key_pressed(KEY_E)) - float(Input.is_key_pressed(KEY_Q)),
		float(Input.is_key_pressed(KEY_S)) - float(Input.is_key_pressed(KEY_W)))
	if get_viewport().gui_get_focus_owner() is LineEdit:       # typing in a HUD dialog: keys are not moves
		v = Vector3.ZERO
	var speed := 400.0 if Input.is_key_pressed(KEY_SHIFT) else 60.0
	cam.position += cam.basis * v * speed * dt
	if follow != "" and link != null and not link.plane_ids().has(follow):   # chased plane landed / left: take the next one
		var ids: Array = link.plane_ids()
		follow = "" if ids.is_empty() else ids[0]
	if follow != "":
		view_name = ""
	if follow != "" and link != null and link.planes.has(follow):
		var ac: Node3D = link.planes[follow]
		var behind := ac.global_basis.z.normalized()           # model forward is -z
		var want := ac.global_position + behind * 90.0 + Vector3.UP * 22.0
		cam.position = want                                     # planes move fast at 30x: no lag
		cam.look_at(ac.global_position + Vector3.UP * 4.0)
		look = Vector2(cam.rotation.y, cam.rotation.x)
	if clock_running:
		sky.set_time(sky.hour + dt * 0.25)           # 1 real second = 15 sim minutes
