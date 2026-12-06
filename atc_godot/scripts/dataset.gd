# CV dataset generator (Docs/biuld_plan/15_build_godot_sim.md section 5; run by atc_sim/scripts/make_cv_dataset.py).
#
# Two pan-tilt-zoom cameras on 8 m masts 38 m south of the 27L centre line. Camera 1 stands at the threshold /
# touchdown boundary and camera 2 at the mid / far-end boundary; each turns to a watch zone in each of its two
# segments (60 m either side of the mast, on the centre line) and zooms to about a 12 m wide view. One zone view =
# one patch = one label: clear / debris / aircraft / vehicle (the CNN classes, CNN/data.py).
#
# One "group" = one scene setup: a real ATL METAR of the chosen weather kind (clear / rain / fog), a time of day of
# the chosen kind (day / dusk / night) on that METAR's date, and one class per segment. Classes and conditions are
# drawn from shuffled bags, so they stay balanced. Small camera shake and zoom changes per patch.
extends Node

const RUNWAY_M := 2743.0
const SEGMENTS := ["threshold", "touchdown", "mid", "far_end"]
const CLASSES := ["clear", "debris", "aircraft", "vehicle"]
const CAMS := [Vector3(-686.0, 8.0, 38.0), Vector3(-2058.0, 8.0, 38.0)]   # mast heads; segments 0-1 and 2-3
const ZONE_DX := 60.0                      # zone centre: this far along the runway from the mast
const VIEW_M := 8.0                        # zoomed view width at the zone
const WEATHERS := ["clear", "rain", "fog"]
const TIMES := ["day", "dusk", "night"]
# --hard-debris (phase 6): extra groups of only debris and clear zones, zoomed in tighter, with the debris the first CNN
# missed most (test recall: metal panel 3%, toolbox 22%, bird 30%, tyre 31%, rock 45%, rim 50%) drawn 3 times as often
const HARD := ["metal_panel", "metal_toolbox", "bird", "old_tyre", "rock_07", "rusted_wheel_rim_01"]
const HARD_CLASSES := ["debris", "debris", "clear", "clear"]
const HARD_VIEW_M := 6.0

var world: Node3D
var out_dir := ""
var n_groups := 10
var first_id := 0
var hard_debris := false
var rng := RandomNumberGenerator.new()
var metar_by_kind := {"clear": [], "rain": [], "fog": []}
var placed: Array[Node3D] = []
var bags := {}
var lamp: SpotLight3D                      # camera floodlight (runway FOD cameras carry their own illuminator)
var ac_script: Script = load("res://scripts/aircraft.gd")
var veh: Script = load("res://scripts/vehicles.gd")
var deb: Script = load("res://scripts/debris.gd")


func weather_kind(m: Dictionary) -> String:
	var wx := String(m["wx"])
	if wx.contains("RA") or wx.contains("DZ") or wx.contains("TS"):
		return "rain"
	if (wx.contains("FG") or wx.contains("BR")) and float(m["vis_m"]) < 5000.0:
		return "fog"
	if wx == "" and float(m["vis_m"]) >= 9000.0:
		return "clear"
	return ""


func draw(bag_name: String, items: Array) -> String:
	"""Take the next item from a shuffled bag; refill when empty (exact balance every len(items) draws)."""
	if not bags.has(bag_name) or bags[bag_name].is_empty():
		var b := items.duplicate()
		for i in range(b.size() - 1, 0, -1):
			var j := rng.randi_range(0, i)
			var t = b[i]; b[i] = b[j]; b[j] = t
		bags[bag_name] = b
	return bags[bag_name].pop_back()


func run() -> void:
	rng.seed = 1000 + first_id
	for m in world.weather.metars:
		var k := weather_kind(m)
		if k != "":
			metar_by_kind[k].append(m)
	DirAccess.make_dir_recursive_absolute(out_dir + "/patches")
	var csv_path := out_dir + "/labels.csv"
	var new_file := not FileAccess.file_exists(csv_path)
	var f := FileAccess.open(csv_path, FileAccess.READ_WRITE if not new_file else FileAccess.WRITE)
	f.seek_end()
	if new_file:
		f.store_line("path,label,split,source,id,segment,camera,time_of_day,local_time,weather,metar_time,metar_wx,sun_alt,object_model,group,reaimed")
	setup_cam()
	var t0 := Time.get_ticks_msec()
	for g in range(first_id, first_id + n_groups):
		var rows := await make_group(g)
		for r in rows:
			f.store_line(",".join(r))
		f.flush()
		if (g - first_id + 1) % 25 == 0:
			var rate := float(g - first_id + 1) / ((Time.get_ticks_msec() - t0) / 1000.0)
			print("dataset: %d / %d groups  (%.1f groups/s)" % [g - first_id + 1, n_groups, rate])
	f.close()
	print("dataset: done, %d groups -> %s" % [n_groups, out_dir])
	get_tree().quit()


func setup_cam() -> void:
	world.cam.fov = 10.0
	lamp = SpotLight3D.new()
	lamp.light_color = Color(1.0, 0.97, 0.9)
	lamp.spot_range = 150.0
	lamp.spot_angle = 6.0
	lamp.shadow_enabled = true
	world.cam.add_child(lamp)


func serve(port: int) -> void:
	"""Live camera for the simulator (atc_sim/atc/godot_camera.py). Per request line
	{"clock": "2024-12-15 13:15", "seed": 7, "segments": [{"key": "touchdown:3", "cls": "debris"}, ...]} it renders the
	4 zone views exactly as the dataset does and sends back 4 x 256 x 256 x 3 bytes (RGB). An object stays in place while
	its key is unchanged, so one obstruction looks the same frame after frame; only the camera shake changes."""
	setup_cam()
	var tcp := StreamPeerTCP.new()
	tcp.connect_to_host("127.0.0.1", port)
	var keys := ["", "", "", ""]
	var objs := [null, null, null, null]
	var hour_key := ""
	var buf := ""
	while true:
		tcp.poll()
		var st := tcp.get_status()
		if st == StreamPeerTCP.STATUS_NONE or st == StreamPeerTCP.STATUS_ERROR:
			get_tree().quit()                         # Python side closed
			return
		var n := tcp.get_available_bytes() if st == StreamPeerTCP.STATUS_CONNECTED else 0
		if n > 0:
			buf += tcp.get_utf8_string(n)
		var end := buf.find(String.chr(10))
		if end < 0:
			await get_tree().process_frame
			continue
		var req: Dictionary = JSON.parse_string(buf.substr(0, end))
		buf = buf.substr(end + 1)
		var clock: String = req["clock"]
		if clock.substr(0, 13) != hour_key:            # new hour: that hour's real METAR (also sets date and time)
			hour_key = clock.substr(0, 13)
			world.weather.set_metar(clock)
		else:
			var hm := clock.substr(11).split(":")
			world.sky.set_time(float(hm[0]) + float(hm[1]) / 60.0)
		lamp.light_energy = 60.0 * (1.0 - smoothstep(-10.0, -3.0, world.sky.sun_alt))
		var changed := false
		for s in 4:
			var seg: Dictionary = req["segments"][s]
			if seg["key"] == keys[s]:
				continue
			changed = true
			keys[s] = seg["key"]
			if objs[s] != null:
				objs[s].queue_free()
				placed.erase(objs[s])
				objs[s] = null
			if seg["cls"] != "clear":
				rng.seed = hash(seg["key"])                # same key -> same object, model and spot
				place(seg["cls"], zone_centre(s))
				objs[s] = placed.back()
		rng.seed = int(req["seed"])
		for i in (3 if changed else 1):              # new objects, light and fog settle
			await RenderingServer.frame_post_draw
		var out := PackedByteArray()
		for s in 4:
			aim(s)
			if objs[s] != null and not world.cam.is_position_in_frustum(objs[s].global_position):
				world.cam.look_at(objs[s].global_position + Vector3(rng.randf_range(-1.0, 1.0), rng.randf_range(0.0, 0.4), rng.randf_range(-1.0, 1.0)))
			await RenderingServer.frame_post_draw
			await RenderingServer.frame_post_draw
			var img := world.get_viewport().get_texture().get_image()
			if img.get_size() != Vector2i(256, 256):
				img.resize(256, 256, Image.INTERPOLATE_BILINEAR)
			img.convert(Image.FORMAT_RGB8)
			out.append_array(img.get_data())
		tcp.put_data(out)


func make_group(g: int) -> Array:
	var wkind := draw("weather", WEATHERS)
	var tkind := draw("time", TIMES)
	var pool: Array = metar_by_kind[wkind]
	var m: Dictionary = pool[rng.randi() % pool.size()]
	var date := String(m["t"]).split(" ")[0].split("-")
	var sky: Node = world.sky
	sky.year = int(date[0]); sky.month = int(date[1]); sky.day = int(date[2])
	sky.set_time(12.0)                                      # updates EST / EDT for this date
	var hour := pick_hour(tkind)
	for n in placed:
		n.queue_free()
	placed.clear()
	var models := []
	var labels := []
	var objs := []
	for s in 4:
		var cls := draw("class", HARD_CLASSES if hard_debris else CLASSES)
		labels.append(cls)
		models.append(place(cls, zone_centre(s)))
		objs.append(placed.back() if cls != "clear" else null)
	world.weather.set_state(m)
	sky.set_time(hour)
	lamp.light_energy = 60.0 * (1.0 - smoothstep(-10.0, -3.0, sky.sun_alt))   # on after sunset
	for i in 3:                                            # new objects, light and fog settle
		await RenderingServer.frame_post_draw
	var split := "train"
	var h := absi(hash("group%d" % g)) % 100
	if h >= 90:
		split = "test"
	elif h >= 80:
		split = "val"
	var rows := []
	for s in 4:
		aim(s)
		# the zone view is about 8 m wide but debris can lie up to about 8 m to the side of the aim point: a debris patch
		# without the debris in it is a wrong label (the first CNN's 50% debris recall). Re-aim at it when it is outside.
		var reaimed := 0
		if labels[s] == "debris" and not world.cam.is_position_in_frustum(objs[s].global_position):
			reaimed = 1
			world.cam.look_at(objs[s].global_position + Vector3(rng.randf_range(-1.0, 1.0), rng.randf_range(0.0, 0.4), rng.randf_range(-1.0, 1.0)))
		await RenderingServer.frame_post_draw
		await RenderingServer.frame_post_draw
		var name := "%06d_%s.png" % [g, SEGMENTS[s]]
		world.get_viewport().get_texture().get_image().save_png(out_dir + "/patches/" + name)
		rows.append(["data/sim/patches/" + name, labels[s], split, "godot_sim_hard" if hard_debris else "godot_sim", "%06d" % g, SEGMENTS[s], "cam%d" % (s / 2 + 1),
					 tkind, "%s-%02d-%02dT%02d:%02d" % [sky.year, sky.month, sky.day, int(hour), int(fmod(hour, 1.0) * 60.0)], wkind, String(m["t"]).replace(" ", "T"), String(m["wx"]).replace(" ", "_"), "%.1f" % sky.sun_alt,
					 models[s], "g%06d" % g, str(reaimed)])
	return rows


func pick_hour(kind: String) -> float:
	"""A random local hour on the current date whose sun height fits day (> 15 deg), dusk (-6..6) or night (< -12)."""
	var sky: Node = world.sky
	var ok: Array[float] = []
	var h := 0.0
	while h < 24.0:
		sky.hour = h
		var alt := rad_to_deg(sky.sun_altaz().x)
		if (kind == "day" and alt > 15.0) or (kind == "dusk" and alt > -6.0 and alt < 6.0) or (kind == "night" and alt < -12.0):
			ok.append(h)
		h += 0.1
	return ok[rng.randi() % ok.size()] + rng.randf_range(0.0, 0.1)


func zone_centre(s: int) -> Vector3:
	var cam: Vector3 = CAMS[s / 2]
	var dx := -ZONE_DX if s % 2 == 1 else ZONE_DX           # threshold side is east (+x) of camera 1
	return Vector3(cam.x + dx + rng.randf_range(-4.0, 4.0), 0.08, rng.randf_range(-7.0, 7.0))


func aim(s: int) -> void:
	"""Point the mast camera at zone s with a little shake and zoom variation."""
	var cam: Camera3D = world.cam
	var mast: Vector3 = CAMS[s / 2]
	var dx := -ZONE_DX if s % 2 == 1 else ZONE_DX
	var target := Vector3(mast.x + dx, 0.0, 0.0) + Vector3(rng.randf_range(-1.5, 1.5), rng.randf_range(-0.3, 0.6), rng.randf_range(-1.5, 1.5))
	cam.position = mast + Vector3(rng.randf_range(-0.05, 0.05), rng.randf_range(-0.05, 0.05), 0.0)
	cam.look_at(target)
	var dist := mast.distance_to(target)
	cam.fov = rad_to_deg(2.0 * atan((HARD_VIEW_M if hard_debris else VIEW_M) * rng.randf_range(0.85, 1.2) / 2.0 / dist))


func place(cls: String, p: Vector3) -> String:
	"""Put an object of class `cls` in a watch zone (around point p). Returns the model name."""
	var node: Node3D
	var model := "none"
	match cls:
		"clear":
			return model
		"debris":
			var names: Array = deb.names()
			if hard_debris:
				names = names + HARD + HARD                   # hard models 3 times as likely
			model = names[rng.randi() % names.size()]
			node = deb.make(model, rng)
			node.position = p + Vector3(rng.randf_range(-1.8, 1.8), -0.08, rng.randf_range(-1.5, 1.5))
			node.rotation.y = rng.randf() * TAU
		"vehicle":
			model = veh.KINDS[rng.randi() % veh.KINDS.size()]
			node = veh.make(model, rng)
			node.position = p + Vector3(rng.randf_range(-3.0, 3.0), -0.08, rng.randf_range(-2.0, 2.0))
			node.rotation.y = rng.randf() * TAU
		"aircraft":
			model = ["E175", "A320", "B777"][rng.randi() % 3]
			node = ac_script.new()
			node.build(model, rng.randi())
			var L: float = node.p["L"]
			node.rotation.y = PI / 2 + rng.randf_range(-0.15, 0.15)       # lined up on 27L, nose west
			node.position = Vector3(p.x - rng.randf_range(0.1, 0.9) * L, node.ground_offset, p.z * 0.4)
			node.set_gear(true)
	world.airport.add_child(node)
	if cls == "aircraft":
		node.add_to_group("aircraft")
	placed.append(node)
	return model
