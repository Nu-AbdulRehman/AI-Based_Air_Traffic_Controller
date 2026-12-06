# Receives the simulator state from Python (atc_sim/atc/godot_link.py) and draws it: aircraft, runway blocks,
# clock (sun, moon) and the real METAR weather for that hour. One JSON line per frame over TCP; only the newest
# line is used. Godot holds no ATC logic.
extends Node

const RUNWAY_M := 2743.0                      # 27L, 9,000 ft; the simulator's 4 segments are its quarters
const SEGMENTS := ["threshold", "touchdown", "mid", "far_end"]

var world: Node3D                             # world.gd: airport, sky, weather
var tcp := StreamPeerTCP.new()
var buf := ""
var started := false                         # connect_to() called (before that the peer is idle, not closed)
var msg: Dictionary = {}
var planes := {}                              # id -> aircraft node
var blocks := {}                              # key -> Node3D on the runway
var movers := {}                              # key -> ground vehicle driving on the airfield (atc_sim/atc/ground.py)
var hour_key := ""
var pinned_wx := ""                           # world arg --wx=<date time>: fixed date, time and METAR (showcase shots)
var minute_key := ""
var ac_script: Script = load("res://scripts/aircraft.gd")
var veh: Script = load("res://scripts/vehicles.gd")
var deb: Script = load("res://scripts/debris.gd")


func connect_to(port: int) -> void:
	tcp.connect_to_host("127.0.0.1", port)
	started = true


var lines: PackedStringArray = []            # play_file: one frame per line, one line per rendered frame
var line_i := 0


func play_file(path: String) -> void:
	"""Video mode (godot --write-movie): draw line k of the file on frame k, then quit. Prints the frame the replay
	starts on, so Python can cut the terrain-loading frames off the video."""
	lines = FileAccess.get_file_as_string(path).strip_edges().split("\n")
	print("PLAY_START %d" % Engine.get_frames_drawn())


func _process(dt: float) -> void:
	if not lines.is_empty():
		if line_i >= lines.size():
			get_tree().quit()
			return
		var parsed = JSON.parse_string(lines[line_i])
		line_i += 1
		if parsed is Dictionary:
			msg = parsed
			apply_state()
			for ac in planes.values():            # every frame is exact: no easing between frames
				ac.set_meta("snap", true)
			smooth(dt)
		return
	if not started:
		return
	tcp.poll()
	if tcp.get_status() == StreamPeerTCP.STATUS_NONE or tcp.get_status() == StreamPeerTCP.STATUS_ERROR:
		get_tree().quit()                         # Python side closed
		return
	if tcp.get_status() != StreamPeerTCP.STATUS_CONNECTED:
		return
	var n := tcp.get_available_bytes()
	if n > 0:
		buf += tcp.get_utf8_string(n)
		var end := buf.rfind("\n")
		if end >= 0:
			var start := buf.rfind("\n", end - 1) + 1
			var parsed = JSON.parse_string(buf.substr(start, end - start))
			buf = buf.substr(end + 1)
			if parsed is Dictionary:
				msg = parsed
				apply_state()
	smooth(dt)


func apply_state() -> void:
	var clock: String = msg["clock"]
	if pinned_wx != "":
		if hour_key != pinned_wx:
			hour_key = pinned_wx
			world.weather.set_metar(pinned_wx)
	elif clock.substr(0, 13) != hour_key:            # new hour: real METAR for that hour (also sets date and time)
		hour_key = clock.substr(0, 13)
		minute_key = clock
		world.weather.set_metar(clock)
	elif clock != minute_key:
		minute_key = clock
		var hm := clock.substr(11).split(":")
		world.sky.set_time(float(hm[0]) + float(hm[1]) / 60.0)
	# aircraft
	var seen := {}
	var added := false
	for a in msg["aircraft"]:
		var id: String = a["id"]
		seen[id] = true
		var ac: Node3D = planes.get(id)
		if ac == null:
			ac = ac_script.new()
			ac.build(a["type"], hash(id))
			ac.add_to_group("aircraft")
			ac.name = id
			world.airport.add_child(ac)
			planes[id] = ac
			added = true
			ac.set_meta("snap", true)
		ac.set_meta("target", Transform3D(
			Basis(Vector3.UP, a["yaw"]) * Basis(Vector3.RIGHT, a["pitch"]) * Basis(Vector3.BACK, a["bank"]),
			Vector3(a["x"], a["y"] + ac.ground_offset, a["z"])))
		ac.set_gear(a["gear"])
		ac.set_meta("phase", a["phase"])
	for id in planes.keys():
		if not seen.has(id):
			planes[id].queue_free()
			planes.erase(id)
	# ground vehicles: drive in, stay, drive out (poses from Python)
	var moving := {}
	for v in msg.get("vehicles", []):
		var key: String = v["key"]
		moving[key] = true
		var node: Node3D = movers.get(key)
		if node == null:
			var rng := RandomNumberGenerator.new()
			rng.seed = hash(key)
			node = veh.make(String(v["kind"]), rng)
			world.airport.add_child(node)
			movers[key] = node
			node.set_meta("snap", true)
			added = true
		node.set_meta("target", Transform3D(Basis(Vector3.UP, v["yaw"]), Vector3(v["x"], 0, v["z"])))
	for key in movers.keys():
		if not moving.has(key):
			movers[key].queue_free()
			movers.erase(key)
	# runway blocks (vehicles and aircraft blocking it come as movers; draw = false)
	var keep := {}
	for b in msg["runway"]:
		var key: String = b["key"]
		if not b.get("draw", true):
			continue
		keep[key] = true
		if not blocks.has(key):
			blocks[key] = place_block(key, b["segment"], b["cls"])
			if b.has("x"):
				blocks[key].position.x = b["x"]
				blocks[key].position.z = b["z"]
	for key in blocks.keys():
		if not keep.has(key):
			blocks[key].queue_free()
			blocks.erase(key)
	if added:
		world.sky.apply()                          # lights and wetness for the new aircraft


func smooth(dt: float) -> void:
	"""Packets come about 30 times a second; ease each plane towards its newest pose so motion stays smooth."""
	var k := 1.0 - exp(-dt * 20.0)
	for ac in planes.values() + movers.values():
		if not ac.has_meta("target"):
			continue
		var tgt: Transform3D = ac.get_meta("target")
		if ac.get_meta("snap", false) or ac.position.distance_to(tgt.origin) > 3000.0:   # new or go-around jump
			ac.transform = tgt
			ac.set_meta("snap", false)
		else:
			ac.transform = ac.transform.interpolate_with(tgt, k)


func place_block(key: String, segment: String, cls: String) -> Node3D:
	"""Something blocking a runway segment: debris, a ground vehicle, a disabled aircraft or crash wreckage."""
	var rng := RandomNumberGenerator.new()
	rng.seed = hash(key)
	var seg_m := RUNWAY_M / SEGMENTS.size()
	var x := -(SEGMENTS.find(segment) + 0.5) * seg_m + rng.randf_range(-0.3, 0.3) * seg_m
	var pos := Vector3(x, 0, rng.randf_range(-12.0, 12.0))
	var node: Node3D
	match cls:
		"ground_vehicle":
			node = veh.make(veh.KINDS[rng.randi() % veh.KINDS.size()], rng)
			node.rotation.y = PI / 2 + rng.randf_range(-0.6, 0.6)
		"aircraft":
			node = ac_script.new()
			node.build("E175" if rng.randf() < 0.5 else "A320", rng.randi())
			pos.y = node.ground_offset
			node.rotation.y = PI / 2 + rng.randf_range(-0.3, 0.3)
		"wreck":
			node = Node3D.new()
			for i in 8:
				var p: Node3D = deb.make("metal_panel", rng)
				p.position = Vector3(rng.randf_range(-25, 25), 0, rng.randf_range(-10, 10))
				p.rotation.y = rng.randf() * TAU
				node.add_child(p)
		_:
			var names: Array = deb.names()
			node = deb.make(names[rng.randi() % names.size()], rng)
			node.rotation.y = rng.randf() * TAU
	node.position = pos
	node.set_meta("segment", segment)
	node.set_meta("cls", cls)
	world.airport.add_child(node)
	return node


func hud_text() -> String:
	if msg.is_empty():
		return "waiting for the simulator ..."
	var s := "%s   %s   %s   %d aircraft" % [msg["title"], msg["clock"] if pinned_wx == "" else world.sky.clock_text().substr(0, 20),
		"paused" if int(msg["speed"]) == 0 else "%dx" % int(msg["speed"]), msg["aircraft"].size()]
	for b in msg["runway"]:
		s += "\nRUNWAY %s BLOCKED: %s" % [String(b["segment"]).to_upper(), String(b["cls"]).replace("_", " ")]
	if msg["unknown"]:
		s += "\nRUNWAY CAMERA: STATUS UNKNOWN"
	s += "\nweather: " + str(world.weather.state.get("wx", "")) + "  vis %d m" % int(world.weather.state.get("vis_m", 0))
	return s


func send(d: Dictionary) -> void:               # HUD button press: atc_sim/atc/godot_link.py command()
	if tcp.get_status() == StreamPeerTCP.STATUS_CONNECTED:
		tcp.put_data((JSON.stringify(d) + "\n").to_utf8_buffer())


func plane_ids() -> Array:                      # aircraft the camera can chase: not taxiing, not parked on the runway
	var ids := []
	for id in planes:
		if not planes[id].get_meta("phase", "") in ["taxi", "ground"]:
			ids.append(id)
	return ids
