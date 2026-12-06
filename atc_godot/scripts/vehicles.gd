# Airport ground vehicles built from parts (real proportions, no brands). Frame: forward = -z, origin on the ground.
#   var v = preload("res://scripts/vehicles.gd").make("arff", rng)
extends RefCounted

const KINDS := ["arff", "follow_me", "ops_pickup", "fuel_truck", "tug_carts", "sweeper"]

static var beacon_mats: Array[StandardMaterial3D] = []      # amber / red beacons, switched by set_night()


static func make(kind: String, rng: RandomNumberGenerator) -> Node3D:
	var v := Node3D.new()
	v.name = kind
	match kind:
		"arff": arff(v)
		"follow_me": pickup(v, Color(1.0, 0.8, 0.05), true, rng)
		"ops_pickup": pickup(v, Color(0.93, 0.93, 0.93), false, rng)
		"fuel_truck": fuel_truck(v)
		"tug_carts": tug_carts(v, rng)
		"sweeper": sweeper(v)
	return v


static func paint(c: Color, rough: float = 0.35, metal: float = 0.1) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = c
	m.roughness = rough
	m.metallic = metal
	return m


static func box(p: Node3D, size: Vector3, pos: Vector3, m: Material) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	var bm := BoxMesh.new()
	bm.size = size
	mi.mesh = bm
	mi.position = pos
	mi.material_override = m
	p.add_child(mi)
	return mi


static func cyl(p: Node3D, r: float, h: float, pos: Vector3, rot: Vector3, m: Material) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	var cm := CylinderMesh.new()
	cm.top_radius = r; cm.bottom_radius = r; cm.height = h
	cm.radial_segments = 20
	mi.mesh = cm
	mi.position = pos
	mi.rotation_degrees = rot
	mi.material_override = m
	p.add_child(mi)
	return mi


static func wheels(p: Node3D, r: float, track: float, axles: Array, w: float = 0.32) -> void:
	var tyre := paint(Color(0.04, 0.04, 0.04), 0.9, 0.0)
	var hub := paint(Color(0.7, 0.7, 0.72), 0.3, 0.8)
	for z in axles:
		for s in [-1.0, 1.0]:
			cyl(p, r, w, Vector3(s * track / 2, r, z), Vector3(0, 0, 90), tyre)
			cyl(p, r * 0.55, w + 0.02, Vector3(s * track / 2, r, z), Vector3(0, 0, 90), hub)


static func glass() -> StandardMaterial3D:
	var g := paint(Color(0.05, 0.07, 0.09), 0.05, 0.4)
	return g


static func beacon(p: Node3D, pos: Vector3, c: Color, w: float = 0.9) -> void:
	var m := StandardMaterial3D.new()
	m.albedo_color = c
	m.emission_enabled = true
	m.emission = c
	m.emission_energy_multiplier = 0.3
	beacon_mats.append(m)
	box(p, Vector3(w, 0.12, 0.22), pos, m)


static func label(p: Node3D, text: String, pos: Vector3, rot_y: float, size_px: int, c: Color) -> void:
	var l := Label3D.new()
	l.text = text
	l.font_size = size_px
	l.pixel_size = 0.004
	l.modulate = c
	l.outline_size = 0
	l.shaded = true
	l.double_sided = false
	l.position = pos
	l.rotation_degrees = Vector3(0, rot_y, 0)
	p.add_child(l)


static func set_night(level: float, day_glow: float = 0.0) -> void:
	"""Amber / red warning beacons: on day and night (day_glow > 0), brighter after dark."""
	for m in beacon_mats:
		m.emission_energy_multiplier = 0.3 + 6.0 * maxf(level, day_glow * 1.5)


# ------------------------------------------------------------------ ARFF crash tender (6x6, 12 m)
static func arff(v: Node3D) -> void:
	var body := paint(Color(0.82, 0.9, 0.08), 0.3, 0.15)          # lime-yellow
	var dark := paint(Color(0.12, 0.12, 0.13), 0.6, 0.3)
	wheels(v, 0.72, 2.55, [-3.6, 1.6, 3.4], 0.45)
	box(v, Vector3(2.9, 1.6, 11.8), Vector3(0, 1.75, 0.2), body)         # main body
	box(v, Vector3(2.9, 1.1, 3.0), Vector3(0, 3.1, -4.2), body)          # cab
	box(v, Vector3(2.85, 0.75, 0.1), Vector3(0, 3.15, -5.72), glass())   # windscreen
	for s in [-1.0, 1.0]:
		box(v, Vector3(0.05, 0.6, 2.2), Vector3(s * 1.46, 3.2, -4.2), glass())
		box(v, Vector3(0.05, 1.0, 7.5), Vector3(s * 1.46, 1.8, 1.6), dark)   # equipment roller doors
	box(v, Vector3(2.9, 0.9, 7.6), Vector3(0, 2.95, 1.9), body)          # water tank housing
	cyl(v, 0.18, 2.2, Vector3(0, 3.7, -2.4), Vector3(-80, 0, 0), dark)   # roof turret boom
	cyl(v, 0.12, 0.9, Vector3(0, 0.75, -6.3), Vector3(-90, 0, 0), dark)  # bumper turret
	box(v, Vector3(2.95, 0.35, 0.25), Vector3(0, 0.75, -5.9), dark)
	beacon(v, Vector3(0, 3.72, -4.4), Color(1, 0.08, 0.05), 1.6)
	label(v, "FIRE RESCUE", Vector3(1.48, 2.3, 0.5), 90, 128, Color(0.75, 0.05, 0.05))
	label(v, "FIRE RESCUE", Vector3(-1.48, 2.3, 0.5), -90, 128, Color(0.75, 0.05, 0.05))


# ------------------------------------------------------------------ pickup truck (follow-me or operations), 5.9 m
static func pickup(v: Node3D, c: Color, follow_me: bool, rng: RandomNumberGenerator) -> void:
	var body := paint(c, 0.3, 0.2)
	wheels(v, 0.4, 1.72, [-1.75, 1.85], 0.3)
	box(v, Vector3(2.0, 0.85, 5.9), Vector3(0, 0.95, 0), body)
	box(v, Vector3(1.95, 0.85, 2.6), Vector3(0, 1.8, -0.75), body)           # cab
	box(v, Vector3(1.9, 0.65, 0.08), Vector3(0, 1.85, -2.06), glass())
	box(v, Vector3(1.9, 0.6, 0.06), Vector3(0, 1.85, 0.56), glass())
	for s in [-1.0, 1.0]:
		box(v, Vector3(0.05, 0.55, 2.3), Vector3(s * 0.98, 1.88, -0.75), glass())
	box(v, Vector3(1.9, 0.05, 2.4), Vector3(0, 1.4, 1.65), paint(Color(0.1, 0.1, 0.1), 0.8))   # bed liner
	beacon(v, Vector3(0, 2.28, -0.5), Color(1.0, 0.6, 0.05), 1.3)
	if follow_me:
		var sign := Node3D.new()
		sign.position = Vector3(0, 2.9, 1.5)
		v.add_child(sign)
		box(sign, Vector3(1.9, 0.75, 0.08), Vector3.ZERO, paint(Color(0.08, 0.08, 0.08), 0.5))
		label(sign, "FOLLOW ME", Vector3(0, 0, 0.05), 180, 96, Color(1.0, 0.85, 0.1))
		label(sign, "FOLLOW ME", Vector3(0, 0, -0.05), 0, 96, Color(1.0, 0.85, 0.1))
		box(v, Vector3(0.08, 0.6, 0.08), Vector3(0, 2.4, 1.5), paint(Color(0.2, 0.2, 0.2)))
		# chequered band along the sides
		for i in 10:
			var col := Color(0.05, 0.05, 0.05) if i % 2 == 0 else c
			for s in [-1.0, 1.0]:
				box(v, Vector3(0.02, 0.3, 0.55), Vector3(s * 1.01, 1.0, -2.6 + i * 0.58), paint(col, 0.4))
	else:
		label(v, "AIRPORT OPERATIONS", Vector3(1.01, 1.0, 0.0), 90, 64, Color(0.1, 0.25, 0.6))
		label(v, "AIRPORT OPERATIONS", Vector3(-1.01, 1.0, 0.0), -90, 64, Color(0.1, 0.25, 0.6))


# ------------------------------------------------------------------ aviation fuel tanker, 10 m
static func fuel_truck(v: Node3D) -> void:
	var cab := paint(Color(0.92, 0.92, 0.93), 0.3, 0.2)
	var tank := paint(Color(0.8, 0.82, 0.85), 0.25, 0.75)
	wheels(v, 0.52, 2.0, [-3.3, 2.0, 3.4], 0.38)
	box(v, Vector3(2.4, 1.7, 2.1), Vector3(0, 1.75, -3.85), cab)
	box(v, Vector3(2.3, 0.75, 0.08), Vector3(0, 2.15, -4.92), glass())
	box(v, Vector3(2.4, 0.3, 8.6), Vector3(0, 0.95, 0.6), paint(Color(0.15, 0.15, 0.16), 0.7, 0.4))   # chassis
	cyl(v, 1.15, 7.0, Vector3(0, 2.25, 1.0), Vector3(90, 0, 0), tank)
	box(v, Vector3(2.2, 0.06, 1.2), Vector3(0, 3.45, 1.0), paint(Color(0.3, 0.3, 0.32)))
	beacon(v, Vector3(0, 2.66, -3.9), Color(1.0, 0.6, 0.05), 1.4)
	label(v, "JET A", Vector3(1.17, 2.3, 1.0), 90, 160, Color(0.1, 0.3, 0.75))
	label(v, "JET A", Vector3(-1.17, 2.3, 1.0), -90, 160, Color(0.1, 0.3, 0.75))


# ------------------------------------------------------------------ baggage tug + 2 carts, 10 m in all
static func tug_carts(v: Node3D, rng: RandomNumberGenerator) -> void:
	var tug := paint([Color(0.95, 0.55, 0.05), Color(0.15, 0.35, 0.7), Color(0.85, 0.1, 0.1)][rng.randi() % 3], 0.4, 0.2)
	wheels(v, 0.33, 1.25, [-1.6, -0.4], 0.24)
	box(v, Vector3(1.4, 0.7, 2.4), Vector3(0, 0.75, -1.0), tug)
	box(v, Vector3(0.06, 1.0, 0.06), Vector3(0.65, 1.6, -0.2), paint(Color(0.2, 0.2, 0.2)))
	box(v, Vector3(0.06, 1.0, 0.06), Vector3(-0.65, 1.6, -0.2), paint(Color(0.2, 0.2, 0.2)))
	box(v, Vector3(1.45, 0.05, 1.0), Vector3(0, 2.1, -0.4), tug)            # canopy
	beacon(v, Vector3(0, 2.18, -0.4), Color(1.0, 0.6, 0.05), 0.5)
	var bag_colors := [Color(0.1, 0.1, 0.12), Color(0.5, 0.1, 0.1), Color(0.1, 0.25, 0.5), Color(0.35, 0.35, 0.3)]
	for k in 2:
		var z := 1.4 + k * 3.2
		wheels(v, 0.2, 1.2, [z - 1.0, z + 1.0], 0.15)
		box(v, Vector3(1.5, 0.08, 2.6), Vector3(0, 0.45, z), paint(Color(0.55, 0.55, 0.58), 0.5, 0.6))
		box(v, Vector3(1.5, 1.1, 0.05), Vector3(0, 1.0, z - 1.28), paint(Color(0.55, 0.55, 0.58), 0.5, 0.6))
		for b in 6:
			box(v, Vector3(rng.randf_range(0.4, 0.7), rng.randf_range(0.2, 0.35), rng.randf_range(0.5, 0.8)),
				Vector3(rng.randf_range(-0.4, 0.4), 0.62 + (b % 2) * 0.3, z + rng.randf_range(-0.9, 0.9)), paint(bag_colors[b % 4], 0.6))


# ------------------------------------------------------------------ runway sweeper truck (FOD removal), 9 m
static func sweeper(v: Node3D) -> void:
	var body := paint(Color(0.97, 0.97, 0.97), 0.35, 0.1)
	var stripe := paint(Color(1.0, 0.4, 0.02), 0.4, 0.1)
	wheels(v, 0.5, 2.0, [-2.9, 2.6], 0.36)
	box(v, Vector3(2.4, 1.6, 2.0), Vector3(0, 1.7, -3.4), body)
	box(v, Vector3(2.3, 0.7, 0.08), Vector3(0, 2.1, -4.42), glass())
	box(v, Vector3(2.45, 2.2, 5.2), Vector3(0, 2.0, 1.0), body)               # hopper
	for s in [-1.0, 1.0]:
		box(v, Vector3(0.03, 0.25, 7.3), Vector3(s * 1.24, 1.2, -0.1), stripe)
	cyl(v, 0.35, 2.3, Vector3(0, 0.35, -0.6), Vector3(0, 0, 90), paint(Color(0.15, 0.15, 0.15), 0.9))   # main broom
	for s in [-1.0, 1.0]:                                                     # gutter brooms
		cyl(v, 0.45, 0.08, Vector3(s * 1.3, 0.06, -2.2), Vector3.ZERO, paint(Color(0.2, 0.2, 0.2), 0.9))
	beacon(v, Vector3(0, 2.58, -3.4), Color(1.0, 0.6, 0.05), 1.4)
