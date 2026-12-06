# Procedural airliner built from real dimensions (no third-party model, no airline branding).
# Frame: nose at the origin, aft = +z, up = +y, right wing = +x. The origin is the nose; `ground_offset` lifts it so the
# wheels touch y = 0 with the gear down.
#   var ac = preload("res://scripts/aircraft.gd").new(); ac.build("A320", seed); add_child(ac); ac.set_gear(true)
extends Node3D

# length, fuselage diameter, span, wing root chord, tip chord, sweep (deg), wing LE at root (m from nose),
# engine diameter, engine length, engine span station, htail span, vtail height, main-gear wheels per side, cabin windows from / to
const TYPES := {
	"E175": {"L": 31.7, "D": 3.0, "span": 26.0, "root": 4.6, "tip": 1.3, "sweep": 25.0, "wing_z": 12.0,
			 "eng_d": 1.45, "eng_l": 3.6, "eng_y": 4.4, "ht_span": 10.0, "vt_h": 5.2, "bogie": 2, "win": [5.0, 25.0], "class": "M"},
	"A320": {"L": 37.6, "D": 3.95, "span": 35.8, "root": 6.1, "tip": 1.5, "sweep": 25.0, "wing_z": 13.6,
			 "eng_d": 2.05, "eng_l": 4.3, "eng_y": 5.75, "ht_span": 12.45, "vt_h": 5.9, "bogie": 2, "win": [5.5, 30.5], "class": "M"},
	"B777": {"L": 63.7, "D": 6.2, "span": 60.9, "root": 13.0, "tip": 2.3, "sweep": 31.6, "wing_z": 23.0,
			 "eng_d": 3.4, "eng_l": 7.3, "eng_y": 9.7, "ht_span": 21.5, "vt_h": 9.2, "bogie": 6, "win": [7.0, 54.0], "class": "H"},
}
const LIVERIES := [   # body, stripe, tail, engine (airline-neutral colour schemes)
	[Color(0.94, 0.95, 0.96), Color(0.08, 0.17, 0.45), Color(0.08, 0.17, 0.45), Color(0.85, 0.86, 0.88)],
	[Color(0.94, 0.95, 0.96), Color(0.7, 0.07, 0.1), Color(0.7, 0.07, 0.1), Color(0.94, 0.95, 0.96)],
	[Color(0.94, 0.95, 0.96), Color(0.05, 0.45, 0.35), Color(0.05, 0.3, 0.25), Color(0.75, 0.77, 0.8)],
	[Color(0.93, 0.93, 0.92), Color(0.95, 0.5, 0.05), Color(0.2, 0.2, 0.25), Color(0.2, 0.2, 0.25)],
	[Color(0.96, 0.96, 0.96), Color(0.3, 0.55, 0.85), Color(0.15, 0.3, 0.6), Color(0.96, 0.96, 0.96)],
	[Color(0.95, 0.95, 0.95), Color(0.95, 0.95, 0.95), Color(0.95, 0.95, 0.95), Color(0.8, 0.8, 0.82)],
]

var kind := "A320"
var p: Dictionary
var gear: Node3D
var nav_mat: Array[StandardMaterial3D] = []
var landing_lights: Array[SpotLight3D] = []
var ground_offset := 0.0
var body_mat: ShaderMaterial
var paint: StandardMaterial3D


func build(type_name: String, livery_seed: int = 0) -> void:
	kind = type_name
	p = TYPES[kind]
	var liv: Array = LIVERIES[livery_seed % LIVERIES.size()]
	var R: float = p["D"] / 2.0
	body_mat = ShaderMaterial.new()
	body_mat.shader = load("res://shaders/livery.gdshader")
	body_mat.set_shader_parameter("body", liv[0])
	body_mat.set_shader_parameter("stripe", liv[1])
	body_mat.set_shader_parameter("radius", R)
	body_mat.set_shader_parameter("win_z0", p["win"][0])
	body_mat.set_shader_parameter("win_z1", p["win"][1])
	body_mat.set_shader_parameter("cockpit_z", 0.62 * p["D"])
	body_mat.set_shader_parameter("stripe_on", 0.0 if liv[1] == liv[0] else 1.0)
	paint = mat(Color(0.82, 0.83, 0.85), 0.35, 0.3)          # wings: painted aluminium
	var tail_mat := mat(liv[2], 0.3, 0.0)
	var eng_mat := mat(liv[3], 0.3, 0.2)

	add_mesh(fuselage(R), body_mat)
	var wy := -0.55 * R                                         # low wing
	for side in [-1.0, 1.0]:
		add_mesh(surface(Vector3(side * 0.55 * R, wy, p["wing_z"]), side, p["span"] / 2.0 - 0.55 * R, p["root"], p["tip"],
			p["sweep"], deg_to_rad(5.0), 0.12, false), paint)
		add_mesh(winglet(side, wy), tail_mat)
		add_engine(side, wy, eng_mat)
		var ht_root: float = p["root"] * 0.55
		add_mesh(surface(Vector3(side * 0.3 * R, 0.25 * R, p["L"] - ht_root * 1.55), side, p["ht_span"] / 2.0 - 0.3 * R,
			ht_root, ht_root * 0.35, p["sweep"] + 5.0, deg_to_rad(6.0), 0.1, false), paint)
	var vt_root: float = p["root"] * 0.85
	add_mesh(surface(Vector3(0, 0.85 * R, p["L"] - vt_root * 1.15), 1.0, p["vt_h"], vt_root, vt_root * 0.38,
		p["sweep"] + 12.0, 0.0, 0.1, true), tail_mat)
	add_gear(R)
	add_nav_lights(R, wy)
	ground_offset = R + gear_height(R)


static func mat(c: Color, rough: float, metal: float) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = c
	m.roughness = rough
	m.metallic = metal
	return m


func add_mesh(mesh: Mesh, m: Material, at: Transform3D = Transform3D.IDENTITY, parent: Node3D = null) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	mi.mesh = mesh
	mi.material_override = m
	mi.transform = at
	(parent if parent != null else self).add_child(mi)
	return mi


# ---- fuselage: lofted rings; nose ellipse, constant section, upswept tail cone
func fuselage(R: float) -> ArrayMesh:
	var L: float = p["L"]
	var nose: float = 1.75 * p["D"]
	var tail: float = 2.9 * p["D"]
	var zs: Array[float] = []
	for i in 14:
		zs.append(nose * (1.0 - cos(PI / 2 * i / 13.0)))
	var z := nose + 1.5
	while z < L - tail:
		zs.append(z)
		z += 1.5
	for i in 15:
		zs.append(L - tail + tail * i / 14.0)
	var rings := []
	for zz in zs:
		var r: float; var cy := 0.0; var sy := 1.0
		if zz < nose:
			var t: float = zz / nose
			r = R * sqrt(maxf(0.0, 1.0 - pow(1.0 - t, 2.2)))
			cy = -0.12 * R * pow(1.0 - t, 1.5)                        # nose droops slightly
		elif zz > L - tail:
			var t: float = (zz - (L - tail)) / tail
			r = R * lerpf(1.0, 0.12, pow(t, 1.15))
			cy = R * 0.62 * pow(t, 1.4)                               # tail cone sweeps up
			sy = lerpf(1.0, 0.8, t)
		else:
			r = R
		rings.append([zz, r, cy, sy])
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var seg := 28
	for i in range(rings.size() - 1):
		var a: Array = rings[i]; var b: Array = rings[i + 1]
		for k in seg:
			var t0 := TAU * k / seg; var t1 := TAU * (k + 1) / seg
			var q := [ring_pt(a, t0), ring_pt(a, t1), ring_pt(b, t1), ring_pt(b, t0)]
			var nq := [Vector3(sin(t0), cos(t0), 0), Vector3(sin(t1), cos(t1), 0), Vector3(sin(t1), cos(t1), 0), Vector3(sin(t0), cos(t0), 0)]
			for j in [0, 1, 2, 0, 2, 3]:
				st.set_normal(nq[j]); st.add_vertex(q[j])
	st.generate_normals()
	return st.commit()


static func ring_pt(r: Array, t: float) -> Vector3:
	return Vector3(sin(t) * r[1], r[2] + cos(t) * r[1] * r[3], r[0])


# ---- lifting surfaces (wing, tails): tapered, swept, with a simple airfoil
func surface(root_le: Vector3, side: float, half_span: float, root_c: float, tip_c: float, sweep_deg: float,
		dihedral: float, tc: float, vertical: bool) -> ArrayMesh:
	var prof := [[0.0, 0.0], [0.03, 0.45], [0.12, 0.85], [0.3, 1.0], [0.55, 0.8], [0.8, 0.4], [1.0, 0.0]]
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var steps := 6
	var span_dir := Vector3(side * cos(dihedral), sin(dihedral), 0) if not vertical else Vector3(0, 1, 0)
	var thick_dir := Vector3(0, 1, 0) if not vertical else Vector3(1, 0, 0)
	var sections := []
	for s in steps + 1:
		var f := float(s) / steps
		var c := lerpf(root_c, tip_c, f)
		var le := root_le + span_dir * half_span * f + Vector3(0, 0, tan(deg_to_rad(sweep_deg)) * half_span * f)
		var up := []; var dn := []
		for pt in prof:
			var along: Vector3 = le + Vector3(0, 0, c * pt[0])
			up.append(along + thick_dir * c * tc * 0.5 * pt[1])
			dn.append(along - thick_dir * c * tc * 0.35 * pt[1])
		sections.append([up, dn])
	for s in steps:
		for surf in 2:
			var a: Array = sections[s][surf]; var b: Array = sections[s + 1][surf]
			for k in range(prof.size() - 1):
				quad(st, a[k], a[k + 1], b[k + 1], b[k], thick_dir if surf == 0 else -thick_dir)
	var tip: Array = sections[steps]
	for k in range(prof.size() - 1):
		quad(st, tip[0][k], tip[0][k + 1], tip[1][k + 1], tip[1][k], span_dir)
	return st.commit()


static func quad(st: SurfaceTool, a: Vector3, b: Vector3, c: Vector3, d: Vector3, want: Vector3) -> void:
	face(st, a, b, c, want)
	face(st, a, c, d, want)


static func face(st: SurfaceTool, a: Vector3, b: Vector3, c: Vector3, want: Vector3) -> void:
	"""One triangle facing `want` (Godot front faces are clockwise, as in airport.gd tri())."""
	var n := (b - a).cross(c - a)
	if n.length_squared() < 1e-12:
		return
	if n.dot(want) > 0.0:
		var t := b; b = c; c = t
		n = -n
	st.set_normal(-n.normalized())
	st.add_vertex(a); st.add_vertex(b); st.add_vertex(c)


func winglet(side: float, wy: float) -> ArrayMesh:
	var half: float = p["span"] / 2.0
	var le := Vector3(side * half * cos(deg_to_rad(5.0)), wy + half * sin(deg_to_rad(5.0)), p["wing_z"] + tan(deg_to_rad(p["sweep"])) * half)
	var h: float = 0.09 * p["span"]
	return surface(le, 1.0, h * 0.85, p["tip"], p["tip"] * 0.4, 40.0, 0.0, 0.08, true)


func add_engine(side: float, wy: float, m: Material) -> void:
	var d: float = p["eng_d"]; var L: float = p["eng_l"]
	var y: float = p["eng_y"]
	var wz: float = p["wing_z"] + tan(deg_to_rad(p["sweep"])) * y
	var c := Vector3(side * y, wy - 0.15 * d - d * 0.55, wz - L * 0.55)
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var prof := [[0.0, 0.47], [0.08, 0.5], [0.5, 0.5], [0.85, 0.42], [1.0, 0.33]]   # nacelle radius / d along length
	var seg := 22
	for i in range(prof.size() - 1):
		for k in seg:
			var t0 := TAU * k / seg; var t1 := TAU * (k + 1) / seg
			var a0 := Vector3(sin(t0) * prof[i][1] * d, cos(t0) * prof[i][1] * d, prof[i][0] * L)
			var a1 := Vector3(sin(t1) * prof[i][1] * d, cos(t1) * prof[i][1] * d, prof[i][0] * L)
			var b1 := Vector3(sin(t1) * prof[i + 1][1] * d, cos(t1) * prof[i + 1][1] * d, prof[i + 1][0] * L)
			var b0 := Vector3(sin(t0) * prof[i + 1][1] * d, cos(t0) * prof[i + 1][1] * d, prof[i + 1][0] * L)
			quad(st, a0, a1, b1, b0, Vector3(a0.x + b1.x, a0.y + b1.y, 0))
	add_mesh(st.commit(), m, Transform3D(Basis.IDENTITY, c))
	var fan := CylinderMesh.new()                                   # dark fan face inside the intake
	fan.top_radius = 0.44 * d; fan.bottom_radius = 0.44 * d; fan.height = 0.05
	add_mesh(fan, mat(Color(0.05, 0.05, 0.06), 0.4, 0.7), Transform3D(Basis(Vector3.RIGHT, PI / 2), c + Vector3(0, 0, 0.25)))
	var cone := CylinderMesh.new()                                  # exhaust plug
	cone.top_radius = 0.0; cone.bottom_radius = 0.22 * d; cone.height = 0.5 * d
	add_mesh(cone, mat(Color(0.35, 0.33, 0.32), 0.5, 0.8), Transform3D(Basis(Vector3.RIGHT, -PI / 2), c + Vector3(0, 0, L + 0.2 * d)))
	var pylon := BoxMesh.new()
	pylon.size = Vector3(0.25 * d, 0.55 * d, L * 0.9)
	add_mesh(pylon, paint, Transform3D(Basis.IDENTITY, c + Vector3(0, 0.55 * d, L * 0.55)))


func gear_height(R: float) -> float:
	return 0.35 * p["D"] + (1.3 if p["class"] == "H" else 0.9)


func add_gear(R: float) -> void:
	gear = Node3D.new()
	add_child(gear)
	var gh := gear_height(R)
	var tyre := mat(Color(0.05, 0.05, 0.05), 0.85, 0.0)
	var strut := mat(Color(0.75, 0.75, 0.78), 0.3, 0.8)
	var wr := 0.62 if p["class"] == "H" else 0.57
	var nz: float = 0.15 * p["L"]
	var mz: float = p["wing_z"] + p["root"] * 0.62
	# nose gear: two wheels
	add_leg(Vector3(0, -R, nz), gh, wr * 0.75, 2, 0.0, tyre, strut)
	var bog: int = p["bogie"]
	for side in [-1.0, 1.0]:
		add_leg(Vector3(side * (0.7 * R + 0.9), -R * 0.55, mz), gh + R * 0.45 - 0.05, wr, bog, side, tyre, strut)


func add_leg(top: Vector3, h: float, wr: float, wheels: int, side: float, tyre: Material, strut: Material) -> void:
	var leg := CylinderMesh.new()
	leg.top_radius = 0.12; leg.bottom_radius = 0.12; leg.height = h
	add_mesh(leg, strut, Transform3D(Basis.IDENTITY, top - Vector3(0, h / 2, 0)), gear)
	var axle_y := top.y - h + wr
	var rows := 1 if wheels <= 2 else wheels / 2
	for r in rows:
		for s in [-1.0, 1.0]:
			var w := CylinderMesh.new()
			w.top_radius = wr; w.bottom_radius = wr; w.height = 0.45
			var z := top.z + (r - (rows - 1) / 2.0) * wr * 2.3
			add_mesh(w, tyre, Transform3D(Basis(Vector3.FORWARD, PI / 2), Vector3(top.x + s * 0.32, axle_y, z)), gear)


func add_nav_lights(R: float, wy: float) -> void:
	var half: float = p["span"] / 2.0
	var tip_z: float = p["wing_z"] + tan(deg_to_rad(p["sweep"])) * half + p["tip"] * 0.3
	var tip_y := wy + half * sin(deg_to_rad(5.0))
	for spec in [[Vector3(-half, tip_y, tip_z), Color(1, 0.05, 0.05)], [Vector3(half, tip_y, tip_z), Color(0.1, 1, 0.2)],
				 [Vector3(0, R * 0.3, p["L"]), Color(1, 1, 1)], [Vector3(0, R * 1.02, p["L"] * 0.45), Color(1, 0.1, 0.05)],
				 [Vector3(0, -R * 1.02, p["L"] * 0.5), Color(1, 0.1, 0.05)]]:
		var b := SphereMesh.new()
		b.radius = 0.3; b.height = 0.6
		var m := StandardMaterial3D.new()
		m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		m.set_meta("base", spec[1])
		m.albedo_color = spec[1] * 0.4
		nav_mat.append(m)
		add_mesh(b, m, Transform3D(Basis.IDENTITY, spec[0]))
	for side in [-1.0, 1.0]:                                   # wing-root landing lights
		var l := SpotLight3D.new()
		l.position = Vector3(side * R * 1.2, -R * 0.5, p["wing_z"] - 0.2)
		l.rotation_degrees = Vector3(-6, 0, 0)
		l.spot_range = 900.0
		l.spot_angle = 9.0
		l.light_energy = 0.0
		l.light_color = Color(1.0, 0.96, 0.88)
		l.shadow_enabled = false
		add_child(l)
		landing_lights.append(l)


func set_gear(down: bool) -> void:
	gear.visible = down


func set_lights(night: float, lit: float, day_glow: float = 0.0) -> void:
	"""Navigation lights (red / green wing tips, white tail) and anti-collision beacons: on day and night (day_glow > 0).
	Landing lights: with the night / bad-weather lights (lit)."""
	for m in nav_mat:                       # unshaded: a colour above 1 blooms like a lamp
		m.albedo_color = Color(m.get_meta("base")) * (0.4 + 5.6 * maxf(night, day_glow))
	for l in landing_lights:
		l.light_energy = 40.0 * maxf(lit, 0.15)


func set_wetness(w: float) -> void:
	body_mat.set_shader_parameter("wetness", w)
