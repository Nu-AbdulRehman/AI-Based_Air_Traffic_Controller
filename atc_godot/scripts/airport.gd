# Builds the ATL airfield from data/atl_layout.json (made by atc_sim/scripts/build_atl_layout.py).
# World axes: x = east, y = up, z = -north, metres; origin = runway 27L threshold.
extends Node3D

const LAYOUT := "res://data/atl_layout.json"
const TEX := "res://assets/textures/"

var lights_mat: ShaderMaterial              # airfield bulbs that come on at night and in bad weather (set_night)
var always_mat: ShaderMaterial              # bulbs that are on day and night: runway threshold / end bars, approach
											# lights, runway guard lights at the holding points, the tower
var always_on := true                       # false in the CV camera (dataset.gd): its lighting stays as the CNN was trained
const DAY_GLOW := 0.5                        # brightness of always-on lights in daylight (night = 1)
var flood_lights: Array[OmniLight3D] = []
var facades: Array[ShaderMaterial] = []
var runway_mats: Array[ShaderMaterial] = []
var runways: Array = []                     # dicts from the layout, used by other scripts (cameras, sim link)


static func w(p: Array, y: float = 0.0) -> Vector3:
	return Vector3(float(p[0]), y, -float(p[1]))


func pbr(name: String, size_m: float, tint: Color = Color.WHITE) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_texture = load(TEX + name + "_diff_2k.jpg")
	m.albedo_color = tint
	m.normal_enabled = true
	m.normal_texture = load(TEX + name + "_nor_gl_2k.jpg")
	m.roughness_texture = load(TEX + name + "_rough_2k.jpg")
	m.uv1_triplanar = true
	m.uv1_world_triplanar = true
	m.uv1_scale = Vector3.ONE / size_m
	m.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
	return m


func _ready() -> void:
	var data: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(LAYOUT))
	runways = data["runways"]
	lights_mat = ShaderMaterial.new()
	lights_mat.shader = load("res://shaders/lights.gdshader")
	always_mat = ShaderMaterial.new()
	always_mat.shader = lights_mat.shader
	build_polys(data["aprons"], pbr("brushed_concrete", 6.0, Color(0.8, 0.84, 0.92)), 0.04)
	build_taxiways(data["taxiways"])
	for r in data["runways"]:
		build_runway(r)
	build_buildings(data["buildings"])
	if data["tower"] != null:
		build_tower(data["tower"])
	build_guard_lights(data["holding"])
	build_apron_floods(data["aprons"])


# --- flat polygons (aprons) --------------------------------------------------------------------
func build_polys(polys: Array, mat: Material, y: float) -> void:
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	st.set_normal(Vector3.UP)
	for poly in polys:
		var pts := PackedVector2Array()
		for p in poly:
			pts.append(Vector2(p[0], -p[1]))
		cap(st, pts, y)
	add_mesh(st, mat)


static func tri(st: SurfaceTool, a: Vector3, b: Vector3, c: Vector3, n: Vector3) -> void:
	"""One triangle facing n. Godot draws clockwise (seen from the viewer) faces as front faces."""
	if (b - a).cross(c - a).dot(n) > 0.0:
		var t := b; b = c; c = t
	st.set_normal(n)
	st.add_vertex(a); st.add_vertex(b); st.add_vertex(c)


static func cap(st: SurfaceTool, pts: PackedVector2Array, y: float) -> void:
	"""Flat polygon at height y facing up (pts are (x, z))."""
	var idx := Geometry2D.triangulate_polygon(pts)
	for i in range(0, idx.size(), 3):
		var a := pts[idx[i]]; var b := pts[idx[i + 1]]; var c := pts[idx[i + 2]]
		tri(st, Vector3(a.x, y, a.y), Vector3(b.x, y, b.y), Vector3(c.x, y, c.y), Vector3.UP)


func add_mesh(st: SurfaceTool, mat: Material, shadows: bool = true) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	mi.mesh = st.commit()
	mi.material_override = mat
	if not shadows:
		mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(mi)
	return mi


# --- ribbons along polylines (taxiways, centre lines) ------------------------------------------
func ribbon(st: SurfaceTool, pts: Array, half_w: float, y: float, off: float = 0.0) -> void:
	var n := pts.size()
	var along := 0.0
	var prev_l := Vector3.ZERO
	var prev_r := Vector3.ZERO
	for i in n:
		var p := w(pts[i], y)
		var d: Vector3
		if i == 0:
			d = w(pts[1], y) - p
		elif i == n - 1:
			d = p - w(pts[i - 1], y)
		else:
			d = (w(pts[i + 1], y) - w(pts[i - 1], y))
		d = d.normalized()
		var side := Vector3(-d.z, 0, d.x)
		var l := p + side * (off - half_w)
		var r := p + side * (off + half_w)
		if i > 0:
			along += p.distance_to(w(pts[i - 1], y))
			for v in [[prev_l, 0.0], [r, 1.0], [prev_r, 1.0], [prev_l, 0.0], [l, 0.0], [r, 1.0]]:
				st.set_uv(Vector2(along, v[1]))
				st.add_vertex(v[0])
		prev_l = l
		prev_r = r


func build_taxiways(taxis: Array) -> void:
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	st.set_normal(Vector3.UP)
	var cl := SurfaceTool.new()
	cl.begin(Mesh.PRIMITIVE_TRIANGLES)
	cl.set_normal(Vector3.UP)
	var bulbs: Array[Transform3D] = []
	for t in taxis:
		var pts: Array = t["pts"]
		if pts.size() < 2:
			continue
		ribbon(st, pts, float(t["width"]) * 0.5, 0.05)
		ribbon(cl, pts, 0.15, 0.065)
		for p in sample_line(pts, 30.0):
			bulbs.append(Transform3D(Basis.IDENTITY.scaled(Vector3.ONE * 0.35), p + Vector3(0, 0.12, 0)))
	add_mesh(st, pbr("brushed_concrete", 6.0, Color(0.72, 0.72, 0.7)), false)
	var ym := StandardMaterial3D.new()
	ym.albedo_color = Color(0.85, 0.65, 0.1)
	ym.roughness = 0.6
	add_mesh(cl, ym, false)
	add_bulbs(bulbs, Color(0.2, 1.0, 0.35))


func sample_line(pts: Array, step: float) -> Array[Vector3]:
	var out: Array[Vector3] = []
	var carry := 0.0
	for i in range(1, pts.size()):
		var a := w(pts[i - 1]); var b := w(pts[i])
		var L := a.distance_to(b)
		var s := step - carry
		while s <= L:
			out.append(a.lerp(b, s / L))
			s += step
		carry = L - (s - step)
	return out


# --- runways -----------------------------------------------------------------------------------
func build_runway(r: Dictionary) -> void:
	var a := w(r["a"]); var b := w(r["b"])
	var L := a.distance_to(b)
	var W := float(r["width"])
	var d := (b - a).normalized()
	var side := Vector3(-d.z, 0, d.x)
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	st.set_normal(Vector3.UP)
	var y := Vector3(0, 0.08, 0)
	var c := [[a - side * W / 2, Vector2(0, -W / 2)], [b + side * W / 2, Vector2(L, W / 2)], [b - side * W / 2, Vector2(L, -W / 2)],
			  [a - side * W / 2, Vector2(0, -W / 2)], [a + side * W / 2, Vector2(0, W / 2)], [b + side * W / 2, Vector2(L, W / 2)]]
	for k in [0, 3]:                                # two triangles; make each face up (see tri())
		var t := [c[k], c[k + 1], c[k + 2]]
		if ((t[1][0] - t[0][0]) as Vector3).cross(t[2][0] - t[0][0]).dot(Vector3.UP) > 0.0:
			t = [t[0], t[2], t[1]]
		for v in t:
			st.set_uv(v[1])
			st.add_vertex(v[0] + y)
	var sm := ShaderMaterial.new()
	sm.shader = load("res://shaders/runway.gdshader")
	sm.set_shader_parameter("length_m", L)
	sm.set_shader_parameter("width_m", W)
	sm.set_shader_parameter("albedo_tex", load(TEX + "asphalt_02_diff_2k.jpg"))
	sm.set_shader_parameter("normal_tex", load(TEX + "asphalt_02_nor_gl_2k.jpg"))
	sm.set_shader_parameter("rough_tex", load(TEX + "asphalt_02_rough_2k.jpg"))
	var mi := add_mesh(st, sm, false)
	mi.add_to_group("runway_surface")
	runway_mats.append(sm)
	# designators: "9R" read from the west end, "27L" from the east end (18 m tall numbers)
	var refs: PackedStringArray = String(r["ref"]).split("/")
	if refs.size() == 2:
		designator(refs[0].trim_prefix("0"), a + d * 70.0, d)
		designator(refs[1], b - d * 70.0, -d)
	# lights: edge (white, 60 m), centre line (white, 15 m), threshold (green), end (red)
	var edge: Array[Transform3D] = []
	var centre: Array[Transform3D] = []
	var s := 0.0
	while s <= L:
		for k in [-1.0, 1.0]:
			edge.append(Transform3D(Basis.IDENTITY.scaled(Vector3.ONE * 0.5), a + d * s + side * k * (W / 2 + 1.5) + Vector3(0, 0.4, 0)))
		s += 60.0
	s = 30.0
	while s < L:
		centre.append(Transform3D(Basis.IDENTITY.scaled(Vector3.ONE * 0.3), a + d * s + Vector3(0, 0.15, 0)))
		s += 15.0
	add_bulbs(edge, Color(1.0, 0.95, 0.8))
	add_bulbs(centre, Color(1.0, 1.0, 0.95))
	for end in [[a, Color(0.2, 1.0, 0.3), Color(1, 0.1, 0.05)], [b, Color(0.2, 1.0, 0.3), Color(1, 0.1, 0.05)]]:
		var bar: Array[Transform3D] = []
		var k := -W / 2
		while k <= W / 2:
			bar.append(Transform3D(Basis.IDENTITY.scaled(Vector3.ONE * 0.45), end[0] + side * k + Vector3(0, 0.3, 0)))
			k += 3.0
		add_bulbs(bar, end[1], always_mat)
	if String(r["ref"]) == "09R/27L":
		build_approach_lights(b, d, side)


func designator(text: String, pos: Vector3, facing: Vector3) -> void:
	var l := Label3D.new()
	l.text = text
	l.font_size = 256
	l.outline_size = 0
	l.pixel_size = 18.0 / 190.0
	l.modulate = Color(0.9, 0.9, 0.9)
	l.shaded = true
	l.double_sided = false
	l.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
	l.position = pos + Vector3(0, 0.1, 0)
	# lie flat, letters upright for a pilot landing in direction -facing... i.e. reading towards the far end
	l.basis = Basis.looking_at(Vector3.DOWN, facing)
	add_child(l)


func build_approach_lights(thr: Vector3, d: Vector3, side: Vector3) -> void:
	# ALSF-2 style: centre-line bars every 30 m out to 730 m, crossbar at 300 m (27L lands westbound, approach is east)
	var bulbs: Array[Transform3D] = []
	var dist := 30.0
	while dist <= 730.0:
		for k in range(-2, 3):
			bulbs.append(Transform3D(Basis.IDENTITY.scaled(Vector3.ONE * 0.5), thr + d * dist + side * k * 1.0 + Vector3(0, 0.8, 0)))
		dist += 30.0
	for k in range(-15, 16):
		bulbs.append(Transform3D(Basis.IDENTITY.scaled(Vector3.ONE * 0.5), thr + d * 300.0 + side * k * 1.5 + Vector3(0, 0.8, 0)))
	add_bulbs(bulbs, Color(1.0, 0.97, 0.85), always_mat)


func build_guard_lights(holding: Array) -> void:
	"""Runway guard lights (pairs of amber lights) at both ends of every holding-position line: on day and night."""
	var bulbs: Array[Transform3D] = []
	for line in holding:
		for p in [line[0], line[-1]]:
			bulbs.append(Transform3D(Basis.IDENTITY.scaled(Vector3.ONE * 0.6), w(p, 0.9)))
	add_bulbs(bulbs, Color(1.0, 0.65, 0.05), always_mat)


func add_bulbs(xf: Array[Transform3D], col: Color, mat: ShaderMaterial = null) -> void:
	if xf.is_empty():
		return
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.use_colors = true
	var sp := SphereMesh.new()
	sp.radius = 0.5
	sp.height = 1.0
	sp.radial_segments = 8
	sp.rings = 4
	mm.mesh = sp
	mm.instance_count = xf.size()
	for i in xf.size():
		mm.set_instance_transform(i, xf[i])
		mm.set_instance_color(i, col)
	var mmi := MultiMeshInstance3D.new()
	mmi.multimesh = mm
	mmi.material_override = mat if mat != null else lights_mat
	mmi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(mmi)


# --- buildings ---------------------------------------------------------------------------------
func build_buildings(bs: Array) -> void:
	var walls := {}
	var roofs := SurfaceTool.new()
	roofs.begin(Mesh.PRIMITIVE_TRIANGLES)
	for kind in ["terminal", "other"]:
		walls[kind] = SurfaceTool.new()
		walls[kind].begin(Mesh.PRIMITIVE_TRIANGLES)
	for bd in bs:
		var pts := PackedVector2Array()
		for p in bd["pts"]:
			pts.append(Vector2(p[0], -p[1]))
		var h := float(bd["h"])
		var y0 := float(bd.get("y", 0.0)) - 2.0         # sink 2 m into the ground so slopes leave no gap
		h += 2.0
		var kind: String = "terminal" if bd["kind"] in ["terminal", "hangar"] else "other"
		var ws: SurfaceTool = walls[kind]
		var sgn := 1.0 if signed_area(pts) > 0.0 else -1.0
		var n := pts.size()
		for i in n:
			var p0 := pts[i]; var p1 := pts[(i + 1) % n]
			var e := p1 - p0
			var nrm := Vector3(e.y, 0, -e.x).normalized() * sgn      # outward normal of this wall
			var b0 := Vector3(p0.x, y0, p0.y); var b1 := Vector3(p1.x, y0, p1.y)
			var t0 := b0 + Vector3(0, h, 0); var t1 := b1 + Vector3(0, h, 0)
			tri(ws, b0, b1, t1, nrm)
			tri(ws, b0, t1, t0, nrm)
		cap(roofs, pts, y0 + h)
	var term := facade(Color(0.78, 0.8, 0.82), 0.6, 5.0)       # terminals and hangars: tall glazing
	var other := facade(Color(0.72, 0.7, 0.66), 0.35, 3.2)
	var roof := pbr("brushed_concrete", 10.0, Color(0.6, 0.6, 0.62))
	add_mesh(walls["terminal"], term)
	add_mesh(walls["other"], other)
	add_mesh(roofs, roof)


func facade(wall: Color, glazing: float, floor_h: float) -> ShaderMaterial:
	var m := ShaderMaterial.new()
	m.shader = load("res://shaders/building.gdshader")
	m.set_shader_parameter("wall_color", wall)
	m.set_shader_parameter("glazing", glazing)
	m.set_shader_parameter("floor_h", floor_h)
	facades.append(m)
	return m


static func signed_area(p: PackedVector2Array) -> float:
	var s := 0.0
	for i in p.size():
		s += p[i].cross(p[(i + 1) % p.size()])
	return s * 0.5


func build_tower(t: Dictionary) -> void:
	var c := Vector3.ZERO
	for p in t["pts"]:
		c += w(p)
	c /= float(t["pts"].size())
	c.y = float(t.get("y", 0.0))
	var h := float(t["h"])
	var shaft := MeshInstance3D.new()
	var cy := CylinderMesh.new()
	cy.top_radius = 5.0
	cy.bottom_radius = 7.0
	cy.height = h - 12.0
	shaft.mesh = cy
	shaft.position = c + Vector3(0, (h - 12.0) / 2, 0)
	shaft.material_override = pbr("brushed_concrete", 6.0)
	add_child(shaft)
	var cab := MeshInstance3D.new()
	var cc := CylinderMesh.new()
	cc.top_radius = 9.0
	cc.bottom_radius = 7.5
	cc.height = 10.0
	cab.mesh = cc
	cab.position = c + Vector3(0, h - 6.0, 0)
	var g := StandardMaterial3D.new()
	g.albedo_color = Color(0.15, 0.25, 0.3)
	g.metallic = 0.8
	g.roughness = 0.05
	cab.material_override = g
	add_child(cab)
	# always on: red obstruction lights round the roof and the lit cab (controllers work day and night)
	var ring: Array[Transform3D] = []
	for i in 8:
		var a := TAU * i / 8.0
		ring.append(Transform3D(Basis.IDENTITY.scaled(Vector3.ONE * 0.9), c + Vector3(cos(a) * 8.5, h - 0.5, sin(a) * 8.5)))
	ring.append(Transform3D(Basis.IDENTITY.scaled(Vector3.ONE * 1.4), c + Vector3(0, h + 2.0, 0)))
	add_bulbs(ring, Color(1.0, 0.08, 0.05), always_mat)
	var glow := MeshInstance3D.new()
	var gc := CylinderMesh.new()
	gc.top_radius = 8.6
	gc.bottom_radius = 7.6
	gc.height = 3.0
	glow.mesh = gc
	glow.position = c + Vector3(0, h - 7.0, 0)
	var gm := StandardMaterial3D.new()
	gm.albedo_color = Color(0.1, 0.12, 0.1)
	gm.emission_enabled = true
	gm.emission = Color(1.0, 0.92, 0.75)
	gm.emission_energy_multiplier = 1.5
	glow.material_override = gm
	add_child(glow)


func build_apron_floods(aprons: Array) -> void:
	for poly in aprons:
		var c := Vector3.ZERO
		for p in poly:
			c += w(p)
		c /= float(poly.size())
		var l := OmniLight3D.new()
		l.position = c + Vector3(0, 30, 0)
		l.omni_range = 260.0
		l.light_color = Color(1.0, 0.85, 0.6)
		l.light_energy = 0.0
		l.shadow_enabled = false
		add_child(l)
		flood_lights.append(l)


func set_night(level: float, lit: float = -1.0) -> void:
	"""level: 0 = day, 1 = full night. lit: how far the night / bad-weather lights are on (night or gloomy weather,
	from sky_time.gd); always-on lights glow at DAY_GLOW by day and full at night."""
	var floor_k := DAY_GLOW if always_on else 0.0
	if lit < 0.0 or not always_on:
		lit = level
	lights_mat.set_shader_parameter("night", lit)
	always_mat.set_shader_parameter("night", maxf(level, floor_k))
	for f in facades:
		f.set_shader_parameter("night", lit)                 # office windows: on at night and on dark, rainy days
	for f in runway_mats:
		f.set_shader_parameter("night", level)                 # (only the surface sheen)
	for l in flood_lights:
		l.light_energy = 6.0 * lit
	for ac in get_tree().get_nodes_in_group("aircraft"):
		ac.set_lights(level, lit, floor_k)
	load("res://scripts/vehicles.gd").set_night(level, floor_k)
