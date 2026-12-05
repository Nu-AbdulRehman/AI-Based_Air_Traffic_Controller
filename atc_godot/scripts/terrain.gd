# Real terrain around ATL (data/terrain.bin, from atc_sim/scripts/build_atl_terrain.py) and its forest.
# Trees: procedural loblolly pines (Poly Haven CC0 twig and bark textures) and bare winter hardwoods.
# Near trees are real meshes; far trees are billboards rendered from those meshes at start-up.
extends Node3D

const DATA := "res://data/"
const TEX := "res://assets/textures/"
const TREES := "res://assets/trees/"
const TREE_RADIUS_M := 9000.0          # trees are placed this far from the airfield centre; beyond, the terrain colour shows forest
const TREE_STEP_M := 14.0              # candidate spacing
const NEAR_M := 260.0                  # real meshes inside this distance, billboards outside
const CHUNK_NEAR_M := 200.0          # real-mesh chunks (small: visibility is per chunk)
const CHUNK_FAR_M := 1000.0          # billboard chunks (big: few draw calls; they hide themselves near the camera per pixel)

var meta: Dictionary
var heights: PackedFloat32Array
var n := 0
var noise_img: Image
var mask_img: Image
var mat: ShaderMaterial
var ready_done := false


func _ready() -> void:
	add_to_group("terrain")
	meta = JSON.parse_string(FileAccess.get_file_as_string(DATA + "terrain.json"))
	n = int(meta["n"])
	heights = FileAccess.get_file_as_bytes(DATA + "terrain.bin").to_float32_array()
	var himg := Image.create_from_data(n, n, false, Image.FORMAT_RF, heights.to_byte_array())
	mask_img = Image.load_from_file(ProjectSettings.globalize_path(DATA + "treemask.png"))

	var fnl := FastNoiseLite.new()
	fnl.seed = 11
	fnl.noise_type = FastNoiseLite.TYPE_SIMPLEX_SMOOTH
	fnl.fractal_octaves = 4
	fnl.frequency = 0.004
	var nt := NoiseTexture2D.new()
	nt.width = 512
	nt.height = 512
	nt.seamless = true
	nt.noise = fnl
	await nt.changed
	noise_img = nt.get_image()

	mat = ShaderMaterial.new()
	mat.shader = load("res://shaders/terrain.gdshader")
	mat.set_shader_parameter("height_tex", ImageTexture.create_from_image(himg))
	mat.set_shader_parameter("tree_mask", ImageTexture.create_from_image(mask_img))
	mat.set_shader_parameter("forest_noise", nt)
	mat.set_shader_parameter("grass_tex", load(TEX + "grass_ground_diff_2k.jpg"))
	mat.set_shader_parameter("grass_nrm", load(TEX + "grass_ground_nor_gl_2k.jpg"))
	mat.set_shader_parameter("dirt_tex", load(TEX + "brown_mud_leaves_01_diff_1k.jpg"))
	mat.set_shader_parameter("size_m", float(meta["size_m"]))
	mat.set_shader_parameter("texel_m", float(meta["step"]))
	mat.set_shader_parameter("origin_en", Vector2(meta["e0"], meta["n0"]))

	var size := float(meta["size_m"])
	var pm := PlaneMesh.new()
	pm.size = Vector2(size, size)
	pm.subdivide_width = n - 2
	pm.subdivide_depth = n - 2
	var ground := MeshInstance3D.new()
	ground.mesh = pm
	ground.material_override = mat
	ground.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	ground.position = Vector3(float(meta["e0"]) + size / 2, 0, -(float(meta["n0"]) + size / 2))
	ground.custom_aabb = AABB(Vector3(-size / 2, -200, -size / 2), Vector3(size, 400, size))
	add_child(ground)
	# far skirt below the edges, hidden by haze
	var skirt := MeshInstance3D.new()
	var sp := PlaneMesh.new()
	sp.size = Vector2(160000, 160000)
	skirt.mesh = sp
	skirt.position = ground.position + Vector3(0, -45, 0)
	var sm := StandardMaterial3D.new()
	sm.albedo_color = Color(0.09, 0.11, 0.07)
	sm.roughness = 1.0
	skirt.material_override = sm
	add_child(skirt)

	await build_forest()
	ready_done = true


func height(e: float, nn: float) -> float:
	"""terrain height (m) at east / north metres, bilinear"""
	var fx := clampf((e - float(meta["e0"])) / float(meta["step"]), 0.0, n - 1.001)
	var fy := clampf((nn - float(meta["n0"])) / float(meta["step"]), 0.0, n - 1.001)
	var ix := int(fx); var iy := int(fy)
	var tx := fx - ix; var ty := fy - iy
	var a := heights[iy * n + ix]; var b := heights[iy * n + ix + 1]
	var c := heights[(iy + 1) * n + ix]; var d := heights[(iy + 1) * n + ix + 1]
	return lerpf(lerpf(a, b, tx), lerpf(c, d, tx), ty)


func forest_at(e: float, nn: float) -> float:
	var mn := mask_img.get_width()
	var mx := int((e - float(meta["e0"])) / float(meta["size_m"]) * (mn - 1))
	var my := int((1.0 - (nn - float(meta["n0"])) / float(meta["size_m"])) * (mn - 1))
	if mx < 0 or my < 0 or mx >= mn or my >= mn or mask_img.get_pixel(mx, my).r < 0.5:
		return 0.0
	var s := 2600.0
	var px := int(fposmod(e / s, 1.0) * 512) % 512
	var py := int(fposmod(nn / s, 1.0) * 512) % 512
	return noise_img.get_pixel(px, py).r


# ---------------------------------------------------------------- tree meshes
func twig_material() -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_texture = load(TREES + "pine_twig_rgba_1k.png")
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
	m.alpha_scissor_threshold = 0.45
	m.cull_mode = BaseMaterial3D.CULL_DISABLED
	m.albedo_color = Color(0.78, 0.9, 0.7)
	m.roughness = 0.85
	m.normal_enabled = true
	m.normal_texture = load(TREES + "pine_twig_nor_gl_1k.jpg")
	return m


func bark_material(tint: Color) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_texture = load(TREES + "pine_bark_diff_1k.jpg")
	m.albedo_color = tint
	m.normal_enabled = true
	m.normal_texture = load(TREES + "pine_bark_nor_gl_1k.jpg")
	m.uv1_scale = Vector3(1, 4, 1)
	m.roughness = 0.95
	return m


static func cylinder(st: SurfaceTool, a: Vector3, b: Vector3, ra: float, rb: float, sides: int) -> void:
	var up := (b - a).normalized()
	var side := up.cross(Vector3.RIGHT if absf(up.x) < 0.9 else Vector3.FORWARD).normalized()
	var fwd := up.cross(side)
	for i in sides:
		var a0 := TAU * i / sides; var a1 := TAU * (i + 1) / sides
		var d0 := side * cos(a0) + fwd * sin(a0)
		var d1 := side * cos(a1) + fwd * sin(a1)
		var v := [a + d0 * ra, a + d1 * ra, b + d1 * rb, b + d0 * rb]
		var uvs := [Vector2(float(i) / sides, 0), Vector2(float(i + 1) / sides, 0), Vector2(float(i + 1) / sides, 1), Vector2(float(i) / sides, 1)]
		var nn := [d0, d1, d1, d0]
		for k in [0, 2, 1, 0, 3, 2]:
			st.set_normal(nn[k]); st.set_uv(uvs[k]); st.add_vertex(v[k])


func pine_mesh(rng: RandomNumberGenerator) -> ArrayMesh:
	"""Loblolly pine, 22 m: tall bare trunk, rounded crown of twig cards in the top 40 %."""
	var H := 22.0
	var trunk := SurfaceTool.new()
	trunk.begin(Mesh.PRIMITIVE_TRIANGLES)
	cylinder(trunk, Vector3.ZERO, Vector3(0, H, 0), 0.32, 0.06, 7)
	var cards := SurfaceTool.new()
	cards.begin(Mesh.PRIMITIVE_TRIANGLES)
	var uv0 := Vector2(0.02, 0.0); var uv1 := Vector2(0.21, 0.44)      # the twig in the top-left of the atlas
	var y := H * 0.58
	while y < H:
		var k := (y - H * 0.58) / (H * 0.42)                          # 0 bottom of crown, 1 top
		var reach := lerpf(3.6, 0.8, k * k) * rng.randf_range(0.8, 1.15)
		var nb := 5
		for b in nb:
			var ang := TAU * (b + rng.randf()) / nb
			var dir := Vector3(cos(ang), rng.randf_range(-0.15, 0.35), sin(ang)).normalized()
			var base := Vector3(0, y, 0)
			cylinder(trunk, base, base + dir * reach * 0.9, 0.06, 0.02, 4)
			for c in 3:                                               # twig clusters along the branch
				var p := base + dir * reach * (0.4 + 0.28 * c)
				var w := 1.9 + rng.randf() * 0.7
				var L := 2.8 + rng.randf() * 1.2
				var right := dir.cross(Vector3.UP).normalized()
				var tilt := Basis(right, rng.randf_range(-0.6, 0.6)) * Basis(dir, rng.randf_range(0, PI))
				var ax := tilt * right * w * 0.5
				var ay := tilt * Vector3.UP * L * 0.5 + dir * 0.4
				var q := [p - ax - ay, p + ax - ay, p + ax + ay, p - ax + ay]
				var qu := [Vector2(uv0.x, uv1.y), Vector2(uv1.x, uv1.y), Vector2(uv1.x, uv0.y), Vector2(uv0.x, uv0.y)]
				var nrm := (dir + Vector3.UP * 0.8).normalized()          # soft, up-facing normals light a crown evenly
				for i in [0, 2, 1, 0, 3, 2]:
					cards.set_normal(nrm); cards.set_uv(qu[i]); cards.add_vertex(q[i])
		y += rng.randf_range(1.0, 1.5)
	var mesh := trunk.commit()
	mesh.surface_set_material(0, bark_material(Color(0.75, 0.68, 0.62)))
	cards.commit(mesh)
	mesh.surface_set_material(1, twig_material())
	return mesh


func hardwood_mesh(rng: RandomNumberGenerator) -> ArrayMesh:
	"""Bare winter oak / sweetgum, about 18 m: recursive branches."""
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	_branch(st, rng, Vector3.ZERO, Vector3.UP, 6.5, 0.36, 0)
	var mesh := st.commit()
	mesh.surface_set_material(0, bark_material(Color(0.55, 0.52, 0.5)))
	return mesh


func _branch(st: SurfaceTool, rng: RandomNumberGenerator, a: Vector3, dir: Vector3, L: float, r: float, depth: int) -> void:
	var b := a + dir * L
	cylinder(st, a, b, r, r * 0.68, 5 if depth < 2 else 3)
	if depth >= 4:
		return
	var kids := 3 if depth > 0 else 4
	for i in kids:
		var ang := TAU * (i + rng.randf() * 0.5) / kids
		var spread := rng.randf_range(0.45, 0.8)
		var side := Vector3(cos(ang), 0, sin(ang))
		var nd := (dir * cos(spread) + side * sin(spread) + Vector3.UP * 0.25).normalized()
		_branch(st, rng, b, nd, L * rng.randf_range(0.6, 0.78), r * 0.62, depth + 1)


# ---------------------------------------------------------------- billboards
func billboard(mesh: ArrayMesh, h: float, w: float) -> Array:
	"""Render the tree from the side into a texture; returns [crossed-quad mesh, material]."""
	var vp := SubViewport.new()
	vp.size = Vector2i(256, 512)
	vp.transparent_bg = true
	vp.render_target_update_mode = SubViewport.UPDATE_ONCE
	vp.own_world_3d = true
	var root := Node3D.new()
	vp.add_child(root)
	var mi := MeshInstance3D.new()
	mi.mesh = mesh
	root.add_child(mi)
	var lt := DirectionalLight3D.new()
	lt.rotation_degrees = Vector3(-40, 30, 0)
	lt.light_energy = 1.2
	root.add_child(lt)
	var we := WorldEnvironment.new()
	var env := Environment.new()
	env.background_mode = Environment.BG_CLEAR_COLOR
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(0.6, 0.65, 0.7)
	env.ambient_light_energy = 0.8
	we.environment = env
	root.add_child(we)
	var cam := Camera3D.new()
	cam.projection = Camera3D.PROJECTION_ORTHOGONAL
	cam.size = h
	cam.position = Vector3(0, h / 2, 60)
	root.add_child(cam)
	add_child(vp)
	await RenderingServer.frame_post_draw
	await RenderingServer.frame_post_draw
	var img := vp.get_texture().get_image()
	vp.queue_free()
	var m := StandardMaterial3D.new()
	m.albedo_texture = ImageTexture.create_from_image(img)
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
	m.alpha_scissor_threshold = 0.5
	m.cull_mode = BaseMaterial3D.CULL_DISABLED
	m.roughness = 1.0
	m.distance_fade_mode = BaseMaterial3D.DISTANCE_FADE_PIXEL_DITHER
	m.distance_fade_min_distance = NEAR_M - 50.0
	m.distance_fade_max_distance = NEAR_M + 10.0
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var half := h / 4.0                                   # image is 1:2, so quad width = h / 2
	for k in 2:
		var a := PI * k / 2.0
		var d := Vector3(cos(a), 0, sin(a)) * half
		var q := [-d, d, d + Vector3(0, h, 0), -d + Vector3(0, h, 0)]
		var qu := [Vector2(0, 1), Vector2(1, 1), Vector2(1, 0), Vector2(0, 0)]
		for i in [0, 2, 1, 0, 3, 2]:
			st.set_normal(Vector3.UP); st.set_uv(qu[i]); st.add_vertex(q[i])
	return [st.commit(), m]


# ---------------------------------------------------------------- placement
func build_forest() -> void:
	var rng := RandomNumberGenerator.new()
	rng.seed = 3
	var kinds := []
	for k in 2:
		var mesh: ArrayMesh = pine_mesh(rng) if k == 0 else hardwood_mesh(rng)
		var bb: Array = await billboard(mesh, 24.0, 12.0)
		kinds.append(dict_of(mesh, bb))
	var centre := Vector2(-1400, 300)
	var thr := float(0.47)
	var near := {}
	var far := {}
	var e := centre.x - TREE_RADIUS_M
	while e < centre.x + TREE_RADIUS_M:
		var nn := centre.y - TREE_RADIUS_M
		while nn < centre.y + TREE_RADIUS_M:
			var pe := e + rng.randf_range(-0.45, 0.45) * TREE_STEP_M
			var pn := nn + rng.randf_range(-0.45, 0.45) * TREE_STEP_M
			if Vector2(pe, pn).distance_to(centre) < TREE_RADIUS_M:
				var f := forest_at(pe, pn)
				if f > thr and rng.randf() < smoothstep(thr, thr + 0.08, f):
					var kind := 0 if rng.randf() < 0.55 else 1
					var s := rng.randf_range(0.7, 1.25)
					var xf := Transform3D(Basis(Vector3.UP, rng.randf() * TAU).scaled(Vector3(s, s * rng.randf_range(0.9, 1.1), s)),
										  Vector3(pe, height(pe, pn) - 0.3, -pn))
					for pair in [[near, CHUNK_NEAR_M], [far, CHUNK_FAR_M]]:
						var key := Vector2i(floori(pe / pair[1]), floori(pn / pair[1]))
						if not pair[0].has(key):
							pair[0][key] = [[], []]
						pair[0][key][kind].append(xf)
			nn += TREE_STEP_M
		e += TREE_STEP_M
	var total := 0
	for key in near:
		for kind in 2:
			if not near[key][kind].is_empty():
				add_mm(near[key][kind], kinds[kind]["mesh"], null, NEAR_M + 60.0, true)
	for key in far:
		for kind in 2:
			total += far[key][kind].size()
			if not far[key][kind].is_empty():
				add_mm(far[key][kind], kinds[kind]["bb_mesh"], kinds[kind]["bb_mat"], 16000.0, false)
	print("trees: ", total, " (", near.size(), " near chunks, ", far.size(), " far chunks)")


static func dict_of(mesh: ArrayMesh, bb: Array) -> Dictionary:
	return {"mesh": mesh, "bb_mesh": bb[0], "bb_mat": bb[1]}


func add_mm(xfs: Array, mesh: Mesh, m: Material, vis_end: float, shadows: bool) -> void:
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.mesh = mesh
	mm.instance_count = xfs.size()
	var c := Vector3.ZERO
	for i in xfs.size():
		mm.set_instance_transform(i, xfs[i])
		c += (xfs[i] as Transform3D).origin
	var mmi := MultiMeshInstance3D.new()
	mmi.multimesh = mm
	if m != null:
		mmi.material_override = m
	mmi.visibility_range_end = vis_end
	mmi.visibility_range_end_margin = 40.0
	mmi.visibility_range_fade_mode = GeometryInstance3D.VISIBILITY_RANGE_FADE_SELF
	mmi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON if shadows else GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(mmi)
