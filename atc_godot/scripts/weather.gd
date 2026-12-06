# Weather from real ATL METARs (data/metar_atl_2024.json, built by atc_sim/scripts/build_atl_metar.py):
# cloud deck at the reported base and cover, fog from the reported visibility, rain streaks, wet surfaces,
# lightning flashes in thunderstorms.
#   weather.set_metar("2024-07-28 13:52")   or   weather.set_state({"wx": "+TSRA", "vis_m": 3000, "cover": 1.0, ...})
extends Node3D

var env: Environment
var sky: Node                  # sky_time.gd: sun_alt, cover / dim inputs, calls on_light() after each update
var world: Node                # airport / terrain / aircraft get wetness
var state := {"wx": "", "vis_m": 16000, "cover": 0.0, "base_m": 3000, "wind_kt": 0, "wind_dir": 0}
var rain := 0.0                # 0 none .. 1 heavy
var thunder := false
var metars: Array = []
var deck: MeshInstance3D
var deck_on := false                          # the METAR has a cloud deck; world.gd hides it while the camera is above it
var deck_mat: ShaderMaterial
var drops: GPUParticles3D
var drop_mat: StandardMaterial3D
var bolt: DirectionalLight3D
var flash := 0.0
var next_flash := 3.0
var rng := RandomNumberGenerator.new()


func setup(environment: Environment, sky_node: Node, world_node: Node) -> void:
	env = environment
	sky = sky_node
	world = world_node
	sky.weather = self
	metars = JSON.parse_string(FileAccess.get_file_as_string("res://data/metar_atl_2024.json"))

	deck_mat = ShaderMaterial.new()
	deck_mat.shader = load("res://shaders/clouds.gdshader")
	var fnl := FastNoiseLite.new()
	fnl.noise_type = FastNoiseLite.TYPE_SIMPLEX_SMOOTH
	fnl.fractal_octaves = 5
	fnl.frequency = 0.008
	var nt := NoiseTexture2D.new()
	nt.width = 512; nt.height = 512
	nt.seamless = true
	nt.generate_mipmaps = true
	nt.noise = fnl
	deck_mat.set_shader_parameter("noise", nt)
	var pm := PlaneMesh.new()
	pm.size = Vector2(70000, 70000)
	deck = MeshInstance3D.new()
	deck.mesh = pm
	deck.material_override = deck_mat
	deck.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(deck)

	# rain: vertical streaks around the camera; particles stay in the world (local_coords off) while the box follows
	drops = GPUParticles3D.new()
	drops.local_coords = false
	drops.amount = 16000
	drops.lifetime = 1.6
	drops.preprocess = 1.6
	drops.visibility_aabb = AABB(Vector3(-60, -40, -60), Vector3(120, 80, 120))
	var pp := ParticleProcessMaterial.new()
	pp.emission_shape = ParticleProcessMaterial.EMISSION_SHAPE_BOX
	pp.emission_box_extents = Vector3(45, 1, 45)
	pp.direction = Vector3(0, -1, 0)
	pp.spread = 2.0
	pp.initial_velocity_min = 8.0
	pp.initial_velocity_max = 10.0
	pp.gravity = Vector3(0, -2, 0)
	drops.process_material = pp
	var q := QuadMesh.new()
	q.size = Vector2(0.012, 0.75)
	drop_mat = StandardMaterial3D.new()
	drop_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	drop_mat.billboard_mode = BaseMaterial3D.BILLBOARD_FIXED_Y
	drop_mat.albedo_color = Color(0.75, 0.78, 0.82, 0.35)
	drop_mat.roughness = 0.2
	drop_mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	q.material = drop_mat
	drops.draw_pass_1 = q
	drops.emitting = false
	add_child(drops)

	bolt = DirectionalLight3D.new()
	bolt.rotation_degrees = Vector3(-70, 20, 0)
	bolt.light_color = Color(0.8, 0.85, 1.0)
	bolt.light_energy = 0.0
	add_child(bolt)
	set_state(state)


func set_metar(local_time: String) -> void:
	"""Use the METAR at or just before `local_time` ("YYYY-MM-DD HH:MM") and move the sky to that date and time."""
	var pick: Dictionary = metars[0]
	for m in metars:
		if String(m["t"]) <= local_time:
			pick = m
		else:
			break
	var d := local_time.split(" ")
	var ymd := d[0].split("-")
	var hm := d[1].split(":")
	sky.year = int(ymd[0]); sky.month = int(ymd[1]); sky.day = int(ymd[2])
	set_state(pick)
	sky.set_time(float(hm[0]) + float(hm[1]) / 60.0)
	print("METAR ", pick)


func set_state(s: Dictionary) -> void:
	state = s
	var wx := String(s.get("wx", ""))
	rain = 0.0
	if wx.contains("RA") or wx.contains("DZ"):
		rain = 1.0 if wx.contains("+") else (0.35 if wx.contains("-") else 0.65)
		if wx.contains("DZ") and not wx.contains("RA"):
			rain = 0.2
	thunder = wx.contains("TS")
	var cover := float(s.get("cover", 0.0))
	if rain > 0.0 or thunder:
		cover = maxf(cover, 0.85)
	deck_mat.set_shader_parameter("cover", cover)
	deck.position = Vector3(-1400, clampf(float(s.get("base_m", 3000)), 120.0, 4000.0), 300)
	deck_on = cover > 0.01 and float(s.get("vis_m", 16000)) >= 1000.0   # in fog the sky is hidden
	deck.visible = deck_on
	var wdir := deg_to_rad(float(s.get("wind_dir", 0)))
	var wspd := float(s.get("wind_kt", 0)) * 0.514
	var to := Vector2(-sin(wdir), cos(wdir)) * wspd                # METAR wind is "from"; x east, z south
	deck_mat.set_shader_parameter("wind", to * 3.0)
	# rain particles: density with intensity, slanted by the wind
	drops.emitting = rain > 0.0
	drops.amount_ratio = rain
	(drops.process_material as ParticleProcessMaterial).gravity = Vector3(to.x * 0.6, -2.0, to.y * 0.6)
	# surfaces: wet while it rains
	var wet := 0.0 if rain == 0.0 else 0.55 + 0.45 * rain
	for m in world.get("runway_mats"):
		m.set_shader_parameter("wetness", wet)
	for t in get_tree().get_nodes_in_group("terrain"):
		if t.mat != null:
			t.mat.set_shader_parameter("wetness", wet)
	for ac in get_tree().get_nodes_in_group("aircraft"):
		ac.set_wetness(wet)
	sky.cover = cover
	sky.apply()


func on_light() -> void:
	"""Called by sky_time after each light update: fog and cloud colours for this sun height and weather."""
	var vis := clampf(float(state.get("vis_m", 16000)), 50.0, 30000.0)
	var day := smoothstep(-8.0, 10.0, sky.sun_alt)
	var cover: float = sky.cover
	# Koschmieder: contrast falls to 2 % at the visibility distance -> extinction 3.9 / vis
	env.fog_density = maxf(0.00011, 3.0 / vis)
	env.fog_sky_affect = lerpf(0.35, 1.0, smoothstep(9000.0, 2000.0, vis))
	env.fog_aerial_perspective = lerpf(0.6, 0.1, smoothstep(9000.0, 2000.0, vis))
	var gloom := 0.42 if thunder else (0.7 if rain > 0.5 else 1.0)    # storm cells are dark underneath
	env.ambient_light_energy *= gloom                                  # (sky_time sets these fresh before each call)
	env.tonemap_exposure *= lerpf(1.0, 0.85, 1.0 - gloom)
	var grey := Color(0.55, 0.58, 0.62) * lerpf(0.04, 1.0, day) * gloom
	env.fog_light_color = env.fog_light_color.lerp(grey, maxf(cover * 0.8, smoothstep(9000.0, 1500.0, vis)))
	var sun_tint: Color = sky.sun.light_color
	var lit := Color(0.97, 0.97, 0.98).lerp(sun_tint, 0.35) * lerpf(0.05, 1.0, day) * (1.0 - 0.45 * cover) * gloom
	var base := Color(0.55, 0.58, 0.63) * lerpf(0.03, 1.0, day) * (1.0 - 0.55 * cover) * gloom
	deck_mat.set_shader_parameter("lit_col", lit)
	deck_mat.set_shader_parameter("base_col", base)
	deck_mat.set_shader_parameter("horizon_col", env.fog_light_color)
	drop_mat.albedo_color = Color(0.7, 0.74, 0.8, 0.28) * Color(lerpf(0.15, 1.0, day), lerpf(0.15, 1.0, day), lerpf(0.15, 1.0, day), 1.0)


func _process(dt: float) -> void:
	var cam := get_viewport().get_camera_3d()
	if cam != null:
		drops.global_position = cam.global_position + Vector3(0, 25, 0) + (-cam.global_basis.z * 20.0)
	if not thunder:
		return
	next_flash -= dt
	if next_flash <= 0.0:
		flash = 1.0
		next_flash = rng.randf_range(4.0, 14.0)
	if flash > 0.0:
		flash = maxf(0.0, flash - dt * 5.0)
	var f := flash * (0.6 + 0.4 * sin(flash * 60.0))        # flicker
	bolt.light_energy = 2.0 * f
	deck_mat.set_shader_parameter("flash", f)


func strike() -> void:
	"""Force a lightning flash now (for screenshots / dataset frames)."""
	flash = 1.0
