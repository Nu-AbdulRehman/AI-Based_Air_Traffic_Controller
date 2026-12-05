# Main scene: ATL airfield, sky / time of day, free camera, screenshot mode.
# Interactive:  WASD / QE move (Shift = fast), right mouse drag = look, [ ] = -/+ 30 min, T = run the clock, 1-4 = views.
# Screenshots:  Godot --path atc_godot -- --shots=<dir> --times=07:00,12:00,17:40,21:00 [--views=approach,threshold]
extends Node3D

const VIEWS := {
	"approach": [Vector3(700, 40, 0), Vector3(-900, 0, 0)],             # short final for 27L, 700 m out, 40 m up
	"threshold": [Vector3(80, 14, 60), Vector3(-500, 0, 0)],            # beside the 27L threshold looking down the runway
	"overview": [Vector3(-1300, 900, 1700), Vector3(-1300, 0, -800)],   # whole airfield from the south
	"top": [Vector3(-60, 160, 0.1), Vector3(-60, 0, 0)],                 # straight down on the 27L threshold
	"markings": [Vector3(40, 9, 18), Vector3(-260, 0, 0)],              # low over the 27L threshold: bars, "27L", touchdown zone
	"terminal": [Vector3(-900, 60, -400), Vector3(-1300, 10, -1300)],   # concourses from the 27L side
}

var env: Environment
var sky: Node3D
var airport: Node3D
var cam: Camera3D
var hud: Label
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

	airport = Node3D.new()
	airport.set_script(load("res://scripts/airport.gd"))
	add_child(airport)
	sky = Node3D.new()
	sky.set_script(load("res://scripts/sky_time.gd"))
	add_child(sky)
	sky.setup(env, airport)

	cam = Camera3D.new()
	cam.far = 40000.0
	cam.near = 0.2
	cam.fov = 60.0
	add_child(cam)
	set_view("threshold")

	hud = Label.new()
	hud.position = Vector2(10, 8)
	hud.add_theme_color_override("font_color", Color.WHITE)
	hud.add_theme_color_override("font_outline_color", Color.BLACK)
	hud.add_theme_constant_override("outline_size", 4)
	var layer := CanvasLayer.new()
	layer.add_child(hud)
	add_child(layer)

	var args := cli_args()
	if args.has("shots"):
		hud.visible = false
		shots(args)


func cli_args() -> Dictionary:
	var out := {}
	for a in OS.get_cmdline_user_args():
		var kv := a.trim_prefix("--").split("=", true, 1)
		out[kv[0]] = kv[1] if kv.size() > 1 else ""
	return out


func set_view(name: String) -> void:
	var v: Array = VIEWS[name]
	cam.position = v[0]
	cam.look_at(v[1])
	look = Vector2(cam.rotation.y, cam.rotation.x)


func shots(args: Dictionary) -> void:
	var dir: String = args["shots"]
	DirAccess.make_dir_recursive_absolute(dir)
	var times: PackedStringArray = String(args.get("times", "12:00")).split(",")
	var views: PackedStringArray = String(args.get("views", "threshold")).split(",")
	for v in views:
		set_view(v)
		for t in times:
			var hm := t.split(":")
			sky.set_time(float(hm[0]) + float(hm[1]) / 60.0)
			for i in 30:                     # let auto exposure, SSAO and shadows settle
				await get_tree().process_frame
			var path := "%s/%s_%s.png" % [dir, v, t.replace(":", "")]
			get_viewport().get_texture().get_image().save_png(path)
			print("saved ", path, "  ", sky.clock_text())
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
			KEY_1: set_view("approach")
			KEY_2: set_view("threshold")
			KEY_3: set_view("overview")
			KEY_4: set_view("terminal")


func _process(dt: float) -> void:
	var v := Vector3(
		float(Input.is_key_pressed(KEY_D)) - float(Input.is_key_pressed(KEY_A)),
		float(Input.is_key_pressed(KEY_E)) - float(Input.is_key_pressed(KEY_Q)),
		float(Input.is_key_pressed(KEY_S)) - float(Input.is_key_pressed(KEY_W)))
	var speed := 400.0 if Input.is_key_pressed(KEY_SHIFT) else 60.0
	cam.position += cam.basis * v * speed * dt
	if clock_running:
		sky.set_time(sky.hour + dt * 0.25)           # 1 real second = 15 sim minutes
	hud.text = sky.clock_text() + "\n[ ] time   T run clock   1-4 views   WASD/QE move (Shift fast)   right-drag look"
