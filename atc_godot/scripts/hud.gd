extends Control
## Screen overlay: help (? icon or H), ATC instruction log (bottom left), event buttons (right, live runs) and, while
## the camera follows an aircraft, that flight's tag (top right) and its own log. Grey see-through rounded boxes,
## same look as the old Panda3D viewer. Button presses go to Python through link.send() (atc_sim/atc/godot_link.py).

var world: Node3D
var link: Node                                   # null in the stand-alone scene (no simulator)
var help_pinned := false
var help_hover := false
var log_all: Array = []                          # every log line of this episode: {t, at, fid, kind, text, level}
var log_mode := "?"                              # "" = all ATC instructions, else the followed flight's id
var episode := -1

var help_btn: Button
var help_panel: PanelContainer
var help_label: Label
var log_panel: PanelContainer
var log_title: Label
var log_small := false                          # minimized: the newest line only
var log_box: VBoxContainer
var log_scroll: ScrollContainer
var actions: PanelContainer
var buttons := {}
var bar: PanelContainer                         # top centre: camera views (1-6, Chase) and playback speed
var view_buttons := {}
var chase_btn: Button
var speed_buttons := {}
var last_speed := 30                            # speed to go back to after a pause (Space)
var tag_panel: PanelContainer
var tag_label: Label
var dialog: PanelContainer
var dlg := {}                                    # the dialog's input widgets

const INK := Color(0.875, 0.894, 0.918)
const MUTED := Color(0.545, 0.58, 0.62)
const LEVEL := {"ok": Color(0.27, 0.82, 0.49), "warn": Color(0.94, 0.65, 0.23), "bad": Color(1.0, 0.35, 0.32), "info": Color(0.62, 0.71, 0.78)}
const EMERGENCIES := ["none", "engine_out", "fire", "medical", "hydraulic", "nordo", "low_fuel"]
const SPEEDS := [0, 5, 10, 30, 60, 120]         # playback speeds of the buttons: simulated seconds per real second, 0 = pause
const KEYS := "H   help on / off\nF   follow the next aircraft (on the last one: free camera)\n1-6   views: far end, runway, overview, terminal, approach, threshold\n-  +  /  Space   slower / faster / pause\nW A S D / Q E   move (Shift: fast)\nright mouse drag   look around"


static func box(alpha := 0.72, radius := 8, col := Color(0.06, 0.07, 0.085)) -> StyleBoxFlat:
	var s := StyleBoxFlat.new()
	s.bg_color = Color(col, alpha)
	s.border_color = Color(1, 1, 1, 0.09)
	s.set_border_width_all(1)
	s.set_corner_radius_all(radius)
	s.set_content_margin_all(10)
	return s


func _ready() -> void:
	set_anchors_preset(PRESET_FULL_RECT)
	mouse_filter = MOUSE_FILTER_IGNORE
	var th := Theme.new()
	th.default_font_size = 14
	th.set_stylebox("panel", "PanelContainer", box())
	th.set_color("font_color", "Label", INK)
	for st in [["normal", 0.07], ["hover", 0.15], ["pressed", 0.24], ["disabled", 0.03], ["focus", 0.0]]:
		var b := box(st[1], 6, Color.WHITE)
		b.border_color = Color(1, 1, 1, 0.12 if st[0] != "focus" else 0.0)
		b.set_content_margin_all(7)
		th.set_stylebox(st[0], "Button", b)
	th.set_color("font_color", "Button", INK)
	th.set_color("font_disabled_color", "Button", Color(MUTED, 0.6))
	theme = th

	help_btn = Button.new()
	help_btn.text = "?"
	help_btn.custom_minimum_size = Vector2(34, 34)
	help_btn.position = Vector2(12, 12)
	help_btn.focus_mode = FOCUS_NONE
	help_btn.mouse_entered.connect(func(): help_hover = true)
	help_btn.mouse_exited.connect(func(): help_hover = false)
	help_btn.pressed.connect(toggle_help)
	add_child(help_btn)
	help_panel = PanelContainer.new()
	help_panel.position = Vector2(12, 54)
	help_panel.mouse_filter = MOUSE_FILTER_IGNORE
	help_label = Label.new()
	help_panel.add_child(help_label)
	add_child(help_panel)

	log_panel = PanelContainer.new()              # bottom left: log
	var lp := log_panel
	var lv := VBoxContainer.new()
	lp.add_child(lv)
	var top := HBoxContainer.new()
	lv.add_child(top)
	log_title = Label.new()
	log_title.add_theme_color_override("font_color", MUTED)
	log_title.add_theme_font_size_override("font_size", 12)
	log_title.size_flags_horizontal = SIZE_EXPAND_FILL
	top.add_child(log_title)
	var mini := Button.new()
	mini.text = "-"
	mini.tooltip_text = "Minimize / expand the log"
	mini.focus_mode = FOCUS_NONE
	mini.custom_minimum_size = Vector2(24, 20)
	var mb := box(0.07, 4, Color.WHITE)
	mb.set_content_margin_all(0)
	mini.add_theme_stylebox_override("normal", mb)
	mini.add_theme_font_size_override("font_size", 12)
	mini.pressed.connect(func():
		log_small = not log_small
		mini.text = "+" if log_small else "-"
		log_scroll.custom_minimum_size.y = 46 if log_small else 196
		log_panel.reset_size()
		await get_tree().process_frame
		log_scroll.scroll_vertical = int(log_scroll.get_v_scroll_bar().max_value))
	top.add_child(mini)
	log_scroll = ScrollContainer.new()
	log_scroll.custom_minimum_size = Vector2(430, 196)            # 3-4 entries
	log_scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	lv.add_child(log_scroll)
	log_box = VBoxContainer.new()
	log_box.size_flags_horizontal = SIZE_EXPAND_FILL
	log_box.add_theme_constant_override("separation", 5)
	log_scroll.add_child(log_box)
	add_child(lp)

	actions = PanelContainer.new()                # right: event buttons (live runs only)
	var av := VBoxContainer.new()
	av.add_theme_constant_override("separation", 7)
	actions.add_child(av)
	var at := Label.new()
	at.text = "EVENTS"
	at.add_theme_color_override("font_color", MUTED)
	at.add_theme_font_size_override("font_size", 12)
	av.add_child(at)
	for k in [["vehicle", "Vehicle", "A ground vehicle drives over the runway"], ["debris", "Debris", "Debris is dropped on the runway"],
			["create", "Create", "Add an arrival with your own settings"], ["update", "Update", "Change an airborne flight's fuel or give it an emergency"]]:
		var b := Button.new()
		b.text = k[1]
		b.tooltip_text = k[2]
		b.custom_minimum_size = Vector2(140, 36)
		b.focus_mode = FOCUS_NONE
		b.pressed.connect(press.bind(k[0]))
		av.add_child(b)
		buttons[k[0]] = b
	add_child(actions)

	bar = PanelContainer.new()                    # top centre: views and speed
	var bv := VBoxContainer.new()
	bv.add_theme_constant_override("separation", 6)
	bar.add_child(bv)
	var vr := HBoxContainer.new()
	vr.add_theme_constant_override("separation", 5)
	bv.add_child(vr)
	for i in world.VIEW_KEYS.size():
		var name: String = world.VIEW_KEYS[i]
		var b := bar_button("%d  %s" % [i + 1, world.VIEW_NAMES[name]], "Camera view %d" % (i + 1))
		b.pressed.connect(Callable(world, "pick_view").bind(name))
		vr.add_child(b)
		view_buttons[name] = b
	if link != null:
		chase_btn = bar_button("F  Chase", "Follow an aircraft; press again for the next one, on the last one back to a free camera")
		chase_btn.pressed.connect(Callable(world, "chase_next"))
		vr.add_child(chase_btn)
		var sr := HBoxContainer.new()
		sr.add_theme_constant_override("separation", 5)
		bv.add_child(sr)
		var sl := Label.new()
		sl.text = "SPEED"
		sl.add_theme_color_override("font_color", MUTED)
		sl.add_theme_font_size_override("font_size", 12)
		sl.size_flags_vertical = SIZE_SHRINK_CENTER
		sr.add_child(sl)
		for v in SPEEDS:
			var b := bar_button("Pause" if v == 0 else "%dx" % v, "Simulation speed: %s" % ("paused" if v == 0 else "%d simulated seconds per real second" % v))
			b.pressed.connect(set_speed.bind(v))
			sr.add_child(b)
			speed_buttons[v] = b
	add_child(bar)

	tag_panel = PanelContainer.new()              # top right: the followed flight
	tag_label = Label.new()
	tag_label.add_theme_font_size_override("font_size", 22)
	tag_panel.add_child(tag_label)
	add_child(tag_panel)


# ------------------------------------------------------------------------------------------- per frame
func _process(_dt: float) -> void:
	var playing: bool = link != null and not link.lines.is_empty()       # recording a video: no buttons or keys
	var msg: Dictionary = link.msg if link != null else {}
	var follow: String = world.follow
	help_btn.visible = not playing
	help_panel.visible = playing or help_pinned or help_hover
	if help_panel.visible:
		var info: String = link.hud_text() if link != null else world.sky.clock_text()
		help_label.text = info if playing else info + "\n\n" + KEYS + ("" if link != null else "\n[ ]   time   T   run the clock   R   random weather")
	if msg.has("log"):
		if int(msg.get("episode", 0)) != episode:
			episode = int(msg.get("episode", 0))
			log_all.clear()
			log_mode = "?"
		if not msg["log"].is_empty():
			var add: Array = msg["log"]
			msg["log"] = []                       # each line once, however many frames show this message
			for e in add:
				log_all.append(e)
				if log_mode != "?" and wanted(e, log_mode):
					add_row(e)
		if log_all.size() > 400:
			log_all = log_all.slice(-300)
	if follow != log_mode:
		log_mode = follow
		for c in log_box.get_children():
			c.queue_free()
		for e in log_all:
			if wanted(e, follow):
				add_row(e)
		log_title.text = "ATC INSTRUCTIONS" if follow == "" else follow + "  ·  INSTRUCTIONS AND EVENTS"
	var live: bool = bool(msg.get("live", false))
	actions.visible = follow == "" and live and not playing
	if actions.visible:
		var busy: Dictionary = msg.get("busy", {})
		for k in buttons:
			buttons[k].disabled = bool(busy.get(k, false)) or dialog != null
			buttons[k].text = String(k).capitalize() + ("  ·  busy" if busy.get(k, false) else "")
		buttons["update"].disabled = buttons["update"].disabled or msg.get("airborne", []).is_empty()
	if dialog != null and not live:
		close_dialog()
	var W := get_viewport_rect().size                 # place the boxes (corners and edges of the screen)
	log_panel.position = Vector2(12, W.y - log_panel.size.y - 12)
	actions.position = Vector2(W.x - actions.size.x - 12, W.y - actions.size.y - 12)
	tag_panel.position = Vector2(W.x - tag_panel.size.x - 12, 12)
	bar.visible = not playing
	bar.position = Vector2((W.x - bar.size.x) / 2, 12)
	for k in view_buttons:
		view_buttons[k].set_pressed_no_signal(world.view_name == k)
	if chase_btn != null:
		chase_btn.set_pressed_no_signal(follow != "")
		var sp := int(msg.get("speed", -1))
		for v in speed_buttons:
			speed_buttons[v].set_pressed_no_signal(v == sp)
			speed_buttons[v].disabled = link.msg.is_empty()
	if dialog != null:
		dialog.position = (W - dialog.size) / 2
	tag_panel.visible = follow != ""
	if tag_panel.visible and tag_label.text != follow:
		tag_label.text = follow
		tag_panel.add_theme_stylebox_override("panel", tag_box(follow, 0.92, 8))
		tag_label.add_theme_color_override("font_color", text_on(tag_color(follow)))


func bar_button(text: String, tip: String) -> Button:
	var b := Button.new()
	b.text = text
	b.tooltip_text = tip
	b.toggle_mode = true                          # the pressed look marks the current view / speed
	b.focus_mode = FOCUS_NONE
	return b


func set_speed(v: int) -> void:
	if v > 0:
		last_speed = v
	if link != null:
		link.send({"cmd": "speed", "value": v})


func step_speed(dir: int) -> void:
	"""- / + keys: the next slower / faster button speed. Slower stops at 5x (Space pauses); + from a pause resumes."""
	if link == null or link.msg.is_empty():
		return
	var cur := int(link.msg.get("speed", 30))
	if cur == 0:
		set_speed(last_speed if dir > 0 else 0)
		return
	var i := SPEEDS.find(cur)
	set_speed(SPEEDS[clampi((3 if i < 0 else i) + dir, 1, SPEEDS.size() - 1)])


func toggle_pause() -> void:
	if link != null and not link.msg.is_empty():
		set_speed(last_speed if int(link.msg.get("speed", 30)) == 0 else 0)


func toggle_help() -> void:
	help_pinned = not help_pinned


# ------------------------------------------------------------------------------------------- log
func wanted(e: Dictionary, follow: String) -> bool:
	return e["kind"] == "instr" if follow == "" else e["fid"] == follow


func tag_color(fid: String) -> Color:
	if fid == "":
		return Color(0.45, 0.5, 0.56)
	var liv: Array = link.ac_script.LIVERIES
	return liv[posmod(hash(fid), liv.size())][2]          # same colour as the aircraft's winglets and tail


static func text_on(c: Color) -> Color:
	return Color(0.06, 0.07, 0.08) if c.get_luminance() > 0.55 else Color.WHITE


func tag_box(fid: String, alpha: float, radius: int) -> StyleBoxFlat:
	var s := box(alpha, radius, tag_color(fid))
	s.set_content_margin_all(3)
	s.content_margin_left = 7
	s.content_margin_right = 7
	return s


func add_row(e: Dictionary) -> void:
	var at_end := log_scroll.scroll_vertical >= log_scroll.get_v_scroll_bar().max_value - log_scroll.size.y - 4
	var row := PanelContainer.new()
	var rb := box(0.06, 6, Color.WHITE)
	rb.set_content_margin_all(6)
	row.add_theme_stylebox_override("panel", rb)
	var h := HBoxContainer.new()
	h.add_theme_constant_override("separation", 8)
	row.add_child(h)
	var fid: String = e.get("fid", "")
	var tag := Label.new()
	tag.text = fid if fid != "" else "ATC"
	tag.add_theme_stylebox_override("normal", tag_box(fid, 0.95, 4))
	tag.add_theme_color_override("font_color", text_on(tag_color(fid)))
	tag.add_theme_font_size_override("font_size", 12)
	tag.size_flags_vertical = SIZE_SHRINK_CENTER
	h.add_child(tag)
	var tm := Label.new()
	tm.text = String(e.get("at", ""))
	tm.add_theme_color_override("font_color", MUTED)
	tm.add_theme_font_size_override("font_size", 12)
	tm.size_flags_vertical = SIZE_SHRINK_CENTER
	h.add_child(tm)
	var tx := Label.new()
	tx.text = e["text"]
	tx.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	tx.size_flags_horizontal = SIZE_EXPAND_FILL
	if e["kind"] == "event":
		tx.add_theme_color_override("font_color", LEVEL.get(e.get("level", "info"), INK))
	h.add_child(tx)
	log_box.add_child(row)
	if log_box.get_child_count() > 150:
		log_box.get_child(0).queue_free()
	if at_end:                                   # keep showing the newest line, unless the user scrolled up
		await get_tree().process_frame
		log_scroll.scroll_vertical = int(log_scroll.get_v_scroll_bar().max_value)


# ------------------------------------------------------------------------------------------- buttons
func press(kind: String) -> void:
	match kind:
		"vehicle", "debris":
			link.send({"cmd": kind})
		"create":
			open_dialog("Create an arrival", "Create", [
				["weight", "Weight class", options(["M  (A320 / E175)", "H  (B777)"])],
				["bearing", "Entry bearing (deg)", spin(0, 359, 90)],
				["fuel", "Fuel on entry (min)", spin(25, 180, 75)],
				["emergency", "Emergency", options(EMERGENCIES)]])
		"update":
			var ids: Array = link.msg.get("airborne", [])
			if ids.is_empty():
				return
			var fuel := spin(0, 180, 0)
			fuel.tooltip_text = "0 = keep the current fuel"
			open_dialog("Update a flight", "Apply", [
				["id", "Flight", options(ids)],
				["fuel", "Set fuel to (min, 0 = keep)", fuel],
				["emergency", "Emergency", options(EMERGENCIES)]])


func options(items: Array) -> OptionButton:
	var o := OptionButton.new()
	for it in items:
		o.add_item(String(it))
	return o


func spin(lo: float, hi: float, v: float) -> SpinBox:
	var s := SpinBox.new()
	s.min_value = lo
	s.max_value = hi
	s.value = v
	return s


func open_dialog(title: String, ok: String, fields: Array) -> void:
	close_dialog()
	dialog = PanelContainer.new()
	dialog.add_theme_stylebox_override("panel", box(0.9, 8))
	var v := VBoxContainer.new()
	v.add_theme_constant_override("separation", 8)
	dialog.add_child(v)
	var t := Label.new()
	t.text = title
	t.add_theme_font_size_override("font_size", 17)
	v.add_child(t)
	var g := GridContainer.new()
	g.columns = 2
	g.add_theme_constant_override("h_separation", 14)
	v.add_child(g)
	dlg = {"_kind": ok}
	for f in fields:
		var l := Label.new()
		l.text = f[1]
		l.add_theme_color_override("font_color", MUTED)
		g.add_child(l)
		f[2].custom_minimum_size.x = 170
		g.add_child(f[2])
		dlg[f[0]] = f[2]
	var h := HBoxContainer.new()
	h.alignment = BoxContainer.ALIGNMENT_END
	v.add_child(h)
	for b in [["Cancel", close_dialog], [ok, submit]]:
		var btn := Button.new()
		btn.text = b[0]
		btn.custom_minimum_size.x = 90
		btn.pressed.connect(b[1])
		h.add_child(btn)
	add_child(dialog)


func close_dialog() -> void:
	if dialog != null:
		dialog.queue_free()
		dialog = null
		get_viewport().gui_release_focus()


func submit() -> void:
	var em: String = EMERGENCIES[dlg["emergency"].selected]
	em = "" if em == "none" else em
	if dlg["_kind"] == "Create":
		link.send({"cmd": "create", "weight": ["M", "H"][dlg["weight"].selected], "bearing": dlg["bearing"].value,
				   "fuel": dlg["fuel"].value, "emergency": em})
	else:
		var o: OptionButton = dlg["id"]
		var d := {"cmd": "update", "id": o.get_item_text(o.selected), "emergency": em}
		if dlg["fuel"].value > 0:
			d["fuel"] = dlg["fuel"].value
		link.send(d)
	close_dialog()

