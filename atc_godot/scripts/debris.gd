# Runway debris (FOD): Poly Haven CC0 scans (assets/debris, fetched by atc_sim/scripts/fetch_godot_assets.py)
# plus procedural pieces that need no model: torn metal panel, traffic cone, dead bird.
#   var d = preload("res://scripts/debris.gd").make("old_tyre", rng)   # Node3D, resting on y = 0
extends RefCounted

const SCANNED := {   # name -> scale (some scans are not to real size)
	"old_tyre": 1.0, "rusted_wheel_rim_01": 1.0, "vintage_suitcase": 0.45, "metal_toolbox": 1.0, "metal_tool_chest": 1.0,
	"metal_jerrycan": 1.0, "wooden_crate_01": 1.0, "cardboard_box_01": 1.0, "trashbag": 1.0, "cement_bag": 1.0,
	"Barrel_01": 1.0, "rock_07": 1.6,
}
const PROCEDURAL := ["metal_panel", "traffic_cone", "bird"]

const SURFACE_Y := 0.08                     # runway mesh height (airport.gd build_runway)
static var _cache := {}


static func names() -> Array:
	return SCANNED.keys() + PROCEDURAL


static func make(name: String, rng: RandomNumberGenerator) -> Node3D:
	var n: Node3D
	if SCANNED.has(name):
		if not _cache.has(name):
			_cache[name] = load("res://assets/debris/%s/%s_1k.gltf" % [name, name])
		n = (_cache[name] as PackedScene).instantiate()
		n.scale = Vector3.ONE * SCANNED[name]
		if name in ["old_tyre", "rusted_wheel_rim_01"] and rng.randf() < 0.8:
			n.rotation.x = PI / 2                         # usually lying flat
	elif name == "metal_panel":
		n = metal_panel(rng)
	elif name == "traffic_cone":
		n = cone()
	else:
		n = bird(rng)
	var holder := Node3D.new()
	holder.name = name
	holder.add_child(n)
	n.position.y = SURFACE_Y - lowest(n, Transform3D.IDENTITY)   # rest on the runway, whatever the scan's origin
	return holder


static func lowest(node: Node, parent_xf: Transform3D) -> float:
	"""Lowest y of all meshes under `node`, in the holder's frame."""
	var xf := parent_xf * (node as Node3D).transform if node is Node3D else parent_xf
	var lo := INF
	if node is MeshInstance3D:
		var mesh: Mesh = (node as MeshInstance3D).mesh
		for i in mesh.get_surface_count():
			for v in mesh.surface_get_arrays(i)[Mesh.ARRAY_VERTEX]:
				lo = minf(lo, (xf * v).y)
	for c in node.get_children():
		lo = minf(lo, lowest(c, xf))
	return lo


static func metal_panel(rng: RandomNumberGenerator) -> Node3D:
	"""A bent, torn aluminium skin panel (about 1.2 x 0.6 m)."""
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var nx := 8; var nz := 5
	var w := rng.randf_range(0.8, 1.5); var d := rng.randf_range(0.4, 0.8)
	var bend := rng.randf_range(0.05, 0.25)
	var pts := []
	for i in nx + 1:
		var row := []
		for j in nz + 1:
			var x := w * (float(i) / nx - 0.5)
			var z := d * (float(j) / nz - 0.5)
			var torn := rng.randf_range(-0.04, 0.04) if (i == 0 or i == nx or j == 0 or j == nz) else 0.0
			row.append(Vector3(x + torn, 0.02 + bend * pow(x / w * 2.0, 2) + rng.randf_range(0, 0.015), z + torn))
		pts.append(row)
	for i in nx:
		for j in nz:
			for v in [pts[i][j], pts[i + 1][j], pts[i + 1][j + 1], pts[i][j], pts[i + 1][j + 1], pts[i][j + 1]]:
				st.add_vertex(v)
	st.generate_normals()
	var mi := MeshInstance3D.new()
	mi.mesh = st.commit()
	var m := StandardMaterial3D.new()
	m.albedo_color = Color(0.78, 0.8, 0.83) if rng.randf() < 0.6 else Color(0.92, 0.93, 0.94)
	m.metallic = 0.85
	m.roughness = 0.35
	m.cull_mode = BaseMaterial3D.CULL_DISABLED
	mi.material_override = m
	return mi


static func cone() -> Node3D:
	"""FAA-style orange traffic cone, 0.7 m, with two white reflective bands."""
	var root := Node3D.new()
	var base := MeshInstance3D.new()
	var bm := BoxMesh.new()
	bm.size = Vector3(0.38, 0.03, 0.38)
	base.mesh = bm
	base.position.y = 0.015
	var orange := StandardMaterial3D.new()
	orange.albedo_color = Color(1.0, 0.33, 0.02)
	orange.roughness = 0.5
	base.material_override = orange
	root.add_child(base)
	var bands := [[0.03, 0.3, orange], [0.3, 0.4, null], [0.4, 0.5, orange], [0.5, 0.58, null], [0.58, 0.7, orange]]
	for b in bands:
		var c := MeshInstance3D.new()
		var cm := CylinderMesh.new()
		cm.bottom_radius = lerpf(0.15, 0.03, b[0] / 0.7)
		cm.top_radius = lerpf(0.15, 0.03, b[1] / 0.7)
		cm.height = b[1] - b[0]
		c.mesh = cm
		c.position.y = (b[0] + b[1]) / 2
		if b[2] == null:
			var wm := StandardMaterial3D.new()
			wm.albedo_color = Color(0.95, 0.95, 0.95)
			wm.roughness = 0.2
			c.material_override = wm
		else:
			c.material_override = b[2]
		root.add_child(c)
	return root


static func bird(rng: RandomNumberGenerator) -> Node3D:
	"""A dead gull / goose lying on its side: body, head and one spread wing."""
	var root := Node3D.new()
	var s := rng.randf_range(0.7, 1.4)
	var feather := StandardMaterial3D.new()
	feather.albedo_color = [Color(0.85, 0.85, 0.82), Color(0.35, 0.3, 0.25), Color(0.55, 0.55, 0.55)][rng.randi() % 3]
	feather.roughness = 0.9
	var body := MeshInstance3D.new()
	var bm := SphereMesh.new()
	bm.radius = 0.12 * s; bm.height = 0.42 * s
	body.mesh = bm
	body.rotation_degrees = Vector3(90, 0, 0)
	body.position.y = 0.09 * s
	body.material_override = feather
	root.add_child(body)
	var head := MeshInstance3D.new()
	var hm := SphereMesh.new()
	hm.radius = 0.05 * s; hm.height = 0.1 * s
	head.mesh = hm
	head.position = Vector3(0, 0.05 * s, -0.27 * s)
	head.material_override = feather
	root.add_child(head)
	var wing := MeshInstance3D.new()
	var wm := BoxMesh.new()
	wm.size = Vector3(0.55 * s, 0.015, 0.18 * s)
	wing.mesh = wm
	wing.position = Vector3(0.3 * s, 0.02, 0.02)
	wing.rotation_degrees = Vector3(0, rng.randf_range(-25, 25), rng.randf_range(-8, 8))
	wing.material_override = feather
	root.add_child(wing)
	return root
