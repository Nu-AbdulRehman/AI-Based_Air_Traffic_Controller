// Airfield light bulbs: dull fixtures by day, bright (bloom) at night. Colour comes from the MultiMesh instance.
shader_type spatial;
render_mode unshaded, shadows_disabled;
uniform float night = 0.0;
void fragment() {
	ALBEDO = COLOR.rgb * mix(0.15, 6.0, night);
}
