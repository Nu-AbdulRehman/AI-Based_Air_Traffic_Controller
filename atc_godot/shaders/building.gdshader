// Building walls: facade with window bands; random windows lit at night. Roofs (flat faces) stay plain.
shader_type spatial;
uniform vec3 wall_color : source_color = vec3(0.75, 0.74, 0.72);
uniform vec3 glass_color : source_color = vec3(0.16, 0.22, 0.28);
uniform float floor_h = 4.0;
uniform float bay_w = 2.5;
uniform float glazing : hint_range(0.0, 1.0) = 0.45;    // window height as a share of a floor
uniform float night = 0.0;
varying vec3 wpos;
varying vec3 wnrm;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }

void vertex() {
	wpos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	wnrm = normalize((MODEL_MATRIX * vec4(NORMAL, 0.0)).xyz);
}

void fragment() {
	float wall = 1.0 - step(0.5, abs(wnrm.y));
	float u = abs(wnrm.x) > abs(wnrm.z) ? wpos.z : wpos.x;
	vec2 cell = vec2(floor(u / bay_w), floor(wpos.y / floor_h));
	vec2 f = vec2(fract(u / bay_w), fract(wpos.y / floor_h));
	float win = step(0.08, f.x) * step(f.x, 0.92) * step(0.3, f.y) * step(f.y, 0.3 + glazing) * step(1.5, wpos.y) * wall;
	float detail = clamp(1.6 - 5.0 * max(fwidth(u / bay_w), fwidth(wpos.y / floor_h)), 0.0, 1.0);   // far away: average, no shimmer
	win = mix(0.84 * glazing * wall, win, detail);
	vec3 col = mix(wall_color, glass_color, win);
	ALBEDO = col;
	ROUGHNESS = mix(0.85, 0.08, win);
	METALLIC = mix(0.0, 0.3, win);
	float lit = mix(0.55, step(0.45, hash(cell + floor(wpos.xz / 97.0))), detail);
	EMISSION = win * lit * night * vec3(1.0, 0.82, 0.55) * mix(0.5, 2.5, detail);
}
