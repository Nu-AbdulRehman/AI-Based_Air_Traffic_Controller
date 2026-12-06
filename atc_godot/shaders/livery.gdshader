// Aircraft paint: white body, coloured cheat line and belly, passenger and cockpit windows.
// Uses the vertex position in the aircraft's own frame: x = right, y = up, z = aft (nose at z = 0).
shader_type spatial;

uniform vec3 body : source_color = vec3(0.93, 0.94, 0.95);
uniform vec3 stripe : source_color = vec3(0.1, 0.2, 0.5);
uniform vec3 belly : source_color = vec3(0.72, 0.74, 0.77);
uniform float radius = 2.0;          // fuselage radius
uniform float win_y = 0.32;          // window centre height / radius
uniform float win_z0 = 6.0;          // first and last window (m from the nose)
uniform float win_z1 = 30.0;
uniform float win_pitch = 0.53;
uniform float cockpit_z = 2.2;
uniform float stripe_on = 1.0;
uniform float wetness = 0.0;
varying vec3 lp;

void vertex() { lp = VERTEX; }

float band(float x, float a, float b) { float w = fwidth(x); return smoothstep(a - w, a + w, x) * (1.0 - smoothstep(b - w, b + w, x)); }

void fragment() {
	float yr = lp.y / radius;
	vec3 col = body;
	col = mix(col, belly, smoothstep(-0.45, -0.55, yr));
	col = mix(col, stripe, stripe_on * band(yr, -0.12, 0.0) * step(win_z0 - 2.0, lp.z));
	// passenger windows
	float fz = fract((lp.z - win_z0) / win_pitch);
	float win = band(yr, win_y - 0.07, win_y + 0.07) * band(fz, 0.3, 0.7) * band(lp.z, win_z0, win_z1);
	// cockpit windows: a dark band wrapping the nose
	float ck = band(lp.z, cockpit_z - 0.7, cockpit_z + 0.6) * band(yr, 0.18, 0.42);
	float glass = max(win, ck);
	col = mix(col, vec3(0.03, 0.04, 0.05), glass);
	ALBEDO = col;
	METALLIC = 0.0;
	ROUGHNESS = mix(mix(0.32, 0.05, glass), 0.06, wetness);
	SPECULAR = 0.5 + 0.3 * glass;
}
