// Cloud deck at the METAR cloud base: a big flat layer seen from below, coverage from the METAR sky condition.
// Colours come from weather.gd (lit by sun / twilight / night), so it needs no scene lights.
shader_type spatial;
render_mode unshaded, cull_disabled, blend_mix, depth_draw_never;

uniform sampler2D noise : filter_linear_mipmap, repeat_enable;
uniform float cover : hint_range(0.0, 1.0) = 0.5;
uniform vec3 lit_col : source_color = vec3(0.95, 0.95, 0.97);    // sunlit edges
uniform vec3 base_col : source_color = vec3(0.55, 0.58, 0.63);   // shaded undersides
uniform vec3 horizon_col : source_color = vec3(0.7, 0.75, 0.8);  // the haze colour the deck fades into far away
uniform float flash = 0.0;                                       // lightning
uniform vec2 wind = vec2(4.0, 0.0);                              // m/s
uniform float scale_m = 5000.0;
varying vec3 wpos;

void vertex() { wpos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz; }

void fragment() {
	vec2 p = (wpos.xz - wind * TIME) / scale_m;
	float n = texture(noise, p).r * 0.65 + texture(noise, p * 3.1 + 0.37).r * 0.25 + texture(noise, p * 9.7).r * 0.1;
	float edge = 1.0 - cover;
	float dens = smoothstep(edge - 0.08, edge + 0.22, n);
	dens = mix(dens, 1.0, smoothstep(0.85, 1.0, cover));            // overcast: a solid deck
	float thick = smoothstep(edge, edge + 0.45, n) + cover * 0.4;   // thick parts are darker underneath
	vec3 col = mix(lit_col, base_col, clamp(thick, 0.0, 1.0));
	float dist = length(wpos.xz - CAMERA_POSITION_WORLD.xz);
	float far = smoothstep(6000.0, 28000.0, dist);                   // fade into the horizon haze
	col = mix(col, horizon_col, far * 0.8);
	col += vec3(0.75, 0.78, 1.0) * flash * dens;
	ALBEDO = col;
	ALPHA = dens * (1.0 - far * far * 0.6);
}
