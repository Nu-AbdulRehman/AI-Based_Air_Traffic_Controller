// Runway surface with FAA precision-runway markings drawn procedurally (AC 150/5340-1).
// UV.x = metres along the runway from end A (west), UV.y = metres across (0 = centre line).
shader_type spatial;

uniform float length_m = 2743.0;
uniform float width_m = 45.72;
uniform sampler2D albedo_tex : source_color, filter_linear_mipmap, repeat_enable;
uniform sampler2D normal_tex : hint_normal, filter_linear_mipmap, repeat_enable;
uniform sampler2D rough_tex : hint_default_white, filter_linear_mipmap, repeat_enable;
uniform float tex_size_m = 4.0;
uniform float wetness : hint_range(0.0, 1.0) = 0.0;
uniform float night : hint_range(0.0, 1.0) = 0.0;

float box(vec2 p, vec2 lo, vec2 hi) {
	vec2 w = fwidth(p) * 0.75;
	vec2 a = smoothstep(lo - w, lo + w, p) * (1.0 - smoothstep(hi - w, hi + w, p));
	return a.x * a.y;
}

// markings for one runway end; x = metres from that end's threshold, y = metres from centre line
float end_marks(float x, float y) {
	float ay = abs(y);
	float m = 0.0;
	// threshold bars: 12 stripes (6 each side), 1.75 m wide, 45.7 m long, starting 6 m in
	for (int i = 0; i < 6; i++) {
		float lo = 1.75 + float(i) * 3.5;
		m = max(m, box(vec2(x, ay), vec2(6.0, lo), vec2(51.7, lo + 1.75)));
	}
	// touchdown zone and aiming point (distances from threshold, metres)
	m = max(m, box(vec2(x, ay), vec2(152.4, 5.5), vec2(175.3, 5.5 + 1.8)));      // 500 ft: 3 stripes
	m = max(m, box(vec2(x, ay), vec2(152.4, 8.8), vec2(175.3, 8.8 + 1.8)));
	m = max(m, box(vec2(x, ay), vec2(152.4, 12.1), vec2(175.3, 12.1 + 1.8)));
	m = max(m, box(vec2(x, ay), vec2(304.8, 11.0), vec2(350.5, 20.1)));         // 1000 ft aiming point
	for (int k = 0; k < 4; k++) {                                              // 1500..3000 ft
		float s = 457.2 + float(k) * 152.4;
		m = max(m, box(vec2(x, ay), vec2(s, 5.5), vec2(s + 22.9, 7.3)));
		if (k < 2) { m = max(m, box(vec2(x, ay), vec2(s, 8.8), vec2(s + 22.9, 10.6))); }
	}
	return m;
}

void fragment() {
	vec2 p = UV;
	float x = p.x, y = p.y;
	float hw = width_m * 0.5;
	vec2 tuv = vec2(x, y) / tex_size_m;
	vec3 base = texture(albedo_tex, tuv).rgb * vec3(0.95, 0.95, 0.97);
	// tyre rubber in both touchdown zones
	float n = texture(albedo_tex, tuv * 0.07).r;
	float tz = (smoothstep(150.0, 350.0, x) * (1.0 - smoothstep(600.0, 1000.0, x)))
			 + (smoothstep(150.0, 350.0, length_m - x) * (1.0 - smoothstep(600.0, 1000.0, length_m - x)));
	float lane = 1.0 - smoothstep(4.0, 9.0, abs(y));
	base *= 1.0 - 0.55 * tz * lane * (0.6 + 0.4 * n);

	float m = 0.0;
	m = max(m, box(vec2(x, abs(y)), vec2(0.0, hw - 1.5), vec2(length_m, hw - 0.6)));     // edge stripes
	float cx = mod(x - 100.0, 61.0);                                                      // centre line 36.6 m dash, 24.4 m gap
	if (x > 100.0 && x < length_m - 100.0) { m = max(m, box(vec2(cx, y), vec2(0.0, -0.45), vec2(36.6, 0.45))); }
	m = max(m, end_marks(x, y));                       // end A
	m = max(m, end_marks(length_m - x, -y));           // end B
	float wear = 0.75 + 0.25 * texture(albedo_tex, tuv * 3.0).r;
	vec3 col = mix(base, vec3(0.92) * wear, m);
	float rough = texture(rough_tex, tuv).r;
	ALBEDO = col * (1.0 - 0.35 * wetness);
	ROUGHNESS = mix(mix(rough, 0.55, m), 0.08, wetness);
	SPECULAR = mix(0.5, 0.06, night) + 0.4 * wetness;      // no bright sky to reflect after dark
	NORMAL_MAP = texture(normal_tex, tuv).rgb;
	NORMAL_MAP_DEPTH = 1.0 - 0.8 * wetness;
}
