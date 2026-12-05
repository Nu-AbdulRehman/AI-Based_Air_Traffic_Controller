// Terrain: heights from data/terrain.bin (R32F texture), grass near the airfield, darker forest floor
// where trees grow (treemask + the same noise the tree placer uses), dirt on steep slopes.
shader_type spatial;

uniform sampler2D height_tex : filter_linear, repeat_disable;
uniform sampler2D tree_mask : filter_linear, repeat_disable;
uniform sampler2D forest_noise : filter_linear, repeat_enable;
uniform sampler2D grass_tex : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D grass_nrm : hint_normal, filter_linear_mipmap, repeat_enable;
uniform sampler2D dirt_tex : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform float size_m = 24000.0;
uniform float texel_m = 23.4375;
uniform vec2 origin_en = vec2(-13400.0, -11700.0);   // south-west corner (e, n)
uniform float noise_scale_m = 2600.0;
uniform float forest_threshold = 0.47;
uniform float wetness : hint_range(0.0, 1.0) = 0.0;

varying vec3 wpos;
varying float slope;
varying vec2 tuv;

vec2 to_uv(vec3 world) {                 // world x = east, z = -north
	return vec2((world.x - origin_en.x) / size_m, (-world.z - origin_en.y) / size_m);
}

float h_at(vec2 uv) { return texture(height_tex, uv).r; }

void vertex() {
	vec3 w = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	vec2 uv = to_uv(w);
	float h = h_at(uv);
	VERTEX.y = h - 0.03;
	float d = texel_m / size_m;
	float hx = h_at(uv + vec2(d, 0.0)) - h_at(uv - vec2(d, 0.0));
	float hn = h_at(uv + vec2(0.0, d)) - h_at(uv - vec2(0.0, d));
	// gradient in world axes: +x east, +z south (north = -z)
	NORMAL = normalize(vec3(-hx, 2.0 * texel_m, hn));
	slope = 1.0 - NORMAL.y;
	tuv = uv;
	wpos = w;
}

void fragment() {
	vec2 g = wpos.xz / 5.0;
	vec3 grass = texture(grass_tex, g).rgb * vec3(0.55, 0.78, 0.42);
	float macro = texture(forest_noise, wpos.xz / 900.0).r;
	grass *= 0.8 + 0.4 * macro;
	vec3 floor_col = texture(dirt_tex, g * 0.8).rgb * vec3(0.8, 0.7, 0.55);       // winter forest floor: pine straw, dead leaves
	float m = texture(tree_mask, vec2(tuv.x, 1.0 - tuv.y)).r;
	float n = texture(forest_noise, wpos.xz * vec2(1.0, -1.0) / noise_scale_m).r;
	float forest = m * smoothstep(forest_threshold - 0.03, forest_threshold + 0.03, n);
	vec3 dirt = texture(dirt_tex, g).rgb * vec3(1.1, 0.62, 0.42);                   // Georgia red clay on steep banks
	vec3 col = mix(grass, floor_col, forest);
	col = mix(col, dirt, smoothstep(0.12, 0.3, slope));
	float far = smoothstep(1500.0, 6000.0, length(VERTEX));
	col = mix(col, mix(grass, vec3(0.07, 0.09, 0.05), forest), far * 0.6);   // distant forest reads as dark canopy
	ALBEDO = col * (1.0 - 0.3 * wetness);
	ROUGHNESS = mix(0.95, 0.35, wetness);
	NORMAL_MAP = texture(grass_nrm, g).rgb;
	NORMAL_MAP_DEPTH = 0.6;
}
