# Sun, moon, stars and day / night light for ATL at a given local date and time.
# Sun: NOAA solar position equations. Moon: low-precision almanac formula (about 1 degree), enough for lighting.
extends Node3D

const LAT := 33.6367
const LON := -84.4281
var TZ := -5.0                            # EST; EDT (-4) between the 2024 DST dates, see apply()

var env: Environment
var sun: DirectionalLight3D               # lights the scene (off below the horizon)
var sun_sky: DirectionalLight3D           # drives the physical sky only (twilight glow)
var moon: DirectionalLight3D
var airport: Node                          # has set_night(level)
var weather: Node                          # weather.gd: on_light() after each update
var cover := 0.0                           # cloud cover 0..1, dims direct sun
var year := 2024
var month := 12
var day := 15
var hour := 12.0                           # local standard time, hours
var sun_alt := 0.0
var moon_alt := 0.0
var moon_illum := 0.0
var stars: ImageTexture


func setup(environment: Environment, airport_node: Node) -> void:
	env = environment
	airport = airport_node
	sun = DirectionalLight3D.new()
	sun.shadow_enabled = true
	sun.directional_shadow_max_distance = 1500.0
	sun.sky_mode = DirectionalLight3D.SKY_MODE_LIGHT_ONLY
	add_child(sun)
	sun_sky = DirectionalLight3D.new()
	sun_sky.sky_mode = DirectionalLight3D.SKY_MODE_SKY_ONLY
	add_child(sun_sky)
	moon = DirectionalLight3D.new()
	moon.light_color = Color(0.65, 0.75, 1.0)
	moon.shadow_enabled = true
	moon.directional_shadow_max_distance = 800.0
	moon.sky_mode = DirectionalLight3D.SKY_MODE_LIGHT_ONLY
	add_child(moon)
	var sm := PhysicalSkyMaterial.new()
	stars = star_map()
	sm.turbidity = 8.0
	sm.ground_color = Color(0.25, 0.3, 0.22)
	sm.energy_multiplier = 1.0
	var sky := Sky.new()
	sky.sky_material = sm
	env.background_mode = Environment.BG_SKY
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	apply()


func set_time(h: float) -> void:
	hour = fposmod(h, 24.0)
	apply()


static func star_map() -> ImageTexture:
	var img := Image.create(2048, 1024, false, Image.FORMAT_RGB8)
	img.fill(Color(0.004, 0.006, 0.012))
	var rng := RandomNumberGenerator.new()
	rng.seed = 7
	for i in 4000:
		var b := pow(rng.randf(), 6.0)
		var c := Color(0.75 + 0.25 * rng.randf(), 0.8 + 0.2 * rng.randf(), 1.0) * (0.25 + 0.75 * b)
		img.set_pixel(rng.randi_range(0, 2047), rng.randi_range(0, 1023), c)
	return ImageTexture.create_from_image(img)


func day_of_year() -> int:
	return Time.get_unix_time_from_datetime_dict({"year": year, "month": month, "day": day}) / 86400 \
		- Time.get_unix_time_from_datetime_dict({"year": year, "month": 1, "day": 1}) / 86400 + 1


func days_since_j2000() -> float:
	var unix := float(Time.get_unix_time_from_datetime_dict({"year": year, "month": month, "day": day})) + (hour - TZ) * 3600.0
	return (unix - 946728000.0) / 86400.0    # 2000-01-01 12:00 UTC


static func alt_az(lat: float, decl: float, ha: float) -> Vector2:
	"""radians in, (altitude, azimuth from north clockwise) in radians out"""
	var alt := asin(sin(lat) * sin(decl) + cos(lat) * cos(decl) * cos(ha))
	var az := atan2(sin(ha), cos(ha) * sin(lat) - tan(decl) * cos(lat)) + PI
	return Vector2(alt, az)


static func dir_from(altaz: Vector2) -> Vector3:
	var alt := altaz.x; var az := altaz.y
	return Vector3(sin(az) * cos(alt), sin(alt), -cos(az) * cos(alt))   # x east, y up, z = -north


func sun_altaz() -> Vector2:
	var g := TAU / 365.0 * (day_of_year() - 1 + (hour - 12.0) / 24.0)
	var eqt := 229.18 * (0.000075 + 0.001868 * cos(g) - 0.032077 * sin(g) - 0.014615 * cos(2 * g) - 0.040849 * sin(2 * g))
	var decl := 0.006918 - 0.399912 * cos(g) + 0.070257 * sin(g) - 0.006758 * cos(2 * g) + 0.000907 * sin(2 * g) \
		- 0.002697 * cos(3 * g) + 0.00148 * sin(3 * g)
	var tst := hour * 60.0 + eqt + 4.0 * LON - 60.0 * TZ
	var ha := deg_to_rad(tst / 4.0 - 180.0)
	return alt_az(deg_to_rad(LAT), decl, ha)


func moon_altaz() -> Vector2:
	var d := days_since_j2000()
	var L := deg_to_rad(218.316 + 13.176396 * d)
	var M := deg_to_rad(134.963 + 13.064993 * d)
	var F := deg_to_rad(93.272 + 13.229350 * d)
	var lon := L + deg_to_rad(6.289) * sin(M)
	var lat := deg_to_rad(5.128) * sin(F)
	var eps := deg_to_rad(23.439)
	var ra := atan2(sin(lon) * cos(eps) - tan(lat) * sin(eps), cos(lon))
	var decl := asin(sin(lat) * cos(eps) + cos(lat) * sin(eps) * sin(lon))
	var lst := deg_to_rad(fposmod(280.46061837 + 360.98564736629 * d + LON, 360.0))
	# phase from the sun's ecliptic longitude
	var g := deg_to_rad(357.528 + 0.9856003 * d)
	var ls := deg_to_rad(280.46 + 0.9856474 * d) + deg_to_rad(1.915) * sin(g) + deg_to_rad(0.02) * sin(2 * g)
	moon_illum = (1.0 - cos(lon - ls) * cos(lat)) * 0.5
	return alt_az(deg_to_rad(LAT), decl, lst - ra)


func gloom() -> float:
	"""0..1: how much the weather calls for the airfield lights by day (low visibility, rain / snow / storms, fog,
	overcast)."""
	if weather == null:
		return 0.0
	var st: Dictionary = weather.state
	var wx := String(st.get("wx", ""))
	var g := smoothstep(8000.0, 3000.0, float(st.get("vis_m", 16000)))
	for k in ["RA", "DZ", "SN", "TS", "FG", "BR", "GR"]:
		if wx.contains(k):
			g = maxf(g, 1.0)
	return maxf(g, smoothstep(0.75, 1.0, cover))


func apply() -> void:
	var md_ := month * 100 + day
	TZ = -4.0 if md_ >= 310 and md_ < 1103 else -5.0       # US DST 2024: 10 Mar .. 3 Nov (METAR times are local clock)
	var s := sun_altaz()
	var m := moon_altaz()
	sun_alt = rad_to_deg(s.x)
	moon_alt = rad_to_deg(m.x)
	var sd := dir_from(s)
	var md := dir_from(m)
	sun.basis = Basis.looking_at(-sd, Vector3.UP if absf(sd.y) < 0.99 else Vector3.FORWARD)
	sun_sky.basis = sun.basis
	sun_sky.light_energy = smoothstep(-14.0, 2.0, sun_alt)          # sky keeps a glow through civil / nautical twilight
	moon.basis = Basis.looking_at(-md, Vector3.UP if absf(md.y) < 0.99 else Vector3.FORWARD)
	var day_k := smoothstep(-4.0, 8.0, sun_alt)
	sun.light_energy = 1.6 * smoothstep(-0.5, 8.0, sun_alt) * (1.0 - 0.85 * cover * cover)
	sun.light_color = Color(1.0, 0.55, 0.3).lerp(Color(1.0, 0.97, 0.92), smoothstep(0.0, 25.0, sun_alt))
	sun.visible = sun_alt > -0.5
	moon.light_energy = 0.12 * moon_illum * smoothstep(-2.0, 10.0, moon_alt) * (1.0 - day_k)
	moon.visible = moon_alt > -2.0 and day_k < 0.99
	var night := 1.0 - smoothstep(-6.0, 4.0, sun_alt)
	# sky light: physical sky in daytime; blue twilight fill and faint moonlight after sunset
	var twilight := smoothstep(-12.0, -1.0, sun_alt) * (1.0 - smoothstep(-1.0, 6.0, sun_alt))
	env.ambient_light_sky_contribution = lerpf(0.25, 1.0, smoothstep(-2.0, 8.0, sun_alt))
	env.ambient_light_color = Color(0.5, 0.56, 0.7).lerp(Color(0.62, 0.64, 0.67), cover)
	env.ambient_light_sky_contribution *= 1.0 - 0.7 * cover          # overcast light is grey, not sky blue
	env.reflected_light_source = Environment.REFLECTION_SOURCE_SKY if sun_alt > 3.0 else Environment.REFLECTION_SOURCE_DISABLED  # dark sky: no glossy sheen
	env.ambient_light_energy = lerpf(1.0, 0.12 + 0.25 * moon_illum * smoothstep(0.0, 20.0, moon_alt), night) + 0.6 * twilight
	# like a camera's auto exposure: open up in twilight, settle at night
	env.tonemap_exposure = lerpf(1.5, 1.3, night) + 1.6 * twilight
	env.fog_light_color = Color(0.03, 0.035, 0.05).lerp(Color(0.62, 0.68, 0.76), smoothstep(-10.0, 6.0, sun_alt))
	var sm: PhysicalSkyMaterial = env.sky.sky_material
	sm.night_sky = stars if sun_alt < -9.0 else null        # the physical sky adds the star map at all hours
	if airport != null:
		airport.set_night(night, maxf(night, gloom()))
	if weather != null:
		weather.on_light()


func clock_text() -> String:
	var hh := int(hour)
	var mm := int(round((hour - hh) * 60.0)) % 60
	return "%04d-%02d-%02d %02d:%02d %s  sun %.1f°  moon %.1f° (%d%% lit)" % [year, month, day, hh, mm, "EDT" if TZ > -4.5 else "EST", sun_alt, moon_alt, int(moon_illum * 100)]
