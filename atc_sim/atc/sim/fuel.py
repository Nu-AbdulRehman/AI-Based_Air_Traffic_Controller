"""Fuel model (13 section 4.2.1). Unit: minutes of endurance at nominal burn.

Everything about speed ramps lives here so the tick walker and the planner
(eta_now / fuel_to_threshold) use identical maths.
"""
import math

_PTS = [(170.0, 0.85), (220.0, 1.0), (250.0, 1.15)]


def set_points(pts):
    global _PTS
    _PTS = [(float(a), float(b)) for a, b in pts]


def factor(v):
    """Burn factor at speed v kt: linear between the points, clipped outside."""
    p = _PTS
    if v <= p[0][0]:
        return p[0][1]
    if v >= p[-1][0]:
        return p[-1][1]
    for (v0, f0), (v1, f1) in zip(p, p[1:]):
        if v <= v1:
            return f0 + (f1 - f0) * (v - v0) / (v1 - v0)
    return p[-1][1]


def G(v):
    """Integral of factor(u) du from the first point up to v (units: kt x factor)."""
    p = _PTS
    v0 = p[0][0]
    if v <= v0:
        return p[0][1] * (v - v0)
    total = 0.0
    for (a, fa), (b, fb) in zip(p, p[1:]):
        if v <= a:
            break
        hi = min(v, b)
        fhi = fa + (fb - fa) * (hi - a) / (b - a)
        total += (fa + fhi) / 2 * (hi - a)
    if v > p[-1][0]:
        total += p[-1][1] * (v - p[-1][0])
    return total


def ramp_fuel_s(v0, v1, accel=1.0):
    """Factor-seconds burned while the speed goes v0 -> v1 at `accel` kt/s."""
    return abs(G(v1) - G(v0)) / accel


def cover(v0, vt, t, accel=1.0):
    """Fly t seconds from speed v0 toward target vt.
    Returns (distance_nm, factor_seconds, v_end)."""
    dv = vt - v0
    t_r = abs(dv) / accel
    if t_r <= 1e-12:
        return v0 * t / 3600.0, factor(v0) * t, v0
    if t <= t_r:
        v1 = v0 + math.copysign(accel * t, dv)
        return (v0 + v1) / 2 * t / 3600.0, ramp_fuel_s(v0, v1, accel), v1
    d = (v0 + vt) / 2 * t_r / 3600.0 + vt * (t - t_r) / 3600.0
    return d, ramp_fuel_s(v0, vt, accel) + factor(vt) * (t - t_r), vt


def time_to_cover(v0, vt, dist_nm, accel=1.0):
    """Seconds needed to fly dist_nm starting at v0 with target vt."""
    if dist_nm <= 0:
        return 0.0
    dv = vt - v0
    t_r = abs(dv) / accel
    d_r = (v0 + vt) / 2 * t_r / 3600.0
    if t_r <= 1e-12 or dist_nm >= d_r:
        return t_r + (dist_nm - d_r) * 3600.0 / vt if t_r > 1e-12 else dist_nm * 3600.0 / v0
    # still inside the ramp: dist = (v0 t + s a t^2 / 2) / 3600 with s = sign(dv)
    s = math.copysign(1.0, dv)
    a = s * accel / 2.0
    b = v0
    c = -dist_nm * 3600.0
    disc = b * b - 4 * a * c
    return (-b + math.sqrt(max(disc, 0.0))) / (2 * a)
