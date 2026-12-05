"""Shared logic of both 3D views (14 section 3, decision 6): the browser replay (web.py + replay.html) and the
desktop viewer (atc/viewer). Display constants, the distance warp, status tags, how events resolve a flight,
runway windows and the per-flight track that turns 1-5 s samples into smooth positions.

Frames: the sim frame is x east (runway from x = 0 to x = RUNWAY_LEN), y north, altitude in ft.
`warp` returns display coordinates (x, y, h) in "display NM", z-up; each renderer maps them to its own axes.
"""
import bisect
import json
import math

from . import meshes as M

# ------------------------------------------------------------------ display constants (one source of truth)
VIEW = dict(
    D0=1.6,            # NM from the runway drawn at true scale
    KC=1.3,            # log-compression strength beyond D0
    ZEX=1.6,           # altitude exaggeration
    RW_W=0.2,          # drawn runway width (NM)
    PRE=0.14,          # paved area before the threshold (NM)
    FADE_S=30.0,       # landed / diverted aircraft fade out over this many seconds
    CRASH_HIDE_S=120.0,
    NO_RES_HIDE_S=30.0,
    V0=140 / 3600,     # landing roll: touchdown speed (NM/s) ...
    DEC=0.0011,        # ... and deceleration (NM/s^2)
    TRAIL_S=150.0,
    FAF_NM=9.43, FAF_FT=3000,
)
RUNWAY_LEN = M.RUNWAY_LEN
SEG_NAMES = M.SEG_NAMES
FT_PER_NM = M.FT_PER_NM

END_TYPES = ("TOUCHDOWN", "DIVERT", "FUEL_EXHAUSTED", "FIRE_LOSS", "COLLISION", "OBSTRUCTION_LANDING")
CRASH_TYPES = END_TYPES[2:]
TICKER_TYPES = END_TYPES + ("GO_AROUND", "BLOCK_START", "BLOCK_END", "UNKNOWN_START", "UNKNOWN_END", "SPAWN")

STATUS_RGB = dict(normal=(211, 216, 222), landed=(70, 209, 125), divert=(139, 147, 156), crash=(255, 77, 77))


def _g(d):
    v = VIEW
    return d if d <= v["D0"] else v["D0"] + v["KC"] * math.log(1 + (d - v["D0"]) / v["KC"])


def warp(x, y, alt_ft=0.0):
    """Sim (x, y NM, alt ft) -> display (x, y, h). True scale near the runway, log-compressed further out."""
    px = min(max(x, 0.0), RUNWAY_LEN)
    dx = x - px
    d = math.hypot(dx, y)
    r = _g(d) / d if d > 1e-6 else 1.0
    return px + dx * r, y * r, alt_ft / FT_PER_NM * VIEW["ZEX"] * math.sqrt(r)


def tag(phase, emergency, fuel_state):
    """Status text for a label (text, not colour: colour is only crash / landed / diverted)."""
    if phase == "crashed":
        return "CRASH"
    parts = ["NORDO"] if emergency == "nordo" else []
    if fuel_state == "fuel_mayday" or emergency in ("engine_out", "fire"):
        parts.append("MAYDAY")
    elif emergency in ("medical", "hydraulic"):
        parts.append("PAN")
    elif fuel_state == "low_fuel":
        parts.append("MIN FUEL")
    return " ".join(parts)


def tag_kind(t):
    """'bad' (red), 'info' (blue-grey) or 'warn' (amber) for a status tag."""
    if "CRASH" in t or "MAYDAY" in t:
        return "bad"
    if "NORDO" in t and "PAN" not in t and "FUEL" not in t:
        return "info"
    return "warn"


# ------------------------------------------------------------------ events -> resolutions, windows, ticker
def as_dict(data):
    if isinstance(data, dict):
        return data
    return json.loads(data) if isinstance(data, str) and data.startswith("{") else {}


def resolutions(events):
    """events: iterable of (t, type, flight_id, data). Returns ({fid: (t, type)}, {fid: touchdown t}).
    The first end event resolves a flight, but a crash wins over an earlier TOUCHDOWN (a COLLISION is also
    logged for the leader that had already landed and was still on the runway)."""
    res, td = {}, {}
    for t, typ, fid, _ in events:
        if typ not in END_TYPES or not fid:
            continue
        if typ == "TOUCHDOWN":
            td.setdefault(fid, float(t))
        prev = res.get(fid)
        if prev is None or (prev[1] == "TOUCHDOWN" and typ in CRASH_TYPES):
            res[fid] = (float(t), typ)
    return res, td


def windows(events):
    """Runway closure windows: [segment index (-1 = whole runway unknown), t0, t1, kind, class]."""
    out, open_blocks = [], {}
    for t, typ, _, data in events:
        d = as_dict(data)
        if typ == "BLOCK_START":
            open_blocks.setdefault(d["segment"], []).append((float(t), d.get("cls", "")))
        elif typ == "BLOCK_END" and open_blocks.get(d.get("segment")):
            t0, cls = open_blocks[d["segment"]].pop(0)
            out.append([SEG_NAMES.index(d["segment"]), t0, float(t), "block", cls])
        elif typ == "UNKNOWN_START":
            out.append([-1, float(t), float(d.get("end", float(t) + 60)), "unknown", ""])
    for seg, lst in open_blocks.items():
        out += [[SEG_NAMES.index(seg), t0, 1e9, "block", cls] for t0, cls in lst]
    return out


def runway_status(wins, t):
    """(blocked class or None per segment, unknown?) at time t."""
    blocked, unknown = [None] * 4, False
    for s, a, b, kind, cls in wins:
        if a <= t < b:
            if kind == "block":
                blocked[s] = cls or "obstruction"
            else:
                unknown = True
    return blocked, unknown


def ticker_text(typ, fid, data):
    d, f = as_dict(data), fid or ""
    seg, cls = str(d.get("segment", "")).replace("_", " "), str(d.get("cls", "")).replace("_", " ")
    return {
        "TOUCHDOWN": f"{f} landed",
        "DIVERT": f"{f} diverted",
        "GO_AROUND": f"{f} go-around ({str(d.get('cause', '')).replace('_', ' ')})",
        "BLOCK_START": f"Runway {seg} blocked: {cls}",
        "BLOCK_END": f"Runway {seg} clear",
        "UNKNOWN_START": "Runway camera: status unknown",
        "UNKNOWN_END": "Runway camera: status back",
        "SPAWN": f"{f} entered the sector",
        "FUEL_EXHAUSTED": f"{f} CRASH: fuel exhausted",
        "FIRE_LOSS": f"{f} CRASH: fire",
        "COLLISION": f"{f} CRASH: collision",
        "OBSTRUCTION_LANDING": f"{f} CRASH: landed on an obstruction",
    }.get(typ, f"{typ} {f}")


def ticker_kind(typ):
    if typ in CRASH_TYPES:
        return "bad"
    return "warn" if typ in ("GO_AROUND", "BLOCK_START", "DIVERT", "UNKNOWN_START") else "ok"


# ------------------------------------------------------------------ one flight's track
class FlightTrack:
    """Samples of one flight (appended in time order, also while a live run grows) and the smooth state at
    any time t: display position, heading / pitch / bank, opacity, status colour, landing roll."""

    def __init__(self, fid, weight=""):
        self.fid, self.weight = fid, weight
        self.t, self.x, self.y, self.a, self.s, self.f = [], [], [], [], [], []
        self.phase, self.em, self.fs = [], [], []
        self.P, self.H, self.Pt, self.R, self.J, self.hold0 = [], [], [], [], [], []
        self.res = None          # (t, type)
        self.td = None           # touchdown time

    def __len__(self):
        return len(self.t)

    def append(self, t, x, y, alt, spd, fuel, phase, emergency, fuel_state):
        n = len(self.t)
        self.t.append(float(t)); self.x.append(float(x)); self.y.append(float(y)); self.a.append(float(alt))
        self.s.append(float(spd)); self.f.append(float(fuel))
        self.phase.append(phase); self.em.append(emergency); self.fs.append(fuel_state)
        self.P.append(warp(x, y, alt))
        self.H.append(0.0); self.Pt.append(0.0); self.R.append(0.0); self.J.append(False)
        self.hold0.append(None if phase != "holding" else (self.hold0[n - 1] if n and self.hold0[n - 1] is not None else float(t)))
        if n > 0:     # the simulator teleports on a go-around: never fly through that jump
            dt = self.t[n] - self.t[n - 1]
            dist = math.hypot(self.x[n] - self.x[n - 1], self.y[n] - self.y[n - 1])
            self.J[n - 1] = dist > max(self.s[n], self.s[n - 1]) / 3600 * dt * 1.6 + 0.03
        for i in range(max(0, n - 1), n + 1):
            self._heading(i)
        for i in range(max(0, n - 2), n + 1):
            self._rate(i)

    def _heading(self, i):
        n, P, J = len(self.t), self.P, self.J
        a = i - 1 if i > 0 and not J[i - 1] else i
        b = i + 1 if i + 1 < n and not J[i] else i
        vx, vy, vz = P[b][0] - P[a][0], P[b][1] - P[a][1], P[b][2] - P[a][2]
        vh = math.hypot(vx, vy)
        last = self.H[i - 1] if i > 0 else (math.atan2(-self.y[0], -self.x[0]) if (self.x[0] or self.y[0]) else 0.0)
        if vh > 1e-5:
            h = math.atan2(vy, vx)
            self.H[i] = last + math.atan2(math.sin(h - last), math.cos(h - last))
            self.Pt[i] = math.atan2(vz, vh)
        else:
            self.H[i], self.Pt[i] = last, 0.0

    def _rate(self, i):
        n = len(self.t)
        a, b = max(0, i - 1), min(n - 1, i + 1)
        dt = self.t[b] - self.t[a]
        ok = dt > 0 and not self.J[a] and not (b > 0 and self.J[b - 1])
        self.R[i] = (self.H[b] - self.H[a]) / dt if ok else 0.0

    def index(self, t):
        return bisect.bisect_right(self.t, t) - 1

    def state(self, t):
        """FlightState at sim time t, or None when the aircraft is not drawn."""
        V = VIEW
        n = len(self.t)
        i = self.index(t)
        if n == 0 or i < 0:
            return None
        res, td = self.res, self.td
        op = min(1.0, 0.2 + (t - self.t[0]) / 8)
        col = "normal"
        rolling = td is not None and t >= td
        crashed = res is not None and res[1] in CRASH_TYPES
        outcome = ""
        if res is not None and t >= res[0]:
            tau = t - res[0]
            if res[1] == "TOUCHDOWN":
                if tau >= V["FADE_S"]:
                    return None
                col, op, outcome = "landed", min(1.0, 1.6 * (1 - tau / V["FADE_S"])), "landed"
            elif res[1] == "DIVERT":
                if tau >= V["FADE_S"]:
                    return None
                col, op, outcome = "divert", 1 - tau / V["FADE_S"], "diverted"
            elif crashed:
                if tau >= V["CRASH_HIDE_S"]:
                    return None
                col, outcome = "crash", "crash"
        elif rolling:
            col = "landed"                      # landed; hit later while still on the runway
        elif res is None and t - self.t[-1] > V["NO_RES_HIDE_S"]:
            return None
        P, H = self.P, self.H
        bank = pitch = 0.0
        if rolling:                              # landing roll along the runway
            tau = min((min(t, res[0]) if crashed else t) - td, V["V0"] / V["DEC"])
            s = V["V0"] * tau - 0.5 * V["DEC"] * tau * tau
            pos, hd = (s, 0.0, 0.0), 0.0
        elif i >= n - 1:
            pos, hd, pitch = P[i], H[i], self.Pt[i] * 0.6
        else:
            u = (t - self.t[i]) / (self.t[i + 1] - self.t[i])
            if self.J[i]:                        # go-around jump: fade out, fade in
                k = i if u < 0.5 else i + 1
                pos, hd = P[k], H[k]
                op *= abs(2 * u - 1)
            else:
                a, b = P[i], P[i + 1]
                pos = (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u)
                hd = H[i] + (H[i + 1] - H[i]) * u
                rate = self.R[i] + (self.R[i + 1] - self.R[i]) * u
                pt = self.Pt[i] + (self.Pt[i + 1] - self.Pt[i]) * u
                bank = max(-0.55, min(0.55, -rate * 9))
                pitch = max(-0.2, min(0.2, pt * 0.6))
        j = min(i, n - 1)
        if not rolling and self.hold0[j] is not None:   # racetrack loop around the holding fix
            pos, hd, bank = self._hold_loop(pos, t - self.hold0[j])
            pitch = 0.0
        ph = "landing roll" if rolling else self.phase[j]
        return FlightState(self.fid, j, (pos[0], pos[1], max(pos[2], 0.0035)), hd, pitch, bank, max(0.0, min(1.0, op)), col,
                           rolling, ph, tag(self.phase[j], self.em[j], self.fs[j]), outcome)

    @staticmethod
    def _hold_loop(pos, tau, a=0.28, b=0.12, period=90.0):
        """The 1-D simulator keeps a holding aircraft on one point; draw a small oval loop (left turns) that starts
        at the fix, so the plane visibly flies the hold instead of hanging still."""
        w = 2 * math.pi / period
        ox, oy = a * math.sin(w * tau), b * (1 - math.cos(w * tau))
        hd = math.atan2(b * math.sin(w * tau), a * math.cos(w * tau))
        return (pos[0] + ox, pos[1] + oy, pos[2]), hd, -0.35


class FlightState:
    __slots__ = ("fid", "i", "pos", "heading", "pitch", "bank", "opacity", "color", "rolling", "phase", "tag", "outcome")

    def __init__(self, fid, i, pos, heading, pitch, bank, opacity, color, rolling, phase, tag_, outcome):
        self.fid, self.i, self.pos, self.heading, self.pitch, self.bank = fid, i, pos, heading, pitch, bank
        self.opacity, self.color, self.rolling, self.phase, self.tag, self.outcome = opacity, color, rolling, phase, tag_, outcome
