"""Ground movements for the Godot view (atc/godot_link.py): nothing on the airfield pops in or out.

- A landed aircraft rolls out on 27L, leaves at a taxiway ahead and taxis on the real ATL taxiways (OpenStreetMap,
  atc_godot/data/atl_layout.json) either to a gate, where it parks, or to 27R, where it takes off westbound and climbs
  out of sight.
- A ground vehicle or a disabled aircraft blocking the runway drives in from the airfield, arrives at its spot when
  the block starts, stays, and drives back when the block ends.
- Debris is left behind: by a landing aircraft that rolled over that spot shortly before, otherwise by a vehicle that
  drives onto the runway, drops it and drives away. A crash leaves its wreckage where it happened.

Pure view logic: the simulator's runway blocks and times are unchanged. Godot frame: x east, z south (-north), metres,
origin at the 27L threshold; models face -z, so yaw = atan2(-dx, -dz).
"""
import heapq
import json
import math
import zlib
from functools import lru_cache
from pathlib import Path

LAYOUT = Path(__file__).resolve().parents[2] / "atc_godot" / "data" / "atl_layout.json"
RUNWAY_M = 2743.0
SEGMENTS = ["threshold", "touchdown", "mid", "far_end"]
TAXI_MS, VEHICLE_MS = 12.0, 15.0        # sim speeds on the ground (m/s)
EXIT_MS = 15.0                          # landing roll down to this speed, then it turns off
DEC = 0.0011 * 1852                     # landing roll deceleration, as the simulator draws it (m/s^2)
V0 = 140 / 3600 * 1852                  # touchdown speed (m/s)
LEAD_MAX_S = 160.0                      # vehicles start at most this long before their block (live lookahead > this)
GATE_SHARE = 0.7                        # landed aircraft: 70 % go to a gate, the rest depart from 27R
RWY27R_EAST = (877.26, -320.73)         # 27R departure end (layout runway 09L/27R, end b)
TO_ACC, TO_V, CLIMB = 2.5, 80.0, 0.12   # take-off roll acceleration, lift-off speed, climb gradient
GONE_AFTER_LIFTOFF_S = 90.0


def h(key, salt=""):
    return zlib.crc32(f"{key}{salt}".encode()) / 2**32


@lru_cache(maxsize=1)
def graph():
    """Taxiway nodes (x, z) and edges (metres), plus the gates, from the OSM layout."""
    d = json.loads(LAYOUT.read_text())
    adj = {}
    for tw in d["taxiways"]:
        pts = [(round(p[0], 1), round(-p[1], 1)) for p in tw["pts"]]
        for a, b in zip(pts, pts[1:]):
            w = math.dist(a, b)
            adj.setdefault(a, {})[b] = w
            adj.setdefault(b, {})[a] = w
    gates = [(g["p"][0], -g["p"][1]) for g in d["gates"]]
    return adj, gates


def nearest(p, ok=lambda n: True):
    adj, _ = graph()
    return min((n for n in adj if ok(n)), key=lambda n: (n[0] - p[0]) ** 2 + (n[1] - p[1]) ** 2)


@lru_cache(maxsize=512)
def route(a, b):
    """Shortest taxi route between two nodes (Dijkstra): list of (x, z)."""
    adj, _ = graph()
    dist, prev, q = {a: 0.0}, {}, [(0.0, a)]
    while q:
        d, u = heapq.heappop(q)
        if u == b:
            break
        if d > dist[u]:
            continue
        for v, w in adj[u].items():
            if d + w < dist.get(v, 1e18):
                dist[v], prev[v] = d + w, u
                heapq.heappush(q, (d + w, v))
    path = [b]
    while path[-1] != a:
        path.append(prev[path[-1]])
    return path[::-1]


class Path_:
    """Polyline walked at a constant speed from time t0."""

    def __init__(self, pts, speed, t0):
        self.pts = [p for i, p in enumerate(pts) if i == 0 or math.dist(p, pts[i - 1]) > 0.01]
        self.cum = [0.0]
        for a, b in zip(self.pts, self.pts[1:]):
            self.cum.append(self.cum[-1] + math.dist(a, b))
        self.speed, self.t0 = speed, t0
        self.t1 = t0 + self.cum[-1] / speed

    def pose(self, t):
        """(x, z, yaw) at time t (clamped to the ends)."""
        s = min(max((t - self.t0) * self.speed, 0.0), self.cum[-1])
        i = max(0, min(len(self.cum) - 2, next((k for k in range(1, len(self.cum)) if self.cum[k] >= s), len(self.cum) - 1) - 1))
        if len(self.pts) < 2:
            return self.pts[0][0], self.pts[0][1], 0.0
        (x0, z0), (x1, z1) = self.pts[i], self.pts[i + 1]
        seg = max(self.cum[i + 1] - self.cum[i], 1e-6)
        u = min(max((s - self.cum[i]) / seg, 0.0), 1.0)
        return x0 + (x1 - x0) * u, z0 + (z1 - z0) * u, math.atan2(-(x1 - x0), -(z1 - z0))


def yaw_of(dx, dz):
    return math.atan2(-dx, -dz)


# ----------------------------------------------------------------------------- landed aircraft
def _exit_node(x):
    """First taxiway node 35-150 m north of 27L, at least 150 m beyond x (west); the field's last exit otherwise."""
    cands = [n for n in graph()[0] if -150 <= n[1] <= -35 and n[0] <= x - 150 and n[0] > -RUNWAY_M]
    return max(cands, key=lambda n: n[0]) if cands else nearest((-RUNWAY_M, -60))


class Landed:
    """After touchdown at td: roll-out on 27L, exit, taxi to a gate (park) or to 27R (take off and climb away)."""

    def __init__(self, fid, td, gate):
        self.td = td
        self.t_roll = (V0 - EXIT_MS) / DEC
        x_exit = -(V0 * self.t_roll - 0.5 * DEC * self.t_roll ** 2)
        ex = _exit_node(x_exit)
        if gate is not None:
            end = nearest(gate)
            pts = [(x_exit, 0.0), (ex[0] + 40, 0.0)] + route(ex, end) + [gate]
            self.depart = False
        else:
            end = nearest(RWY27R_EAST)
            pts = [(x_exit, 0.0), (ex[0] + 40, 0.0)] + route(ex, end) + [RWY27R_EAST]
            self.depart = True
        self.taxi = Path_(pts, TAXI_MS, td + self.t_roll)
        self.t_line = self.taxi.t1 + 30.0          # lined up, then the take-off roll
        self.t_lift = self.t_line + TO_V / TO_ACC
        self.t_gone = self.t_lift + GONE_AFTER_LIFTOFF_S if self.depart else math.inf

    def pose(self, t):
        """(x, y, z, yaw, pitch, gear) or None once it has left."""
        if t < self.td or t >= self.t_gone:
            return None
        if t < self.td + self.t_roll:
            tau = t - self.td
            return -(V0 * tau - 0.5 * DEC * tau * tau), 0.0, 0.0, math.pi / 2, 0.0, True
        if not self.depart or t < self.t_line:
            x, z, yaw = self.taxi.pose(t)
            return x, 0.0, z, yaw, 0.0, True
        if t < self.t_lift:                         # take-off roll west along 27R
            tau = t - self.t_line
            return RWY27R_EAST[0] - 0.5 * TO_ACC * tau * tau, 0.0, RWY27R_EAST[1], math.pi / 2, 0.0, True
        tau = t - self.t_lift
        x0 = RWY27R_EAST[0] - 0.5 * TO_V ** 2 / TO_ACC
        return x0 - TO_V * tau, TO_V * tau * CLIMB, RWY27R_EAST[1], math.pi / 2, math.atan(CLIMB), tau < 8.0


# ----------------------------------------------------------------------------- runway blocks
def spot(key, segment):
    """Where an obstruction sits on 27L (x, z), stable per incident key."""
    seg_m = RUNWAY_M / len(SEGMENTS)
    x = -(SEGMENTS.index(segment) + 0.5) * seg_m + (h(key, "x") - 0.5) * 0.6 * seg_m
    return round(x, 1), round((h(key, "z") - 0.5) * 24.0, 1)


def _approach(key, p, speed):
    """Route from a start point on the airfield (500-1200 m away, south or north of 27L) to p."""
    side = -1 if h(key, "side") < 0.5 else 1          # -1: north side, 1: south side
    want = 500 + 700 * h(key, "dist")
    ok = lambda n: side * n[1] > 40 and 0.6 * want < math.dist(n, p) < 1.4 * want    # noqa: E731
    try:
        start = nearest((p[0] + want * (h(key, "dx") - 0.5), p[1] + side * want), ok)
    except ValueError:
        start = nearest(p)
    edge = nearest((p[0], side * 40.0), lambda n: side * n[1] > 25)
    pts = route(start, edge) + [(p[0], side * 25.0), p]
    while Path_(pts, speed, 0).t1 > LEAD_MAX_S and len(pts) > 3:     # too long for the live lookahead: start closer
        pts = pts[1:]
    return pts


class Mover:
    """A vehicle or aircraft that drives in, arrives at t_arrive, stays until t_leave and drives back out."""

    def __init__(self, key, p, t_arrive, t_leave, speed):
        self.pts = _approach(key, p, speed)
        self.speed = speed
        self.inp = Path_(self.pts, speed, 0.0)
        self.inp.t0, self.inp.t1 = t_arrive - self.inp.t1, t_arrive
        self.t_leave = t_leave
        self.outp = Path_(self.pts[::-1], speed, t_leave)
        self.park_yaw = self.inp.pose(t_arrive - 0.01)[2]

    @property
    def t_start(self):
        return self.inp.t0

    def pose(self, t):
        if t < self.inp.t0 or t >= self.outp.t1:
            return None
        if t < self.inp.t1:
            return self.inp.pose(t)
        if t < self.t_leave:
            return self.pts[-1][0], self.pts[-1][1], self.park_yaw
        return self.outp.pose(t)


DEBRIS_DROPPERS = ["ops_pickup", "follow_me", "fuel_truck", "tug_carts"]


class Ground:
    """Everything the Godot view needs at time t, built lazily from a viewer RunData (flights, touchdowns, windows)."""

    def __init__(self):
        self.landed, self.blocks, self.gates = {}, {}, {}

    def _gate(self, fid, order):
        if fid not in self.gates:
            _, gates = graph()
            used = set(self.gates.values())
            k = int(h(fid, "gate") * len(gates))
            while gates[k % len(gates)] in used:
                k += 7
            self.gates[fid] = gates[k % len(gates)]
        return self.gates[fid]

    def landed_pose(self, data, fid, t):
        td = data.td.get(fid)
        res = data.res.get(fid)
        if td is None or (res is not None and res[1] != "TOUCHDOWN"):   # crashed / never landed: the simulator's track
            return None
        lp = self.landed.get(fid)
        if lp is None or lp.td != td:
            order = sorted(data.td.values()).index(td)
            gate = self._gate(fid, order) if h(fid, "dest") < GATE_SHARE else None
            lp = self.landed[fid] = Landed(fid, td, gate)
        return lp.pose(t)

    def runway(self, data, t):
        """(static objects, moving vehicles, moving aircraft) at t. Static: [{key, segment, cls, x, z}] for Godot's
        place_block; movers: [{key, kind, x, z, yaw}]. A vehicle / aircraft block is drawn only as a mover."""
        static, vehicles, planes = [], [], []
        for s, a, b, kind, cls in data.wins:
            if kind != "block":
                continue
            seg = SEGMENTS[s]
            key = f"{seg}:{a:.1f}"
            cls = cls or "debris"
            p = spot(key, seg)
            if cls in ("ground_vehicle", "aircraft"):
                m = self._mover(key, p, a, b, VEHICLE_MS if cls == "ground_vehicle" else TAXI_MS)
                pose = m.pose(t)
                if pose:
                    x, z, yaw = pose
                    if cls == "aircraft":
                        planes.append(dict(id=key, type="E175" if h(key, "ac") < 0.5 else "A320", x=round(x, 2), y=0.0,
                                           z=round(z, 2), yaw=round(yaw, 4), pitch=0.0, bank=0.0, gear=True, phase="ground",
                                           crash=False))
                    else:
                        vehicles.append(dict(key=key, kind=VEHICLE_KINDS[int(h(key, "kind") * len(VEHICLE_KINDS))],
                                             x=round(x, 2), z=round(z, 2), yaw=round(yaw, 4)))
                if a <= t < b:
                    static.append(dict(key=key, segment=seg, cls=cls, x=p[0], z=p[1], draw=False))
                continue
            if cls == "debris" and not self._by_plane(data, a, p):
                m = self._mover(key + ":drop", p, a, a, VEHICLE_MS)        # drives on, drops it, drives off
                pose = m.pose(t)
                if pose:
                    x, z, yaw = pose
                    vehicles.append(dict(key=key + ":drop", kind=DEBRIS_DROPPERS[int(h(key, "drop") * len(DEBRIS_DROPPERS))],
                                         x=round(x, 2), z=round(z, 2), yaw=round(yaw, 4)))
            if a <= t < b:
                static.append(dict(key=key, segment=seg, cls=cls, x=p[0], z=p[1], draw=True))
        return static, vehicles, planes

    def _mover(self, key, p, a, b, speed):
        m = self.blocks.get(key)
        if m is None or m.t_leave != b:
            m = self.blocks[key] = Mover(key, p, a, b, speed)
        return m

    @staticmethod
    def _by_plane(data, a, p):
        """A landing aircraft rolled over this spot in the 10 minutes before the debris appeared."""
        roll = V0 ** 2 / (2 * DEC)
        return any(a - 600 <= td <= a and -p[0] <= roll for td in data.td.values())


VEHICLE_KINDS = ["arff", "follow_me", "ops_pickup", "fuel_truck", "tug_carts", "sweeper"]    # atc_godot/scripts/vehicles.gd
