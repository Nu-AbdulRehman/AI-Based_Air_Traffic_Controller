"""Aircraft of the desktop viewer: one shared low-poly model, a node per flight, and one shared line buffer
for trails and altitude drop lines (rebuilt with numpy each frame, so 20+ flights cost well under a ms).
The motion itself (interpolation, landing roll, fades, holding loop) comes from common.FlightTrack.state."""
import bisect
import math

import numpy as np
from panda3d.core import (Geom, GeomLines, GeomNode, GeomVertexArrayFormat, GeomVertexData, GeomVertexFormat, InternalName,
                          OmniBoundingVolume, TransparencyAttrib, Vec4)

from ..view3d import common as CM
from .scene import Mesh, sprites

TRAIL_S = CM.VIEW["TRAIL_S"]
COLORS = {k: Vec4(r / 255, g / 255, b / 255, 1) for k, (r, g, b) in CM.STATUS_RGB.items()}
BG = np.array([0x30, 0x34, 0x3a], np.float32) / 255       # trails fade from the plane colour into the dusk
TR = np.array([0xa9, 0xb3, 0xbe], np.float32) / 255
DROP = np.array([0x6a, 0x72, 0x7c, 0.5 * 255], np.float32) / 255


def _tube(m, r0, r1, y0, y1, n=10, x=0.0, z=0.0, col=(1, 1, 1, 1)):
    """Ring of quads along the y axis (fuselage, cones, engines); r = 0 closes it to a point."""
    for i in range(n):
        a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
        P = lambda r, a, y: (x + r * math.cos(a), y, z + r * math.sin(a))
        if r1 == 0:
            m.tri(P(r0, a0, y0), P(r0, a1, y0), (x, y1, z), col)
        elif r0 == 0:
            m.tri((x, y0, z), P(r1, a1, y1), P(r1, a0, y1), col)
        else:
            m.quad(P(r0, a0, y0), P(r0, a1, y0), P(r1, a1, y1), P(r1, a0, y1), col)


def model():
    """Airliner, nose along +y, wings along x, about 1 unit long (same shape as the three.js page)."""
    m = Mesh("aircraft")
    _tube(m, 0.05, 0.05, -0.39, 0.39)
    _tube(m, 0.05, 0.0, 0.39, 0.55)                      # nose cone
    _tube(m, 0.05, 0.0, -0.39, -0.61, z=0.01)            # tail cone
    for sx in (1, -1):
        wing = [(0.045, 0.14), (0.52, -0.14), (0.52, -0.25), (0.045, -0.1)]
        stab = [(0.03, -0.4), (0.2, -0.55), (0.2, -0.61), (0.03, -0.53)]
        for pts, z in ((wing, -0.015), (stab, 0.02)):
            q = [(sx * a, b, z) for a, b in pts]
            m.quad(*q) if sx == 1 else m.quad(q[3], q[2], q[1], q[0])
        _tube(m, 0.022, 0.026, 0.135, 0.005, n=8, x=sx * 0.2, z=-0.045)    # engines
    fin = [(-0.32, 0.04), (-0.56, 0.27), (-0.63, 0.27), (-0.6, 0.04)]
    m.quad(*[(0.0, a, b) for a, b in fin])
    np_ = m.node()
    np_.setTwoSided(True)
    return np_


def _line_format():
    arr = GeomVertexArrayFormat()
    arr.addColumn(InternalName.getVertex(), 3, Geom.NT_float32, Geom.C_point)
    arr.addColumn(InternalName.getColor(), 4, Geom.NT_float32, Geom.C_color)
    return GeomVertexFormat.registerFormat(GeomVertexFormat(arr))


class Aircraft:
    def __init__(self, render, glow_tex):
        self.root = render.attachNewNode("aircraft")
        self.model = model()
        self.glow = glow_tex
        self.nodes = {}
        self.parr = {}            # fid -> (n samples cached, numpy (n, 3) display positions)
        geom = Geom(GeomVertexData("trails", _line_format(), Geom.UH_dynamic))
        geom.addPrimitive(GeomLines(Geom.UH_dynamic))
        gn = GeomNode("trails")
        gn.addGeom(geom)
        gn.setBounds(OmniBoundingVolume())       # contents change every frame: never cull
        gn.setFinal(True)
        self.lines = render.attachNewNode(gn)
        self.lines.setLightOff()
        self.lines.setTransparency(TransparencyAttrib.MAlpha)
        self.lines.setDepthWrite(False)

    def reset(self):
        """New episode: drop every aircraft node and cached trail."""
        for n in self.nodes.values():
            n.removeNode()
        self.nodes.clear()
        self.parr.clear()
        self._upload([], [])

    def node(self, fid):
        n = self.nodes.get(fid)
        if n is None:
            n = self.root.attachNewNode(fid)
            self.model.instanceTo(n)
            n.setTransparency(TransparencyAttrib.MAlpha)
            land = sprites([(0.0, 0.58, -0.03)], 0.55, Vec4(1, 1, 1, 1), self.glow, "land")
            land.reparentTo(n)
            strobe = sprites([(0.0, -0.6, 0.29)], 0.4, Vec4(1, 1, 1, 1), self.glow, "strobe")
            strobe.reparentTo(n)
            n.setPythonTag("lights", (land, strobe, (hash(fid) % 997) / 997.0))
            self.nodes[fid] = n
        return n

    def _positions(self, tr):
        """Display positions as a numpy array that grows with the track (only new samples are copied)."""
        n, arr = self.parr.get(tr.fid, (0, None))
        m = len(tr.P)
        if m != n:
            if arr is None or m > len(arr):
                big = np.empty((max(64, 2 * m), 3), np.float32)
                if arr is not None:
                    big[:n] = arr[:n]
                arr = big
            if m > n:
                arr[n:m] = tr.P[n:m]
            self.parr[tr.fid] = (m, arr)
        return arr[:m]

    def update(self, data, t, real_t, cam_pos, selected):
        """Place every flight at sim time t. Returns {fid: FlightState} of the drawn flights."""
        states = {}
        segs, cols = [], []
        cx, cy, cz = cam_pos
        for fid, tr in data.flights.items():
            st = tr.state(t)
            n = self.nodes.get(fid)
            if st is None:
                if n is not None:
                    n.hide()
                continue
            n = n or self.node(fid)
            n.show()
            states[fid] = st
            x, y, z = st.pos
            n.setPos(x, y, z)
            n.setHpr(math.degrees(st.heading) - 90.0, math.degrees(st.pitch), math.degrees(st.bank))
            n.setScale(max(0.12, min(0.5, math.dist(st.pos, (cx, cy, cz)) * 0.032)))
            c = COLORS[st.color]
            n.setColor(c)
            n.setColorScale(1.25, 1.25, 1.25, st.opacity) if fid == selected else n.setColorScale(1, 1, 1, st.opacity)
            land, strobe, off = n.getPythonTag("lights")
            ph = st.phase
            (land.show() if (st.rolling or ph in ("final", "cleared") or tr.a[st.i] < 2000) else land.hide())
            (strobe.show() if ((real_t * 0.9 + off) % 1) < 0.07 else strobe.hide())
            if st.rolling:
                continue
            # trail: samples of the last TRAIL_S seconds, then the current position
            P = self._positions(tr)
            k = max(0, bisect.bisect_left(tr.t, t - TRAIL_S))
            i = st.i
            if i >= k:
                pts = np.vstack([P[k:i + 1], np.array([st.pos], np.float32)])
                ts = np.array(tr.t[k:i + 1] + [t], np.float32)
                ok = ~np.array(tr.J[k:i + 1], bool)
                if tr.hold0[i] is not None:          # the hold loop is drawn by the plane itself
                    ok[-1] = False
                a, b = pts[:-1][ok], pts[1:][ok]
                if len(a):
                    age = 1 - np.clip((t - ts) / TRAIL_S, 0, 1)
                    ka, kb = age[:-1][ok], age[1:][ok]
                    seg = np.empty((len(a) * 2, 3), np.float32)
                    seg[0::2], seg[1::2] = a, b
                    kk = np.empty(len(a) * 2, np.float32)
                    kk[0::2], kk[1::2] = ka, kb
                    col = np.empty((len(kk), 4), np.float32)
                    col[:, :3] = BG + (TR - BG) * kk[:, None]
                    col[:, 3] = st.opacity
                    segs.append(seg)
                    cols.append(col)
            if z > 0.02:                              # altitude drop line
                segs.append(np.array([[x, y, z], [x, y, 0.0]], np.float32))
                d = np.tile(DROP, (2, 1))
                d[:, 3] *= st.opacity
                cols.append(d)
        self._upload(segs, cols)
        return states

    def _upload(self, segs, cols):
        if segs:
            buf = np.ascontiguousarray(np.hstack([np.vstack(segs), np.vstack(cols)]), np.float32)
        else:
            buf = np.zeros((0, 7), np.float32)
        n = len(buf)
        geom = self.lines.node().modifyGeom(0)
        vd = geom.modifyVertexData()
        vd.setNumRows(n)
        if n:
            vd.modifyArray(0).modifyHandle().copyDataFrom(memoryview(buf).cast("B"))
        prim = geom.modifyPrimitive(0)
        prim.clearVertices()
        if n:
            prim.addConsecutiveVertices(0, n)
            prim.closePrimitive()
