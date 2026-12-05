"""The static airport scene of the desktop viewer: a Panda3D port of the three.js replay (replay.html).

Frame: Panda3D is z-up, so display coordinates from common.warp map straight across: x east (runway from
x = 0 to x = L), y north, z up, all in "display NM". Textures are drawn with Pillow / numpy at start-up.
"""
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from panda3d.core import (AmbientLight, ColorBlendAttrib, DirectionalLight, Fog, Geom, GeomLines, GeomNode, GeomPoints,
                          GeomTriangles, GeomVertexData, GeomVertexFormat, GeomVertexWriter, NodePath, SamplerState,
                          TexGenAttrib, Texture, TextureStage, TransparencyAttrib, Vec3, Vec4)

from ..view3d import common as CM

V = CM.VIEW
L, RW_W, PRE = CM.RUNWAY_LEN, V["RW_W"], V["PRE"]
FONTS = Path(__file__).parent / "fonts"
FOG = (0x2b / 255, 0x2f / 255, 0x35 / 255)
TZ = -0.38                    # parallel taxiway (south of the runway = left on screen)
SPRITE_K = 0.36               # three.js point size -> Panda3D perspective thickness (tan of half the vertical FOV)


def hexc(h, a=1.0):
    return Vec4(((h >> 16) & 255) / 255, ((h >> 8) & 255) / 255, (h & 255) / 255, a)


# ------------------------------------------------------------------ textures
def texture(rgba, repeat=False, name="tex", mip=True):
    """numpy (h, w, 4) uint8 -> Panda texture (rows flipped: Panda images start at the bottom)."""
    h, w = rgba.shape[:2]
    t = Texture(name)
    t.setup2dTexture(w, h, Texture.T_unsigned_byte, Texture.F_rgba8)
    bgra = np.ascontiguousarray(np.flipud(rgba)[:, :, [2, 1, 0, 3]])
    t.setRamImage(bgra.tobytes())
    if repeat:
        t.setWrapU(SamplerState.WM_repeat)
        t.setWrapV(SamplerState.WM_repeat)
    else:
        t.setWrapU(SamplerState.WM_clamp)
        t.setWrapV(SamplerState.WM_clamp)
    t.setMinfilter(SamplerState.FT_linear_mipmap_linear if mip else SamplerState.FT_linear)
    t.setMagfilter(SamplerState.FT_linear)
    t.setAnisotropicDegree(8)
    return t


def _rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32)


def speckle(w, h, n, base, spread, seed=7):
    """Flat colour with small random light/dark flecks (asphalt, ground)."""
    rng = np.random.default_rng(seed)
    img = np.empty((h, w, 3), np.float32)
    img[:] = _rgb(base)
    xs, ys = rng.integers(0, w, n), rng.integers(0, h, n)
    v = (spread * (rng.random(n) - 0.5))[:, None]
    for dx in (0, 1):
        for dy in (0, 1):
            keep = rng.random(n) < (1.0 if dx == dy == 0 else 0.5)
            img[(ys[keep] + dy) % h, (xs[keep] + dx) % w] += v[keep]
    out = np.empty((h, w, 4), np.uint8)
    out[:, :, :3] = np.clip(img, 0, 255)
    out[:, :, 3] = 255
    return out


def glow(size=64):
    y, x = np.mgrid[0:size, 0:size]
    r = np.hypot(x - size / 2 + 0.5, y - size / 2 + 0.5) / (size / 2)
    a = np.interp(r, [0, 0.18, 0.45, 1.0], [1.0, 0.85, 0.18, 0.0])
    out = np.full((size, size, 4), 255, np.uint8)
    out[:, :, 3] = (a * 255).astype(np.uint8)
    return out


def stripes(fg, size=64):
    y, x = np.mgrid[0:size, 0:size]
    on = ((x + y) % 16) < 8
    out = np.zeros((size, size, 4), np.uint8)
    out[:, :, :3] = _rgb(fg)
    out[:, :, 3] = on * 255
    return out


def soft_pad(w=256, h=256, base="#3f4349"):
    img = speckle(w, h, 6000, base, 30, seed=11)
    a = Image.new("L", (w, h), 0)
    ImageDraw.Draw(a).rectangle([28, 28, w - 28, h - 28], fill=255)
    img[:, :, 3] = np.asarray(a.filter(ImageFilter.GaussianBlur(14)))
    return img


def runway_image():
    """Runway markings in one texture (as in the three.js page): piano keys, 09/27, TDZ and aiming bars,
    centreline, approach arrows before the threshold. x of the image = along the runway."""
    rw_len = L + PRE
    W = 4096
    H = round(W * RW_W / rw_len)
    base = Image.fromarray(speckle(W, H, 60000, "#24272b", 30, seed=3)[:, :, :3])
    g = ImageDraw.Draw(base)
    ink = (0xd5, 0xd9, 0xde)
    ppn = W / rw_len
    X = lambda nm: (nm + PRE) * ppn

    def rect(x, y, w, h):
        g.rectangle([x, y, x + max(w, 1) - 1, y + max(h, 1) - 1], fill=ink)
    rect(0, 3, W, 3)
    rect(0, H - 6, W, 3)
    rect(X(-0.004), 0, 0.006 * ppn, H)
    rect(X(L - 0.002), 0, 0.006 * ppn, H)
    for x0, x1 in ((0.012, 0.062), (L - 0.062, L - 0.012)):      # piano keys
        kw, gap = H * 0.055, H * 0.035
        for i in range(8):
            off = 14 + i * (kw + gap)
            rect(X(x0), off, (x1 - x0) * ppn, kw)
            rect(X(x0), H - off - kw, (x1 - x0) * ppn, kw)
    try:
        font = ImageFont.truetype(str(FONTS / "DejaVuSans-Bold.ttf"), round(H * 0.34))
    except OSError:
        font = ImageFont.load_default()
    for txt, x, rot in (("09", 0.108, -90), ("27", L - 0.108, 90)):
        tw = round(H * 0.34 * 1.4)
        tile = Image.new("L", (tw, round(H * 0.34 * 1.2)), 0)
        ImageDraw.Draw(tile).text((tw / 2, tile.height / 2), txt, fill=255, font=font, anchor="mm")
        tile = tile.resize((tile.width, round(tile.height * 1.7))).rotate(rot, expand=True)
        base.paste(ink, (round(X(x) - tile.width / 2), round(H / 2 - tile.height / 2)), tile)

    def tdz(x, ln, w, off):
        rect(X(x), H / 2 - off - w, ln * ppn, w)
        rect(X(x), H / 2 + off, ln * ppn, w)
    for x in (0.17, 0.31, 0.39, 0.47):
        tdz(x, 0.022, H * 0.045, H * 0.17)
    tdz(0.215, 0.05, H * 0.085, H * 0.1)
    for x in (L - 0.192, L - 0.332):
        tdz(x, 0.022, H * 0.045, H * 0.17)
    tdz(L - 0.265, 0.05, H * 0.085, H * 0.1)
    x = 0.29
    while x < L - 0.29:
        rect(X(x), H / 2 - 2, 0.02 * ppn, 4)
        x += 0.034
    s = H * 0.09
    for x in (-0.11, -0.05):
        for yc in (H * 0.3, H * 0.7):
            ax = X(x)
            g.polygon([(ax + s * 1.6, yc), (ax, yc - s * 0.9), (ax, yc - s * 0.3), (ax - s * 2.2, yc - s * 0.3),
                       (ax - s * 2.2, yc + s * 0.3), (ax, yc + s * 0.3), (ax, yc + s * 0.9)], fill=ink)
    out = np.empty((H, W, 4), np.uint8)
    out[:, :, :3] = np.asarray(base)
    out[:, :, 3] = 255
    return out


# ------------------------------------------------------------------ geometry
class Mesh:
    """Collects flat-shaded triangles (one normal per face) and builds one GeomNode."""
    FMT = GeomVertexFormat.getV3n3c4t2()

    def __init__(self, name="mesh"):
        self.name = name
        self.tris = []          # (p0, p1, p2, color, uv0, uv1, uv2)

    def tri(self, a, b, c, col=(1, 1, 1, 1), uv=((0, 0), (0, 0), (0, 0))):
        self.tris.append((a, b, c, col, *uv))

    def quad(self, a, b, c, d, col=(1, 1, 1, 1), uv=((0, 0), (1, 0), (1, 1), (0, 1))):
        self.tri(a, b, c, col, (uv[0], uv[1], uv[2]))
        self.tri(a, c, d, col, (uv[0], uv[2], uv[3]))

    def node(self):
        vd = GeomVertexData(self.name, self.FMT, Geom.UH_static)
        vd.setNumRows(len(self.tris) * 3)
        vw, nw, cw, tw = (GeomVertexWriter(vd, k) for k in ("vertex", "normal", "color", "texcoord"))
        prim = GeomTriangles(Geom.UH_static)
        for k, (a, b, c, col, ua, ub, uc) in enumerate(self.tris):
            n = Vec3(*b) - Vec3(*a)
            n = n.cross(Vec3(*c) - Vec3(*a))
            n.normalize()
            cols = col if isinstance(col[0], (tuple, list, Vec4)) else (col, col, col)   # per-vertex or per-face colour
            for p, uv, cv in ((a, ua, cols[0]), (b, ub, cols[1]), (c, uc, cols[2])):
                vw.addData3(*p)
                nw.addData3(n)
                cw.addData4(*cv)
                tw.addData2(*uv)
            prim.addVertices(3 * k, 3 * k + 1, 3 * k + 2)
        geom = Geom(vd)
        geom.addPrimitive(prim)
        gn = GeomNode(self.name)
        gn.addGeom(geom)
        return NodePath(gn)


def flat(w, h, cx, cy, z, heading=0.0, uv_rep=(1, 1), name="flat"):
    """Horizontal rectangle w (along heading) x h, centred at (cx, cy, z)."""
    m = Mesh(name)
    c, s = math.cos(heading), math.sin(heading)
    P = lambda u, v: (cx + u * c - v * s, cy + u * s + v * c, z)
    ru, rv = uv_rep
    m.quad(P(-w / 2, -h / 2), P(w / 2, -h / 2), P(w / 2, h / 2), P(-w / 2, h / 2), uv=((0, 0), (ru, 0), (ru, rv), (0, rv)))
    return m.node()


def prism(r_top, r_bot, h, n, cx, cy, z0, heading=0.0, sx=1.0, sy=1.0, col=(1, 1, 1, 1), m=None):
    """n-sided frustum standing on z0 (low-poly cylinder / cone), scaled sx, sy, turned by heading."""
    m = m or Mesh("prism")
    c, s = math.cos(heading), math.sin(heading)

    def P(r, a, z):
        x, y = r * math.cos(a) * sx, r * math.sin(a) * sy
        return (cx + x * c - y * s, cy + x * s + y * c, z)
    for i in range(n):
        a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
        m.quad(P(r_bot, a0, z0), P(r_bot, a1, z0), P(r_top, a1, z0 + h), P(r_top, a0, z0 + h), col)
        if r_top > 0:
            m.tri((cx, cy, z0 + h), P(r_top, a0, z0 + h), P(r_top, a1, z0 + h), col)
    return m


def box(sx, sy, sz, cx, cy, z0, heading=0.0, col=(1, 1, 1, 1), m=None):
    m = m or Mesh("box")
    c, s = math.cos(heading), math.sin(heading)
    P = lambda x, y, z: (cx + x * c - y * s, cy + x * s + y * c, z0 + z)
    x, y = sx / 2, sy / 2
    v = [P(-x, -y, 0), P(x, -y, 0), P(x, y, 0), P(-x, y, 0), P(-x, -y, sz), P(x, -y, sz), P(x, y, sz), P(-x, y, sz)]
    for a, b, cc, d in ((0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)):
        m.quad(v[a], v[b], v[cc], v[d], col)
    return m


def lines(polys, color, loop=False, name="lines"):
    """Polylines (lists of xyz) as one GeomLines node."""
    vd = GeomVertexData(name, GeomVertexFormat.getV3(), Geom.UH_static)
    vw = GeomVertexWriter(vd, "vertex")
    prim = GeomLines(Geom.UH_static)
    k = 0
    for pts in polys:
        n = len(pts)
        for p in pts:
            vw.addData3(*p)
        for i in range(n - 1 + (1 if loop else 0)):
            prim.addVertices(k + i, k + (i + 1) % n)
        k += n
    geom = Geom(vd)
    geom.addPrimitive(prim)
    gn = GeomNode(name)
    gn.addGeom(geom)
    np_ = NodePath(gn)
    np_.setColor(color)
    np_.setLightOff()
    if color[3] < 1:
        np_.setTransparency(TransparencyAttrib.MAlpha)
        np_.setDepthWrite(False)
    return np_


def additive(np_):
    np_.setAttrib(ColorBlendAttrib.make(ColorBlendAttrib.MAdd, ColorBlendAttrib.OIncomingAlpha, ColorBlendAttrib.OOne))
    np_.setDepthWrite(False)
    np_.setLightOff()
    np_.setBin("fixed", 10)
    return np_


def sprites(pts, size, color, glow_tex, name="lights"):
    """Glowing light points: perspective point sprites with additive blending."""
    vd = GeomVertexData(name, GeomVertexFormat.getV3(), Geom.UH_static)
    vw = GeomVertexWriter(vd, "vertex")
    for p in pts:
        vw.addData3(*p)
    prim = GeomPoints(Geom.UH_static)
    prim.addConsecutiveVertices(0, len(pts))
    geom = Geom(vd)
    geom.addPrimitive(prim)
    gn = GeomNode(name)
    gn.addGeom(geom)
    np_ = NodePath(gn)
    np_.setRenderModeThickness(size * SPRITE_K)
    np_.setRenderModePerspective(True)
    np_.setTexGen(TextureStage.getDefault(), TexGenAttrib.MPointSprite)
    np_.setTexture(glow_tex)
    np_.setColor(color)
    return additive(np_)


# ------------------------------------------------------------------ the scene
class AirportScene:
    def __init__(self, render, routes=()):
        self.root = render.attachNewNode("airport")
        self.glow = texture(glow(), name="glow")
        self._lights(render)
        self._sky()
        self._ground()
        self._buildings()
        self._runway()
        self._runway_lights()
        self._guides(routes)
        self.ring_labels = [(R, CM.warp(-R * 0.72, R * 0.69, 0)) for R in (5, 10, 20, 40)]
        fog = Fog("fog")
        fog.setColor(*FOG)
        fog.setLinearRange(9, 26)
        self.root.setFog(fog)
        self.fog = fog

    # lights, sky
    def _lights(self, render):
        amb = AmbientLight("amb")
        amb.setColor((0.50, 0.53, 0.58, 1))
        moon = DirectionalLight("moon")
        moon.setColor((0.62, 0.66, 0.71, 1))
        self.amb, self.moon = render.attachNewNode(amb), render.attachNewNode(moon)
        self.moon.setPos(-4, -3, 7)
        self.moon.lookAt(0, 0, 0)
        render.setLight(self.amb)
        render.setLight(self.moon)

    def _sky(self):
        """Dome around the fixed camera: dusk gradient that meets the fog colour at the horizon."""
        stops = [(-90, FOG), (0, FOG), (1.5, (0x23 / 255, 0x27 / 255, 0x2c / 255)), (9, (0x17 / 255, 0x1a / 255, 0x1e / 255)),
                 (22, (0x0e / 255, 0x10 / 255, 0x13 / 255)), (90, (0x0b / 255, 0x0d / 255, 0x10 / 255))]
        m = Mesh("sky")
        R, nseg = 150.0, 36

        def col(el):
            for (e0, c0), (e1, c1) in zip(stops, stops[1:]):
                if el <= e1:
                    u = (el - e0) / (e1 - e0)
                    return tuple(c0[i] + (c1[i] - c0[i]) * u for i in range(3)) + (1.0,)
            return stops[-1][1] + (1.0,)
        els = [-20, 0, 0.7, 1.5, 3, 5, 9, 14, 22, 35, 60, 89]
        for j in range(len(els) - 1):
            e0, e1 = els[j], els[j + 1]
            for i in range(nseg):
                a0, a1 = 2 * math.pi * i / nseg, 2 * math.pi * (i + 1) / nseg
                P = lambda a, e: (R * math.cos(math.radians(e)) * math.cos(a), R * math.cos(math.radians(e)) * math.sin(a), R * math.sin(math.radians(e)))
                c0, c1 = col(e0), col(e1)
                m.tri(P(a0, e0), P(a1, e1), P(a1, e0), (c0, c1, c0))
                m.tri(P(a0, e0), P(a0, e1), P(a1, e1), (c0, c1, c1))
        self.sky = m.node()
        self.sky.reparentTo(self.root)
        self.sky.setLightOff()
        self.sky.setFogOff()
        self.sky.setTwoSided(True)
        self.sky.setBin("background", 0)
        self.sky.setDepthWrite(False)
        self.sky.setDepthTest(False)

    def place_sky(self, cam_pos):
        self.sky.setPos(cam_pos[0], cam_pos[1], cam_pos[2] - 0.66)

    # ground, taxiways, apron
    def _ground(self):
        g = flat(160, 160, -6, 0, -0.004, uv_rep=(90, 90), name="ground")
        g.setTexture(texture(speckle(256, 256, 9000, "#3a3e44", 34), repeat=True, name="ground"))
        g.setColor(hexc(0x8a9098))
        g.reparentTo(self.root)
        pad = flat(4.6, 3.4, 1.0, -0.2, -0.003, name="pad")
        pad.setTexture(texture(soft_pad(), name="pad"))
        pad.setColor(hexc(0x9ba1a9))
        pad.setTransparency(TransparencyAttrib.MAlpha)
        pad.setDepthWrite(False)
        pad.reparentTo(self.root)
        taxi = texture(speckle(128, 128, 2000, "#2d3035", 26, seed=5), repeat=True, name="taxi")
        apron = texture(speckle(128, 128, 2000, "#393d43", 22, seed=9), repeat=True, name="apron")
        self.shoulder_tex = texture(speckle(128, 128, 2000, "#43474d", 24, seed=13), repeat=True, name="shoulder")

        def strip(x0, y0, x1, y1, w, tex, z, off, col=0x9aa0a8):
            ln = math.hypot(x1 - x0, y1 - y0)
            s = flat(ln, w, (x0 + x1) / 2, (y0 + y1) / 2, z, math.atan2(y1 - y0, x1 - x0), uv_rep=(ln * 30, w * 30))
            if tex is not None:
                s.setTexture(tex)
            s.setColor(hexc(col))
            s.setDepthOffset(off)
            s.reparentTo(self.root)
            return s
        strip(0.02, TZ, L - 0.02, TZ, 0.05, taxi, 0.0005, 1)
        strip(0.02, TZ, L - 0.02, TZ, 0.003, None, 0.0012, 2, 0x6b7078).setLightOff()
        for x0, x1 in ((0.05, 0.05), (0.85, 1.12), (1.42, 1.7), (L - 0.05, L - 0.05)):
            strip(x0, -RW_W / 2, x1, TZ, 0.045, taxi, 0.0004, 1)
            strip(x0, -RW_W / 2, x1, TZ, 0.003, None, 0.0011, 2, 0x6b7078).setLightOff()
        a = flat(1.3, 0.22, 0.85, -0.58, 0.0003, uv_rep=(26, 4.4))
        a.setTexture(apron)
        a.setColor(hexc(0x9aa0a8))
        a.setDepthOffset(1)
        a.reparentTo(self.root)
        for x in (0.35, 0.85, 1.35):
            strip(x, TZ, x, -0.47, 0.04, taxi, 0.0004, 1)
        strip(-0.8, -1.2, 2.0, -1.12, 0.035, taxi, 0.0004, 1)          # landside road
        strip(0.1, 0.36, L - 0.1, 0.36, 0.03, taxi, 0.0004, 1)          # service road, north side

    def _buildings(self):
        light, dark = hexc(0x7d838b), hexc(0x5b6067)
        m = Mesh("buildings")
        prism(0.13, 0.2, 0.04, 6, 0.85, -0.9, 0.0, 0.3, 1.7, 0.7, light, m)          # main terminal
        prism(0.08, 0.13, 0.032, 5, 0.25, -0.95, 0.0, 0.9, 1.4, 0.8, light, m)
        box(1.15, 0.045, 0.018, 0.8, -0.74, 0.0, 0, dark, m)                          # pier
        prism(0.008, 0.012, 0.09, 8, 0.05, -0.7, 0.0, 0, 1, 1, dark, m)               # tower
        for i in range(6):
            box(0.15, 0.065, 0.022, 0.2 + i * 0.25, 0.46, 0.0, 0, dark, m)           # hangars
        for i in range(5):
            box(0.1, 0.05, 0.018, 2.55 + (i % 2) * 0.15, 0.3 + i * 0.12, 0.0, 0, dark, m)
        b = m.node()
        b.reparentTo(self.root)
        lit = Mesh("lit")
        box(0.4, 0.004, 0.004, 0.85, -0.79, 0.024, 0, hexc(0xe9eef4), lit)           # lit facade slits
        prism(0.022, 0.016, 0.016, 8, 0.05, -0.7, 0.089, 0, 1, 1, hexc(0x8ea2b4), lit)  # tower cab
        n = lit.node()
        n.setLightOff()
        n.reparentTo(self.root)

    # runway, overlays
    def _runway(self):
        rw_len = L + PRE
        sh = flat(rw_len + 0.02, RW_W + 0.05, (L - PRE) / 2, 0, 0.0006, uv_rep=(rw_len * 30, 7))
        sh.setTexture(self.shoulder_tex)
        sh.setColor(hexc(0x9aa0a8))
        sh.setDepthOffset(1)
        sh.reparentTo(self.root)
        rw = flat(rw_len, RW_W, (L - PRE) / 2, 0, 0.001, name="runway")
        rw.setTexture(texture(runway_image(), name="runway"))
        rw.setColor(hexc(0xc0c5cc))
        rw.setDepthOffset(2)
        rw.reparentTo(self.root)
        block = texture(stripes("#f0a73a"), repeat=True, name="block")
        unk = texture(stripes("#9fb4c7"), repeat=True, name="unknown")
        self.seg_ov = []
        for i in range(4):
            o = flat(L / 4, RW_W * 1.06, (i + 0.5) * L / 4, 0, 0.002, uv_rep=(10, 2.2))
            o.setTexture(block)
            o.setTransparency(TransparencyAttrib.MAlpha)
            o.setDepthWrite(False)
            o.setDepthOffset(4)
            o.setLightOff()
            o.reparentTo(self.root)
            o.hide()
            self.seg_ov.append(o)
        self.unk_ov = flat(L, RW_W * 1.06, L / 2, 0, 0.0018, uv_rep=(36, 2.2))
        self.unk_ov.setTexture(unk)
        self.unk_ov.setTransparency(TransparencyAttrib.MAlpha)
        self.unk_ov.setDepthWrite(False)
        self.unk_ov.setDepthOffset(3)
        self.unk_ov.setLightOff()
        self.unk_ov.reparentTo(self.root)
        self.unk_ov.hide()
        self.obstacle = box(0.03, 0.018, 0.012, 0, 0, 0, 0.3, hexc(0xf0a73a)).node()
        self.obstacle.reparentTo(self.root)
        self.obstacle.hide()

    def _runway_lights(self):
        n = 40
        edge = []
        for k in range(n + 1):
            x = L * k / n
            edge += [(x, RW_W / 2 + 0.006, 0.004), (x, -RW_W / 2 - 0.006, 0.004)]
        sprites(edge, 0.04, hexc(0xfff3dc), self.glow, "edge").reparentTo(self.root)
        bars = []
        for k in range(-4, 5):
            bars += [(-0.006, k * RW_W / 9, 0.004), (L + 0.006, k * RW_W / 9, 0.004)]
        sprites(bars, 0.035, hexc(0xdfe8f0), self.glow, "bars").reparentTo(self.root)
        self.apr_line = [(-0.03 * (k + 1), 0.0, 0.004) for k in range(20)]
        apr = list(self.apr_line)
        for xb in (-0.15, -0.3):
            apr += [(xb, k * 0.018, 0.004) for k in range(-3, 4) if k]
        sprites(apr, 0.03, hexc(0xfff6e6, 0.4), self.glow, "approach").reparentTo(self.root)
        self.rabbit = sprites([(0, 0, 0)], 0.07, hexc(0xffffff), self.glow, "rabbit")
        self.rabbit.reparentTo(self.root)

    def _guides(self, routes):
        def seg(x0, y0, a0, x1, y1, a1, n):
            return [CM.warp(x0 + (x1 - x0) * u, y0 + (y1 - y0) * u, a0 + (a1 - a0) * u) for u in (i / n for i in range(n + 1))]
        faf, faf_ft = V["FAF_NM"], V["FAF_FT"]
        lines([seg(-faf, 0, 0, 0, 0, 0, 40)], hexc(0x5c646e, 0.55), name="centreline").reparentTo(self.root)
        gs = seg(-faf, 0, faf_ft, 0, 0, 0, 60)
        lines([gs[i:i + 2] for i in range(0, len(gs) - 1, 2)], hexc(0x7c8590, 0.7), name="glideslope").reparentTo(self.root)
        self.routes_np = None
        self.set_routes(routes)
        rings = []
        for R in (5, 10, 20, 40):
            pts = []
            for a in range(90, 271, 4):
                p = CM.warp(R * math.cos(math.radians(a)), R * math.sin(math.radians(a)))
                pts.append((p[0], p[1], 0.001))
            for a in range(-90, 91, 4):
                p = CM.warp(L + R * math.cos(math.radians(a)), R * math.sin(math.radians(a)))
                pts.append((p[0], p[1], 0.001))
            rings.append(pts)
        lines(rings, hexc(0x59616b, 0.32), loop=True, name="rings").reparentTo(self.root)

    def set_routes(self, routes):
        """Entry routes (one line per flight's entry bearing to the FAF); replaced for every new episode."""
        if self.routes_np is not None:
            self.routes_np.removeNode()
            self.routes_np = None
        faf, faf_ft = V["FAF_NM"], V["FAF_FT"]
        rts = []
        for brg in routes:
            th = math.radians(brg)
            rts.append([CM.warp(-40 * math.cos(th) + (-faf + 40 * math.cos(th)) * u, 40 * math.sin(th) * (1 - u), faf_ft)
                        for u in (i / 60 for i in range(61))])
        if rts:
            self.routes_np = lines(rts, hexc(0x4d545d, 0.45), name="routes")
            self.routes_np.reparentTo(self.root)

    # per frame
    def update(self, t, real_t, wins):
        blocked, unknown = CM.runway_status(wins, t)
        first = next((i for i, b in enumerate(blocked) if b), -1)
        a = 0.7 + 0.15 * math.sin(real_t * 3)
        for i, o in enumerate(self.seg_ov):
            if blocked[i]:
                o.show()
                o.setAlphaScale(a)
            else:
                o.hide()
        if first >= 0:
            self.obstacle.show()
            self.obstacle.setPos((first + 0.5) * L / 4, 0.0, 0.0)
        else:
            self.obstacle.hide()
        if unknown and first < 0:
            self.unk_ov.show()
            self.unk_ov.setAlphaScale(0.45 + 0.15 * math.sin(real_t * 3))
        else:
            self.unk_ov.hide()
        k = int((1 - (real_t * 2) % 1) * len(self.apr_line)) % len(self.apr_line)
        self.rabbit.setPos(*self.apr_line[k])
        return blocked, unknown
