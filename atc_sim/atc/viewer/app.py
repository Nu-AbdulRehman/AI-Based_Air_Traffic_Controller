"""The desktop viewer window (Panda3D ShowBase): fixed camera, frame loop, input.

Each frame: move the view clock (play / pause / speed), let a live source simulate up to it, place the aircraft,
update runway overlays, then ImGui draws the overlay (hud.py). The simulation runs on this thread: one decision
step costs about 0.1 ms, far below a 16 ms frame.
"""
import math
import time

from panda3d.core import AntialiasAttrib, Point3, loadPrcFileData

from ..view3d import common as CM

CAM_POS = (3.25, -0.74, 0.66)       # same fixed camera as the browser replay (three.js frame converted to z-up)
CAM_AT = (-0.9, 0.25, -0.32)
HFOV, VFOV_MIN, VFOV_MAX = 66.0, 30.0, 44.0
PICK_PX = 28


def configure(size=(1600, 900), offscreen=False, title="ATC simulator"):
    prc = [f"window-title {title}", f"win-size {size[0]} {size[1]}", "framebuffer-multisample 1", "multisamples 4",
           "audio-library-name null", "textures-power-2 none", "notify-level-display error", "notify-level-glgsg error",
           "sync-video " + ("#f" if offscreen else "#t"), "default-near 0.05", "default-far 400",
           "hardware-point-sprites #t"]
    if offscreen:
        prc.append("window-type offscreen")
    loadPrcFileData("atc-viewer", "\n".join(prc))


class _NoPointer:
    def getInWindow(self):
        return False


class _OffscreenWin:
    """Offscreen buffers have no mouse pointer; ImGui's backend asks for one every frame."""
    def __init__(self, win):
        self._w = win

    def __getattr__(self, k):
        return getattr(self._w, k)

    def getPointer(self, i):
        return _NoPointer()


def _patch_imgui_bounds():
    """p3dimgui stores (x, y, u, v) in a 4-float vertex column; Panda reads it as a homogeneous point and divides
    by v when it computes bounds, so a glyph on the top row of the font atlas (v = 0) gives NaN bounds and an
    assertion. An overlay never needs culling: give its nodes fixed infinite bounds instead."""
    from p3dimgui import backend as B
    from panda3d.core import OmniBoundingVolume
    if getattr(B.ImGuiBackend, "_atc_patched", False):
        return
    orig = B.ImGuiBackend._ImGuiBackend__createGeomnode

    def create(vdata):
        np_ = orig(vdata)
        node = np_.node()
        node.modifyGeom(0).setBounds(OmniBoundingVolume())
        node.setBounds(OmniBoundingVolume())
        node.setFinal(True)
        return np_
    B.ImGuiBackend._ImGuiBackend__createGeomnode = staticmethod(create)
    B.ImGuiBackend._atc_patched = True


def _make_base():
    from direct.showbase.ShowBase import ShowBase

    class ViewerBase(ShowBase):
        def windowEvent(self, win):
            super().windowEvent(win)
            if getattr(self, "viewer", None) is not None and win == self.win:
                self.viewer.fit_lens()
    return ViewerBase


class Viewer:
    def __init__(self, source, speed=30, autoplay=True, offscreen=False):
        import p3dimgui
        from panda3d.core import ButtonThrower, NodePath
        from .aircraft import Aircraft
        from .hud import Hud
        from .scene import FOG, AirportScene
        self.base = base = _make_base()()
        base.viewer = self
        base.disableMouse()
        base.setBackgroundColor(*FOG, 1)
        base.render.setAntialias(AntialiasAttrib.MMultisample)
        self.render = base.render
        self.src, self.data = source, source.data
        self.offscreen = offscreen
        self.scene = AirportScene(base.render, getattr(self.data, "routes", ()))
        self.aircraft = Aircraft(base.render, self.scene.glow)
        base.camera.setPos(*CAM_POS)
        base.camera.lookAt(Point3(*CAM_AT))
        self.scene.place_sky(CAM_POS)
        self.lens = base.camLens
        self.lens.setNearFar(0.05, 400)
        self.fit_lens()
        # state
        self.t = float(self.data.t0 or 0.0)
        self.playing, self.speed = bool(autoplay), speed
        self.selected = None
        self.real_t, self.fps, self._fc, self._ft = 0.0, 0.0, 0, 0.0
        self.states, self.items, self.active = {}, [], []
        self.rwy, self.runway_labels = ([None] * 4, False), []
        self.counts = dict(air=0, landed=0, div=0, crash=0)
        self.training = hasattr(source, "pol_snapshot")      # watching training (TrainingSource)
        self.loops = hasattr(source, "next_episode")          # training or a looping live run (LoopSource)
        self._hold = 0.0                  # seconds the finished episode stays on screen before the next one
        # ImGui overlay
        win = _OffscreenWin(base.win) if offscreen else base.win
        if not base.buttonThrowers:
            base.buttonThrowers = [NodePath(ButtonThrower("bt"))]
        _patch_imgui_bounds()
        p3dimgui.init(window=win, wantPlaceManager=False, wantExplorerManager=False, wantTimeSliderManager=False)
        self.hud = Hud(self)
        base.accept("imgui-new-frame", self.hud.draw)
        base.taskMgr.add(self._frame, "viewer-frame", sort=-20)
        for key, fn in (("space", self.toggle_play), ("escape", lambda: self.select(None)),
                        ("arrow_left", lambda: self.seek(self.t - 30)), ("arrow_right", lambda: self.seek(self.t + 30)),
                        ("mouse1", self._click)):
            base.accept(key, self._key(fn))
        for k, s in enumerate((5, 10, 30, 60, 120), 1):
            base.accept(str(k), self._key(lambda s=s: setattr(self, "speed", s)))
        base.exitFunc = self._on_exit
        self._last = time.perf_counter()

    # ------------------------------------------------------------------ view
    def win_size(self):
        w = self.base.win
        return w.getXSize(), w.getYSize()

    def fit_lens(self):
        W, H = self.win_size()
        asp = W / max(1, H)
        v = math.degrees(2 * math.atan(math.tan(math.radians(HFOV / 2)) / asp))
        v = min(VFOV_MAX, max(VFOV_MIN, v))
        h = math.degrees(2 * math.atan(math.tan(math.radians(v / 2)) * asp))
        self.lens.setFov(h, v)

    def to_screen(self, p):
        """Display point -> window pixels (None when behind the camera). Off-screen points still get pixels."""
        q = self.base.cam.getRelativePoint(self.render, Point3(*p))
        if q.y <= 1e-4:
            return None
        full = self.lens.getProjectionMat().xform((q.x, q.y, q.z, 1.0))
        if full[3] <= 0:
            return None
        W, H = self.win_size()
        return ((full[0] / full[3] + 1) * 0.5 * W, (1 - full[1] / full[3]) * 0.5 * H)

    # ------------------------------------------------------------------ controls
    def _key(self, fn):
        def run(*a):
            im = getattr(self.base, "imgui", None)
            if im is not None and im.isKeyboardCaptured():
                return
            fn(*a)
        return run

    def toggle_play(self):
        d = self.data
        if not self.playing and not self.src.live and self.t >= d.t_end - 1e-6:
            self.t = d.t0                     # replay finished: play again from the start
        self.playing = not self.playing

    def seek(self, t):
        if self.src.live:                    # live runs only move forward
            return
        self.t = min(max(t, self.data.t0), self.data.t_end)

    def select(self, fid):
        self.selected = fid

    def finish_now(self):
        self.src.close()
        self.t = self.t_avail()
        self.playing = False

    def _click(self):
        im = getattr(self.base, "imgui", None)
        if im is not None and im.isMouseCaptured():
            return
        if not self.base.mouseWatcherNode.hasMouse():
            return
        m = self.base.mouseWatcherNode.getMouse()
        W, H = self.win_size()
        mx, my = (m.x + 1) * 0.5 * W, (1 - m.y) * 0.5 * H
        for x0, y0, x1, y1, fid in reversed(self.hud.hits):
            if x0 <= mx <= x1 and y0 <= my <= y1:
                self.select(fid)
                return
        best, bd = None, PICK_PX
        for it in self.items:
            if it["off"]:
                continue
            d = math.hypot(it["sx"] - mx, it["sy"] - my)
            if d < bd:
                best, bd = it["fid"], d
        if best:
            self.select(best)

    def t_avail(self):
        """Latest sim time the view may show: the live engine clock, or the end of the replay."""
        return float(self.src.engine.t) if self.src.live else self.data.t_end

    # ------------------------------------------------------------------ frame
    def _frame(self, task):
        now = time.perf_counter()
        dt = min(0.1, now - self._last)
        self._last = now
        self.step(dt)
        return task.cont

    def step(self, dt):
        """Advance the view by dt real seconds (the frame task calls this; tests call it directly)."""
        self.real_t += dt
        self._fc += 1
        self._ft += dt
        if self._ft >= 0.5:
            self.fps, self._fc, self._ft = self._fc / self._ft, 0, 0.0
        d, src = self.data, self.src
        if self.training:
            src.read_progress()
        if self.loops:
            if d.finished and self.t >= self.t_avail() - 1e-6:
                self._hold += dt
                if self._hold > 3.0:          # show the result for 3 s, then fly the next episode with the newest snapshot
                    self.next_episode()
                    d = self.data
            else:
                self._hold = 0.0
        if self.playing:
            self.t += dt * self.speed
            if src.live:
                src.advance_to(self.t)
            avail = self.t_avail()
            if self.t >= avail:
                self.t = avail
                if d.finished and not self.loops:
                    self.playing = False
        elif src.live:
            src.advance_to(self.t)
        self.rwy = self.scene.update(self.t, self.real_t, d.wins)
        self._runway_labels()
        self.states = self.aircraft.update(d, self.t, self.real_t, CAM_POS, self.selected)
        self._items()

    def next_episode(self):
        self.src.next_episode()
        self.data = self.src.data
        self.t = float(self.data.t0 or 0.0)
        self._hold = 0.0
        if self.selected not in self.data.flights:
            self.selected = None
        self.aircraft.reset()
        self.scene.set_routes(getattr(self.data, "routes", ()))
        self.hud.on_new_episode()

    def _runway_labels(self):
        blocked, unknown = self.rwy
        L = CM.RUNWAY_LEN
        self.runway_labels = [(f"BLOCKED · {b.replace('_', ' ')}", ((i + 0.5) * L / 4, 0.0, 0.01), 0xf0a73a)
                              for i, b in enumerate(blocked) if b]
        if unknown and not self.runway_labels:
            self.runway_labels = [("RUNWAY STATUS UNKNOWN", (L / 2, 0.0, 0.01), 0x9fb4c7)]

    def _items(self):
        W, H = self.win_size()
        items, active = [], []
        c = dict(air=0, landed=0, div=0, crash=0)
        t = self.t
        for fid, tr in self.data.flights.items():
            if tr.res and t >= tr.res[0]:
                typ = tr.res[1]
                c["landed" if typ == "TOUCHDOWN" else "div" if typ == "DIVERT" else "crash"] += 1
        for fid, st in self.states.items():
            tr = self.data.flights[fid]
            i = st.i
            it = dict(fid=fid, st=st, alt=0 if st.rolling else tr.a[i], spd=round(tr.s[i]), thr=math.hypot(tr.x[i], tr.y[i]))
            active.append(it)
            if not st.outcome:
                c["air"] += 1
            s = self.to_screen(st.pos)
            if s is None:
                continue
            off = "L" if s[0] < 0 else "R" if s[0] > W else ("" if 0 <= s[1] <= H else "B")
            if off == "B":
                continue
            it.update(sx=s[0], sy=s[1], off=off)
            if off:
                it.update(lx=max(8, min(W - 130, s[0])), ly=max(60, min(H - 140, s[1] - 30)), ld=1e9)
            else:
                it.update(lx=s[0] + 12, ly=s[1] - 44, ld=math.dist(st.pos, CAM_POS))
            items.append(it)
        self.items, self.active, self.counts = items, active, c

    # ------------------------------------------------------------------ run / exit
    def _on_exit(self):
        try:
            self.src.close()
        except Exception as e:          # never lose the window close because of a write error
            print("viewer: could not finish the run:", e)
        if self.data.out_dir and self.src.live:
            print(f"viewer: run saved to {self.data.out_dir}")

    def run(self):
        self.base.run()

    def screenshot(self, path, frames=3):
        """Render a few frames and save the window (offscreen tests and docs)."""
        for _ in range(frames):
            self.base.taskMgr.step()
        self.base.win.saveScreenshot(str(path))
        return path
