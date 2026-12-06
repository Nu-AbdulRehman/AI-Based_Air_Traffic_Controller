"""Builds the ~60 s motion-graphics ad (ad_video/ATC_AI_ad.mp4) from real footage:
Godot replays (footage/, shots/), the Streamlit app capture (app_capture/) and real model outputs.
Run with the project venv:  atc_sim/venv/Scripts/python.exe ad_video/make_ad.py [--preview]"""
import json, math, subprocess, sys, wave
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
SIM = HERE.parent / "atc_sim"
FF = imageio_ffmpeg.get_ffmpeg_exe()
W, H, FPS = 1920, 1080, 30
PREVIEW = "--preview" in sys.argv          # fast low-res pass
ORANGE, CREAM, BG, SLAB, RED, GREEN, BLUE = (242, 140, 40), (189, 185, 176), (12, 13, 14), (24, 24, 24), (235, 64, 52), (46, 204, 113), (30, 106, 150)
FONT = "C:/Windows/Fonts/bahnschrift.ttf"
MONO = "C:/Windows/Fonts/consolab.ttf"
_fc = {}


def font(size, weight="Bold Condensed"):
    k = (size, weight)
    if k not in _fc:
        if weight == "mono":
            _fc[k] = ImageFont.truetype(MONO, size)
        else:
            f = ImageFont.truetype(FONT, size)
            f.set_variation_by_name(weight)
            _fc[k] = f
    return _fc[k]


def ease(x):  # ease out cubic, clamped
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


def ease_io(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def clamp01(x):
    return min(max(x, 0.0), 1.0)


# ------------------------------------------------------------------ video sources
class Video:
    """Sequential reader: frame at local time t (seconds) of `path` from src_t0, played at `speed`, scaled to 1920x1080."""

    def __init__(self, path, src_t0=0.0, speed=1.0, dur=20.0):
        self.path, self.src_t0, self.speed = str(path), src_t0, speed
        vf = f"setpts=(PTS-STARTPTS)/{speed},fps={FPS},scale={W}:{H}:flags=lanczos"
        self.gen = imageio_ffmpeg.read_frames(self.path, input_params=["-ss", f"{src_t0:.3f}"],
                                              output_params=["-vf", vf, "-t", f"{dur:.3f}"])
        next(self.gen)
        self.idx, self.last = -1, np.zeros((H, W, 3), np.uint8)

    def at(self, t):
        want = int(round(t * FPS))
        while self.idx < want:
            try:
                b = next(self.gen)
                self.last = np.frombuffer(b, np.uint8).reshape(H, W, 3)
            except StopIteration:
                self.idx = want          # hold the last frame
                break
            self.idx += 1
        return self.last


_open = {}


def vframe(key, path, t, src_t0=0.0, speed=1.0, dur=20.0):
    if key not in _open:
        _open[key] = Video(path, src_t0, speed, dur)
    return _open[key].at(t)


def kenburns(arr, t, dur, z0=1.0, z1=1.12, c0=(0.5, 0.5), c1=None):
    c1 = c1 or c0
    p = ease_io(t / dur) if dur > 0 else 0
    z = z0 + (z1 - z0) * p
    cx = (c0[0] + (c1[0] - c0[0]) * p) * W
    cy = (c0[1] + (c1[1] - c0[1]) * p) * H
    if abs(z - 1) < 1e-3:
        return Image.fromarray(arr)
    cw, ch = W / z, H / z
    x0 = min(max(cx - cw / 2, 0), W - cw)
    y0 = min(max(cy - ch / 2, 0), H - ch)
    im = Image.fromarray(arr)
    return im.resize((W, H), Image.BILINEAR, box=(x0, y0, x0 + cw, y0 + ch))


def grade(im, dark=0.0, contrast=1.08, warm=True):
    a = np.asarray(im).astype(np.float32)
    a = (a - 128) * contrast + 128
    if warm:  # teal shadows / orange highlights
        lum = a.mean(2, keepdims=True) / 255
        a += (np.array([10, 2, -8]) * lum + np.array([-6, 0, 6]) * (1 - lum))
    a *= (1 - dark)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


# ------------------------------------------------------------------ overlays (precomputed)
def make_vignette():
    y, x = np.mgrid[0:H, 0:W]
    r = np.sqrt(((x - W / 2) / (W / 2)) ** 2 + ((y - H / 2) / (H / 2)) ** 2)
    a = np.clip((r - 0.65) / 0.75, 0, 1) ** 1.6 * 200
    v = np.zeros((H, W, 4), np.uint8)
    v[..., 3] = a.astype(np.uint8)
    scan = np.zeros((H, W, 4), np.uint8)
    scan[::3, :, 3] = 22
    return Image.fromarray(v), Image.fromarray(scan)


VIGNETTE, SCAN = make_vignette()


def glitch(im, amt, seed):
    """RGB split + horizontal slice shifts + noise bars. amt 0..1."""
    if amt <= 0.01:
        return im
    rng = np.random.default_rng(seed)
    a = np.asarray(im).copy()
    s = int(4 + 28 * amt)
    a[..., 0] = np.roll(a[..., 0], s, 1)
    a[..., 2] = np.roll(a[..., 2], -s, 1)
    for _ in range(int(3 + 14 * amt)):
        y = rng.integers(0, H - 10)
        h = int(rng.integers(4, 10 + 80 * amt))
        a[y:y + h] = np.roll(a[y:y + h], int(rng.integers(-160, 160) * amt), 1)
    if amt > 0.4:
        for _ in range(3):
            y = rng.integers(0, H - 6)
            a[y:y + int(rng.integers(2, 6))] = np.array(ORANGE if rng.random() < .5 else (255, 255, 255))
    return Image.fromarray(a)


def flash(im, amt, color=(255, 255, 255)):
    if amt <= 0.01:
        return im
    return Image.blend(im, Image.new("RGB", (W, H), color), min(amt, 1) * 0.85)


# ------------------------------------------------------------------ drawing helpers
def text(d, xy, s, size, fill=(255, 255, 255), weight="Bold Condensed", anchor="la", track=0):
    f = font(size, weight)
    if not track:
        d.text(xy, s, font=f, fill=fill, anchor=anchor)
        return f.getbbox(s, anchor=anchor)
    x, y = xy
    total = sum(f.getlength(c) + track for c in s) - track
    if anchor[0] == "m":
        x -= total / 2
    elif anchor[0] == "r":
        x -= total
    for c in s:
        d.text((x, y), c, font=f, fill=fill, anchor="l" + anchor[1])
        x += f.getlength(c) + track
    return None


def tlen(s, size, weight="Bold Condensed"):
    return font(size, weight).getlength(s)


def kinetic(im, t, s, xy, size, fill=ORANGE, stagger=0.035, dur=0.35, anchor="l", weight="Bold Condensed", out_t=None,
            shadow=True):
    """Per-letter rise + fade reveal; optional exit at out_t."""
    f = font(size, weight)
    x, y = xy
    total = f.getlength(s)
    if anchor == "m":
        x -= total / 2
    elif anchor == "r":
        x -= total
    layer = Image.new("RGBA", (W, H))
    d = ImageDraw.Draw(layer)
    for i, c in enumerate(s):
        p = ease((t - i * stagger) / dur)
        if out_t is not None:
            p *= 1 - ease((t - out_t - i * stagger * 0.5) / (dur * 0.7))
        if p > 0.01:
            dy = (1 - p) * size * 0.6
            a = int(255 * p)
            if shadow:
                d.text((x + 6, y + dy + 6), c, font=f, fill=(0, 0, 0, int(a * 0.55)), anchor="ls")
            d.text((x, y + dy), c, font=f, fill=fill + (a,), anchor="ls")
        x += f.getlength(c)
    im.alpha_composite(layer) if im.mode == "RGBA" else im.paste(layer, (0, 0), layer)
    return total


def brackets(d, box, color=ORANGE, L=40, w=5):
    x0, y0, x1, y1 = box
    for (px, py, sx, sy) in [(x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)]:
        d.line([(px, py), (px + sx * L, py)], fill=color, width=w)
        d.line([(px, py), (px, py + sy * L)], fill=color, width=w)


def hud(im, t, label, gt=0.0, color=ORANGE):
    """Screen HUD: corner brackets, REC dot, timecode, section label."""
    d = ImageDraw.Draw(im, "RGBA")
    m = 36
    brackets(d, (m, m, W - m, H - m), color + (210,), L=70, w=4)
    if int(gt * 2) % 2 == 0:
        d.ellipse((m + 26, m + 26, m + 44, m + 44), fill=RED)
    text(d, (m + 56, m + 22), "REC", 26, (255, 255, 255), "SemiBold Condensed")
    tc = f"T+{int(gt // 60):02d}:{gt % 60:05.2f}"
    text(d, (W - m - 26, m + 22), tc, 26, (255, 255, 255), "mono", anchor="ra")
    if label:
        text(d, (m + 26, H - m - 24), label, 26, color, "SemiBold Condensed", anchor="ls", track=3)
    # ticks along the bottom
    for i in range(41):
        x = W / 2 - 400 + i * 20
        hh = 16 if i % 5 == 0 else 8
        d.line([(x, H - m - 10), (x, H - m - 10 - hh)], fill=(255, 255, 255, 90), width=2)


def panel(im, box, alpha=200, color=SLAB, edge=ORANGE):
    d = ImageDraw.Draw(im, "RGBA")
    d.rectangle(box, fill=color + (alpha,))
    d.rectangle((box[0], box[1], box[0] + 8, box[3]), fill=edge)
    return d


def alert(im, t, msg, y=120, color=RED, sub=None):
    """Hazard banner sliding in from the left, blinking warning chip."""
    p = ease(t / 0.35)
    if p <= 0:
        return
    d = ImageDraw.Draw(im, "RGBA")
    w = tlen(msg, 58) + 220
    x0 = -w + p * (w + 90)
    d.rectangle((x0, y, x0 + w, y + 96), fill=(10, 10, 10, 225))
    d.rectangle((x0, y, x0 + 18, y + 96), fill=color)
    # hazard stripes
    for k in range(0, 120, 24):
        d.polygon([(x0 + 30 + k, y + 96), (x0 + 42 + k, y + 96), (x0 + 60 + k, y), (x0 + 48 + k, y)], fill=color + (255,))
    blink = 255 if int(t * 4) % 2 == 0 else 120
    text(d, (x0 + 170, y + 50), msg, 58, color[:3] + (blink,) if False else color, "Bold Condensed", anchor="lm")
    if sub:
        text(d, (x0 + 172, y + 120), sub, 30, (255, 255, 255), "SemiBold Condensed", anchor="lm", track=2)


def lockon(im, t, box, label, color=RED, conf=None):
    """Target brackets collapse from wide onto the box, then a label tag."""
    p = ease(t / 0.5)
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    g = (1 - p) * 300
    b = (x0 - g, y0 - g, x1 + g, y1 + g)
    d = ImageDraw.Draw(im, "RGBA")
    a = int(255 * min(1, t / 0.2)) if t > 0 else 0
    if a <= 0:
        return
    brackets(d, b, color + (a,), L=28, w=5)
    if p > 0.95:
        d.line([(cx, y0 - 40), (cx, y0 - 12)], fill=color, width=3)
        d.line([(cx, y1 + 12), (cx, y1 + 40)], fill=color, width=3)
        d.line([(x0 - 40, cy), (x0 - 12, cy)], fill=color, width=3)
        d.line([(x1 + 12, cy), (x1 + 40, cy)], fill=color, width=3)
        tag = label + (f"  {conf}" if conf else "")
        tw = tlen(tag, 34) + 30
        d.rectangle((x1 + 50, y0 - 60, x1 + 50 + tw, y0 - 14), fill=color + (235,))
        d.line([(x1, y0), (x1 + 50, y0 - 37)], fill=color, width=3)
        text(d, (x1 + 65, y0 - 37), tag, 34, (255, 255, 255), "Bold Condensed", anchor="lm")


def terminal(im, t, lines, box, title="AI CONTROLLER // INSTRUCTIONS", cps=85, line_gap=0.15):
    """Typewriter log. lines: [(text, color)]. Each line types after the previous."""
    p = ease(t / 0.3)
    x0, y0, x1, y1 = box
    x0s = x1 - (x1 - x0) * p
    d = panel(im, (x0s, y0, x1, y1), 215)
    if p < 0.99:
        return
    text(d, (x0 + 30, y0 + 22), title, 26, ORANGE, "SemiBold Condensed", track=3)
    d.line([(x0 + 30, y0 + 60), (x1 - 24, y0 + 60)], fill=(255, 255, 255, 60), width=2)
    tt, y = t - 0.3, y0 + 80
    for s, col in lines:
        n = int(max(tt, 0) * cps)
        shown = s[:n]
        if n <= 0:
            break
        cursor = "█" if n < len(s) and int(t * 8) % 2 == 0 else ""
        text(d, (x0 + 30, y), "> " + shown + cursor, 30, col, "mono")
        y += 46
        tt -= len(s) / cps + line_gap


def counter(d, t, val, fmt, xy, size, fill=ORANGE, dur=0.9, anchor="la"):
    v = val * ease(t / dur)
    text(d, xy, fmt.format(v), size, fill, "Bold Condensed", anchor=anchor)


def pip(im, src, box, t, label=None, color=ORANGE):
    p = ease(t / 0.35)
    if p <= 0:
        return
    x0, y0, x1, y1 = box
    w, h = int((x1 - x0) * p), int((y1 - y0))
    if w < 4:
        return
    s = src.resize((x1 - x0, y1 - y0), Image.LANCZOS).crop((0, 0, w, h))
    im.paste(s, (x0, y0))
    d = ImageDraw.Draw(im, "RGBA")
    d.rectangle((x0 - 3, y0 - 3, x0 + w + 3, y1 + 3), outline=color, width=4)
    if label and p > 0.95:
        d.rectangle((x0 - 3, y0 - 44, x0 + tlen(label, 28) + 26, y0 - 3), fill=color)
        text(d, (x0 + 10, y0 - 24), label, 28, (10, 10, 10), "Bold Condensed", anchor="lm")


def runway_strip(d, t, y=930):
    d.rectangle((0, y, W, y + 150), fill=SLAB)
    off = (t * 600) % 240
    for k in range(-1, 10):
        x = k * 240 - off
        d.rectangle((x, y + 69, x + 120, y + 81), fill=(255, 255, 255))
    d.rectangle((0, H - 16, W, H), fill=ORANGE)


# ------------------------------------------------------------------ assets
F = HERE / "footage"
S = HERE / "shots"
APP = HERE / "app_capture"
RUN3 = SIM / "runs" / "ad" / "s03_touchdown_blocked"
CVDEMO = SIM / "models" / "godot_cnn" / "demo"
cv_conf = [(r.split(",")) for r in (RUN3 / "cv_frames.csv").read_text().splitlines()[1:]]
cv_td = [(float(r[0]), r[3], float(r[4])) for r in cv_conf if r[1] == "touchdown"]
debris_cam = Image.open(RUN3 / "cv_samples" / "debris_02.png").convert("RGB")
clear_cam = Image.open(RUN3 / "cv_samples" / "clear_04.png").convert("RGB")
marks = json.loads((APP / "marks.json").read_text()) if (APP / "marks.json").exists() else {}
APPV = APP / "app_capture.mp4"
stills = {p.stem: Image.open(p).convert("RGB") for p in (APP / "stills").glob("*.png")} if (APP / "stills").exists() else {}
cv_sheet = stills.get("image_1")          # the app's CNN-labelled CV sheet (Model Stats), captured at 2x


def app_t(name, default):
    return marks.get(name, default) - marks.get("start", 0)


# ------------------------------------------------------------------ scenes: (start, end, fn(t, gt) -> Image, label)
def sc_intro(t, gt):
    a = vframe("ov_intro", S / "s16_overview.mp4", t, 0, 1.0)
    im = grade(kenburns(a, t, 4.5, 1.25, 1.05), dark=0.55).convert("RGBA")
    d = ImageDraw.Draw(im, "RGBA")
    # grid
    for x in range(0, W, 96):
        d.line([(x, 0), (x, H)], fill=(242, 140, 40, 18))
    for y in range(0, H, 96):
        d.line([(0, y), (W, y)], fill=(242, 140, 40, 18))
    text(d, (160, 300), "AI2002 // FALL 2026", 32, (255, 255, 255, int(255 * clamp01(t / 0.4))), "SemiBold Condensed", track=6)
    kinetic(im, t - 0.3, "AI AIR TRAFFIC", (150, 520), 190, (255, 255, 255), stagger=0.03)
    kinetic(im, t - 0.8, "CONTROLLER", (150, 720), 230, ORANGE, stagger=0.035)
    if t > 1.9:
        d = ImageDraw.Draw(im, "RGBA")
        w = ease((t - 1.9) / 0.5) * 1100
        d.rectangle((160, 772, 160 + w, 784), fill=ORANGE)
        kinetic(im, t - 2.2, "PERCEIVE  ·  REASON  ·  ACT", (160, 870), 54, CREAM, stagger=0.02, weight="SemiBold Condensed")
    im = im.convert("RGB")
    return glitch(im, max(0, 1 - t / 0.5) + (0.6 if 2.0 < t < 2.12 else 0), int(t * 30))


def sc_stakes(t, gt):
    if t < 2.4:
        a = vframe("chase3", F / "s03_touchdown_blocked.mp4", t, 12.0, 4.0)
        im = grade(kenburns(a, t, 2.4, 1.0, 1.08)).convert("RGBA")
        d = ImageDraw.Draw(im, "RGBA")
        text(d, (W - 90, 110), "SIM SPEED ×240", 40, ORANGE, "Bold Condensed", anchor="ra", track=2)
        kinetic(im, t - 0.1, "8 ARRIVALS.", (110, 640), 150, (255, 255, 255))
        kinetic(im, t - 0.5, "ONE RUNWAY.", (110, 800), 150, ORANGE)
    else:
        tt = t - 2.4
        a = vframe("land_appr", S / "s03_land_approach.mp4", tt, 0.5, 1.3)
        im = grade(kenburns(a, tt, 2.1, 1.0, 1.1)).convert("RGBA")
        kinetic(im, tt - 0.05, "ZERO MARGIN.", (110, 940), 150, ORANGE)
    hud(im, t, "LIVE SIM  //  ATL RWY 27L", gt)
    return im.convert("RGB")


def sc_app(t, gt):
    # setup -> Run click (real time), then jump to results
    t_run = app_t("run_clicked", 5.3)
    if t < 1.8:          # setup panel, cursor moves to Run and clicks
        a = vframe("app1", APPV, t, max(0.0, t_run - 1.9), 1.0)
        im = kenburns(a, t, 1.8, 2.3, 2.0, (0.2, 0.22), (0.24, 0.27))
    elif t < 3.4:        # results: metrics + PASS + Godot replay in the page
        tt = t - 1.8
        a = vframe("app2", APPV, tt, app_t("results", 411.8) + 0.6, 2.0)
        im = kenburns(a, tt, 1.6, 1.75, 1.55, (0.6, 0.27), (0.6, 0.33))
    else:                # instruction log with the go-around
        tt = t - 3.4
        a = vframe("app3", APPV, tt, app_t("instruction_log", 424.6) + 0.8, 1.2)
        im = kenburns(a, tt, 1.6, 1.9, 1.9, (0.58, 0.62))
    im = im.convert("RGBA")
    d = ImageDraw.Draw(im, "RGBA")
    if t < 3.4:
        w = tlen("MISSION CONTROL", 96) + 80
        d.rectangle((70, 820, 70 + w * ease(t / 0.4), 1000), fill=(12, 13, 14, 235))
        if t > 0.25:
            kinetic(im, t - 0.25, "MISSION CONTROL", (110, 930), 96, ORANGE)
            text(ImageDraw.Draw(im, "RGBA"), (112, 975), "THE STREAMLIT DASHBOARD: PICK A SCENARIO, HIT RUN", 28, (255, 255, 255), "SemiBold Condensed", track=2)
    else:                # highlight the real go-around rows of the instruction log
        tt = t - 3.4
        q = ease(tt / 0.3)
        hl = Image.new("RGBA", (W, H))
        hd = ImageDraw.Draw(hl)
        hd.rectangle((40, 668, 40 + (W - 80) * q, 794), fill=(242, 140, 40, 55))
        im.alpha_composite(hl)
        d = ImageDraw.Draw(im, "RGBA")
        d.rectangle((40, 668, 40 + (W - 80) * q, 794), outline=ORANGE, width=5)
        if q > 0.95:
            tag = "AI DECISION: GO-AROUND"
            tw = tlen(tag, 40) + 40
            d.rectangle((W - 40 - tw, 610, W - 40, 668), fill=ORANGE)
            text(d, (W - 40 - tw + 20, 639), tag, 40, BG, "Bold Condensed", anchor="lm")
    hud(im, t, "STREAMLIT // LOCALHOST:8501", gt)
    return im.convert("RGB")


def section(im, t, num, word, color=ORANGE):
    d = ImageDraw.Draw(im, "RGBA")
    p = ease(t / 0.3)
    d.rectangle((0, H / 2 - 170, W * p, H / 2 + 170), fill=(12, 13, 14, 225))
    if t > 0.15:
        kinetic(im, t - 0.15, num, (140, H / 2 + 110), 300, color, stagger=0.05)
        kinetic(im, t - 0.35, word, (520, H / 2 + 100), 250, (255, 255, 255), stagger=0.04)


def sc_perceive(t, gt):
    a = vframe("tdside", S / "s03_touchdown_side.mp4", t, 0, 1.0)
    im = grade(kenburns(a, t, 2.0, 1.1, 1.0), 0.25).convert("RGBA")
    section(im, t, "01", "PERCEIVE")
    im = im.convert("RGB")
    return glitch(im, max(0, 1 - t / 0.35), int(gt * 30))


def sc_debris(t, gt):
    # debris close-up: real Godot runway frame, punch-in on the cement bag
    a = vframe("debris", S / "s03_debris_close.mp4", t, 0.0, 0.75)
    z = 1.0 + 0.9 * ease_io(t / 3.0)
    im = grade(kenburns(a, min(t, 3.0), 3.0, 1.0, 1.9, (0.5, 0.5), (0.497, 0.52))).convert("RGBA")
    # bag location in the zoomed frame (source ~ (954, 564))
    zz = 1.0 + 0.9 * ease_io(min(t, 3.0) / 3.0)
    cx, cy = 0.5 + (0.497 - 0.5) * ease_io(min(t, 3.0) / 3.0), 0.5 + (0.52 - 0.5) * ease_io(min(t, 3.0) / 3.0)
    vx0, vy0 = cx * W - W / zz / 2, cy * H - H / zz / 2
    bx, by = (954 - vx0) * zz, (564 - vy0) * zz
    hw, hh = 42 * zz, 28 * zz
    lockon(im, t - 0.9, (bx - hw, by - hh, bx + hw, by + hh), "DEBRIS", RED, "97.8%")
    alert(im, t - 0.4, "CONFLICT: DEBRIS ON TOUCHDOWN ZONE", y=110, sub="RUNWAY 27L  //  CNN RUNWAY CAMERA")
    # CNN read-out panel: real touchdown-camera confidences from the run
    if t > 1.6:
        tt = t - 1.6
        d = panel(im, (W - 640, 300, W - 70, 760), 220)
        text(d, (W - 610, 322), "CNN  //  TOUCHDOWN CAMERA", 28, ORANGE, "SemiBold Condensed", track=2)
        pip(im, debris_cam, (W - 610, 370, W - 410, 570), tt, None, RED)
        d = ImageDraw.Draw(im, "RGBA")
        seq = [r for r in cv_td if 1180 <= r[0] <= 1240]
        k = min(len(seq) - 1, int(tt * 6))
        tcur, lab, conf = seq[k]
        col = RED if lab == "debris" else GREEN
        text(d, (W - 390, 380), lab.upper(), 64, col, "Bold Condensed")
        text(d, (W - 390, 460), f"{conf * 100:.1f}%", 64, (255, 255, 255), "Bold Condensed")
        text(d, (W - 390, 535), f"SIM {int(tcur // 60):02d}:{int(tcur % 60):02d}", 26, CREAM, "mono")
        # confidence bars over time
        x0, yb = W - 610, 730
        for i, (tq, lb, cf) in enumerate(seq[:k + 1]):
            hgt = cf * 120
            d.rectangle((x0 + i * 42, yb - hgt, x0 + i * 42 + 30, yb), fill=(RED if lb == "debris" else GREEN))
        text(d, (W - 610, 745), "CLEAR → DEBRIS IN 5 s", 24, (255, 255, 255), "SemiBold Condensed", track=2)
    hud(im, t, "PERCEPTION // CV MODEL", gt, RED)
    im = im.convert("RGB")
    return glitch(im, 0.5 if 0.4 < t < 0.52 else 0, int(gt * 30))


def sc_act(t, gt):
    if t < 3.0:
        a = vframe("high3", S / "s03_conflict_high.mp4", t, 0.6, 1.3)
        im = grade(kenburns(a, t, 3.0, 1.05, 1.18, (0.45, 0.55))).convert("RGBA")
        if t < 0.9:
            section(im, t, "02", "REASON")
        terminal(im, t - 0.6, [
            ("RUNWAY CLOSED  ~5 MIN LEFT", RED),
            ("S3-3, CANCEL LANDING CLEARANCE,", (255, 255, 255)),
            ("   GO AROUND, RUNWAY BLOCKED", ORANGE),
            ("S3-4, GO AROUND, RUNWAY CLOSED", ORANGE),
        ], (W - 860, 250, W - 70, 520))
        label = "DECISION // PPO CONTROLLER"
    else:
        tt = t - 3.0
        a = vframe("ga_chase", S / "s03_goaround_chase.mp4", tt, 1.0, 1.4)
        im = grade(kenburns(a, tt, 3.0, 1.0, 1.12)).convert("RGBA")
        alert(im, tt, "GO-AROUND EXECUTED", y=120, color=ORANGE, sub="S3-3  CLIMBS AWAY FROM THE BLOCKED RUNWAY")
        # decision timeline: detect / confirm / act (real event times from the run)
        if tt > 0.4:
            d = panel(im, (90, 820, 1180, 960), 215)
            pts = [("DEBRIS", "20:00", RED), ("CNN CONFIRMS", "+15 s", ORANGE), ("GO-AROUND", "+22 s", GREEN)]
            for i, (nm, tm, c) in enumerate(pts):
                q = ease((tt - 0.4 - i * 0.25) / 0.3)
                x = 150 + i * 360
                if q > 0:
                    d.ellipse((x - 14, 860 - 14, x + 14, 860 + 14), fill=c)
                    if i:
                        d.line([(x - 346, 860), (x - 346 + 330 * q, 860)], fill=c, width=5)
                    text(d, (x + 26, 860), nm, 40, (255, 255, 255), "Bold Condensed", anchor="lm")
                    text(d, (x + 26, 910), tm, 30, c, "mono", anchor="lm")
        label = "ACTION // REAL-TIME INSTRUCTIONS"
    hud(im, t, label, gt)
    im = im.convert("RGB")
    return glitch(im, max(0, 1 - abs(t - 3.0) / 0.12) if abs(t - 3.0) < 0.12 else 0, int(gt * 30))


def sc_recover(t, gt):
    a = vframe("rec", S / "s03_recover_farend.mp4", t, 1.0, 1.3)
    im = grade(kenburns(a, t, 3.0, 1.15, 1.0)).convert("RGBA")
    d = ImageDraw.Draw(im, "RGBA")
    if t > 0.3:
        d.rectangle((0, 760, W * ease((t - 0.3) / 0.35), 1000), fill=(12, 13, 14, 215))
        kinetic(im, t - 0.4, "8/8 LANDED.", (110, 900), 150, (255, 255, 255))
        kinetic(im, t - 0.9, "0 CRASHES.", (980, 900), 150, ORANGE)
    text(d, (W - 90, 110), "RUNWAY CLEAR  ✓", 44, GREEN, "Bold Condensed", anchor="ra")
    hud(im, t, "SCENARIO S3 // PASSED", gt, GREEN)
    return im.convert("RGB")


def sc_emerg(t, gt):
    if t < 1.6:
        a = vframe("ov16", S / "s16_overview.mp4", t, 1.5, 2.0)
        im = grade(kenburns(a, t, 1.6, 1.0, 1.15), 0.3).convert("RGBA")
        kinetic(im, t, "FIRE + MEDICAL.", (W / 2, 520), 170, RED, anchor="m", stagger=0.025)
        kinetic(im, t - 0.4, "SAME SKY.", (W / 2, 700), 170, (255, 255, 255), anchor="m", stagger=0.03)
        im = im.convert("RGB")
        return glitch(im, max(0, 1 - t / 0.3), int(gt * 30))
    if t < 4.6:
        tt = t - 1.6
        a = vframe("fire", S / "s16_fire_chase.mp4", tt, 1.5, 1.4)
        im = grade(kenburns(a, tt, 3.0, 1.0, 1.1)).convert("RGBA")
        alert(im, tt, "MAYDAY  //  FIRE ON BOARD  //  S16-4", y=120, color=RED, sub="SECOND EMERGENCY: MEDICAL, S16-5")
        terminal(im, tt - 0.7, [
            ("PRIORITY TO S16-4 (FIRE)", RED),
            ("S16-5, TURN RIGHT HEADING 010,", (255, 255, 255)),
            ("   FOR SPACING", ORANGE),
            ("S16-5, PROCEED DIRECT TO THE FAF", ORANGE),
        ], (W - 860, 320, W - 70, 590))
        hud(im, t, "CONFLICT // TWO EMERGENCIES", gt, RED)
        return im.convert("RGB")
    tt = t - 4.6
    a = vframe("fire_thr", S / "s16_fire_land_chase.mp4", tt, 2.3, 1.0)
    im = grade(kenburns(a, tt, 2.4, 1.0, 1.08)).convert("RGBA")
    d = ImageDraw.Draw(im, "RGBA")
    d.rectangle((0, 780, W * ease(tt / 0.3), 1000), fill=(12, 13, 14, 215))
    kinetic(im, tt - 0.1, "2/2 EMERGENCIES", (110, 920), 140, (255, 255, 255))
    kinetic(im, tt - 0.5, "ON TIME.", (1180, 920), 140, ORANGE)
    hud(im, t, "PRIORITY LANDING // S16-4", gt, GREEN)
    return glitch(im.convert("RGB"), max(0, 1 - tt / 0.25), int(gt * 30))


def sc_bird(t, gt):
    if t < 2.0:
        a = vframe("birdblk", S / "s17_block_close.mp4", t, 0.4, 1.0)
        im = grade(kenburns(a, t, 2.0, 1.2, 1.5)).convert("RGBA")
        alert(im, t, "BIRD STRIKE  //  RUNWAY CLOSED", y=120, color=RED, sub="SCENARIO S17")
    else:
        tt = t - 2.0
        a = vframe("birdrw", S / "s17_runway.mp4", tt, 0.4, 1.4)
        im = grade(kenburns(a, tt, 2.6, 1.0, 1.12)).convert("RGBA")
        terminal(im, tt - 0.1, [
            ("S17-3, GO AROUND, RUNWAY CLOSED", ORANGE),
            ("S17-4, HOLD AT HOLDA-L1", (255, 255, 255)),
            ("S17-6, HOLD AT HOLDB-L1", (255, 255, 255)),
        ], (W - 860, 250, W - 70, 470), cps=75)
        if tt > 1.2:
            d = ImageDraw.Draw(im, "RGBA")
            d.rectangle((0, 820, W * ease((tt - 1.2) / 0.3), 990), fill=(12, 13, 14, 215))
            kinetic(im, tt - 1.25, "HOLD. RESEQUENCE. 6/6 LANDED.", (110, 940), 110, ORANGE, stagger=0.015)
    hud(im, t, "CONFLICT // RUNWAY CLOSURE", gt, RED)
    return glitch(im.convert("RGB"), max(0, 1 - t / 0.25), int(gt * 30))


def sc_proof_app(t, gt):
    a = vframe("stats", APPV, t, app_t("live_demo", 475) + 1.0, 2.6)
    im = kenburns(a, t, 3.0, 1.25, 1.05, (0.5, 0.6), (0.5, 0.5)).convert("RGBA")
    section(im, t, "03", "PROVE IT") if t < 1.1 else None
    hud(im, t, "STREAMLIT // MODEL STATS", gt)
    return glitch(im.convert("RGB"), max(0, 1 - t / 0.3), int(gt * 30))


def sc_numbers(t, gt):
    im = Image.new("RGBA", (W, H), BG + (255,))
    d = ImageDraw.Draw(im, "RGBA")
    for x in range(0, W, 96):
        d.line([(x, 0), (x, H)], fill=(255, 255, 255, 10))
    # left: four stat tiles; right: CV sheet / confusion
    tiles = [("97.7%", 97.7, "{:.1f}%", "EMERGENCIES LANDED ON TIME", "PPO, 500 TEST EPISODES"),
             ("0.30", 0.30, "{:.2f}", "CRASHES PER 100 FLIGHTS", "5,043 FLIGHTS"),
             ("94.0%", 94.0, "{:.1f}%", "CNN RUNWAY ACCURACY", "AIRCRAFT · VEHICLE · DEBRIS · CLEAR"),
             ("6.16", 6.16, "{:.2f}", "MIN ETA ERROR (XGBOOST)", "R² 0.969  vs  12.29 BASELINE")]
    for i, (_, v, fmt, lab, sub) in enumerate(tiles):
        q = ease((t - i * 0.18) / 0.35)
        if q <= 0:
            continue
        x, y = 110 + (i % 2) * 520, 150 + (i // 2) * 330
        d.rectangle((x - (1 - q) * 60, y, x + 470, y + 290), fill=(24, 24, 24, int(255 * q)))
        d.rectangle((x, y, x + 10, y + 290), fill=ORANGE if i != 2 else RED)
        counter(d, t - i * 0.18, v, fmt, (x + 40, y + 30), 120, ORANGE if i % 3 == 0 else (255, 255, 255))
        text(d, (x + 42, y + 180), lab, 34, (255, 255, 255), "Bold Condensed")
        text(d, (x + 42, y + 228), sub, 24, CREAM, "SemiBold Condensed", track=1)
    # crashes comparison bar: with vs without camera (real eval numbers)
    if t > 1.2:
        tt = t - 1.2
        y0 = 850
        text(d, (110, y0 - 50), "CRASHES IN 500 EPISODES", 32, ORANGE, "Bold Condensed", track=2)
        for j, (nm, v, c) in enumerate([("PPO + CAMERA", 15, ORANGE), ("PPO, NO CAMERA", 1364, (110, 110, 110))]):
            w = 760 * v / 1364 * ease((tt - j * 0.2) / 0.7)
            d.rectangle((420, y0 + j * 80, 420 + max(w, 6), y0 + j * 80 + 56), fill=c)
            text(d, (110, y0 + j * 80 + 28), nm, 32, (255, 255, 255), "Bold Condensed", anchor="lm")
            counter(d, tt - j * 0.2, v, "{:,.0f}", (430 + max(w, 6), y0 + j * 80 + 28), 40, (255, 255, 255), 0.7, "lm")
    # right side: CNN labelled sheet (real app output)
    if cv_sheet is not None:
        q = ease((t - 0.3) / 0.4)
        if q > 0:
            sz = 760
            sh = cv_sheet.resize((sz, sz), Image.LANCZOS)
            sh = sh.crop((0, 0, int(sz * q), sz))
            im.paste(sh, (1110, 160))
            d.rectangle((1107, 157, 1110 + int(sz * q) + 3, 160 + sz + 3), outline=ORANGE, width=4)
            if q > 0.95:
                d.rectangle((1107, 112, 1500, 157), fill=ORANGE)
                text(d, (1122, 135), "CV SHEET  //  CNN LABELS", 30, BG, "Bold Condensed", anchor="lm")
                lk = int(t * 3) % 16
                bx, by = 1110 + (lk % 4) * sz / 4, 160 + (lk // 4) * sz / 4
                brackets(d, (bx + 6, by + 6, bx + sz / 4 - 6, by + sz / 4 - 6), (255, 255, 255, 255), 22, 4)
    hud(im, t, "RESULTS // 500 HELD-OUT EPISODES", gt)
    return im.convert("RGB")


MONTAGE = [("m1", S / "s03_land_threshold.mp4", 0.3), ("m2", S / "s17_terminal.mp4", 0.5), ("m3", F / "s16_two_emergencies.mp4", 14.0),
           ("m4", S / "s16_medical_chase.mp4", 1.0), ("m5", S / "s03_touchdown_side.mp4", 1.5), ("m6", F / "s17_bird_strike.mp4", 18.0),
           ("m7", S / "s03_recover_farend.mp4", 0.0), ("m8", S / "s16_fire_threshold.mp4", 2.2)]


def sc_montage(t, gt):
    seg = 0.5
    k = min(int(t / seg), len(MONTAGE) - 1)
    key, path, s0 = MONTAGE[k]
    tt = t - k * seg
    a = vframe(key, path, tt, s0, 2.0 if key in ("m3", "m6") else 1.0)
    im = grade(kenburns(a, tt, seg, 1.12, 1.0), 0.15).convert("RGBA")
    words = [("PERCEIVE.", 0.0, (255, 255, 255)), ("REASON.", 1.3, (255, 255, 255)), ("ACT.", 2.6, ORANGE)]
    for w, st, c in words:
        if st <= t < st + 1.3 or (w == "ACT." and t >= st):
            kinetic(im, t - st, w, (W / 2, 640), 260, c, anchor="m", stagger=0.02, dur=0.2)
    hud(im, t, "", gt)
    return glitch(im.convert("RGB"), 0.7 if tt < 0.07 else 0, int(gt * 30))


def sc_end(t, gt):
    im = Image.new("RGBA", (W, H), BG + (255,))
    d = ImageDraw.Draw(im, "RGBA")
    r = 190 * ease(t / 0.6)
    d.ellipse((1590 - r, 300 - r, 1590 + r, 300 + r), fill=ORANGE)
    w = ease((t - 0.1) / 0.4)
    d.rectangle((128, 230, 128 + 1500 * w, 760), fill=SLAB)
    if t > 0.35:
        text(d, (200, 300), "AI2002  ·  ARTIFICIAL INTELLIGENCE  ·  FALL 2026", 28, (255, 255, 255), "SemiBold Condensed", track=4)
        kinetic(im, t - 0.4, "AI-BASED AIR TRAFFIC", (196, 470), 120, (255, 255, 255), stagger=0.02)
        kinetic(im, t - 0.7, "ARRIVAL CONTROLLER", (196, 600), 120, ORANGE, stagger=0.02)
        d = ImageDraw.Draw(im, "RGBA")
        if t > 1.3:
            a = int(255 * clamp01((t - 1.3) / 0.4))
            text(d, (200, 680), "XGBOOST ARRIVAL PREDICTOR  ·  CNN RUNWAY CAMERA  ·  PPO CONTROLLER", 32, CREAM + (a,), "SemiBold Condensed", track=2)
    runway_strip(ImageDraw.Draw(im, "RGBA"), t)
    out = im.convert("RGB")
    if t > 3.5:
        out = Image.blend(out, Image.new("RGB", (W, H), (0, 0, 0)), clamp01((t - 3.5) / 0.5))
    return glitch(out, max(0, 1 - t / 0.3), int(gt * 30))


SCENES = [(0.0, 4.5, sc_intro), (4.5, 9.0, sc_stakes), (9.0, 14.0, sc_app), (14.0, 16.0, sc_perceive),
          (16.0, 22.0, sc_debris), (22.0, 28.0, sc_act), (28.0, 31.0, sc_recover), (31.0, 38.0, sc_emerg),
          (38.0, 42.6, sc_bird), (42.6, 45.6, sc_proof_app), (45.6, 52.0, sc_numbers), (52.0, 56.0, sc_montage),
          (56.0, 60.0, sc_end)]
CUTS = [s for s, _, _ in SCENES[1:]]
TOTAL = SCENES[-1][1]


# ------------------------------------------------------------------ soundtrack (original, synthesized)
def soundtrack(path, sr=48000):
    n = int(TOTAL * sr)
    t = np.arange(n) / sr
    mix = np.zeros(n)
    rng = np.random.default_rng(7)
    bpm, beat = 128, 60 / 128
    roots = [36.71, 36.71, 43.65, 41.20]  # D1 D1 F1 E1 (Hz)

    def add(sig, at):
        i = int(at * sr)
        j = min(n, i + len(sig))
        if i < n:
            mix[i:j] += sig[:j - i]

    def kick():
        tt = np.arange(int(0.35 * sr)) / sr
        f = 45 + 110 * np.exp(-tt * 30)
        return np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-tt * 9) * 0.9

    def hat():
        tt = np.arange(int(0.05 * sr)) / sr
        x = rng.standard_normal(len(tt))
        x = np.diff(x, prepend=0)
        return x * np.exp(-tt * 90) * 0.12

    def impact():
        tt = np.arange(int(1.8 * sr)) / sr
        boom = np.sin(2 * np.pi * np.cumsum(30 + 60 * np.exp(-tt * 6)) / sr) * np.exp(-tt * 2.2)
        noise = rng.standard_normal(len(tt)) * np.exp(-tt * 10) * 0.35
        return (boom + noise) * 0.9

    def riser(dur):
        tt = np.arange(int(dur * sr)) / sr
        x = rng.standard_normal(len(tt))
        x = np.convolve(x, np.ones(6) / 6, "same")
        sweep = np.sin(2 * np.pi * np.cumsum(200 + 1800 * (tt / dur) ** 2) / sr) * 0.15
        return (x * 0.25 + sweep) * (tt / dur) ** 2.2

    def blip(f=1800, dur=0.06):
        tt = np.arange(int(dur * sr)) / sr
        return np.sign(np.sin(2 * np.pi * f * tt)) * np.exp(-tt * 40) * 0.12

    def alarm(dur):
        tt = np.arange(int(dur * sr)) / sr
        f = np.where((tt * 4).astype(int) % 2 == 0, 880, 660)
        return np.sin(2 * np.pi * np.cumsum(f) / sr) * 0.09 * (np.sin(np.pi * tt * 4) > -0.2)

    # music: drums from 0.5 s to 56 s, half-time in the intro, breaks before section hits
    nb = int(TOTAL / beat)
    for b in range(nb):
        at = b * beat
        if at < 1.0 or at > 56.0:
            continue
        if at < 4.5 and b % 2:
            continue
        add(kick(), at)
        if at > 4.5:
            add(hat(), at + beat / 2)
            if b % 2:
                add(hat() * 0.7, at + beat * 0.75)
    # sub bass + pad, 4-beat bars following the roots
    bass = np.zeros(n)
    for b in range(nb):
        at = b * beat
        if at > 57:
            break
        f = roots[(b // 8) % 4]
        i0, i1 = int(at * sr), min(n, int((at + beat) * sr))
        tt = np.arange(i1 - i0) / sr
        env = np.minimum(1, tt * 60) * np.exp(-tt * 3.5)
        sig = np.sin(2 * np.pi * f * 2 * tt) + 0.5 * np.sin(2 * np.pi * f * 4 * tt + 0.3)
        bass[i0:i1] += np.tanh(sig * 1.6) * env * 0.32
    pad = np.zeros(n)
    for k, f in enumerate([146.8, 220.0, 293.7, 349.2]):
        pad += np.sin(2 * np.pi * f * t + k) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.07 * t + k))
    pad = np.convolve(pad, np.ones(30) / 30, "same") * 0.035
    mix += bass + pad
    for c in CUTS:
        add(riser(1.2) * 0.6, c - 1.2)
        add(impact() * (1.0 if c in (14.0, 16.0, 31.0, 38.0, 42.6, 56.0) else 0.45), c)
        for k in range(3):
            add(blip(1200 + 500 * k), c + 0.02 + k * 0.05)
    add(impact(), 0.3)
    for at, dur in [(16.4, 2.0), (32.6, 1.8), (38.0, 1.6)]:
        add(alarm(dur), at)
    for at in np.arange(22.6, 24.6, 0.07):    # terminal typing ticks
        add(blip(3000, 0.015) * 0.5, at)
    mix[int(57.5 * sr):] *= np.linspace(1, 0, n - int(57.5 * sr))
    mix = np.tanh(mix * 1.2) * 0.85
    pcm = (mix * 32767).astype(np.int16)
    st = np.stack([pcm, pcm], 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2), w.setsampwidth(2), w.setframerate(sr)
        w.writeframes(st.tobytes())


# ------------------------------------------------------------------ main render
def render(out, t_from=0.0, t_to=None):
    t_to = t_to or TOTAL
    wav = HERE / "soundtrack.wav"
    soundtrack(wav)
    scale = "scale=960:540," if PREVIEW else ""
    cmd = [FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-ss", f"{t_from}", "-i", str(wav), "-shortest", "-vf", scale + "format=yuv420p",
           "-c:v", "libx264", "-preset", "veryfast" if PREVIEW else "slow", "-crf", "24" if PREVIEW else "16",
           "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n0, n1 = int(t_from * FPS), int(t_to * FPS)
    for fi in range(n0, n1):
        gt = fi / FPS
        for s, e, fn in SCENES:
            if s <= gt < e:
                im = fn(gt - s, gt)
                break
        # global cut flash
        for c in CUTS:
            if 0 <= gt - c < 0.1:
                im = flash(im, 1 - (gt - c) / 0.1, ORANGE if c in (14.0, 31.0, 38.0) else (255, 255, 255))
        im = im.convert("RGBA")
        im.alpha_composite(SCAN)
        im.alpha_composite(VIGNETTE)
        p.stdin.write(im.convert("RGB").tobytes())
        if fi % 150 == 0:
            print(f"{gt:5.1f}s", flush=True)
    p.stdin.close()
    p.wait()
    print("wrote", out)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = HERE / ("ad_preview.mp4" if PREVIEW else "ATC_AI_ad.mp4")
    if len(args) >= 2:
        render(HERE / f"part_{args[0]}_{args[1]}.mp4", float(args[0]), float(args[1]))
    else:
        render(out)
