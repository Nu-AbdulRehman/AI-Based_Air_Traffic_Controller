"""Camera stand-ins (08 section 5). CVSource.frame(t, truth_classes, bad) -> list of 4
(class, confidence) pairs, or None for a bad frame."""
import csv
import json
import math
from pathlib import Path

from ..contracts import SEGMENTS
from .rng import u, u2

NON_CLEAR = ["debris", "ground_vehicle", "aircraft"]


class NoisyCV:
    """Stand-in noise model (not a model of the real CNN)."""

    def __init__(self, cfg, camera_seed):
        c = cfg["cv"]
        self.miss = c["miss_rate"]
        self.fa = c["false_alarm_rate"]
        self.ok = c["conf_correct"]
        self.bad = c["conf_wrong"]
        self.seed = camera_seed

    def frame(self, t, truth, bad=False):
        if bad:
            return None
        out = []
        for i, seg in enumerate(SEGMENTS):
            tc = truth[seg]
            r = u("cam", self.seed, int(t), i)
            r2 = u2("cam", self.seed, int(t), i)
            if tc == "clear":
                if r < self.fa:
                    cls = NON_CLEAR[int(r2 * 3) % 3]
                    out.append((cls, self.bad[0] + (self.bad[1] - self.bad[0]) * r2))
                else:
                    out.append(("clear", self.ok[0] + (self.ok[1] - self.ok[0]) * r2))
            else:
                if r < self.miss:
                    out.append(("clear", self.bad[0] + (self.bad[1] - self.bad[0]) * r2))
                else:
                    out.append((tc, self.ok[0] + (self.ok[1] - self.ok[0]) * r2))
        return out


class PatchPoolCV:
    """The CV dev's real predictions (12_handoffs.md): per segment, pick a held-out patch of
    the true class and use its predicted class and confidence."""

    CLASS_MAP = {"vehicle": "ground_vehicle", "clear": "clear", "aircraft": "aircraft", "debris": "debris"}

    def __init__(self, cfg, camera_seed, path):
        self.seed = camera_seed
        self.pool = {}
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if row.get("split", "test") != "test":
                    continue
                lab = self.CLASS_MAP.get(row["label"], row["label"])
                pred = self.CLASS_MAP.get(row["pred_label"], row["pred_label"])
                self.pool.setdefault(lab, []).append((pred, float(row["confidence"])))
        for k in ("clear", "aircraft", "debris", "ground_vehicle"):
            if not self.pool.get(k):
                raise ValueError(f"patch_predictions.csv has no held-out patches for class '{k}'")

    def frame(self, t, truth, bad=False):
        if bad:
            return None
        out = []
        for i, seg in enumerate(SEGMENTS):
            tc = truth[seg]
            key = "aircraft" if tc == "wreck" else tc
            pool = self.pool[key]
            out.append(pool[int(u("cam", self.seed, int(t), i) * len(pool)) % len(pool)])
        return out


class GodotCNNCV(PatchPoolCV):
    """Phase 6 (15_build_godot_sim.md): the runway CNN fine-tuned on Godot camera patches. Per segment and frame it
    picks a held-out test patch (models/godot_cnn/test_predictions.csv) of the true class, rendered in the same time
    of day (day / dusk / night, from the sun height at the run's local time) and weather (clear / rain / fog, from the
    real ATL METAR of that hour), and returns the CNN's class and confidence for it."""

    def __init__(self, cfg, camera_seed, path, scenario=None):
        self.seed = camera_seed
        self.pool = {}
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                lab = self.CLASS_MAP[row["label"]]
                item = (self.CLASS_MAP[row["pred_label"]], float(row["confidence"]))
                self.pool.setdefault((lab, row["time_of_day"], row["weather"]), []).append(item)
                self.pool.setdefault(lab, []).append(item)
        info = getattr(scenario, "info", None) or {}
        self.day = int(info.get("day") or 15)                      # same defaults as atc/godot_link.py clock_fn
        self.h0 = float(info["start_h"]) if info.get("start_h") is not None else 12.0
        self.metar = {m["t"][:13]: m for m in json.loads(METAR.read_text())}
        self._cond = {}

    def condition(self, t):
        """(time_of_day, weather) at sim time t; cached per 10 minutes."""
        key = int(t // 600)
        if key not in self._cond:
            hour = self.h0 + t / 3600.0
            day = self.day + int(hour // 24)
            hour %= 24
            alt = sun_altitude(2024, 12, min(day, 31), hour)
            tod = "day" if alt > 10 else ("night" if alt < -9 else "dusk")
            m = self.metar.get(f"2024-12-{min(day, 31):02d} {int(hour):02d}") or {"wx": "", "vis_m": 16000}
            self._cond[key] = (tod, metar_kind(m))
        return self._cond[key]

    def frame(self, t, truth, bad=False):
        if bad:
            return None
        tod, wx = self.condition(t)
        out = []
        for i, seg in enumerate(SEGMENTS):
            key = "aircraft" if truth[seg] == "wreck" else truth[seg]
            pool = self.pool.get((key, tod, wx)) or self.pool[key]
            out.append(pool[int(u("cam", self.seed, int(t), i) * len(pool)) % len(pool)])
        return out


class LiveCNNCV:
    """Live camera (cv_source "godot_cnn_live"): every frame Godot renders the 4 watch zones with the true runway
    state at the run's local time and real weather, and the fine-tuned CNN classifies the images (atc/godot_camera.py).
    An obstruction keeps its object and spot while it stays, so frames of one incident are alike, as on a real camera."""

    TO_GODOT = {"clear": "clear", "debris": "debris", "ground_vehicle": "vehicle", "aircraft": "aircraft", "wreck": "aircraft"}

    def __init__(self, cfg, camera_seed, scenario=None):
        from .. import godot_camera
        self.cam = godot_camera.get()
        self.seed = camera_seed
        info = getattr(scenario, "info", None) or {}
        self.day = int(info.get("day") or 15)                      # same defaults as atc/godot_link.py clock_fn
        self.origin = 60 * (float(info["start_h"]) if info.get("start_h") is not None else 12.0)
        self.keys, self.n = {}, 0

    def clock(self, t):
        m = int(self.origin + t / 60.0)
        d, m = self.day + m // 1440, m % 1440
        return f"2024-12-{min(d, 31):02d} {m // 60:02d}:{m % 60:02d}"

    def frame(self, t, truth, bad=False):
        if bad:
            return None
        segs = []
        for seg in SEGMENTS:
            cls = self.TO_GODOT[truth[seg]]
            if cls == "clear":
                self.keys.pop(seg, None)
            elif not self.keys.get(seg, "").startswith(cls + ":"):
                self.n += 1
                self.keys[seg] = f"{cls}:{seg}:{self.seed}:{self.n}"
            segs.append((self.keys.get(seg, ""), cls))
        req = (self.clock(t), segs, self.seed * 100003 + int(t))
        try:
            preds = self.cam.classify(self.cam.render(*req))
        except OSError:                          # camera window closed or crashed: start a new one, try once more
            from .. import godot_camera
            self.cam.close()
            self.cam = godot_camera.get()
            preds = self.cam.classify(self.cam.render(*req))
        return [(PatchPoolCV.CLASS_MAP[c], conf) for c, conf in preds]


METAR = Path(__file__).resolve().parents[3] / "atc_godot" / "data" / "metar_atl_2024.json"


def metar_kind(m):
    """clear / rain / fog, as the dataset generator bins it (atc_godot/scripts/dataset.gd)."""
    wx = m["wx"]
    if any(k in wx for k in ("RA", "DZ", "TS")):
        return "rain"
    if ("FG" in wx or "BR" in wx) and m["vis_m"] < 5000:
        return "fog"
    return "clear"


def sun_altitude(year, month, day, hour, lat=33.6367, lon=-84.4281, tz=-5.0):
    """Sun height (degrees) at ATL, local standard time; NOAA approximation (about 0.5 degree)."""
    n = (math.floor(275 * month / 9) - math.floor((month + 9) / 12) * (1 + math.floor((year - 4 * math.floor(year / 4) + 2) / 3))
         + day - 30)
    g = 2 * math.pi / 365 * (n - 1 + (hour - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g) + 0.000907 * math.sin(2 * g)
            - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    ha = math.radians((hour * 60 + eqt + 4 * lon - 60 * tz) / 4 - 180)
    la = math.radians(lat)
    return math.degrees(math.asin(math.sin(la) * math.sin(decl) + math.cos(la) * math.cos(decl) * math.cos(ha)))


def make_cv(cfg, camera_seed, root=None, scenario=None):
    src = cfg["cv"]["cv_source"]
    if src == "assume_clear":
        return None
    if src == "godot_cnn":
        root = Path(root) if root else Path(__file__).resolve().parents[2]
        return GodotCNNCV(cfg, camera_seed, root / "models" / "godot_cnn" / "test_predictions.csv", scenario)
    if src == "godot_cnn_live":
        return LiveCNNCV(cfg, camera_seed, scenario)
    if src == "patch_pool":
        root = Path(root) if root else Path(__file__).resolve().parents[2]
        return PatchPoolCV(cfg, camera_seed, root / "data" / "inputs" / "patch_predictions.csv")
    return NoisyCV(cfg, camera_seed)
