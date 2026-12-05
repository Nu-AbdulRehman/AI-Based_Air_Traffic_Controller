"""Camera stand-ins (08 section 5). CVSource.frame(t, truth_classes, bad) -> list of 4
(class, confidence) pairs, or None for a bad frame."""
import csv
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


def make_cv(cfg, camera_seed, root=None):
    src = cfg["cv"]["cv_source"]
    if src == "assume_clear":
        return None
    if src == "patch_pool":
        root = Path(root) if root else Path(__file__).resolve().parents[2]
        return PatchPoolCV(cfg, camera_seed, root / "data" / "inputs" / "patch_predictions.csv")
    return NoisyCV(cfg, camera_seed)
