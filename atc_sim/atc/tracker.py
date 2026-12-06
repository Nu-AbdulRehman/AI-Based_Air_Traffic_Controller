"""Camera frames -> per-segment status + landing status (08 section 5, D6).
All controllers share this. It reads camera frames only (no truth)."""
from .contracts import SEGMENTS


class Tracker:
    def __init__(self, cfg, reduced_ops_permitted):
        s = cfg["sim"]
        self.confirm = s["confirm_frames"]
        self.clear_time = dict(s["clear_time_s"])
        self.unknown_window = s["unknown_window_s"]
        self.reduced = reduced_ops_permitted
        self.status = {k: "CLEAR" for k in SEGMENTS}
        self.nb = {k: 0 for k in SEGMENTS}      # consecutive non-clear frames
        self.nc = {k: 0 for k in SEGMENTS}      # consecutive clear frames
        self.cls = {k: "clear" for k in SEGMENTS}
        self.since = {k: None for k in SEGMENTS}    # time of confirmation
        self.events = []                          # (t, kind, segment) kinds: confirmed, cleared, unknown

    def update(self, t, frame):
        """frame: list of 4 (class, conf) or None (bad frame)."""
        if frame is None:
            for k in SEGMENTS:
                if self.status[k] != "UNKNOWN":
                    self.events.append((t, "unknown", k))
                self.status[k] = "UNKNOWN"
                self.nb[k] = 0
                self.nc[k] = 0
                self.since[k] = None
            return
        for k, (cls, _conf) in zip(SEGMENTS, frame):
            if cls != "clear":
                self.nb[k] += 1
                self.nc[k] = 0
                self.cls[k] = cls
            else:
                self.nc[k] += 1
                self.nb[k] = 0
            if self.nb[k] >= self.confirm and self.status[k] != "BLOCKED":
                self.status[k] = "BLOCKED"
                self.since[k] = t
                self.events.append((t, "confirmed", k))
            elif self.nc[k] >= self.confirm and self.status[k] != "CLEAR":
                self.status[k] = "CLEAR"
                self.since[k] = None
                self.cls[k] = "clear"
                self.events.append((t, "cleared", k))

    @property
    def closing_segments(self):
        segs = ["threshold", "touchdown", "mid"]
        if not self.reduced:
            segs.append("far_end")
        return segs

    def blocked_segments(self):
        return [k for k in SEGMENTS if self.status[k] == "BLOCKED"]

    def landing_status(self):
        cs = self.closing_segments
        if any(self.status[k] == "BLOCKED" for k in cs):
            return "closed"
        if any(self.status[k] == "UNKNOWN" for k in cs):
            return "unknown"
        return "open"

    def runway_status(self):
        st = set(self.status.values())
        if "UNKNOWN" in st:
            return "UNKNOWN"
        return "BLOCKED" if "BLOCKED" in st else "CLEAR"

    def est_block_left_s(self, t):
        cs = self.closing_segments
        best = 0.0
        for k in cs:
            if self.status[k] == "BLOCKED":
                base = self.clear_time.get(self.cls[k], self.clear_time["debris"])
                left = base - (t - self.since[k])
                if left <= 0:
                    left = 60.0 - ((-left) % 60.0)
                best = max(best, left)
            elif self.status[k] == "UNKNOWN":
                best = max(best, float(self.unknown_window))
        return best
