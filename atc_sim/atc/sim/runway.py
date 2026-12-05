"""Runway truth: blocks, wrecks, occupancy (08 section 5, 13 section 4.2.3)."""
from ..contracts import SEGMENTS


class Block:
    __slots__ = ("seg", "cls", "start", "end", "closure", "confirmed")

    def __init__(self, seg, cls, start, end, closure=None):
        self.seg, self.cls, self.start, self.end, self.closure = seg, cls, start, end, closure
        self.confirmed = False


class Runway:
    def __init__(self, cfg, reduced_ops_permitted):
        self.cfg = cfg
        self.reduced = reduced_ops_permitted
        self.blocks = []              # active blocks
        self.occupied_until = -1.0
        self.occupant = None
        self.occupant_class = None
        self.last_td_t = None
        self.last_td_class = None
        self.last_td_fid = None
        self.occ_expected_s = 50.0
        self.occ_start = -1e9

    @property
    def closing_segments(self):
        segs = ["threshold", "touchdown", "mid"]
        if not self.reduced:
            segs.append("far_end")
        return segs

    def occupied(self, t):
        return t < self.occupied_until - 1e-9

    def add_block(self, seg, cls, start, end, closure=None):
        b = Block(seg, cls, start, end, closure)
        self.blocks.append(b)
        return b

    def add_wreck(self, t):
        end = t + self.cfg["runway"]["wreck_closure_min"] * 60.0
        return [self.add_block(s, "wreck", t, end, None) for s in SEGMENTS]

    def expire(self, t):
        """Remove blocks whose end has passed; return them."""
        done = [b for b in self.blocks if b.end <= t + 1e-9]
        if done:
            self.blocks = [b for b in self.blocks if b.end > t + 1e-9]
        return done

    def truth_class(self, seg):
        best = "clear"
        for b in self.blocks:
            if b.seg == seg:
                if b.cls == "wreck":
                    return "wreck"
                best = b.cls
        return best

    def truth_blocked_closing(self):
        cs = self.closing_segments
        return any(b.seg in cs for b in self.blocks)

    def segment_classes(self):
        return {s: self.truth_class(s) for s in SEGMENTS}

    def set_occupied(self, t, fid, wclass, seconds):
        self.occupied_until = t + seconds
        self.occupant = fid
        self.occupant_class = wclass
        self.occ_start = t
