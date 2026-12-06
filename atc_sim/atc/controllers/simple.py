import numpy as np

from .. import contracts as C
from .base import Controller


class RandomMasked(Controller):
    name = "random"

    def __init__(self, cfg=None, seed=0):
        self.rng = np.random.default_rng(seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    def act(self, obs, mask):
        out = np.zeros(12, dtype=int)
        for i in range(min(12, len(obs.aircraft))):
            ok = np.nonzero(mask[i])[0]
            out[i] = int(self.rng.choice(ok))
        return out


class FixedPath(Controller):
    """No air traffic controller: every plane flies its published route straight to the runway.

    The plan is made before take-off for an ideal day. Nobody watches the runway, the fuel or the emergencies, so a
    plane is never held, vectored, slowed, sent around or diverted. Each plane takes its landing clearance as soon as
    it reaches the clearance point, even onto a blocked or occupied runway. This is the "no AI" baseline: it shows
    what happens when nothing reacts to the complications.

    rule_masks = False tells whoever builds the environment to drop the safety rules (M1-M4). With them on, the
    environment would refuse an unsafe clearance and send the plane around, which is a decision this baseline must
    not get.
    """
    name = "fixed_path"
    rule_masks = False

    def __init__(self, cfg=None):
        pass

    def act(self, obs, mask):
        out = np.zeros(12, dtype=int)            # 0 = keep: stay on the planned route
        for i in range(min(12, len(obs.aircraft))):
            if mask[i, C.CLEAR]:
                out[i] = C.CLEAR
        return out


class NullPolicy(Controller):
    """Keep everything, but clear to land whenever allowed (tests only)."""
    name = "null"

    def __init__(self, cfg=None):
        pass

    def act(self, obs, mask):
        out = np.zeros(12, dtype=int)
        for i in range(min(12, len(obs.aircraft))):
            if mask[i, C.CLEAR]:
                out[i] = C.CLEAR
            elif mask[i].sum() == 1 and mask[i, C.GOAROUND]:
                out[i] = C.GOAROUND
        return out
