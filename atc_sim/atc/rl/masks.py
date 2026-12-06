"""Action masks (13 section 5.3): physical masks always, rule masks M1-M4 optionally."""
import numpy as np

from .. import contracts as C
from ..sim import aircraft as A

K = 12
NACT = 10
SPEEDS = (170.0, 220.0, 250.0)


def _held_forbidden(a):
    return (a.entered_low_fuel or a.fuel_state in ("low_fuel", "fuel_mayday")
            or a.complication in ("engine_out", "fire", "medical"))


def build(obs, rule_masks=True, hold_slots_free=None):
    """bool[12, 10]. Row i is the aircraft in slot i (empty slots: keep only)."""
    m = np.zeros((K, NACT), dtype=bool)
    m[:, C.KEEP] = True
    faf = A.P["faf"]
    for i, a in enumerate(obs.aircraft[:K]):
        if a.complication == "nordo":
            continue
        past = a.past_faf
        if a.in_go_around:
            m[i, C.DIVERT] = True
        else:
            if not past:
                for k, kt in enumerate(SPEEDS):
                    if kt <= a.max_speed_kt + 1e-9 and abs(kt - a.target_speed_kt) > 1e-9:
                        m[i, C.SPD170 + k] = True
                if (a.dist_faf_nm >= A.P["vec_nm"] - 1e-9 and not a.vector_active and not a.hold_active):
                    m[i, C.VECTOR] = True
                if (not a.hold_active) and (not a.vector_active) and obs.free_hold_slots > 0:
                    m[i, C.HOLD] = True
                if a.hold_active or a.vector_active:
                    m[i, C.DIRECT] = True
            if past and a.dist_thr_nm <= A.P["clear_nm"] + 1e-9 and not a.cleared:
                m[i, C.CLEAR] = True
            if past or a.cleared:
                m[i, C.GOAROUND] = True
            m[i, C.DIVERT] = True
        if rule_masks:
            if _held_forbidden(a):
                m[i, C.HOLD] = False
            if obs.landing_status != "open" or obs.on_runway:
                m[i, C.CLEAR] = False
            if not a.divert_allowed:
                m[i, C.DIVERT] = False
            if a.cleared and obs.landing_status != "open":
                m[i, :] = False
                m[i, C.GOAROUND] = True
    return m


def flat(m):
    return m.reshape(-1)


def violations(obs, actions, phys_mask=None):
    """For the no-mask ablation: which rule masks does each applied action break?
    actions: dict slot -> action. Returns list of (flight_id, rule)."""
    out = []
    for i, act in actions.items():
        if i >= len(obs.aircraft):
            continue
        a = obs.aircraft[i]
        if act == C.HOLD and _held_forbidden(a):
            out.append((a.flight_id, "M1"))
        elif act == C.CLEAR and (obs.landing_status != "open" or obs.on_runway):
            out.append((a.flight_id, "M2"))
        elif act == C.DIVERT and not a.divert_allowed:
            out.append((a.flight_id, "M3"))
        elif a.cleared and obs.landing_status != "open" and act != C.GOAROUND:
            out.append((a.flight_id, "M4"))
    return out
