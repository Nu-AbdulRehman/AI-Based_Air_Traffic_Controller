"""Rule-based controller (09 section 6.1): baseline and demo fallback."""
import numpy as np

from .. import contracts as C
from .base import Controller, fix_choice


def p_class(a):
    if a.complication in ("engine_out", "fire") or a.fuel_state == "fuel_mayday":
        return 0
    if a.complication == "medical" or a.fuel_state == "low_fuel":
        return 1
    if a.complication == "hydraulic":
        return 1 if a.margin_min < 5.0 else 3
    return 2


class RuleBased(Controller):
    name = "rule_based"
    use_priority = True
    hold_for_all = False

    def __init__(self, cfg):
        self.cfg = cfg
        self.rb = cfg["rule_based"]
        self.hys = self.rb["hysteresis_s"]

    # ------------------------------------------------------------------ plan
    def wake(self, obs, lead, follow):
        return (obs.wake_m_behind_h_s if (lead == "H" and follow == "M") else obs.wake_s) + self.rb["gap_buffer_s"]

    def targets(self, obs):
        """Target touchdown time (seconds from now) for every aircraft (09 6.1 step 2).
        Flights are ordered by class and then by `earliest` (first come, first served on
        the arrival time they could reach), which does not change when we instruct them,
        so the plan stays stable from step to step."""
        acs = obs.aircraft
        closed = obs.landing_status != "open"
        reopen = (obs.est_block_left_s + self.rb["closure_cushion_s"]) if closed else 0.0
        assigned = []          # (t, wclass)
        if obs.last_td_ago_s < 600:
            assigned.append((-obs.last_td_ago_s, obs.last_td_class))
        target = {}
        for a in acs:
            if a.complication == "nordo" or a.cleared or a.in_go_around or (a.past_faf and not closed):
                target[a.flight_id] = a.eta_now_s
                assigned.append((a.eta_now_s, a.weight_class))
        rest = [a for a in acs if a.flight_id not in target]
        key = (lambda a: (p_class(a), a.earliest_s)) if self.use_priority else (lambda a: a.earliest_s)
        for a in sorted(rest, key=key):
            t = max(a.earliest_s, reopen)
            p3 = self.use_priority and p_class(a) == 3
            for _ in range(60):
                moved = False
                for tj, wj in assigned:
                    after = self.wake(obs, wj, a.weight_class)
                    before = self.wake(obs, a.weight_class, wj)
                    if tj - before + 1e-6 < t < tj + after - 1e-6:
                        t = tj + after
                        moved = True
                    elif p3 and t - 1e-6 <= tj < t + 600.0 + after:
                        t = tj + after
                        moved = True
                if not moved:
                    break
            target[a.flight_id] = t
            assigned.append((t, a.weight_class))
        return target

    # ------------------------------------------------------------------- act
    def act(self, obs, mask):
        out = np.zeros(12, dtype=int)
        target = self.targets(obs)
        for i, a in enumerate(obs.aircraft[:12]):
            if a.complication == "nordo":
                continue
            d = target[a.flight_id] - a.eta_now_s
            out[i] = fix_choice(mask[i], self.choose(obs, a, d, mask[i], i))
        return out

    def leader_gap(self, obs, i):
        """(gap_s, needed_s) to the aircraft ahead that has not landed yet, or to the last touchdown."""
        a = obs.aircraft[i]
        best = None
        for j in range(i - 1, -1, -1):
            l = obs.aircraft[j]
            if l.past_faf and not l.in_go_around:
                need = obs.wake_m_behind_h_s if (l.weight_class == "H" and a.weight_class == "M") else obs.wake_s
                best = (a.eta_now_s - l.eta_now_s, need)
                break
        if best is None and obs.last_td_ago_s < 600:
            need = obs.wake_m_behind_h_s if (obs.last_td_class == "H" and a.weight_class == "M") else obs.wake_s
            best = (obs.last_td_ago_s + a.eta_now_s, need)
        return best

    def best_speed(self, a, target, m):
        """Speed whose what-if arrival is within the tolerance band around the target. If none is, slow
        down when we are early (170 kt, never overshoot into 'too early') and otherwise keep: being
        a little late is cheap, flipping between speeds every step is not."""
        band = [(abs(a.eta_by_speed[k] - target), act) for k, act in enumerate((C.SPD170, C.SPD220, C.SPD250))
                if m[act] and abs(a.eta_by_speed[k] - target) <= self.hys]
        if band:
            return min(band)[1]
        if target > a.eta_now_s and m[C.SPD170] and a.eta_by_speed[0] > a.eta_now_s:
            return C.SPD170
        return None

    def choose(self, obs, a, d, m, i=0):
        closed = obs.landing_status != "open"
        final = a.past_faf and not a.in_go_around
        if a.cleared and closed:
            return C.GOAROUND
        if closed and a.fuel_min < self.rb["divert_fuel_min"] and m[C.DIVERT]:
            return C.DIVERT
        if (a.complication == "fire" and closed and m[C.DIVERT]
                and a.deadline_left_s < a.trip_min * 60.0 + self.rb["fire_divert_buffer_min"] * 60.0):
            return C.DIVERT
        if final:
            if closed:
                est = obs.est_block_left_s + self.rb["closure_cushion_s"]
                if a.eta_now_s < est - self.hys and m[C.GOAROUND]:
                    return C.GOAROUND
                return C.KEEP
            lg = self.leader_gap(obs, i)
            if lg is not None and lg[0] < lg[1] + 3.0 and m[C.GOAROUND] and a.dist_thr_nm > 0.6:
                return C.GOAROUND
            if m[C.CLEAR]:
                return C.CLEAR
            if d > 60.0 and m[C.GOAROUND]:
                return C.GOAROUND
            return C.KEEP
        if a.in_go_around:
            return C.KEEP
        # before the FAF
        hys = self.hys
        if abs(d) <= hys and not ((a.hold_active or a.vector_active) and d < -hys):
            return C.KEEP
        if d > hys:
            if self.hold_for_all:
                return C.HOLD if m[C.HOLD] else (self.best_speed(a, a.eta_now_s + d, m) or C.KEEP)
            slow_gain = a.eta_by_speed[0] - a.eta_now_s
            if slow_gain >= d - hys and not (a.hold_active or a.vector_active):
                s = self.best_speed(a, a.eta_now_s + d, m)
                return s if s is not None else C.KEEP
            if d >= 220.0 and m[C.HOLD]:
                return C.HOLD
            if m[C.VECTOR]:
                return C.VECTOR
            if m[C.SPD170]:
                return C.SPD170
            return C.KEEP
        if d < -hys:
            if (a.hold_active or a.vector_active) and m[C.DIRECT]:
                return C.DIRECT
            s = self.best_speed(a, a.eta_now_s + d, m)
            return s if s is not None else C.KEEP
        return C.KEEP


class HoldEveryone(RuleBased):
    name = "hold_everyone"
    use_priority = False
    hold_for_all = True
