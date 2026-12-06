"""The tick loop (13 section 4.5, 08 section 4). One Engine = one episode.

`Engine.apply(actions)` applies one action per aircraft, `Engine.advance(seconds)` runs
ticks, `Engine.observation()` returns the truth-free Observation.
"""
from __future__ import annotations

import math

from .. import contracts as C
from ..contracts import AircraftObs, Observation, SEGMENTS
from ..tracker import Tracker
from . import aircraft as A
from . import events as E
from .aircraft import Aircraft, P
from .camera import make_cv
from .events import Event
from .failures import check_final_spacing, check_wake, wake_min_s
from .rng import u
from .runway import Runway

GUARD_FUEL = ("low_fuel", "fuel_mayday")


class ClosureState:
    __slots__ = ("c", "state", "drawn_t", "armed", "start_t", "end_t", "blocks", "waiting_since", "nominal_ok")

    def __init__(self, c):
        self.c = c
        self.state = "pending"        # pending | active | done | dropped
        self.drawn_t = None
        self.armed = not c.late
        self.start_t = None
        self.end_t = None
        self.blocks = []
        self.waiting_since = None


class Onset:
    __slots__ = ("comp", "state", "fid")

    def __init__(self, comp):
        self.comp = comp
        self.fid = comp.flight_id
        self.state = "pending"


class Engine:
    def __init__(self, cfg, trace_s=0):
        self.cfg = cfg
        A.configure(cfg)
        s = cfg["sim"]
        self.tick = float(s["tick_s"])
        self.cam_s = float(s["camera_s"])
        self.trace_s = trace_s
        self.events = []
        self.step_events = []

    # ------------------------------------------------------------------ reset
    def reset(self, scenario, rule_masks=True, cv_source=None, eta_source="regression"):
        from .scenario import finalize
        self.sc = finalize(scenario, self.cfg)
        sc = self.sc
        self.rule_masks = rule_masks
        self.eta_source = eta_source
        self.t = 0.0
        self.events = []
        self.step_events = []
        self.airborne = []
        self.all_aircraft = []
        self.by_id = {}
        self.pending = sorted(sc.flights, key=lambda f: f.spawn_s)
        self.spec_by_id = {f.flight_id: f for f in sc.flights}
        self.n_flights = len(sc.flights)
        self.runway = Runway(self.cfg, sc.reduced_ops_permitted)
        cfg = self.cfg
        if cv_source:
            cfg = dict(cfg)
            cfg["cv"] = dict(cfg["cv"], cv_source=cv_source)
        self.cv = make_cv(cfg, sc.camera_seed, scenario=sc)
        self.tracker = Tracker(self.cfg, sc.reduced_ops_permitted)
        self.unknown_until = -1.0
        self.unknown_closure = None
        self.dirty = set()
        self.prev_td = None
        self.onsets = [Onset(c) for c in sc.complications]
        self.onsets_by_fid = {}
        self.closures = [ClosureState(c) for c in sc.closures]
        self.step_snap = {}
        self.instr_count = 0
        self.slow_vacate_ids = set(sc.forced_slow_vacate)
        self.pilot_ga_ids = set(sc.forced_pilot_go_around)
        self.rates = dict(sc.rates)
        self.rates.setdefault("slow_vacate_p", 0.0)
        self.rates.setdefault("pilot_ga_p", 0.0)
        self.trace = []
        self.blocked_windows = []
        self._open_windows = {}
        self.landing_log = []
        self.occ_slow = False
        self.outcomes = {}
        self.guard_delay_log = []
        self.clock_ticks = 0
        self.hold_labels_used = {}
        # nothing happens before the first aircraft is in the scene: jump the clock to its spawn
        if self.pending:
            self.t = max(0.0, math.floor(self.pending[0].spawn_s / self.tick) * self.tick)
        self._spawn_due()
        self._process_onsets()
        self._camera_frame()
        return self

    # ----------------------------------------------------------------- helpers
    def emit(self, type_, fid=None, t=None, **data):
        ev = Event(self.t if t is None else t, type_, fid, data)
        self.events.append(ev)
        self.step_events.append(ev)
        return ev

    def mark_dirty(self, ac):
        self.dirty.add(ac)

    def landing_status(self):
        return self.tracker.landing_status() if self.cv is not None else "open"

    def get(self, fid):
        return self.by_id.get(fid)

    # ------------------------------------------------------------------- spawn
    def _spawn_due(self):
        while self.pending and self.pending[0].spawn_s <= self.t + 1e-9:
            spec = self.pending.pop(0)
            ac = Aircraft(spec, len(self.all_aircraft), self, self.t)
            self.all_aircraft.append(ac)
            self.by_id[ac.fid] = ac
            self.airborne.append(ac)
            self.dirty.add(ac)
            self.emit(E.SPAWN, ac.fid, weight=ac.wclass, fuel=ac.fuel, fuel_state=ac.fuel_state)

    # ---------------------------------------------------------------- onsets
    def _trigger_ready(self, o, ac):
        at = o.comp.at
        if "t_s" in at:
            return self.t >= at["t_s"] - 1e-9
        if at.get("entry"):
            return True
        fid = at.get("flight_id", o.fid)
        a2 = self.by_id.get(fid)
        if a2 is None or a2.resolved:
            return False
        if "nm" in at:
            return a2.rem <= at["nm"] + 1e-9
        if "eta_s" in at:
            return a2.eta_now() <= at["eta_s"] + 1e-9
        return True

    def _process_onsets(self):
        for o in self.onsets:
            if o.state != "pending":
                continue
            at = o.comp.at
            ac = self.by_id.get(o.fid)
            tgt_id = at.get("flight_id", o.fid)
            if ac is None:
                # not spawned yet: nothing to do unless its timing already passed (then it is dropped later)
                continue
            if ac.resolved:
                o.state = "dropped"
                self.emit(E.DROPPED, o.fid, what="onset", type=o.comp.type, reason="aircraft_resolved")
                continue
            if self._trigger_ready(o, ac):
                self._apply_onset(o, ac)

    def _apply_onset(self, o, ac):
        typ = o.comp.type
        o.state = "done"
        if typ == "engine_out":
            ac.emergency = "engine_out"
            ac.make_engine_out()
        elif typ == "fire":
            ac.emergency = "fire"
            ac.deadline_at = self.t + P["fire_s"]
        elif typ == "medical":
            ac.emergency = "medical"
            ac.deadline_at = self.t + P["med_s"]
        elif typ == "hydraulic":
            ac.emergency = "hydraulic"
        elif typ == "nordo":
            ac.emergency = "nordo"
        ac.onset_t = self.t
        self.mark_dirty(ac)
        self.emit(E.EMERGENCY_ONSET, ac.fid, type=typ, deadline_at=ac.deadline_at)
        if typ == "engine_out" and o.comp.params.get("bird_debris_min"):
            pass

    # ---------------------------------------------------------------- closures
    def _emergency_on_final(self):
        for ac in self.airborne:
            if ac.on_final and (ac.fuel_state in GUARD_FUEL or ac.emergency in ("fire", "medical")):
                return True
        return False

    def _final_too_close(self):
        for ac in self.airborne:
            if ac.on_final and ac.rem * 3600.0 / ac.v < self.cfg["generator"]["block_guard_s"]:
                return True
        return False

    def _closure_trigger(self, cs):
        at = cs.c.at
        if "t_s" in at:
            return self.t >= at["t_s"] - 1e-9
        fid = at.get("flight_id")
        ac = self.by_id.get(fid)
        if ac is None or ac.resolved:
            return False
        if "nm" in at:
            return ac.rem <= at["nm"] + 1e-9
        if "eta_s" in at:
            return ac.eta_now() <= at["eta_s"] + 1e-9
        return False

    def _process_closures(self):
        gen = self.cfg["generator"]
        for cs in self.closures:
            c = cs.c
            if cs.state == "pending":
                if not cs.armed:
                    continue
                if cs.drawn_t is None:
                    if not self._closure_trigger(cs):
                        continue
                    cs.drawn_t = self.t
                elif self.t < cs.drawn_t - 1e-9:
                    continue
                if cs.waiting_since is None:
                    cs.waiting_since = cs.drawn_t
                ok = not self._emergency_on_final()
                if c.kind == "block":
                    ok = ok and (not self.runway.occupied(self.t)) and (not self._final_too_close())
                if ok and c.generated and (self.t - cs.drawn_t) > 1e-9 and self.sc.info.get("recheck"):
                    from .complications import closure_still_solvable
                    ok = closure_still_solvable(self, cs)
                if ok:
                    self._start_closure(cs)
                elif c.generated and self.t - cs.drawn_t > gen["max_guard_delay_min"] * 60.0:
                    cs.state = "dropped"
                    self.emit(E.DROPPED, None, what="closure", kind=c.kind, reason="guard_delay", name=c.name)
            elif cs.state == "active" and self.t >= cs.end_t - 1e-9:
                cs.state = "done"
                if c.kind == "unknown":
                    self.unknown_until = -1.0
                    self.emit(E.UNKNOWN_END, None)

    def _start_closure(self, cs):
        c = cs.c
        cs.state = "active"
        cs.start_t = self.t
        cs.end_t = self.t + c.duration_s
        if c.kind == "block":
            b = self.runway.add_block(c.segment, c.cls, self.t, cs.end_t, cs)
            cs.blocks.append(b)
            self.emit(E.BLOCK_START, None, segment=c.segment, cls=c.cls, end=cs.end_t, late=c.late, delayed_s=self.t - (cs.drawn_t or self.t))
        else:
            self.unknown_until = cs.end_t
            self.emit(E.UNKNOWN_START, None, end=cs.end_t)

    def _on_clearance(self, ac):
        """Late-block hook: arm a pending late block 5 s after the next eligible clearance."""
        gen = self.cfg["generator"]
        if ac.fuel_state in GUARD_FUEL or ac.emergency in ("fire", "medical"):
            return
        if ac.eta_now() < gen["late_block_min_time_to_td_s"]:
            return
        for cs in self.closures:
            if cs.state == "pending" and not cs.armed and cs.c.late:
                if cs.c.at.get("t_s") is not None and self.t < cs.c.at["t_s"] - 1e-9:
                    continue
                cs.armed = True
                cs.drawn_t = self.t + gen["late_block_delay_s"]
                break

    # ---------------------------------------------------------------- callbacks
    def on_pilot_check(self, ac):
        if ac.fuel_state in GUARD_FUEL or ac.emergency in ("fire", "medical"):
            return
        forced = ac.fid in self.pilot_ga_ids and ac.approach_no == 0
        p = self.rates["pilot_ga_p"]
        if forced or (p > 0 and u("pga", self.sc.seed, ac.fid, ac.approach_no) < p):
            self.go_around(ac, "pilot_unstable", t=ac.t)

    def on_half_nm(self, ac):
        rw = self.runway
        if ac.emergency == "nordo":
            if rw.occupied(self.t) or rw.truth_blocked_closing():
                self.go_around(ac, "nordo_self", t=ac.t)
            return
        if not ac.cleared:
            self.go_around(ac, "no_clearance", t=ac.t)

    def go_around(self, ac, cause, forced=False, t=None):
        status = self.landing_status()
        slow_after = bool(self.runway.occupied(self.t) and self.occ_slow and self.t > self.runway.occ_start + self.cfg["runway"]["occupancy_s"])
        ac.start_go_around()
        self.emit(E.GO_AROUND, ac.fid, t=t, cause=cause, landing_status=status, engine_out=ac.emergency == "engine_out",
                  forced=forced, slow_vacate_late=slow_after, runway_occupied=self.runway.occupied(self.t))

    def on_touchdown(self, ac, t):
        rw = self.runway
        cfg = self.cfg
        prev_ev = None
        if rw.occupied(t):
            other = rw.occupant
            self._crash(ac, E.COLLISION, t, other=other)
            oth = self.by_id.get(other)
            self.emit(E.COLLISION, other, t=t, other=ac.fid, role="leader")
            rw.add_wreck(t)
        elif rw.truth_blocked_closing():
            self._crash(ac, E.OBSTRUCTION_LANDING, t)
            rw.add_wreck(t)
        else:
            ac.resolved = "landed"
            ac.res_t = t
            ac.landed_t = t
            self.airborne.remove(ac)
            slow = ac.fid in self.slow_vacate_ids or (
                self.rates["slow_vacate_p"] > 0 and ac.emergency != "hydraulic"
                and u("sv", self.sc.seed, ac.fid, ac.approach_no) < self.rates["slow_vacate_p"])
            if ac.emergency == "hydraulic":
                occ = cfg["complications"]["hydraulic_occupancy_s"]
                slow = False
            elif slow:
                occ = cfg["runway"]["slow_vacate_s"]
            else:
                occ = cfg["runway"]["occupancy_s"]
            self.occ_slow = slow
            rw.set_occupied(t, ac.fid, ac.wclass, occ)
            rw.occ_expected_s = cfg["complications"]["hydraulic_occupancy_s"] if ac.emergency == "hydraulic" else cfg["runway"]["occupancy_s"]
            deadline_ok = ac.deadline_at is None or t <= ac.deadline_at + 1e-9
            eligible = (ac.emergency in ("engine_out", "fire", "hydraulic") or ac.entered_low
                        or (ac.emergency == "medical" and deadline_ok))
            if ac.emergency == "fire" and not deadline_ok:
                eligible = False
            spec = self.spec_by_id[ac.fid]
            self.emit(E.TOUCHDOWN, ac.fid, t=t, r2_eligible=bool(eligible), emergency=ac.emergency,
                      fuel=ac.fuel, delay_s=t - spec.actual_arrival_s, wclass=ac.wclass,
                      fuel_state=ac.fuel_state, entered_low=ac.entered_low, gas=ac.gas, holds=ac.holds)
            self.landing_log.append((ac.fid, t, spec.actual_arrival_s))
        # wake check for every touchdown (landed or crashed)
        w = check_wake(self.prev_td, ac.fid, ac.wclass, t, cfg)
        if w is not None and not ac.sep_flag:
            ac.sep_flag = True
            self.emit(E.WAKE_LOSS, ac.fid, t=t, gap_s=w[0], needed_s=w[1], leader=self.prev_td[2])
        self.prev_td = (t, ac.wclass, ac.fid)

    def _crash(self, ac, ev, t, **data):
        ac.resolved = "crashed"
        ac.res_t = t
        ac.crash_cause = ev
        ac.outcome_color = "crash"
        if ac in self.airborne:
            self.airborne.remove(ac)
        self.emit(ev, ac.fid, t=t, **data)

    # ------------------------------------------------------------------ actions
    def apply(self, actions, forced_ids=(), violations=None):
        """actions: dict flight_id -> action id (0..9). Illegal physical actions are the env's job;
        here we just execute."""
        out = []
        for fid, a in actions.items():
            if a == C.KEEP:
                continue
            ac = self.by_id.get(fid)
            if ac is None or ac.resolved:
                continue
            if ac.emergency == "nordo":
                continue
            kind = None
            if a in (C.SPD170, C.SPD220, C.SPD250):
                kt = P["speeds"][a - 1]
                kt = min(kt, ac.vmax)
                ac.set_speed(kt)
                kind = "speed"
                params = {"target_speed_kt": kt}
            elif a == C.VECTOR:
                ac.start_vector()
                kind = "vector"
                params = {"extra_path_nm": P["vec_nm"]}
            elif a == C.HOLD:
                lab = self._assign_hold(ac)
                ac.start_hold(lab)
                kind = "hold"
                params = {"hold_loops": 1, "fix": lab}
            elif a == C.DIRECT:
                ac.direct()
                kind = "direct"
                params = {}
            elif a == C.CLEAR:
                ac.cleared = True
                ac.last_cleared_t = self.t
                kind = "cleared_to_land"
                params = {}
                self._on_clearance(ac)
            elif a == C.GOAROUND:
                forced = fid in forced_ids
                self.go_around(ac, "forced" if forced else "ordered", forced=forced)
                kind = "go_around"
                params = {"forced": forced}
            elif a == C.DIVERT:
                kind = "divert"
                params = {}
                self._divert(ac)
            if kind is None:
                continue
            ac.last_instr_t = self.t
            self.instr_count += 1
            ev = self.emit(E.INSTRUCTION, fid, type=kind, action=C.ACTION_NAMES[a], params=params,
                           landing_status=self.landing_status())
            out.append(ev)
        for fid, rule in (violations or []):
            self.emit(E.RULE_VIOLATION, fid, rule=rule)
        for ac in list(self.airborne):
            if ac in self.dirty:
                ac.compute_margin()
        return out

    def _assign_hold(self, ac):
        own = "HOLDA" if ac.bearing <= 0 else "HOLDB"
        other = "HOLDB" if own == "HOLDA" else "HOLDA"
        used = {}
        for a in self.airborne:
            if a.hold_left > 1e-9 and a.hold_label:
                used[a.hold_label] = used.get(a.hold_label, 0) + 1
        for fix in (own, other):
            if used.get(fix + "-L1", 0) == 0:
                return fix + "-L1"
        for lvl in (2, 3):
            for fix in (own, other):
                if used.get(f"{fix}-L{lvl}", 0) == 0:
                    return f"{fix}-L{lvl}"
        return own + "-L1"

    def free_hold_slots(self):
        return max(0, self.cfg["sim"]["hold_slots"] - sum(1 for a in self.airborne if a.hold_left > 1e-9))

    def divert_allowed(self, ac):
        if not self.sc.altn_open:
            return False
        trip_min, trip_fuel = ac.trip()
        if ac.fuel < trip_fuel + P["reserve"] - 1e-9:
            return False
        if ac.emergency == "fire" and ac.deadline_at is not None and self.t + trip_min * 60.0 > ac.deadline_at + 1e-9:
            return False
        return True

    def _divert(self, ac):
        trip_min, trip_fuel = ac.trip()
        ok_altn = self.sc.altn_open
        ac.diverting = True
        ac.resolved = "diverted"
        ac.res_t = self.t
        if ac in self.airborne:
            self.airborne.remove(ac)
        arrive = self.t + trip_min * 60.0
        if not ok_altn or ac.fuel < trip_fuel - 1e-9:
            ac.resolved = "crashed"
            ac.crash_cause = E.FUEL_EXHAUSTED
            self.emit(E.FUEL_EXHAUSTED, ac.fid, cause="divert_no_fuel" if ok_altn else "altn_closed")
            return
        if ac.emergency == "fire" and ac.deadline_at is not None and arrive > ac.deadline_at + 1e-9:
            ac.resolved = "crashed"
            ac.crash_cause = E.FIRE_LOSS
            self.emit(E.FIRE_LOSS, ac.fid, cause="divert_late")
            return
        self.emit(E.DIVERT, ac.fid, fuel=ac.fuel, fuel_at_altn=ac.fuel - trip_fuel, trip_min=trip_min,
                  emergency=ac.emergency, entered_low=ac.entered_low)
        ac.fuel -= trip_fuel
        if ac.emergency == "medical" and ac.deadline_at is not None and arrive > ac.deadline_at + 1e-9:
            self.emit(E.MEDICAL_LATE, ac.fid, cause="divert")
            ac.flags.add("med_late")

    # ----------------------------------------------------------------- the loop
    def begin_step(self):
        self.step_events = []
        self.step_snap = {}

    def advance(self, seconds=None):
        seconds = self.cfg["sim"]["step_s"] if seconds is None else seconds
        n = int(round(seconds / self.tick))
        for _ in range(n):
            self._tick()
            if self.done():
                break
        return self.step_events

    def _tick(self):
        dt = self.tick
        self._spawn_due()
        self._process_onsets()
        self._process_closures()
        t0 = self.t
        for ac in list(self.airborne):
            if ac.resolved:
                continue
            ac.t = t0
            ac.advance(dt)
        self.t = t0 + dt
        self.clock_ticks += 1
        t = self.t
        # runway: blocks that ended
        for b in self.runway.expire(t):
            self.emit(E.BLOCK_END, None, segment=b.seg, cls=b.cls)
        # 6 exhaustion and deadlines
        for ac in list(self.airborne):
            if ac.fuel <= 1e-9:
                self._crash(ac, E.FUEL_EXHAUSTED, t, fuel=ac.fuel)
                continue
            if ac.deadline_at is not None and t >= ac.deadline_at - 1e-9:
                if ac.emergency == "fire":
                    self._crash(ac, E.FIRE_LOSS, t)
                elif ac.emergency == "medical" and "med_late" not in ac.flags:
                    ac.flags.add("med_late")
                    self.emit(E.MEDICAL_LATE, ac.fid, t=t)
        # 7 spacing on final
        fin = sorted((a for a in self.airborne if a.on_final), key=lambda a: a.rem)
        if len(fin) > 1:
            for fol, lead, gap in check_final_spacing(fin, self.cfg["separation"]["final_min_nm"]):
                if not fol.sep_flag:
                    fol.sep_flag = True
                    self.emit(E.FINAL_SPACING_LOSS, fol.fid, t=t, gap_nm=gap, leader=lead.fid)
        # 8 MAYDAY FUEL latch
        if self.dirty:
            for ac in list(self.dirty):
                if ac.resolved:
                    continue
                m = ac.compute_margin()
                if m < -1e-9 and ac.fuel_state != "fuel_mayday":
                    ac.fuel_state = "fuel_mayday"
                    ac.mayday_t = t
                    self.emit(E.FUEL_MAYDAY, ac.fid, t=t, margin=m)
            self.dirty.clear()
        # 9 snapshots (R11 / R12)
        snap = self.step_snap
        for ac in self.airborne:
            rec = snap.get(ac.fid)
            if rec is None:
                rec = snap[ac.fid] = [0.0, 0.0]
            rec[0] += ac.weight() * dt
            if ac.margin < 0:
                rec[1] += dt
        # camera
        if abs((t / self.cam_s) - round(t / self.cam_s)) < 1e-9:
            self._camera_frame()
        if self.trace_s and abs((t / self.trace_s) - round(t / self.trace_s)) < 1e-9:
            self._trace()

    def _camera_frame(self):
        if self.cv is None:
            return
        bad = self.t < self.unknown_until - 1e-9
        frame = self.cv.frame(self.t, self.runway.segment_classes(), bad)
        before = len(self.tracker.events)
        self.tracker.update(self.t, frame)
        for (te, kind, seg) in self.tracker.events[before:]:
            if kind == "confirmed":
                self.emit(E.BLOCK_CONFIRMED, None, t=te, segment=seg)
        self._track_windows()

    def _track_windows(self):
        ls = self.tracker.landing_status()
        key = "w"
        if ls != "open" and key not in self._open_windows:
            self._open_windows[key] = [self.t, ls, self.tracker.blocked_segments(), self.t + self.tracker.est_block_left_s(self.t)]
        elif ls == "open" and key in self._open_windows:
            st, reason, segs, est = self._open_windows.pop(key)
            self.blocked_windows.append(dict(start=st, est_end=est, real_end=self.t,
                                             reason="blocked" if reason == "closed" else "unknown", segments=";".join(segs)))

    def _trace(self):
        for ac in self.all_aircraft:
            if ac.resolved is not None and ac.res_t is not None and self.t - ac.res_t > 60:
                continue
            if ac.resolved == "diverted":
                continue
            x, y, alt, _ = ac.geometry()
            self.trace.append((self.t, ac.fid, x, y, alt, ac.v, ac.fuel, ac.phase() if ac.resolved is None else ac.resolved,
                               ac.emergency, ac.fuel_state, ac.outcome_color))

    def done(self):
        return not self.pending and not self.airborne

    # ------------------------------------------------------------- observation
    def snapshots(self):
        return [(fid, ws, rs) for fid, (ws, rs) in self.step_snap.items()]

    def observation(self):
        t = self.t
        obs_ac = []
        for ac in self.airborne:
            eta = ac.eta_now()
            ftt = ac.fuel_to_threshold()
            margin = ac.fuel - ftt - P["reserve"]
            trip_min, trip_fuel = ac.trip()
            x, y, alt, _ = ac.geometry()
            obs_ac.append(AircraftObs(
                flight_id=ac.fid, weight_class=ac.wclass, phase=ac.phase(), x_nm=x, y_nm=y, alt_ft=alt,
                speed_kt=ac.v, target_speed_kt=ac.vt, dist_thr_nm=ac.rem,
                dist_faf_nm=max(0.0, ac.rem - P["faf"]) if not ac.in_ga else 0.0,
                eta_now_s=eta, earliest_s=ac.earliest(), fuel_min=ac.fuel, fuel_to_threshold_min=ftt,
                margin_min=margin, fuel_state=ac.fuel_state, entered_low_fuel=ac.entered_low,
                complication=ac.emergency, deadline_left_s=(max(0.0, ac.deadline_at - t) if ac.deadline_at is not None else 0.0),
                cleared=ac.cleared, hold_active=ac.hold_left > 1e-9, vector_active=ac.vec > 1e-9,
                in_go_around=ac.in_ga, past_faf=ac.past_faf, trip_min=trip_min, trip_fuel_min=trip_fuel,
                max_speed_kt=ac.vmax, holds_flown=ac.holds, go_arounds=ac.gas,
                time_since_instr_s=t - ac.last_instr_t, divert_allowed=self.divert_allowed(ac),
                eta_by_speed=self._eta_by_speed(ac)))
        obs_ac.sort(key=lambda a: (a.eta_now_s, a.flight_id))
        outside = []
        for spec in sorted(self.pending, key=lambda f: f.eta_s)[:3]:
            if self.eta_source == "scheduled":
                outside.append((max(spec.scheduled_s - t, 0.0), 0.0))
            else:
                outside.append((max(spec.eta_s - t, 0.0), spec.eta_p90_s - spec.eta_p10_s))
        rw = self.runway
        on_rw = rw.occupied(t)
        occ_left = max(0.0, rw.occ_expected_s - (t - rw.occ_start)) if on_rw else 0.0
        if self.cv is None:
            seg = {k: "CLEAR" for k in SEGMENTS}
            ls, est = "open", 0.0
        else:
            seg = dict(self.tracker.status)
            ls, est = self.tracker.landing_status(), self.tracker.est_block_left_s(t)
        return Observation(
            t=t, aircraft=obs_ac, seg_status=seg, landing_status=ls, est_block_left_s=est, on_runway=on_rw,
            occupancy_left_s=occ_left, reduced_ops_permitted=self.sc.reduced_ops_permitted, altn_open=self.sc.altn_open,
            free_hold_slots=self.free_hold_slots(), outside=outside, n_remaining=len(self.pending) + len(self.airborne),
            last_td_ago_s=(t - self.prev_td[0]) if self.prev_td else 9999.0,
            last_td_class=self.prev_td[1] if self.prev_td else "M",
            wake_s=self.cfg["separation"]["wake_s"], wake_m_behind_h_s=self.cfg["separation"]["wake_m_behind_h_s"])

    def _eta_by_speed(self, ac):
        if ac.in_ga or ac.rem <= P["faf"] + 1e-9:
            e = ac.plan()[0]
            return (e, e, e)
        return tuple(ac.plan(speed=min(kt, ac.vmax))[0] for kt in P["speeds"])

    def c9_flights(self, threshold_s=480.0):
        """C9 (prediction error): flights whose |ETA - real arrival| exceeds the threshold. Reporting only."""
        return {f.flight_id for f in self.sc.flights if abs(f.eta_s - f.actual_arrival_s) > threshold_s}

    def outcomes_summary(self):
        res = {}
        for ac in self.all_aircraft:
            res[ac.fid] = dict(outcome=ac.resolved or "airborne", gas=ac.gas, holds=ac.holds, emergency=ac.emergency,
                               entered_low=ac.entered_low, mayday=ac.fuel_state == "fuel_mayday", res_t=ac.res_t)
        return res
