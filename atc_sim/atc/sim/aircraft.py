"""1-D aircraft model (08 section 3, 13 section 4.2).

An aircraft moves along its own path. `rem` = NM still to fly (along the route) to
the threshold. The FAF sits at rem == FAF_NM. x, y, altitude are computed for
drawing only (D2). Everything is in seconds (D17).
"""
import math

from . import fuel as F

P = {}                # filled by configure()
FAF_NM = 3000 / 318
EPS = 1e-9


def configure(cfg):
    s, fu, ga = cfg["sim"], cfg["fuel"], cfg["go_around"]
    F.set_points(fu["burn_by_speed"])
    P.update(
        faf=s["faf_nm"], entry=s["entry_nm"], accel=s["accel_kt_s"], nominal=s["nominal_kt"],
        final=dict(s["final_kt"]), eo_add=s["engine_out_final_add_kt"], eo_max=s["engine_out_max_kt"],
        hold_s=s["hold_loop_s"], vec_nm=s["vector_extra_nm"], glide=s["glide_ft_per_nm"],
        faf_alt=s["faf_alt_ft"], clear_nm=s["clearance_nm"], pilot_nm=s["pilot_check_nm"],
        b_hold=fu["burn_holding"], b_final=fu["burn_final"], b_div=fu["burn_divert"],
        b_ga_climb=fu["burn_go_around_climb"], b_ga_rest=fu["burn_go_around_rest"],
        ga_climb_s=fu["go_around_climb_s"], eo_mult=fu["engine_out_multiplier"],
        alt_nm=fu["alternate_nm"], alt_kt=fu["alternate_speed_kt"], reserve=fu["reserve_min"],
        ga_nm=ga["circuit_nm"], ga_kt=ga["circuit_speed_kt"], half_nm=ga["no_clearance_nm"],
        ga_total=ga["circuit_nm"] / ga["circuit_speed_kt"] * 3600.0,
        w=cfg["reward"]["weights"], speeds=list(s["speeds_kt"]),
        fire_s=cfg["complications"]["fire_deadline_min"] * 60.0,
        med_s=cfg["complications"]["medical_deadline_min"] * 60.0,
    )
    global FAF_NM
    FAF_NM = P["faf"]


def entry_leg_nm(bearing_deg):
    """Length of the straight leg entry -> FAF."""
    th = math.radians(bearing_deg)
    e, f = P["entry"], P["faf"]
    return math.sqrt(e * e + f * f - 2 * e * f * math.cos(th))


def final_speed(wclass, engine_out=False):
    return P["final"].get(wclass, P["final"]["M"]) + (P["eo_add"] if engine_out else 0)


def nominal_times(wclass, bearing_deg):
    """(time entry->FAF, time FAF->threshold) in seconds on the no-instruction profile."""
    l1 = entry_leg_nm(bearing_deg)
    t1 = l1 / P["nominal"] * 3600.0
    t2 = P["faf"] / final_speed(wclass) * 3600.0
    return t1, t2


class Aircraft:
    __slots__ = (
        "fid", "wclass", "idx", "bearing", "L1", "spawn_t", "eng", "t",
        "rem", "vec", "hold_left", "v", "vt", "vf", "vmax",
        "in_ga", "ga_t", "ga_lead", "cleared", "approach_no", "p1", "p5", "sep_flag",
        "fuel", "fuel_state", "entered_low", "emergency", "onset_t", "deadline_at", "fuel_mult",
        "resolved", "res_t", "holds", "gas", "last_instr_t", "hold_label", "margin", "mayday_t",
        "landed_t", "td_flag", "on_final_since", "crash_cause", "flags", "last_cleared_t",
        "outcome_color", "diverting", "ga_cause_hist", "vec_total", "vec_side",
    )

    def __init__(self, spec, idx, eng, spawn_t):
        self.fid = spec.flight_id
        self.wclass = spec.weight_class if spec.weight_class in ("M", "H") else ("H" if spec.weight_class == "J" else "M")
        self.idx = idx
        self.bearing = spec.entry_bearing_deg
        self.L1 = entry_leg_nm(self.bearing)
        self.spawn_t = spawn_t
        self.eng = eng
        self.t = spawn_t
        self.rem = self.L1 + P["faf"]
        self.vec = 0.0
        self.vec_total = 0.0
        self.vec_side = 1.0 if self.bearing <= 0 else -1.0
        self.hold_left = 0.0
        self.v = float(P["nominal"])
        self.vt = float(P["nominal"])
        self.vf = float(final_speed(self.wclass))
        self.vmax = 250.0
        self.in_ga = False
        self.ga_t = 0.0
        self.ga_lead = 0.0
        self.cleared = False
        self.approach_no = 0
        self.p1 = False
        self.p5 = False
        self.sep_flag = False
        self.fuel = float(spec.entry_fuel_min)
        self.fuel_state = "low_fuel" if spec.fuel_state == "low_fuel" else "normal"
        self.entered_low = self.fuel_state == "low_fuel"
        self.emergency = "none"
        self.onset_t = None
        self.deadline_at = None
        self.fuel_mult = 1.0
        self.resolved = None
        self.res_t = None
        self.holds = 0
        self.gas = 0
        self.last_instr_t = spawn_t
        self.hold_label = ""
        self.margin = 0.0
        self.mayday_t = None
        self.landed_t = None
        self.td_flag = False
        self.on_final_since = None
        self.crash_cause = None
        self.flags = set()
        self.last_cleared_t = None
        self.outcome_color = "normal"
        self.diverting = False
        self.ga_cause_hist = []

    # ------------------------------------------------------------------ state
    @property
    def past_faf(self):
        return self.in_ga or self.rem <= P["faf"] + 1e-9

    @property
    def on_final(self):
        """Past the FAF, not going around (used for spacing and guards)."""
        return (not self.in_ga) and self.rem <= P["faf"] + 1e-9

    @property
    def vector_active(self):
        return self.vec > 1e-9

    @property
    def hold_active(self):
        return self.hold_left > 1e-9

    def phase(self):
        if self.in_ga:
            return "go_around"
        if self.cleared:
            return "cleared"
        if self.rem <= P["faf"] + 1e-9:
            return "final"
        if self.hold_left > 1e-9:
            return "holding"
        if self.vec > 1e-9:
            return "vectoring"
        return "inbound"

    def weight(self):
        w = P["w"]
        best = w["normal"]
        em = self.emergency
        if em == "engine_out":
            best = max(best, w["engine_out"])
        elif em == "fire":
            best = max(best, w["fire"])
        elif em == "medical":
            best = max(best, w["medical"])
        elif em == "hydraulic":
            best = max(best, w["hydraulic"])
        if self.fuel_state == "fuel_mayday":
            best = max(best, w["fuel_mayday"])
        elif self.fuel_state == "low_fuel":
            best = max(best, w["low_fuel"])
        return best

    def trip(self):
        vmax_alt = min(P["alt_kt"], self.vmax)
        trip_min = P["alt_nm"] / vmax_alt * 60.0
        trip_fuel = trip_min * P["b_div"] * (P["eo_mult"] if self.emergency == "engine_out" else 1.0)
        return trip_min, trip_fuel

    # ---------------------------------------------------------------- movement
    def advance(self, dt):
        """Fly dt seconds. Calls back into the engine at touchdown and at the
        1 NM / 0.5 NM checkpoints. Stops early if the aircraft is resolved."""
        rem_t = dt
        m = self.fuel_mult
        acc = P["accel"]
        faf = P["faf"]
        while rem_t > EPS and self.resolved is None:
            if self.in_ga:
                lead = self.ga_lead
                tot = lead + P["ga_total"]
                if self.ga_t < lead - 1e-9:
                    bound, b = lead - self.ga_t, P["b_final"]
                elif self.ga_t < lead + P["ga_climb_s"] - 1e-9:
                    bound, b = lead + P["ga_climb_s"] - self.ga_t, P["b_ga_climb"]
                else:
                    bound, b = tot - self.ga_t, P["b_ga_rest"]
                seg = min(rem_t, bound)
                self.fuel -= b * m * seg / 60.0
                self.ga_t += seg
                self.t += seg
                rem_t -= seg
                if self.ga_t >= tot - 1e-7:
                    self.in_ga = False
                    self.ga_t = 0.0
                    self.ga_lead = 0.0
                    self.rem = faf
                    self.v = self.vf
                    self.margin_dirty()
                continue
            if self.rem > faf + 1e-9:
                if self.hold_left > EPS:
                    seg = min(rem_t, self.hold_left)
                    self.fuel -= P["b_hold"] * m * seg / 60.0
                    dv = self.vt - self.v
                    self.v += math.copysign(min(abs(dv), acc * seg), dv) if dv else 0.0
                    self.hold_left -= seg
                    if self.hold_left <= 1e-7:
                        self.hold_left = 0.0
                        self.margin_dirty()
                    self.t += seg
                    rem_t -= seg
                    continue
                to_faf = (self.rem - faf) + self.vec
                fb = to_faf
                vec_end = False
                if self.vec > EPS and 2 * self.vec < to_faf - 1e-12:
                    fb = 2 * self.vec
                    vec_end = True
                tb = F.time_to_cover(self.v, self.vt, fb, acc)
                seg = min(rem_t, tb)
                d, fs, v1 = F.cover(self.v, self.vt, seg, acc)
                self.fuel -= fs * m / 60.0
                self.v = v1
                if self.vec > EPS:
                    prog = d / 2.0
                    self.vec -= prog
                    self.rem -= prog
                else:
                    self.rem -= d
                self.t += seg
                rem_t -= seg
                if seg >= tb - 1e-9:
                    if vec_end:
                        self.vec = 0.0
                        self.margin_dirty()
                    else:
                        self.rem = faf
                        self.vec = 0.0
                        self.v = self.vf
                        self.p1 = False
                        self.p5 = False
                        self.on_final_since = self.t
                        self.margin_dirty()
                continue
            # ----- final
            if (not self.p1) and self.rem > P["pilot_nm"] + 1e-9:
                nxt, tag = P["pilot_nm"], "p1"
            elif (not self.p5) and self.rem > P["half_nm"] + 1e-9:
                nxt, tag = P["half_nm"], "p5"
            else:
                nxt, tag = 0.0, "td"
            dist = self.rem - nxt
            tb = dist * 3600.0 / self.v
            seg = min(rem_t, tb)
            self.fuel -= P["b_final"] * m * seg / 60.0
            self.t += seg
            rem_t -= seg
            if seg >= tb - 1e-9:
                self.rem = nxt
                if tag == "p1":
                    self.p1 = True
                    self.eng.on_pilot_check(self)
                elif tag == "p5":
                    self.p5 = True
                    self.eng.on_half_nm(self)
                else:
                    self.eng.on_touchdown(self, self.t)
                    return
            else:
                self.rem -= self.v * seg / 3600.0

    def margin_dirty(self):
        self.eng.mark_dirty(self)

    # ------------------------------------------------------------------ planner
    def plan(self, ignore_hold=False, ignore_vec=False, speed=None):
        """(time_s, factor_seconds) to the threshold along the current plan."""
        faf = P["faf"]
        acc = P["accel"]
        t = 0.0
        f = 0.0
        if self.in_ga:
            lead = self.ga_lead
            lead_left = max(0.0, lead - self.ga_t)
            climb_start = lead
            climb_left = max(0.0, climb_start + P["ga_climb_s"] - max(self.ga_t, climb_start))
            tot_left = lead + P["ga_total"] - self.ga_t
            rest = tot_left - lead_left - climb_left
            t += tot_left
            f += lead_left * P["b_final"] + climb_left * P["b_ga_climb"] + rest * P["b_ga_rest"]
            tf = faf / self.vf * 3600.0
            return t + tf, f + tf * P["b_final"]
        if self.rem > faf + 1e-9:
            v = self.v
            vt = self.vt if speed is None else speed
            if self.hold_left > EPS and not ignore_hold:
                t += self.hold_left
                f += P["b_hold"] * self.hold_left
                dv = vt - v
                v += math.copysign(min(abs(dv), acc * self.hold_left), dv) if dv else 0.0
            vec = 0.0 if ignore_vec else self.vec
            flown = (self.rem - faf) + vec
            tt = F.time_to_cover(v, vt, flown, acc)
            _, fs, _ = F.cover(v, vt, tt, acc)
            t += tt
            f += fs
            tf = faf / self.vf * 3600.0
            return t + tf, f + tf * P["b_final"]
        tf = self.rem * 3600.0 / self.vf
        return tf, tf * P["b_final"]

    def eta_now(self):
        return self.plan()[0]

    def fuel_to_threshold(self):
        return self.plan()[1] * self.fuel_mult / 60.0

    def earliest(self):
        if self.in_ga or self.rem <= P["faf"] + 1e-9:
            return self.plan()[0]
        vn = min(P["nominal"], self.vmax)
        return self.plan(ignore_hold=True, ignore_vec=True, speed=vn)[0]

    def compute_margin(self):
        self.margin = self.fuel - self.fuel_to_threshold() - P["reserve"]
        return self.margin

    # ------------------------------------------------------------ instructions
    def set_speed(self, kt):
        self.vt = min(float(kt), self.vmax)
        self.margin_dirty()

    def start_vector(self):
        self.vec = float(P["vec_nm"])
        self.vec_total = float(P["vec_nm"])
        self.margin_dirty()

    def start_hold(self, label=""):
        self.hold_left = float(P["hold_s"])
        self.holds += 1
        self.hold_label = label
        self.margin_dirty()

    def direct(self):
        self.hold_left = 0.0
        self.vec = 0.0
        self.margin_dirty()

    def start_go_around(self):
        """A go-around flies on over the runway first (lead-in at final speed), then the
        circuit and rejoins at the FAF. The lead-in keeps the order and spacing of aircraft
        that go around together."""
        self.ga_lead = (self.rem * 3600.0 / self.vf) if self.rem <= P["faf"] + 1e-9 else 0.0
        self.in_ga = True
        self.ga_t = 0.0
        self.cleared = False
        self.rem = P["faf"]
        self.v = float(P["ga_kt"])
        self.gas += 1
        self.approach_no += 1
        self.p1 = False
        self.p5 = False
        self.sep_flag = False
        self.margin_dirty()

    # --------------------------------------------------------- complication fx
    def make_engine_out(self):
        self.emergency = "engine_out"
        self.vmax = float(P["eo_max"])
        self.vt = min(self.vt, self.vmax)
        self.vf = float(final_speed(self.wclass, True))
        self.fuel_mult = P["eo_mult"]
        if self.rem <= P["faf"] + 1e-9 and not self.in_ga:
            self.v = self.vf
        self.margin_dirty()

    # ------------------------------------------------------------------ drawing
    def geometry(self):
        """x, y (NM, threshold at 0,0, approach along -x), altitude (ft), heading (deg)."""
        faf = P["faf"]
        if self.in_ga:
            u = self.ga_t / P["ga_total"]
            ang = u * 2 * math.pi
            r = P["ga_nm"] / (2 * math.pi) * 1.0
            x = -faf + r * math.sin(ang)
            y = self.vec_side * r * (1 - math.cos(ang))
            return x, y, P["faf_alt"] + 500, 0.0
        if self.rem <= faf + 1e-9:
            return -self.rem, 0.0, self.rem * P["glide"], 0.0
        th = math.radians(self.bearing)
        ex, ey = -P["entry"] * math.cos(th), P["entry"] * math.sin(th)
        fx, fy = -faf, 0.0
        s = (self.rem - faf) / self.L1
        x = fx + (ex - fx) * s
        y = fy + (ey - fy) * s
        if self.vec > 1e-9 and self.vec_total > 0:
            p = self.vec_total - self.vec
            lat = math.tan(math.radians(60)) * min(p, self.vec_total - p)
            y += self.vec_side * lat
        return x, y, float(P["faf_alt"]), 0.0
