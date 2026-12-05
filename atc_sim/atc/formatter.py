"""Action -> instruction record with ICAO-style text and a rationale (09 section 9, D13).
The rationale is written from the observation (what a controller would say); the network
gives no reasons, and the report says so."""
from . import contracts as C
from .contracts import Instruction


def _hms(t):
    t = int(t)
    return f"{t // 3600 % 24:02d}:{t // 60 % 60:02d}:{t % 60:02d}"


def rationale(obs, i, action, ev):
    a = obs.aircraft[i]
    if obs.landing_status != "open":
        if obs.landing_status == "closed":
            return f"runway closed (~{max(1, round(obs.est_block_left_s / 60))} min left)"
        return "runway status unknown"
    if action == C.DIVERT:
        if a.complication == "fire":
            return f"fire: {a.deadline_left_s / 60:.0f} min to deadline"
        return f"fuel {a.fuel_min:.0f} min, below divert limit"
    if i > 0:
        lead = obs.aircraft[i - 1]
        gap = a.eta_now_s - lead.eta_now_s
        need = obs.wake_m_behind_h_s if (lead.weight_class == "H" and a.weight_class == "M") else obs.wake_s
        if gap < need:
            return f"spacing: {gap:.0f} s behind {lead.flight_id}, needs {need:.0f} s"
        if lead.complication in ("engine_out", "fire", "medical") or lead.fuel_state != "normal":
            return f"priority to {lead.flight_id} ({lead.complication if lead.complication != 'none' else lead.fuel_state})"
    return "sequencing"


def text(obs, i, action, ev):
    a = obs.aircraft[i]
    f = a.flight_id
    if action in (C.SPD170, C.SPD220, C.SPD250):
        kt = ev.data["params"]["target_speed_kt"]
        verb = "reduce" if kt < a.target_speed_kt else "increase"
        return f"{f}, {verb} speed to {kt:.0f} knots"
    if action == C.VECTOR:
        side = "right" if a.y_nm <= 0 else "left"
        hdg = "010" if side == "right" else "350"
        return f"{f}, turn {side} heading {hdg}, for spacing"
    if action == C.HOLD:
        t_exp = _hms(obs.t + 240)
        return f"{f}, hold at {ev.data['params'].get('fix', 'HOLDA')}, expect further clearance {t_exp[:5]}"
    if action == C.DIRECT:
        return f"{f}, proceed direct to the final approach fix"
    if action == C.CLEAR:
        return f"{f}, runway 1, cleared to land"
    if action == C.GOAROUND:
        if ev.data["params"].get("forced"):
            state = "blocked" if obs.landing_status == "closed" else "status unknown"
            return f"{f}, cancel landing clearance, go around, runway {state}"
        return f"{f}, go around, {rationale(obs, i, action, ev)}"
    if action == C.DIVERT:
        return f"{f}, divert to ALTN, {rationale(obs, i, action, ev)}"
    return f"{f}, {C.ACTION_NAMES[action]}"


class Formatter:
    def __init__(self):
        self.records = []
        self._active = {}          # flight_id -> last record

    def add(self, obs, events, applied_eta):
        """obs = observation the decision was made on; events = INSTRUCTION events of the step."""
        idx = {a.flight_id: i for i, a in enumerate(obs.aircraft)}
        for ev in events:
            if ev.type != "INSTRUCTION" or ev.flight_id not in idx:
                continue
            i = idx[ev.flight_id]
            action = C.ACTION_NAMES.index(ev.data["action"])
            rec = Instruction(
                time=ev.t, flight_id=ev.flight_id, action=ev.data["action"], params=dict(ev.data["params"]),
                text=text(obs, i, action, ev), rationale=rationale(obs, i, action, ev),
                target_slot=obs.t + applied_eta.get(ev.flight_id, obs.aircraft[i].eta_now_s),
                status="issued", fallback=bool(ev.data["params"].get("forced")))
            prev = self._active.get(ev.flight_id)
            if prev is not None:
                if action == C.GOAROUND and prev.action == "cleared_to_land" and prev.status == "issued":
                    prev.status = "cancelled"
                elif prev.status == "issued" and prev.action in ("hold", "vector", "speed_170", "speed_220", "speed_250") \
                        and rec.action in ("direct", "hold", "vector", "speed_170", "speed_220", "speed_250"):
                    prev.status = "superseded"
            self._active[ev.flight_id] = rec
            self.records.append(rec)
