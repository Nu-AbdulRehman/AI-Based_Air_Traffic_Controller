"""Observation vector (13 section 5.1). Built only from the Observation dataclass (no truth)."""
import numpy as np

from ..contracts import EMERGENCIES, LANDING, PHASES, SEG_STATUS, SEGMENTS

K = 12
AIRCRAFT_FEATURES = (
    ["present", "dist_thr_nm", "dist_faf_nm", "eta_now_min", "earliest_min", "speed_kt_250"]
    + [f"phase_{p}" for p in PHASES]
    + ["fuel_min", "fuel_to_thr_min", "landing_margin_min", "mayday_fuel", "divert_allowed"]
    + [f"em_{e}" for e in EMERGENCIES]
    + ["entered_low_fuel", "deadline_left_min", "heavy", "holds_flown", "go_arounds_flown",
       "time_since_instr_min", "gap_ahead_min", "wake_needed_min", "eta_slow_min", "eta_fast_min"]
)
GLOBAL_FEATURES = (
    [f"seg_{s}_{st}" for s in SEGMENTS for st in SEG_STATUS]
    + [f"landing_{x}" for x in LANDING]
    + ["est_block_left_min", "on_runway", "occupancy_left_min", "reduced_ops", "altn_open", "free_hold_slots"]
    + [f"next{i}_{k}" for i in range(3) for k in ("present", "eta_min", "band_min")]
    + ["last_td_ago_min", "last_td_heavy", "wind_kt", "n_remaining"]
)
NA = len(AIRCRAFT_FEATURES)
NG = len(GLOBAL_FEATURES)
OBS_DIM = K * NA + NG
_PH = {p: i for i, p in enumerate(PHASES)}
_EM = {e: i for i, e in enumerate(EMERGENCIES)}


def build(obs):
    v = np.zeros(OBS_DIM, dtype=np.float32)
    prev = None
    for i, a in enumerate(obs.aircraft[:K]):
        b = i * NA
        row = v[b:b + NA]
        row[0] = 1.0
        row[1] = a.dist_thr_nm
        row[2] = a.dist_faf_nm
        row[3] = a.eta_now_s / 60.0
        row[4] = a.earliest_s / 60.0
        row[5] = a.speed_kt / 250.0
        row[6 + _PH[a.phase]] = 1.0
        j = 6 + len(PHASES)
        row[j] = a.fuel_min
        row[j + 1] = a.fuel_to_threshold_min
        row[j + 2] = a.margin_min
        row[j + 3] = 1.0 if a.fuel_state == "fuel_mayday" else 0.0
        row[j + 4] = 1.0 if a.divert_allowed else 0.0
        j += 5
        row[j + _EM[a.complication]] = 1.0
        j += len(EMERGENCIES)
        row[j] = 1.0 if a.entered_low_fuel else 0.0
        row[j + 1] = a.deadline_left_s / 60.0
        row[j + 2] = 1.0 if a.weight_class == "H" else 0.0
        row[j + 3] = a.holds_flown
        row[j + 4] = a.go_arounds
        row[j + 5] = min(a.time_since_instr_s, 1800.0) / 60.0
        if prev is None:
            row[j + 6] = 10.0
            row[j + 7] = 0.0
        else:
            row[j + 6] = min((a.eta_now_s - prev.eta_now_s) / 60.0, 10.0)
            need = obs.wake_m_behind_h_s if (prev.weight_class == "H" and a.weight_class == "M") else obs.wake_s
            row[j + 7] = need / 60.0
        row[j + 8] = a.eta_by_speed[0] / 60.0
        row[j + 9] = a.eta_by_speed[2] / 60.0
        prev = a
    g = v[K * NA:]
    j = 0
    for s in SEGMENTS:
        g[j + SEG_STATUS.index(obs.seg_status[s])] = 1.0
        j += 3
    g[j + LANDING.index(obs.landing_status)] = 1.0
    j += 3
    g[j] = obs.est_block_left_s / 60.0
    g[j + 1] = 1.0 if obs.on_runway else 0.0
    g[j + 2] = obs.occupancy_left_s / 60.0
    g[j + 3] = 1.0 if obs.reduced_ops_permitted else 0.0
    g[j + 4] = 1.0 if obs.altn_open else 0.0
    g[j + 5] = obs.free_hold_slots
    j += 6
    for i in range(3):
        if i < len(obs.outside):
            eta, band = obs.outside[i]
            g[j] = 1.0
            g[j + 1] = eta / 60.0
            g[j + 2] = band / 60.0
        j += 3
    g[j] = min(obs.last_td_ago_s, 600.0) / 60.0
    g[j + 1] = 1.0 if obs.last_td_class == "H" else 0.0
    g[j + 2] = 0.0
    g[j + 3] = obs.n_remaining
    return v


def feature_list():
    return [f"slot_k.{n}" for n in AIRCRAFT_FEATURES] + GLOBAL_FEATURES
