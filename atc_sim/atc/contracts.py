"""Data contracts (tables in Docs/01_interfaces.md).

`Observation` is everything a controller may see. It has NO field for the real
arrival time (`actual_arrival`); tests/test_boundary.py checks this.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

PHASES = ["inbound", "vectoring", "holding", "final", "cleared", "go_around", "diverting"]
EMERGENCIES = ["none", "engine_out", "fire", "medical", "hydraulic", "nordo"]
SEGMENTS = ["threshold", "touchdown", "mid", "far_end"]
SEG_STATUS = ["CLEAR", "BLOCKED", "UNKNOWN"]
LANDING = ["open", "closed", "unknown"]

# action ids (13 section 5.2)
KEEP, SPD170, SPD220, SPD250, VECTOR, HOLD, DIRECT, CLEAR, GOAROUND, DIVERT = range(10)
ACTION_NAMES = ["keep", "speed_170", "speed_220", "speed_250", "vector", "hold", "direct",
                "cleared_to_land", "go_around", "divert"]


@dataclass
class FlightSpec:
    """One flight of a scenario. Times are seconds from the episode start.
    `actual_arrival_s` is simulator truth only."""
    flight_id: str
    weight_class: str = "M"
    actual_arrival_s: float = 0.0
    scheduled_s: float = 0.0
    eta_s: float = 0.0
    eta_p10_s: float = 0.0
    eta_p90_s: float = 0.0
    entry_bearing_deg: float = 0.0
    entry_fuel_min: float = 75.0
    fuel_state: str = "normal"          # normal | low_fuel
    spawn_s: Optional[float] = None     # back-solved by scenario.finalize()
    csv_low_fuel: bool = False


@dataclass
class Complication:
    type: str                            # engine_out | fire | medical | hydraulic | nordo
    flight_id: str
    at: dict = field(default_factory=dict)   # {"t_s":..} | {"entry":True} | {"flight_id","nm"} | {"flight_id","eta_s"}
    params: dict = field(default_factory=dict)


@dataclass
class Closure:
    kind: str                            # block | unknown
    at: dict = field(default_factory=dict)
    duration_s: float = 120.0
    segment: str = "touchdown"
    cls: str = "debris"
    late: bool = False
    generated: bool = False              # generated closures can be dropped after a guard delay
    name: str = ""


@dataclass
class Scenario:
    name: str = "generated"
    seed: int = 0
    camera_seed: int = 0
    reduced_ops_permitted: bool = False
    altn_open: bool = True
    flights: list = field(default_factory=list)
    complications: list = field(default_factory=list)
    closures: list = field(default_factory=list)
    forced_slow_vacate: list = field(default_factory=list)
    forced_pilot_go_around: list = field(default_factory=list)
    stage: int = 3
    airport: str = ""
    day: str = ""
    info: dict = field(default_factory=dict)
    modified_truth: bool = False
    rates: dict = field(default_factory=dict)   # slow_vacate_p, pilot_ga_p
    cv_source: str = ""


@dataclass
class AircraftObs:
    flight_id: str
    weight_class: str
    phase: str
    x_nm: float
    y_nm: float
    alt_ft: float
    speed_kt: float
    target_speed_kt: float
    dist_thr_nm: float
    dist_faf_nm: float
    eta_now_s: float
    earliest_s: float
    fuel_min: float
    fuel_to_threshold_min: float
    margin_min: float
    fuel_state: str                      # normal | low_fuel | fuel_mayday
    entered_low_fuel: bool
    complication: str                    # none | engine_out | fire | medical | hydraulic | nordo
    deadline_left_s: float               # 0 when no deadline
    cleared: bool
    hold_active: bool
    vector_active: bool
    in_go_around: bool
    past_faf: bool
    trip_min: float
    trip_fuel_min: float
    max_speed_kt: float
    holds_flown: int
    go_arounds: int
    time_since_instr_s: float
    divert_allowed: bool = False         # filled by the engine from M3
    eta_by_speed: tuple = (0.0, 0.0, 0.0)  # what-if eta_now if the target speed were 170 / 220 / 250 (physics the controller knows)


@dataclass
class Observation:
    t: float
    aircraft: list                       # AircraftObs sorted by eta_now_s
    seg_status: dict                     # segment -> CLEAR | BLOCKED | UNKNOWN
    landing_status: str                  # open | closed | unknown
    est_block_left_s: float
    on_runway: bool
    occupancy_left_s: float
    reduced_ops_permitted: bool
    altn_open: bool
    free_hold_slots: int
    outside: list                        # up to 3 of (eta_rel_s, band_s) for flights not yet in the scene
    n_remaining: int                     # flights not yet resolved (in scene + outside)
    last_td_ago_s: float = 9999.0        # seconds since the last touchdown (surface radar); 9999 = none yet
    last_td_class: str = "M"
    wake_s: float = 120.0
    wake_m_behind_h_s: float = 150.0


@dataclass
class Instruction:
    time: float
    flight_id: str
    action: str
    params: dict
    text: str
    rationale: str
    target_slot: float
    status: str = "issued"
    fallback: bool = False
