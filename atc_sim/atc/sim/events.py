"""Event bus (13 section 4). The engine appends; reward, metrics, log and replay read."""
from dataclasses import dataclass, field

SPAWN = "SPAWN"
EMERGENCY_ONSET = "EMERGENCY_ONSET"
FUEL_MAYDAY = "FUEL_MAYDAY"
INSTRUCTION = "INSTRUCTION"
GO_AROUND = "GO_AROUND"
TOUCHDOWN = "TOUCHDOWN"
DIVERT = "DIVERT"
COLLISION = "COLLISION"
OBSTRUCTION_LANDING = "OBSTRUCTION_LANDING"
FUEL_EXHAUSTED = "FUEL_EXHAUSTED"
FIRE_LOSS = "FIRE_LOSS"
WAKE_LOSS = "WAKE_LOSS"
FINAL_SPACING_LOSS = "FINAL_SPACING_LOSS"
MEDICAL_LATE = "MEDICAL_LATE"
BLOCK_START = "BLOCK_START"
BLOCK_CONFIRMED = "BLOCK_CONFIRMED"
BLOCK_END = "BLOCK_END"
UNKNOWN_START = "UNKNOWN_START"
UNKNOWN_END = "UNKNOWN_END"
RULE_VIOLATION = "RULE_VIOLATION"
DROPPED = "DROPPED"          # an onset or closure dropped by the rules (logged)

CRASH_EVENTS = {COLLISION, OBSTRUCTION_LANDING, FUEL_EXHAUSTED, FIRE_LOSS}
INCIDENT_EVENTS = {WAKE_LOSS, FINAL_SPACING_LOSS, MEDICAL_LATE}
RESOLVING = {TOUCHDOWN, DIVERT, FUEL_EXHAUSTED, FIRE_LOSS}


@dataclass(slots=True)
class Event:
    t: float
    type: str
    flight_id: str = None
    data: dict = field(default_factory=dict)

    def __repr__(self):
        return f"Event({self.t:.1f}, {self.type}, {self.flight_id}, {self.data})"
