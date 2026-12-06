"""Which complications each curriculum stage switches on (13 section 6, 2.1)."""

STAGES = {
    0: dict(csv_low=False, extra_low=False, slow_vacate=False, pilot_ga=False,
            blocks=False, unknown=False, emergencies=False, nordo=False, altn=False),
    1: dict(csv_low=True, extra_low=True, slow_vacate=True, pilot_ga=True,
            blocks=False, unknown=False, emergencies=False, nordo=False, altn=False),
    2: dict(csv_low=True, extra_low=True, slow_vacate=True, pilot_ga=True,
            blocks=True, unknown=True, emergencies=False, nordo=False, altn=False),
    3: dict(csv_low=True, extra_low=True, slow_vacate=True, pilot_ga=True,
            blocks=True, unknown=True, emergencies=True, nordo=True, altn=True),
}


def stage_settings(stage):
    return STAGES[max(0, min(3, int(stage)))]
