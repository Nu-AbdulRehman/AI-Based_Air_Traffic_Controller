"""Live stats of a running episode for the Streamlit "Live Demo" (read about once a second).

Episode.step calls write() at most once a second of wall time and once at the end, so a finished run folder keeps
the final state too. Files in the run folder:
- live.json: sim time, the flights seen so far (predicted ETA, real arrival once it has happened), the RL curves
  (cumulative return, crashes and serious incidents per 100 flights so far) and the newest camera frame's answers
- live_cam.png: the newest live camera frame, the 4 runway views side by side (cv_source godot_cnn_live only)
"""
import bisect
import json
import os
import time
from pathlib import Path

import numpy as np

from .contracts import SEGMENTS
from .sim import events as E

MAX_POINTS = 600


def _replace(path, write):
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    for _ in range(20):                          # Windows: the reader may hold the file for a moment
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.02)


def write(ep, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    eng, t = ep.engine, float(ep.engine.t)
    fl = sorted(eng.sc.flights, key=lambda f: f.spawn_s)
    flights = [dict(id=f.flight_id, spawn_s=f.spawn_s, eta_s=f.eta_s, p10_s=getattr(f, "eta_p10_s", None),
                    p90_s=getattr(f, "eta_p90_s", None),
                    actual_s=f.actual_arrival_s if f.actual_arrival_s is not None and (f.actual_arrival_s <= t or ep.done) else None)
               for f in fl if f.spawn_s <= t or ep.done]
    spawn = [f.spawn_s for f in fl]
    crash = sorted(e.t for e in eng.events if e.type in E.CRASH_EVENTS)
    inc = sorted(e.t for e in eng.events if e.type in E.INCIDENT_EVENTS)

    def per100(times, x):
        n = bisect.bisect_right(spawn, x)
        return 100.0 * bisect.bisect_right(times, x) / n if n else 0.0

    rows = ep.term_rows
    ret = np.cumsum([r["reward"] for r in rows]) if rows else []
    idx = list(range(0, len(rows), max(1, len(rows) // MAX_POINTS)))
    if rows and idx[-1] != len(rows) - 1:
        idx.append(len(rows) - 1)
    rl = [[rows[i]["t"], float(ret[i]), per100(crash, rows[i]["t"]), per100(inc, rows[i]["t"])] for i in idx]
    cam = None
    last = getattr(eng.cv, "last", None)
    if last is not None:
        ct, imgs, truth, preds, tod, wx = last
        if getattr(ep, "_cam_t", None) != ct:
            from PIL import Image
            _replace(folder / "live_cam.png", lambda p: Image.fromarray(np.concatenate(list(imgs), axis=1)).save(p, format="PNG"))
            ep._cam_t = ct
        cam = dict(t=ct, segments=list(SEGMENTS), truth=list(truth), pred=[c for c, _ in preds], conf=[round(p, 3) for _, p in preds],
                   time_of_day=tod, weather=wx)
    state = dict(t=t, done=ep.done, policy=ep.policy.name, n_flights=len(fl), flights=flights, rl=rl, cam=cam,
                 cv_source=eng.cfg["cv"]["cv_source"])
    _replace(folder / "live.json", lambda p: p.write_text(json.dumps(state, default=float)))
