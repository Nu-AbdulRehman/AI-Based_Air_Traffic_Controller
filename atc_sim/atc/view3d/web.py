"""Run folder -> one self-contained three.js replay page (10 section 1, the three.js renderer).

Reads only the run folder. The page plays in the browser at 60 fps: the simulator's trace samples are
interpolated every frame, so Streamlit never reruns during playback. three.js is inlined from `static/`,
so the page also works offline. Display constants and status rules come from `common.py`, shared with the
desktop viewer (atc/viewer).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as CM
from .scene import load_run

STATIC = Path(__file__).parent / "static"
TRACE_S = 5.0      # the page interpolates; denser traces (the live viewer records 1 s) are thinned to this


def _tags(df):
    return [CM.tag(p, e, f) for p, e, f in zip(df["phase"], df["emergency"], df["fuel_state"])]


def event_rows(ev):
    """events.csv rows as (t, type, flight_id, data dict), in time order."""
    ev = ev.sort_values("t", kind="stable")
    return [(float(e.t), e.type, e.flight_id if isinstance(e.flight_id, str) and e.flight_id else None, CM.as_dict(e.data))
            for e in ev.itertuples()]


def _thin(traj):
    """Keep one sample every TRACE_S seconds, plus each flight's last sample (traj sorted by flight, t)."""
    t = traj["t"].to_numpy()
    if len(t) < 3 or np.median(np.diff(t)[np.diff(t) > 0]) >= TRACE_S - 1e-6:
        return traj
    m = np.mod(t, TRACE_S)
    keep = np.isclose(m, 0) | np.isclose(m, TRACE_S)
    fid = traj["flight_id"].to_numpy()
    keep[np.r_[fid[1:] != fid[:-1], True]] = True
    return traj[keep].reset_index(drop=True)


def build_payload(run_dir):
    traj, ev, ins, cfg = load_run(run_dir)
    traj = traj.sort_values(["flight_id", "t"], kind="stable").reset_index(drop=True)
    traj = _thin(traj)
    traj["tag"] = _tags(traj)
    phases = sorted(traj["phase"].unique().tolist())
    tags = sorted(traj["tag"].unique().tolist())
    ems = sorted(traj["emergency"].unique().tolist())
    fss = sorted(traj["fuel_state"].unique().tolist())
    rows = event_rows(ev)
    res, td = CM.resolutions(rows)
    weights = {f["flight_id"]: f.get("weight", "") for f in cfg.get("_run", {}).get("flights", [])}

    flights = {}
    for fid, g in traj.groupby("flight_id", sort=True):
        flights[fid] = dict(
            t=g["t"].round(1).tolist(), x=g["x_nm"].round(4).tolist(), y=g["y_nm"].round(4).tolist(),
            a=g["alt_ft"].round(0).astype(int).tolist(), s=g["speed_kt"].round(0).astype(int).tolist(),
            f=g["fuel_min"].round(1).tolist(),
            p=g["phase"].map(phases.index).tolist(), g=g["tag"].map(tags.index).tolist(),
            e=g["emergency"].map(ems.index).tolist(), u=g["fuel_state"].map(fss.index).tolist(),
            res=list(res[fid]) if fid in res else None, td=td.get(fid), w=weights.get(fid, ""))

    ticker = [[t, CM.ticker_text(typ, fid, d), CM.ticker_kind(typ), fid or ""] for t, typ, fid, d in rows if typ in CM.TICKER_TYPES]
    instr = []
    if len(ins):
        for r in ins.sort_values("time", kind="stable").itertuples():
            slot = r.target_slot if "target_slot" in ins.columns and pd.notna(r.target_slot) else None
            instr.append([float(r.time), r.flight_id, str(r.text), None if slot is None else float(slot)])

    routes = [[float(f["entry_bearing_deg"])] for f in cfg.get("_run", {}).get("flights", []) if "entry_bearing_deg" in f]
    V = CM.VIEW
    return dict(
        t0=float(traj["t"].min()), t1=float(traj["t"].max()), fade_s=V["FADE_S"],
        view={k: V[k] for k in ("D0", "KC", "ZEX", "RW_W", "PRE", "CRASH_HIDE_S", "NO_RES_HIDE_S", "V0", "DEC", "TRAIL_S")},
        runway=dict(len_nm=CM.RUNWAY_LEN, segs=CM.SEG_NAMES), faf_nm=V["FAF_NM"], faf_ft=V["FAF_FT"],
        phases=phases, tags=tags, ems=ems, fss=fss, flights=flights,
        windows=CM.windows(rows), ticker=ticker, instr=instr, routes=routes)


def build_html(run_dir, autoplay=True, speed=30):
    """The replay page as one HTML string (deterministic for a given run folder)."""
    payload = build_payload(run_dir)
    payload["autoplay"], payload["speed"] = bool(autoplay), speed
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    page = (STATIC / "replay.html").read_text(encoding="utf-8")
    three = (STATIC / "three.min.js").read_text(encoding="utf-8")
    return page.replace("/*__THREE__*/", three, 1).replace("/*__DATA__*/null", data, 1)
