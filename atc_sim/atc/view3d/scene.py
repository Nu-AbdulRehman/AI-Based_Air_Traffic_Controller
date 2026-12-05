"""Run folder -> Plotly figure with frames (10 section 1). Reads only the run folder."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from . import meshes as M

FADE_S = 30.0
GROUND_RGB = np.array([120, 120, 120], dtype=float)


def _blend(rgb, k):
    return (np.array(rgb, dtype=float) * (1 - k) + GROUND_RGB * k).round().astype(int).tolist()


def _tag(row):
    if row.phase == "crashed" or row.outcome == "crash":
        return "CRASH"
    tags = []
    if row.emergency == "nordo":
        tags.append("NORDO")
    if row.fuel_state == "fuel_mayday" or row.emergency in ("engine_out", "fire"):
        tags.append("MAYDAY")
    elif row.emergency in ("medical", "hydraulic"):
        tags.append("PAN")
    elif row.fuel_state == "low_fuel":
        tags.append("MIN FUEL")
    return " ".join(tags)


def _runway_status(events, t, reduced):
    """Per-segment status for the drawing, from the simulator's truth (block / unknown windows)."""
    st = ["clear"] * 4
    for _, e in events.iterrows():
        pass
    return st


def load_run(run_dir):
    run_dir = Path(run_dir)
    traj = pd.read_parquet(run_dir / "trajectories.parquet")
    ev = pd.read_csv(run_dir / "events.csv")
    ins = pd.read_csv(run_dir / "instructions.csv") if (run_dir / "instructions.csv").exists() else pd.DataFrame()
    with open(run_dir / "config.json") as f:
        cfg = json.load(f)
    return traj, ev, ins, cfg


def block_windows(ev):
    """List of (segment index, t0, t1, kind) from BLOCK_START / BLOCK_END / UNKNOWN events."""
    out = []
    names = M.SEG_NAMES
    open_blocks = {}
    for _, e in ev.iterrows():
        d = json.loads(e["data"]) if isinstance(e["data"], str) else {}
        if e["type"] == "BLOCK_START":
            open_blocks.setdefault(d["segment"], []).append(e["t"])
        elif e["type"] == "BLOCK_END":
            lst = open_blocks.get(d["segment"], [])
            if lst:
                out.append((names.index(d["segment"]), lst.pop(0), e["t"], "block"))
        elif e["type"] == "UNKNOWN_START":
            out.append((-1, e["t"], d.get("end", e["t"] + 60), "unknown"))
    for seg, lst in open_blocks.items():
        for t0 in lst:
            out.append((names.index(seg), t0, 1e9, "block"))
    return out


def build_figure(run_dir, highlight=None, frame_s=10, max_frames=700, height=640):
    traj, ev, ins, cfg = load_run(run_dir)
    t_min, t_max = float(traj.t.min()), float(traj.t.max())
    step = max(frame_s, (t_max - t_min) / max_frames)
    times = np.arange(t_min, t_max + step, step)
    res_t = {}
    for _, e in ev.iterrows():
        if e["type"] in ("TOUCHDOWN", "DIVERT", "FUEL_EXHAUSTED", "FIRE_LOSS", "COLLISION", "OBSTRUCTION_LANDING"):
            res_t.setdefault(e["flight_id"], (e["t"], e["type"]))
    wins = block_windows(ev)
    by_flight = {fid: g.sort_values("t").reset_index(drop=True) for fid, g in traj.groupby("flight_id")}
    ins_by = {fid: g.sort_values("time") for fid, g in ins.groupby("flight_id")} if len(ins) else {}

    gv, gf = M.ground_quad()
    rv, rf = M.runway_quads()
    base = [
        go.Mesh3d(x=gv[:, 0], y=gv[:, 1], z=gv[:, 2], i=gf[:, 0], j=gf[:, 1], k=gf[:, 2], color=M.GROUND, flatshading=True, hoverinfo="skip", showscale=False),
        go.Mesh3d(x=rv[:, 0], y=rv[:, 1], z=rv[:, 2] + 0.01, i=rf[:, 0], j=rf[:, 1], k=rf[:, 2], vertexcolor=[[225, 225, 225]] * len(rv),
                  flatshading=True, hoverinfo="skip", name="runway"),
        go.Scatter3d(x=[-45, 0], y=[0, 0], z=[0, 0], mode="lines", line=dict(color="rgb(70,70,70)", width=2), hoverinfo="skip", name="centreline"),
        go.Scatter3d(x=[-9.43, 0], y=[0, 0], z=[3000 / M.FT_PER_NM * M.Z_EXAGGERATION, 0], mode="lines", line=dict(color="rgb(60,60,60)", width=3, dash="dot"),
                     hoverinfo="skip", name="glide slope"),
    ]
    # route lines of the flights
    fl = cfg.get("_run", {}).get("flights", [])
    for f in fl:
        th = np.radians(f["entry_bearing_deg"])
        ex, ey = -40 * np.cos(th), 40 * np.sin(th)
        base.append(go.Scatter3d(x=[ex, -9.43], y=[ey, 0], z=[3000 / M.FT_PER_NM * M.Z_EXAGGERATION] * 2, mode="lines",
                                 line=dict(color="rgb(95,95,95)", width=1), hoverinfo="skip", showlegend=False))

    def frame_data(t):
        verts, faces, cols, lx, ly, lz, ltxt, hover = [], [], [], [], [], [], [], []
        hud = ""
        for fid, g in by_flight.items():
            idx = g.t.searchsorted(t, side="right") - 1
            if idx < 0:
                continue
            r = g.iloc[idx]
            rt = res_t.get(fid)
            k_fade = 0.0
            if rt is not None and t >= rt[0]:
                if rt[1] == "DIVERT":
                    k_fade = min(1.0, (t - rt[0]) / FADE_S)
                elif rt[1] == "TOUCHDOWN":
                    k_fade = min(1.0, (t - rt[0]) / FADE_S)
                else:
                    k_fade = 0.0 if t - rt[0] < 120 else 1.0
                if k_fade >= 1.0:
                    continue
            if t - r.t > 30 and rt is None and idx == len(g) - 1:
                continue
            if idx + 1 < len(g):
                nx = g.iloc[idx + 1]
                dx, dy = nx.x_nm - r.x_nm, nx.y_nm - r.y_nm
            elif idx > 0:
                pv = g.iloc[idx - 1]
                dx, dy = r.x_nm - pv.x_nm, r.y_nm - pv.y_nm
            else:
                dx, dy = -r.x_nm, -r.y_nm
            head = np.arctan2(dy, dx) if (abs(dx) + abs(dy)) > 1e-9 else np.arctan2(-r.y_nm, -r.x_nm)
            pitch = -0.05 if r.alt_ft < 3000 and r.alt_ft > 10 else 0.0
            v = M.aircraft_vertices(r.x_nm, r.y_nm, r.alt_ft, head, pitch)
            if rt is not None and rt[1] in ("COLLISION", "OBSTRUCTION_LANDING", "FUEL_EXHAUSTED", "FIRE_LOSS") and t >= rt[0]:
                col = [220, 30, 30]
            elif rt is not None and rt[1] == "TOUCHDOWN" and t >= rt[0]:
                col = _blend([40, 170, 60], k_fade)
            elif rt is not None and rt[1] == "DIVERT" and t >= rt[0]:
                col = _blend([150, 150, 150], k_fade)
            elif r.outcome == "crash":
                col = [220, 30, 30]
            else:
                shade = 245 if fid == highlight else 205
                col = [shade, shade, shade]
            b = len(verts) * 10
            verts.append(v)
            faces.append(M.AC_FACES + b)
            cols += [col] * 10
            tag = _tag(r)
            lx.append(r.x_nm); ly.append(r.y_nm); lz.append(v[:, 2].max() + 0.5)
            ltxt.append(f"{fid}{' ' + tag if tag else ''}")
            hover.append(f"{fid}<br>{r.phase}<br>fuel {r.fuel_min:.1f} min<br>{r.speed_kt:.0f} kt, {r.alt_ft:.0f} ft")
            if fid == highlight:
                last = ""
                if fid in ins_by:
                    ii = ins_by[fid][ins_by[fid].time <= t].tail(3)
                    last = "<br>".join(f"{int(x.time)} s: {x.text}" for x in ii.itertuples())
                hud = (f"<b>{fid}</b> {tag}<br>phase: {r.phase}<br>fuel {r.fuel_min:.1f} min · speed {r.speed_kt:.0f} kt<br>"
                       f"x {r.x_nm:.1f} y {r.y_nm:.1f} NM · alt {r.alt_ft:.0f} ft<br>emergency: {r.emergency} · fuel state: {r.fuel_state}<br>{last}")
        if verts:
            V = np.vstack(verts)
            Fc = np.vstack(faces)
            ac = go.Mesh3d(x=V[:, 0], y=V[:, 1], z=V[:, 2], i=Fc[:, 0], j=Fc[:, 1], k=Fc[:, 2], vertexcolor=cols, flatshading=True, hoverinfo="skip", name="aircraft")
        else:
            ac = go.Mesh3d(x=[0], y=[0], z=[-5], i=[0], j=[0], k=[0], hoverinfo="skip", name="aircraft")
        lab = go.Scatter3d(x=lx, y=ly, z=lz, mode="text", text=ltxt, textfont=dict(color="rgb(30,30,30)", size=10), hovertext=hover, hoverinfo="text", name="labels")
        # runway segment colours
        rc = []
        for si in range(4):
            c = [225, 225, 225]
            for (s, t0, t1, kind) in wins:
                if t0 <= t < t1:
                    if kind == "block" and s == si:
                        c = [20, 20, 20]
                    elif kind == "unknown" and c == [225, 225, 225]:
                        c = [150, 150, 150]
            rc += [c] * 4
        rw = go.Mesh3d(x=rv[:, 0], y=rv[:, 1], z=rv[:, 2] + 0.01, i=rf[:, 0], j=rf[:, 1], k=rf[:, 2], vertexcolor=rc, flatshading=True, hoverinfo="skip", name="runway")
        ann = [dict(text=hud or "select a flight in the HUD box", x=0.01, y=0.99, xref="paper", yref="paper", showarrow=False, align="left",
                    bgcolor="rgba(235,235,235,0.9)", font=dict(size=11, color="black"), bordercolor="gray")]
        ann.append(dict(text=f"t = {int(t // 60)}:{int(t % 60):02d}", x=0.99, y=0.99, xref="paper", yref="paper", showarrow=False, xanchor="right",
                        font=dict(size=14)))
        return [rw, ac, lab], ann

    n_static = len(base)
    first, ann0 = frame_data(times[0])
    fig = go.Figure(data=base + first[1:])
    frames = []
    for t in times:
        data, ann = frame_data(t)
        frames.append(go.Frame(data=data, traces=[1, n_static, n_static + 1], name=str(int(t)), layout=dict(annotations=ann)))
    # (trace 1 = runway quads, n_static = aircraft, n_static + 1 = labels)
    fig.frames = frames
    speeds = [1, 2, 5, 10, 30]
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgb(235,235,235)", showlegend=False, annotations=ann0,
        scene=dict(xaxis=dict(range=[-45, 45], title="x (NM)", backgroundcolor="rgb(200,200,200)", showgrid=False, color="gray"),
                   yaxis=dict(range=[-45, 45], title="y (NM)", backgroundcolor="rgb(200,200,200)", showgrid=False, color="gray"),
                   zaxis=dict(range=[-0.5, 4.5], title="altitude (5x exaggerated)", backgroundcolor="rgb(200,200,200)", showgrid=False, color="gray"),
                   aspectmode="manual", aspectratio=dict(x=2, y=2, z=0.35), camera=dict(eye=dict(x=-1.1, y=-1.3, z=0.7))),
        updatemenus=[
            dict(type="buttons", direction="left", x=0.0, y=-0.02, pad=dict(t=0, r=6), buttons=[
                dict(label="▶ play", method="animate", args=[None, dict(frame=dict(duration=int(step * 1000 / 1), redraw=True), fromcurrent=True, transition=dict(duration=0))]),
                dict(label="⏸ pause", method="animate", args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate", transition=dict(duration=0))])]),
            dict(type="buttons", direction="left", x=0.30, y=-0.02, pad=dict(t=0, r=6), buttons=[
                dict(label=f"{s}x", method="animate", args=[None, dict(frame=dict(duration=max(20, int(step * 1000 / s)), redraw=True), fromcurrent=True, transition=dict(duration=0))])
                for s in speeds])],
        sliders=[dict(active=0, x=0.0, y=0, len=1.0, pad=dict(t=30, b=0), currentvalue=dict(prefix="sim time (s): "),
                      steps=[dict(method="animate", label=str(int(t)), args=[[str(int(t))], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))]) for t in times])])
    return fig
