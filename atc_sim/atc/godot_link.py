"""Draw a live run or a replay in the realistic Godot renderer (atc_godot/, Docs/biuld_plan/15_build_godot_sim.md).

    python -m atc.viewer                                  live run (python -m atc.viewer --help for the options)
    python -m atc.viewer --replay runs/<run>              replay a run folder

Python keeps all the ATC logic. It opens a TCP socket on 127.0.0.1, starts Godot with `-- --link=<port>`, and
sends one JSON line per frame (about 30 per second):

    {"t": 4512.0, "clock": "2024-12-15 13:15", "title": "...", "speed": 30,
     "aircraft": [{"id": "DL123", "type": "A320", "x": -1520.0, "y": 85.3, "z": 40.1,
                   "yaw": 1.57, "pitch": 0.05, "bank": 0.0, "gear": true, "phase": "final"}],
     "runway": [{"key": "touchdown:812.0", "segment": "touchdown", "cls": "debris"}],
     "unknown": false}

Godot coordinates: metres, x east, y up, z south, origin at the 27L threshold. The simulator lands towards +x
from x = 0, so a 180 degree turn maps it onto runway 27L (which lands towards the west).
The run folder is written by the source as usual (live runs: when the episode ends or Godot is closed).
"""
import json
import math
import socket
import subprocess
import time
import zlib
from pathlib import Path

from . import ground as G
from .view3d import common as CM

ROOT = Path(__file__).resolve().parents[2]
GODOT = ROOT / "tools" / "godot" / "Godot_v4.7.2-stable_win64.exe"
PROJECT = ROOT / "atc_godot"
NM, FT = 1852.0, 0.3048
FPS = 30.0
TAIL_S = 40.0               # keep drawing this long after the last sample (landing roll, fade)


def aircraft_type(fid, weight):
    """Model for a flight: heavy -> B777; medium -> A320 or E175 (stable per flight id)."""
    if weight == "H":
        return "B777"
    return "E175" if zlib.crc32(fid.encode()) % 3 == 0 else "A320"


def to_world(x_nm, y_nm, alt_ft):
    """Sim frame (x east along the landing direction, y north, NM / ft) -> Godot metres on runway 27L."""
    return -x_nm * NM, max(alt_ft, 0.0) * FT, y_nm * NM


def true_pos(tr, t, st):
    """Undistorted position at time t (FlightState.pos is warped for the overview displays)."""
    if st.rolling:
        tau = min(t - tr.td, CM.VIEW["V0"] / CM.VIEW["DEC"])
        return CM.VIEW["V0"] * tau - 0.5 * CM.VIEW["DEC"] * tau * tau, 0.0, 0.0
    i = st.i
    if i + 1 < len(tr.t) and not tr.J[i] and tr.t[i] <= t:
        u = (t - tr.t[i]) / (tr.t[i + 1] - tr.t[i])
        return (tr.x[i] + (tr.x[i + 1] - tr.x[i]) * u, tr.y[i] + (tr.y[i + 1] - tr.y[i]) * u,
                tr.a[i] + (tr.a[i + 1] - tr.a[i]) * u)
    return tr.x[i], tr.y[i], tr.a[i]


def frame(data, t, clock, speed):
    gr = data.__dict__.setdefault("ground", G.Ground())     # taxiing, take-offs, vehicles (atc/ground.py)
    planes = []
    for fid, tr in data.flights.items():
        if fid in data.td and (data.res.get(fid) or (0, "TOUCHDOWN"))[1] == "TOUCHDOWN":
            p = gr.landed_pose(data, fid, t)                # landed: roll-out, taxi, gate or 27R take-off
            if p is not None:
                x, y, z, yaw, pitch, gear = p
                planes.append(dict(id=fid, type=aircraft_type(fid, tr.weight), x=round(x, 2), y=round(y, 2), z=round(z, 2),
                                   yaw=round(yaw, 4), pitch=round(pitch, 4), bank=0.0, gear=gear,
                                   phase="taxi", crash=False))
                continue
            if t >= data.td[fid]:
                continue
        st = tr.state(t)
        if st is None or st.outcome == "diverted":
            continue
        x, y, a = true_pos(tr, t, st)
        gx, gy, gz = to_world(x, y, a)
        planes.append(dict(id=fid, type=aircraft_type(fid, tr.weight), x=round(gx, 2), y=round(gy, 2), z=round(gz, 2),
                           yaw=round(st.heading + math.pi / 2, 4), pitch=round(st.pitch, 4), bank=round(-st.bank, 4),
                           gear=bool(st.rolling or a < 2500), phase=st.phase, crash=st.outcome == "crash"))
    runway, vehicles, blockers = gr.runway(data, t)           # obstructions arrive and leave (atc/ground.py)
    unknown = any(kind == "unknown" and a <= t < b for s, a, b, kind, cls in data.wins)
    return dict(t=round(t, 2), clock=clock(t), title=data.title, speed=speed, aircraft=planes + blockers, runway=runway,
                vehicles=vehicles, unknown=unknown)


def clock_fn(source):
    """Sim seconds -> local time "YYYY-MM-DD HH:MM". Generated traffic: December 2024 day + window start hour."""
    sc = getattr(source, "scenario", None)
    info = getattr(sc, "info", None) or {}
    if not info and getattr(source.data, "out_dir", None):
        info = json.loads((Path(source.data.out_dir) / "config.json").read_text()).get("_run", {}).get("traffic", {})
    day, h0 = int(info.get("day") or 15), float(info.get("start_h") if info.get("start_h") is not None else 12.0)
    origin = h0 * 3600.0

    def clock(t):
        m = int((origin + t) // 60)
        d, m = day + m // 1440, m % 1440
        return f"2024-12-{min(d, 31):02d} {m // 60:02d}:{m % 60:02d}"
    return clock


def run(source, speed=30, godot=GODOT, start_t=None, godot_args=()):
    """Stream `source` (viewer.source LiveSource / ReplaySource) to a Godot window until it closes.
    start_t: sim time to start from (default: the first sample). godot_args: extra world.gd arguments (testing:
    "--snap=out.png", "--snap-after=20", "--follow=first")."""
    if not Path(godot).exists():
        raise FileNotFoundError(f"Godot not found at {godot}. Install Godot 4.7.2 into tools/godot/ (see atc_godot/README.md).")
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    proc = subprocess.Popen([str(godot), "--path", str(PROJECT), "--", f"--link={port}", *godot_args])
    srv.settimeout(120)                                # Godot builds the terrain and forest first (10-30 s)
    try:
        conn, _ = srv.accept()
    except socket.timeout:
        proc.kill()
        raise RuntimeError("Godot did not connect within 120 s")
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    clock = clock_fn(source)
    data = source.data
    t = float(data.t0 or 0.0) if start_t is None else float(start_t)
    last = time.perf_counter()
    print(f"godot: streaming '{data.title}' at {speed}x on port {port}", flush=True)
    try:
        while proc.poll() is None:
            now = time.perf_counter()
            t_next = t + (now - last) * speed
            last = now
            source.advance_to(t_next)
            if data.finished and hasattr(source, "next_episode") and t_next >= data.t_end + TAIL_S:
                source.next_episode()                   # looping live run: the next episode starts
                data, clock = source.data, clock_fn(source)
                t_next = float(data.t0 or 0.0)
                print(f"godot: next episode '{data.title}'", flush=True)
            if data.finished and not hasattr(source, "next_episode") and t >= data.t_end + TAIL_S:
                break                                   # replay (or --once run) shown to the end: close the window
            if data.finished:
                t_next = min(t_next, data.t_end + TAIL_S)
            elif source.live:
                t_next = min(t_next, data.t_end)        # never run ahead of the simulator
            t = t_next
            conn.sendall((json.dumps(frame(data, t, clock, speed), separators=(",", ":")) + "\n").encode())
            time.sleep(max(0.0, 1.0 / FPS - (time.perf_counter() - now)))
    except (ConnectionError, OSError):
        pass                                           # window closed
    finally:
        conn.close()
        srv.close()
        if proc.poll() is None:
            proc.terminate()
    return 0


def record(run_dir, out_mp4=None, speed=60, fps=30, size=(1280, 720), godot=GODOT):
    """Render a finished run folder to an MP4 video in Godot (the Streamlit replay). Godot's Movie Maker mode draws
    every frame at a fixed frame rate, however long each frame takes, so the video is smooth. The camera chases one
    aircraft after another. Writes <run>/replay.mp4 and returns its path; takes about a minute on the RTX 3050."""
    import tempfile

    import imageio_ffmpeg

    from .viewer.source import ReplaySource
    run_dir = Path(run_dir)
    out_mp4 = Path(out_mp4) if out_mp4 else run_dir / "replay.mp4"
    if not Path(godot).exists():
        raise FileNotFoundError(f"Godot not found at {godot}. Install Godot 4.7.2 into tools/godot/ (see atc_godot/README.md).")
    src = ReplaySource(run_dir)
    data, clock = src.data, clock_fn(src)
    with tempfile.TemporaryDirectory() as tmp:
        frames, avi = Path(tmp) / "frames.jsonl", Path(tmp) / "replay.avi"
        n = int((data.t_end + TAIL_S - data.t0) * fps / speed) + 1
        with open(frames, "w") as f:
            for k in range(n):
                f.write(json.dumps(frame(data, data.t0 + k * speed / fps, clock, speed), separators=(",", ":")) + "\n")
        log = Path(tmp) / "godot.log"
        with open(log, "w") as f:               # a file, not a pipe: Godot must never block on its output
            r = subprocess.run([str(godot), "--path", str(PROJECT), "--resolution", f"{size[0]}x{size[1]}", "--write-movie",
                                avi.as_posix(), "--fixed-fps", str(fps), "--", f"--play={frames.as_posix()}", "--follow="],
                               stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, timeout=1800)
        text = log.read_text(errors="replace")
        start = [int(line.split()[1]) for line in text.splitlines() if line.startswith("PLAY_START")]
        if not avi.exists() or not start:
            raise RuntimeError(f"Godot did not render the replay (exit {r.returncode}):\n{text[-1500:]}")
        # the first frames are the terrain loading: start the video where the replay starts
        r = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-y", "-loglevel", "error", "-ss", f"{start[0] / fps:.3f}",
                            "-i", str(avi), "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", str(out_mp4)], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           timeout=1800)
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg could not encode the replay: {r.stderr[-800:]}")
    return out_mp4
