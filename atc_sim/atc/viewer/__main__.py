"""Desktop 3D simulator (14_build_desktop_sim.md).

  python -m atc.viewer                                     live run: random scenario seed 950001, trained PPO controller
  python -m atc.viewer --policy fixed_path                 same traffic, no controller (planes fly their planned route)
  python -m atc.viewer --scenario s03_touchdown_blocked    live run of a hand-written scenario
  python -m atc.viewer --replay runs/demo_rb               replay a finished run folder
  python -m atc.viewer --godot [--replay RUN]              same, drawn in the realistic Godot renderer (atc_godot)
  python -m atc.viewer --train                             train PPO from scratch in the background and watch it learn
  python -m atc.viewer --watch-training runs/train_live_X/live   watch a training started with atc.rl.train --live

A live run keeps going until the window is closed: each finished episode is saved (runs/viewer_<date>_<time>/ep001, ...)
and the next starts (random traffic: next seed; a scenario: again). --once stops after one episode. The Streamlit
dashboard reads each episode folder like any other run. Keys: space play / pause, 1-5 speed, left / right 30 s
(replay), Esc clear the selection.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from ..controllers import UI_POLICIES  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def parse(argv=None):
    ap = argparse.ArgumentParser(prog="python -m atc.viewer", description=__doc__.split("\n")[1])
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--replay", metavar="RUN_DIR", help="replay a finished run folder instead of simulating")
    src.add_argument("--scenario", help="hand-written scenario name from config/scenarios (e.g. s03_touchdown_blocked)")
    src.add_argument("--train", action="store_true", help="start PPO training from scratch in the background and watch it learn")
    src.add_argument("--watch-training", metavar="LIVE_DIR", help="watch a training run that writes snapshots to LIVE_DIR (atc.rl.train --live)")
    ap.add_argument("--seed", type=int, default=950001, help="random scenario seed (default 950001)")
    ap.add_argument("--policy", default="ppo", choices=UI_POLICIES,
                    help="ppo: trained AI controller (default). fixed_path: no controller, planned route only")
    ap.add_argument("--airport"), ap.add_argument("--day", type=int), ap.add_argument("--start-h", type=float)
    ap.add_argument("--n", type=int, help="number of flights"), ap.add_argument("--density", type=float, help="flights per hour")
    ap.add_argument("--setup", metavar="JSON", help="full run settings as the Streamlit Run tab builds them (overrides the above)")
    ap.add_argument("--out", help="run folder to write (live runs; default runs/viewer_<time>)")
    ap.add_argument("--no-save", action="store_true", help="do not write a run folder")
    ap.add_argument("--once", action="store_true", help="live runs: stop after one episode (default: keep going, next seed / same scenario)")
    ap.add_argument("--speed", type=int, choices=[5, 10, 30, 60, 120], help="playback speed (default 30, or 60 when watching training)")
    ap.add_argument("--train-envs", type=int, default=6, help="--train: parallel training environments (default 6, leaves CPU for the window)")
    ap.add_argument("--train-args", default="", help='--train: extra atc.rl.train arguments, e.g. "--stage 0 --steps 300000"')
    ap.add_argument("--keep-training", action="store_true", help="--train: keep training when the window closes")
    ap.add_argument("--greedy", action="store_true", help="watching training: take each snapshot's most likely action "
                    "instead of sampling actions like training does (trial and error)")
    ap.add_argument("--godot", action="store_true", help="draw in the realistic Godot renderer (atc_godot) instead of the Panda3D window")
    ap.add_argument("--paused", action="store_true", help="start paused")
    ap.add_argument("--size", default="1600x900", help="window size WxH")
    ap.add_argument("--screenshot", metavar="PNG", help="render offscreen, save one image and exit (testing)")
    ap.add_argument("--at", type=float, help="with --screenshot: sim time to show (s)")
    ap.add_argument("--select", help="with --screenshot: flight to select")
    return ap.parse_args(argv)


def wait_for_snapshot(live, proc=None, log=None, timeout=300):
    """Block until the trainer has written its first snapshot (training start-up takes 10-30 s)."""
    t0 = time.time()
    print(f"viewer: waiting for the first training snapshot in {live} ...", flush=True)
    while not (Path(live) / "progress.json").exists():
        if proc is not None and proc.poll() is not None:
            tail = Path(log).read_text()[-1500:] if log and Path(log).exists() else ""
            raise RuntimeError(f"training stopped before its first snapshot (exit {proc.returncode}).\n{tail}")
        if time.time() - t0 > timeout:
            raise RuntimeError(f"no training snapshot in {live} after {timeout} s. Is atc.rl.train running with --live {live}?")
        time.sleep(0.5)


def start_training(a):
    """Start python -m atc.rl.train from scratch in its own process group, writing to runs/train_live_<time>/."""
    import shlex
    import subprocess
    out = ROOT / "runs" / time.strftime("train_live_%Y%m%d_%H%M%S")
    live = out / "live"
    out.mkdir(parents=True, exist_ok=True)
    extra = shlex.split(a.train_args)
    cmd = [sys.executable, "-m", "atc.rl.train", "--out", str(out), "--live", str(live), "--n-envs", str(a.train_envs)]
    if "--stage" not in extra:
        cmd.append("--all-stages")
    cmd += extra
    log = out / "train.log"
    import os
    # low CPU priority (nice 15, inherited by the environment workers): training takes all the CPU the window
    # does not need, so the window keeps its frame rate
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True,
                            preexec_fn=lambda: os.nice(15))
    print(f"viewer: training started (pid {proc.pid}), log {log}", flush=True)
    return proc, out, live, log


def make_source(a):
    from .source import LiveSource, LoopSource, ReplaySource, TrainingSource
    if a.replay:
        return ReplaySource(a.replay)
    if a.train:
        proc, out, live, log = start_training(a)
        try:
            wait_for_snapshot(live, proc, log)
        except BaseException:
            _stop(proc)
            raise
        src = TrainingSource(live, explore=not a.greedy)
        src.proc, src.train_out, src.keep = proc, out, a.keep_training
        return src
    if a.watch_training:
        wait_for_snapshot(a.watch_training)
        return TrainingSource(a.watch_training, explore=not a.greedy)
    if a.setup:
        args = json.loads(a.setup)
    else:
        args = dict(policy=a.policy, mode="scenario" if a.scenario else "random", scenario=a.scenario, seed=a.seed,
                    airport=a.airport, day=a.day, start_h=a.start_h, n=a.n, density=a.density)
    out = None
    if not a.no_save:
        out = Path(a.out) if a.out else ROOT / "runs" / time.strftime("viewer_%Y%m%d_%H%M%S")
    return LiveSource(args, out=out) if (a.once or a.screenshot) else LoopSource(args, out=out)


def _stop(proc):
    import os
    import signal
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)       # the trainer and its environment worker processes
        except ProcessLookupError:
            pass


def main(argv=None):
    a = parse(argv)
    if a.speed is None:
        a.speed = 60 if (a.train or a.watch_training) else 30
    if a.godot:
        from .. import godot_link
        try:
            src = make_source(a)
            return godot_link.run(src, speed=a.speed)
        except (FileNotFoundError, ValueError, RuntimeError) as e:
            print(f"viewer: {e}", file=sys.stderr)
            return 2
        finally:
            if "src" in locals():
                src.close()
    from .app import configure
    w, h = (int(v) for v in a.size.lower().split("x"))
    configure((w, h), offscreen=bool(a.screenshot))
    try:
        src = make_source(a)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"viewer: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    from .app import Viewer
    v = Viewer(src, speed=a.speed, autoplay=not (a.paused or a.screenshot), offscreen=bool(a.screenshot))
    if a.screenshot:
        if a.at is not None:
            if src.live:
                while src.engine.t < a.at and not src.data.finished:
                    src.advance_to(a.at)
            v.t = min(a.at, v.t_avail())
        v.selected = a.select
        try:
            v.screenshot(a.screenshot, frames=4)
        finally:
            src.close()
        print(a.screenshot)
        return 0
    print(f"viewer: {src.data.title}" + (f" -> {src.out}" if getattr(src, "out", None) else ""))
    try:
        v.run()
    finally:                          # Ctrl+C in the terminal: still save the run / stop a training we started
        src.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
