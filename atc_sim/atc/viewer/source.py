"""Where the viewer's data comes from (14 section 3).

Both sources fill the same `RunData`: per-flight tracks (common.FlightTrack), the event list, instructions,
runway windows and the ticker. The renderer only reads RunData, so live and replay look identical.

- LiveSource drives an Episode (the real simulator + controller) from the frame loop. It stays one decision
  step ahead of the view clock and records 1 s samples, so motion is smooth at any speed. Interventions
  (runway block, emergency, low fuel) are applied to the engine and recorded for the run folder.
- ReplaySource reads a finished run folder.
"""
import json
import math
import random
import threading
import time
from pathlib import Path

import pandas as pd

from ..contracts import Closure, Complication, FlightSpec
from ..sim.engine import ClosureState, Onset
from ..view3d import common as CM

LOOKAHEAD_S = 180.0         # live: simulate this far ahead of the view clock (> one 15 s decision step, and > the
                            # 160 s a vehicle may drive before its runway block starts: atc/ground.py LEAD_MAX_S)
MAX_STEPS_PER_FRAME = 12    # live: never spend more than this many decision steps in one frame
WATCH_TYPES = set(CM.END_TYPES) | {"BLOCK_START", "BLOCK_END", "UNKNOWN_START", "UNKNOWN_END"}


class RunData:
    def __init__(self, title=""):
        self.title = title
        self.flights = {}            # fid -> FlightTrack, in order of first appearance
        self.events = []             # (t, type, fid, data)
        self.instr = []              # (t, fid, text, target_slot, rationale)
        self.instr_by = {}
        self.ticker = []             # (t, text, kind, fid)
        self.res, self.td, self.wins = {}, {}, []
        self.weights = {}
        self.t0 = None
        self.t_end = 0.0             # latest sim time with data
        self.finished = False
        self.metrics = None
        self.out_dir = None
        self.lock = threading.Lock()        # live window: held while the simulator adds data and while a frame reads it
        self.sim_lock = threading.RLock()   # held while the engine steps and while a HUD button changes it

    def track(self, fid):
        tr = self.flights.get(fid)
        if tr is None:
            tr = self.flights[fid] = CM.FlightTrack(fid, self.weights.get(fid, ""))
        return tr

    def add_sample(self, t, fid, x, y, alt, spd, fuel, phase, emergency, fuel_state):
        tr = self.track(fid)
        if tr.t and t <= tr.t[-1]:
            return
        tr.append(t, x, y, alt, spd, fuel, phase, emergency, fuel_state)
        if self.t0 is None or t < self.t0:
            self.t0 = t
        self.t_end = max(self.t_end, t)

    def add_events(self, rows):
        changed = False
        for row in rows:
            self.events.append(row)
            t, typ, fid, d = row
            if typ in CM.TICKER_TYPES:
                self.ticker.append((t, CM.ticker_text(typ, fid, d), CM.ticker_kind(typ), fid or ""))
            changed |= typ in WATCH_TYPES
        if changed:
            self.res, self.td = CM.resolutions(self.events)
            self.wins = CM.windows(self.events)
            for fid, tr in self.flights.items():
                tr.res, tr.td = self.res.get(fid), self.td.get(fid)

    def add_instr(self, t, fid, text, slot, rationale=""):
        row = (float(t), fid, text, slot, rationale)
        self.instr.append(row)
        self.instr_by.setdefault(fid, []).append(row)

    def sync_tracks(self):
        for fid, tr in self.flights.items():
            tr.res, tr.td = self.res.get(fid), self.td.get(fid)


# --------------------------------------------------------------------------------------------- replay
class ReplaySource:
    live = False

    def __init__(self, run_dir):
        run_dir = Path(run_dir)
        traj = pd.read_parquet(run_dir / "trajectories.parquet").sort_values(["t", "flight_id"], kind="stable")
        ev = pd.read_csv(run_dir / "events.csv")
        ins = pd.read_csv(run_dir / "instructions.csv") if (run_dir / "instructions.csv").exists() else pd.DataFrame()
        cfg = json.loads((run_dir / "config.json").read_text())
        run = cfg.get("_run", {})
        self.data = d = RunData(title=f"{run.get('scenario') or run_dir.name} · {run.get('policy', '')} (replay)")
        d.weights = {f["flight_id"]: f.get("weight", "") for f in run.get("flights", [])}
        d.modified = bool(run.get("modified_truth"))
        d.routes = [f["entry_bearing_deg"] for f in run.get("flights", []) if "entry_bearing_deg" in f]
        for r in traj.itertuples(index=False):
            d.add_sample(r.t, r.flight_id, r.x_nm, r.y_nm, r.alt_ft, r.speed_kt, r.fuel_min, r.phase, r.emergency, r.fuel_state)
        ev = ev.sort_values("t", kind="stable")
        d.add_events([(float(e.t), e.type, e.flight_id if isinstance(e.flight_id, str) and e.flight_id else None, CM.as_dict(e.data))
                      for e in ev.itertuples()])
        d.sync_tracks()
        if len(ins):
            for r in ins.sort_values("time", kind="stable").itertuples():
                d.add_instr(r.time, r.flight_id, str(r.text), None if pd.isna(r.target_slot) else float(r.target_slot), str(r.rationale))
        mp = run_dir / "metrics.json"
        d.metrics = json.loads(mp.read_text()) if mp.exists() else None
        d.finished = True
        d.out_dir = str(run_dir)

    def advance_to(self, t):
        return

    def close(self):
        return


# ----------------------------------------------------------------------------------------------- live
class LiveSource:
    live = True

    def __init__(self, args, cfg=None, out=None, policy=None):
        from .. import config as config_mod
        from ..controllers import make
        from ..episode import Episode
        from ..rl.env import AtcEnv
        from .setup import build_scenario
        self.cfg = cfg or config_mod.load()
        self.args = args
        sc, mod, _ = build_scenario(args, self.cfg)
        self.scenario = sc
        if args["policy"] == "ppo":
            import torch
            torch.set_num_threads(1)     # one observation per decision: 1 thread is ~3x faster and doesn't fight the renderer
        policy = policy or make(args["policy"], self.cfg)
        env = AtcEnv(self.cfg, stage=3, trace_s=1, rule_masks=getattr(policy, "rule_masks", True))
        self.ep = Episode(env, policy, seed=args.get("seed"), scenario=sc, record=True, live_dir=out)
        self.out = out
        name = args.get("scenario") if args["mode"] == "scenario" else f"seed {args.get('seed')}"
        self.data = d = RunData(title=f"{name} · {args['policy']} (live)")
        d.weights = {f.flight_id: f.weight_class for f in sc.flights}
        d.routes = [f.entry_bearing_deg for f in sc.flights]
        d.modified = mod
        self._n_trace = self._n_events = self._n_instr = 0
        self.step_ms = 0.0
        self._worker, self._want, self._stop = None, None, False
        self.busy_until = {}          # Godot HUD buttons: event kind -> sim time until it is over (cooldown)
        self.created = []             # flights added from the HUD ("Create")
        self.rng = random.Random(args.get("seed"))
        self._ingest()
        if d.t0 is None:              # no trace sample yet: the view clock starts at the engine clock
            d.t0 = d.t_end = float(self.engine.t)

    @property
    def engine(self):
        return self.ep.engine

    def _ingest(self):
        eng, d = self.engine, self.data
        tr = eng.trace
        for row in tr[self._n_trace:]:
            t, fid, x, y, alt, v, fuel, phase, em, fs, _ = row
            d.add_sample(t, fid, x, y, alt, v, fuel, phase, em, fs)
        self._n_trace = len(tr)
        evs = eng.events
        if len(evs) > self._n_events:
            d.add_events([(e.t, e.type, e.flight_id, e.data) for e in evs[self._n_events:] if e.type != "INSTRUCTION"])
            self._n_events = len(evs)
        recs = self.ep.fmt.records
        for r in recs[self._n_instr:]:
            d.add_instr(r.time, r.flight_id, r.text, r.target_slot, r.rationale)
        self._n_instr = len(recs)
        d.sync_tracks()

    def advance_to(self, t_view, wait=True):
        """Simulate until the engine is LOOKAHEAD_S ahead of the view clock (or the episode ends).
        wait=False (the Godot window): return at once and let a worker thread do the simulating, so a slow decision
        step (PPO, the live CNN camera, about 0.4 s) never holds up the frames sent to Godot."""
        if not wait:
            self._want = t_view
            if self._worker is None:
                self._worker = threading.Thread(target=self._work, daemon=True)
                self._worker.start()
            return
        if self.ep.done:
            self._finish()
            return
        steps, c0 = 0, time.perf_counter()
        while not self.ep.done and self.engine.t < t_view + LOOKAHEAD_S and steps < MAX_STEPS_PER_FRAME:
            self.ep.step()
            steps += 1
        if steps:
            self.step_ms = (time.perf_counter() - c0) * 1000.0
            self._ingest()
        if self.ep.done:
            self._finish()

    def _work(self):
        d = self.data
        while not self._stop and not self.ep.done:
            if self.engine.t >= self._want + LOOKAHEAD_S:
                time.sleep(0.01)
                continue
            with d.sim_lock:
                c0 = time.perf_counter()
                self.ep.step()
                self.step_ms = (time.perf_counter() - c0) * 1000.0
            with d.lock:
                self._ingest()
        if self.ep.done and not self._stop:
            with d.lock:
                self._ingest()
            self._finish()

    def _finish(self):
        d = self.data
        if d.finished:
            return
        self._ingest()
        d.finished = True
        d.metrics = self.ep.metrics()
        if self.out:
            d.metrics = self.ep.write(self.out, extra=dict(source="viewer"))
            d.out_dir = str(self.out)

    # ---------------------------------------------------------------- interventions (applied to the engine)
    def _note(self, what, **kw):
        eng = self.engine
        rec = dict(t=round(eng.t, 1), what=what, **kw)
        self.ep.interventions.append(rec)
        self.scenario.modified_truth = True
        self.data.modified = True
        self.data.ticker.append((eng.t, f"Intervention: {what.replace('_', ' ')} {kw.get('flight', kw.get('segment', ''))}".strip(), "warn", kw.get("flight", "")))
        return rec

    def inject_block(self, segment="touchdown", cls="debris", minutes=5.0):
        eng = self.engine
        c = Closure(kind="block", at={"t_s": eng.t}, duration_s=float(minutes) * 60.0, segment=segment, cls=cls, name="viewer")
        eng.closures.append(ClosureState(c))
        return self._note("runway_block", segment=segment, cls=cls, minutes=float(minutes))

    def inject_unknown(self, minutes=3.0):
        eng = self.engine
        c = Closure(kind="unknown", at={"t_s": eng.t}, duration_s=float(minutes) * 60.0, name="viewer")
        eng.closures.append(ClosureState(c))
        return self._note("camera_unknown", minutes=float(minutes))

    def inject_emergency(self, fid, typ):
        """typ: engine_out | fire | medical | hydraulic | nordo | low_fuel"""
        eng = self.engine
        ac = eng.by_id.get(fid)
        if ac is None or ac.resolved:
            return None
        if typ == "low_fuel":
            ac.fuel = min(ac.fuel, 22.0)
            if ac.fuel_state == "normal":
                ac.fuel_state = "low_fuel"
                ac.entered_low = True
            eng.mark_dirty(ac)
        else:
            o = Onset(Complication(typ, fid, {"t_s": eng.t}))
            eng.onsets.append(o)
            eng.onsets_by_fid.setdefault(fid, []).append(o)
        return self._note(typ, flight=fid)

    def airborne_ids(self):
        return [ac.fid for ac in self.engine.airborne if not ac.resolved]

    # ---------------------------------------------------------------- Godot HUD buttons
    EVENT_MIN = {"vehicle": 2.0, "debris": 5.0}

    def inject_event(self, kind, t_view):
        """HUD "Vehicle" / "Debris": a ground vehicle crossing, or debris, on a random runway segment."""
        if self.busy(t_view).get(kind):
            return None
        mins = self.EVENT_MIN[kind]
        rec = self.inject_block(self.rng.choice(CM.SEG_NAMES), "ground_vehicle" if kind == "vehicle" else "debris", mins)
        self.busy_until[kind] = self.engine.t + mins * 60.0 + 160.0       # + the drive off / clean-up (atc/ground.py)
        return rec

    def create_flight(self, weight="M", bearing=90.0, fuel=60.0, emergency=None):
        """HUD "Create": a new arrival that enters now at the given bearing, with the given entry fuel and, optionally,
        an emergency from entry. Its real arrival is its no-instruction arrival."""
        from ..sim import aircraft as A
        eng = self.engine
        fid = f"USR{len(self.created) + 1}"
        weight = weight if weight in ("M", "H") else "M"
        bearing = float(bearing) % 360.0
        t1, t2 = A.nominal_times(weight, bearing)
        tick = float(self.cfg["sim"]["tick_s"])
        spawn = math.ceil(eng.t / tick) * tick + tick
        arr = spawn + t1 + t2
        low = emergency == "low_fuel"
        spec = FlightSpec(fid, weight, actual_arrival_s=arr, scheduled_s=arr, eta_s=arr, eta_p10_s=arr - 120.0,
                          eta_p90_s=arr + 120.0, entry_bearing_deg=bearing, entry_fuel_min=min(float(fuel), 22.0) if low else float(fuel),
                          fuel_state="low_fuel" if low else "normal", spawn_s=spawn)
        eng.sc.flights.append(spec)
        eng.spec_by_id[fid] = spec
        eng.n_flights += 1
        eng.pending.append(spec)
        eng.pending.sort(key=lambda f: f.spawn_s)
        if emergency and not low:
            o = Onset(Complication(emergency, fid, {"entry": True}))
            eng.onsets.append(o)
            eng.onsets_by_fid.setdefault(fid, []).append(o)
        self.data.weights[fid] = weight
        self.created.append(fid)
        return self._note("create_flight", flight=fid, weight=weight, bearing=round(bearing), fuel=float(fuel),
                          emergency=emergency or "")

    def update_flight(self, fid, t_view, fuel=None, emergency=None):
        """HUD "Update": set an airborne flight's fuel (minutes left) and / or give it an emergency."""
        ac = self.engine.by_id.get(fid)
        if ac is None or ac.resolved:
            return None
        if fuel is not None:
            ac.fuel = max(1.0, float(fuel))
            self.engine.mark_dirty(ac)
            self._note("set_fuel", flight=fid, fuel=float(fuel))
        if emergency:
            self.inject_emergency(fid, emergency)
        self.busy_until["update"] = t_view + 60.0
        return fid

    def busy(self, t_view):
        """Cooldowns at view time t_view: an event of the same kind is still going on."""
        d = self.data
        out = {k: t_view < self.busy_until.get(k, -1.0) for k in ("vehicle", "debris", "update")}
        out["create"] = any(f not in d.res or d.res[f][0] > t_view for f in self.created)
        return out

    def close(self):
        """Window closed: run the rest of the episode headless and write the run folder."""
        if self._worker is not None:
            self._stop = True
            self._worker.join()
        if not self.data.finished:
            self.ep.run()
            self._finish()


class LoopSource:
    """A live run that never ends: when an episode is over it is saved (out/ep001, ep002, ...) and the next one starts.
    Random traffic moves to the next seed; a hand-written scenario plays again. Everything else goes to the episode."""
    live = True

    def __init__(self, args, out=None):
        self.args, self.out, self.episode_no, self.inner = dict(args), out, 0, None
        self.next_episode()

    def next_episode(self):
        if self.inner is not None:
            self.inner.close()
            if self.args.get("mode") != "scenario" and self.args.get("seed") is not None:
                self.args["seed"] += 1
        self.episode_no += 1
        out = Path(self.out) / f"ep{self.episode_no:03d}" if self.out else None
        self.inner = LiveSource(self.args, getattr(self.inner, "cfg", None), out=out)
        self.inner.data.title += f" · episode {self.episode_no}"
        self.data = self.inner.data

    def __getattr__(self, name):          # engine, advance_to, inject_*, airborne_ids, scenario ...
        return getattr(self.__dict__["inner"], name)

    def close(self):
        self.inner.close()


# ------------------------------------------------------------------------------------ watch training
class TrainingSource:
    """Watches PPO learn: training runs in another process (python -m atc.rl.train --live DIR) and publishes a
    snapshot of the network after every rollout. This source flies one episode at a time with the newest
    snapshot, then starts the next episode (new seed, the curriculum stage training is on) with whatever
    snapshot is newest by then. Nothing is saved: these are demonstration episodes, not evaluation runs."""
    live = True
    SEED0 = 990001            # outside the training (1-99,999), validation (900,001+) and test (950,001+) seeds

    def __init__(self, live_dir, cfg=None, seed0=None, explore=True):
        """explore=True: sample each action from the network's probabilities, exactly as training episodes do
        (trial and error). explore=False: always take the most likely action (what the snapshot has learned)."""
        from .. import config as config_mod
        self.explore = explore
        self.dir = Path(live_dir)
        self.cfg = cfg or config_mod.load()
        self.seed = seed0 or self.SEED0
        self.policy, self.pol_snapshot = None, None
        self.progress, self._poll_t = {}, 0.0
        self.episode_no = 0
        self.inner = None
        self.out = None
        self.next_episode()

    def read_progress(self, force=False):
        now = time.time()
        if force or now - self._poll_t > 1.0:
            self._poll_t = now
            try:
                self.progress = json.loads((self.dir / "progress.json").read_text())
            except (OSError, ValueError):
                pass                      # file being replaced right now: keep the last good copy
        return self.progress

    def _load_policy(self, snap):
        from ..controllers.ppo_policy import PPOPolicy
        for _ in range(5):                # the trainer replaces the files atomically, but retry a busy moment
            try:
                self.policy = PPOPolicy(self.cfg, model_dir=self.dir, deterministic=not self.explore)
                self.pol_snapshot = snap
                return
            except Exception:
                time.sleep(0.2)

    def next_episode(self):
        p = self.read_progress(force=True)
        snap = dict(n=p.get("snapshot", 0), step=p.get("step", 0), stage=p.get("stage", 0))
        if self.policy is None or snap["n"] != (self.pol_snapshot or {}).get("n"):
            self._load_policy(snap)
        self.episode_no += 1
        args = dict(policy="ppo", mode="random", seed=self.seed, stage=snap["stage"])
        self.seed += 1
        self.inner = LiveSource(args, self.cfg, policy=self.policy)
        s = self.pol_snapshot
        self.inner.data.title = f"watching training · episode {self.episode_no} · snapshot #{s['n']} (step {s['step']:,}) · stage {s['stage']}"
        self.data = self.inner.data

    @property
    def engine(self):
        return self.inner.engine

    def advance_to(self, t, wait=True):
        self.inner.advance_to(t, wait)

    def inject_block(self, *a, **k):
        return self.inner.inject_block(*a, **k)

    def inject_unknown(self, *a, **k):
        return self.inner.inject_unknown(*a, **k)

    def inject_emergency(self, *a, **k):
        return self.inner.inject_emergency(*a, **k)

    def airborne_ids(self):
        return self.inner.airborne_ids()

    def close(self):
        """Window closed. Demonstration episodes are not saved; a training started by the viewer (--train) is
        stopped unless --keep-training was given. Its snapshots and checkpoints stay in its runs/ folder."""
        proc = getattr(self, "proc", None)
        if proc is None or proc.poll() is not None:
            return
        out = getattr(self, "train_out", self.dir)
        if getattr(self, "keep", False):
            print(f"viewer: training keeps running (pid {proc.pid}); watch it again with: "
                  f"python -m atc.viewer --watch-training {self.dir}", flush=True)
            return
        from .__main__ import _stop
        _stop(proc)
        print(f"viewer: training stopped at step {self.read_progress(force=True).get('step', 0):,}; files in {out}", flush=True)
