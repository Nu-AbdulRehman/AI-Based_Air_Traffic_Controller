"""Live runway camera: Godot renders the 4 watch-zone views of the current runway state and the fine-tuned CNN
classifies them (cv_source "godot_cnn_live", Docs/biuld_plan/15_build_godot_sim.md).

One Godot window (256 x 256, the dataset's camera) is started on first use and kept for the whole Python process, so
episodes after the first do not wait for the terrain build. Per camera frame Python sends one JSON line and reads back
4 x 256 x 256 x 3 bytes (atc_godot/scripts/dataset.gd serve).
"""
import atexit
import json
import socket
import subprocess
from pathlib import Path

import numpy as np
import torch

from . import cnn

ROOT = Path(__file__).resolve().parents[2]
GODOT = ROOT / "tools" / "godot" / "Godot_v4.7.2-stable_win64.exe"      # same as godot_link.py
PROJECT = ROOT / "atc_godot"

SIZE = 256
FRAME_BYTES = 4 * SIZE * SIZE * 3


class Camera:
    def __init__(self, godot=GODOT):
        if not godot.exists():
            raise FileNotFoundError(f"Godot not found at {godot}. Install Godot 4.7.2 into tools/godot/ (see atc_godot/README.md).")
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        self.proc = subprocess.Popen([str(godot), "--path", str(PROJECT), "--resolution", f"{SIZE}x{SIZE}", "--",
                                      f"--camera={srv.getsockname()[1]}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        srv.settimeout(120)                                # Godot builds the terrain and forest first (10-30 s)
        try:
            self.conn, _ = srv.accept()
        except socket.timeout:
            self.proc.kill()
            raise RuntimeError("Godot camera did not connect within 120 s")
        finally:
            srv.close()
        self.conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.model, self.mean, self.std, self.classes = cnn.load()
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"     # GPU: 9 ms per frame, CPU (4 threads): 92 ms
        self.model, self.mean, self.std = self.model.to(self.dev), self.mean.to(self.dev), self.std.to(self.dev)
        atexit.register(self.close)

    def render(self, clock, segments, seed):
        """segments: 4 (key, cls) with cls in clear / debris / vehicle / aircraft. Returns uint8 (4, 256, 256, 3)."""
        req = dict(clock=clock, seed=int(seed) % 2**31, segments=[dict(key=k, cls=c) for k, c in segments])
        self.conn.sendall((json.dumps(req) + "\n").encode())
        buf = bytearray()
        while len(buf) < FRAME_BYTES:
            chunk = self.conn.recv(FRAME_BYTES - len(buf))
            if not chunk:
                raise ConnectionError("Godot camera closed")
            buf += chunk
        return np.frombuffer(bytes(buf), np.uint8).reshape(4, SIZE, SIZE, 3)

    def classify(self, imgs):
        """[(class, confidence)] per image, class names as in CNN/data.py (clear / aircraft / vehicle / debris)."""
        x = torch.from_numpy(imgs.transpose(0, 3, 1, 2).copy()).to(self.dev).float() / 255
        n = torch.get_num_threads()               # the viewer runs PPO on 1 thread; the CNN is 3x faster on 4
        torch.set_num_threads(max(n, 4))
        try:
            with torch.no_grad():
                p = torch.softmax(self.model((x - self.mean) / self.std), 1)
        finally:
            torch.set_num_threads(n)
        conf, k = p.max(1)
        conf, k = conf.cpu(), k.cpu()
        return [(self.classes[i], float(c)) for i, c in zip(k.tolist(), conf.tolist())]

    def close(self):
        try:
            self.conn.close()
        except OSError:
            pass
        if self.proc.poll() is None:
            self.proc.terminate()


_camera = None


def get():
    global _camera
    if _camera is None or _camera.proc.poll() is not None or _camera.conn.fileno() == -1:
        _camera = Camera()
    return _camera


def shutdown():
    """Close the camera window if one is open (one-off runs: the Streamlit Run button). The next use starts a new one."""
    global _camera
    if _camera is not None:
        _camera.close()
        _camera = None
