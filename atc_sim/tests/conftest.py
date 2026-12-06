import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# The default camera is the live Godot + CNN one (cv_source "godot_cnn_live"): it opens a Godot window and its answers
# depend on the GPU render. Tests use the fast, seeded stand-in unless a test sets cv_source itself.
os.environ.setdefault("ATC_CV_SOURCE", "noisy")      # also reaches the viewer tests' subprocesses
