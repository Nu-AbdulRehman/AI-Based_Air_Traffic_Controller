"""Runway CNN (the CV dev's RunwayCNN, CNN/model.py on dev-Abdul) and the fine-tuned Godot model loader."""
import json
from pathlib import Path

import torch
import torch.nn as nn

MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "godot_cnn"


def block(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True), nn.MaxPool2d(2))


class RunwayCNN(nn.Module):
    """Same layers and parameter names as CNN/model.py (dev-Abdul)."""

    def __init__(self, num_classes=4, p_drop=0.3, pool="max"):
        super().__init__()
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        # max pooling (no weights, so the state dict is unchanged): a small object anywhere still fires; average pooling
        # over the whole patch dilutes a 15 px piece of debris to almost nothing (debris recall 0.48 with "avg")
        self.pool = nn.AdaptiveMaxPool2d(1) if pool == "max" else nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Dropout(p_drop), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.head(torch.flatten(self.pool(self.features(x)), 1))


def load(model_dir=MODEL_DIR):
    """(model in eval mode on the CPU, mean, std, classes) from scripts/train_godot_cnn.py's output."""
    st = json.loads((Path(model_dir) / "stats.json").read_text())
    model = RunwayCNN(num_classes=len(st["classes"]), pool=st.get("pool", "max"))
    model.load_state_dict(torch.load(Path(model_dir) / "best.pt", map_location="cpu"))
    shape = (1, 3, 1, 1)
    return model.eval(), torch.tensor(st["mean"]).view(shape), torch.tensor(st["std"]).view(shape), st["classes"]
