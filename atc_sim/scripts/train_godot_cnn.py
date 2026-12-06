"""Phase 6: fine-tune the runway CNN on the Godot patches and write its held-out predictions for the simulator.

Runs in the CNN environment (it has CUDA PyTorch):
    CNN/venv/Scripts/python atc_sim/scripts/train_godot_cnn.py [--epochs 25]

- Architecture: RunwayCNN, the CV dev's network (CNN/model.py on dev-Abdul), copied below so the weights interchange.
- Start: the CV dev's weights trained on real photos (CNN/runs/custom_cnn/best.pt) when present, else from scratch.
- Data: CNN/data/sim/labels.csv (train / val / test split by scene group, made by make_cv_dataset.py).
- Writes atc_sim/models/godot_cnn/: best.pt, stats.json, metrics.json (accuracy by class, time of day, weather; the
  CV dev's model before fine-tuning for comparison) and test_predictions.csv, which the `godot_cnn` CV source reads.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "CNN" / "data" / "sim"
OUT = ROOT / "atc_sim" / "models" / "godot_cnn"
START = ROOT / "CNN" / "runs" / "custom_cnn" / "best.pt"
CLASSES = ["clear", "aircraft", "vehicle", "debris"]     # CNN/data.py order (never reorder)
SIZE = 256                                            # full patch size: small debris keeps its pixels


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


class Patches:
    """A split's patches in a .npy cache on disk (uint8 N x 3 x SIZE x SIZE), read a batch at a time with plain file reads.

    20k patches at 256 px are 3.9 GB. Holding them in a 12 GB laptop's RAM (plus the copies np.stack and a float
    conversion made) pushed Windows into swapping until it froze, and a memory map (np.load mmap_mode) grew the
    process by every page it touched (killed at 4.5 GB). Plain reads only fill the OS file cache, which Windows frees
    whenever another program needs the memory."""

    def __init__(self, path):
        self.f = open(path, "rb")
        version = np.lib.format.read_magic(self.f)
        read_header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        self.shape = read_header(self.f)[0]
        self.offset = self.f.tell()
        self.row = int(np.prod(self.shape[1:]))

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, idx):
        out = np.empty((len(idx),) + tuple(self.shape[1:]), np.uint8)
        for k, i in enumerate(idx):
            self.f.seek(self.offset + int(i) * self.row)
            out[k] = np.frombuffer(self.f.read(self.row), np.uint8).reshape(self.shape[1:])
        return out


def load(df, split):
    """A split's patches, building the cache file once (written one patch at a time)."""
    path = DATA / f"cache_{split}_{SIZE}.npy"
    if path.exists() and len(Patches(path)) != len(df):     # dataset grew (make_cv_dataset.py --hard-debris): rebuild
        path.unlink()
    if not path.exists():
        tmp = path.with_suffix(".tmp.npy")
        with open(tmp, "wb") as f:
            np.lib.format.write_array_header_1_0(f, dict(descr="|u1", fortran_order=False, shape=(len(df), 3, SIZE, SIZE)))
            for p in df["path"]:
                im = Image.open(DATA / "patches" / Path(p).name).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
                f.write(np.ascontiguousarray(np.asarray(im).transpose(2, 0, 1)).tobytes())
        tmp.replace(path)
    return Patches(path)


def batch(X, idx, dev):
    """Rows idx of a split as a float 0..1 batch on dev (sorted reads are faster on disk)."""
    return torch.from_numpy(X[np.sort(np.asarray(idx))]).to(dev, non_blocking=True).float() / 255


def augment(x):
    """GPU augmentation on a float batch in 0..1: mirror, zoom-crop, brightness / contrast, sensor noise."""
    n = x.shape[0]
    flip = torch.rand(n, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    s = float(np.random.uniform(0.8, 1.0))
    if s < 1.0:
        c = int(SIZE * s)
        i, j = np.random.randint(0, SIZE - c + 1, 2)
        x = F.interpolate(x[:, :, i:i + c, j:j + c], size=(SIZE, SIZE), mode="bilinear", align_corners=False)
    b = torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.7, 1.3)
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    k = torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.75, 1.25)
    x = (x - m) * k + m * b
    x = x + torch.randn_like(x) * torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.0, 0.04)
    return x.clamp(0, 1)


def predict(model, X, mean, std, dev, bs=128):
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(X), bs):
            x = (batch(X, range(i, min(i + bs, len(X))), dev) - mean) / std
            out.append(torch.softmax(model(x).float(), 1).cpu())
    return torch.cat(out)


def scores(df, prob):
    pred = prob.argmax(1).numpy()
    y = df["y"].to_numpy()
    nc_t, nc_p = y != 0, pred != 0
    res = dict(acc=float((pred == y).mean()), not_clear_recall=float((nc_t & nc_p).sum() / max(1, nc_t.sum())),
               not_clear_precision=float((nc_t & nc_p).sum() / max(1, nc_p.sum())),
               recall={c: float((pred[y == i] == i).mean()) for i, c in enumerate(CLASSES)})
    for col in ("time_of_day", "weather"):
        res[f"acc_by_{col}"] = {k: float((pred[(df[col] == k).to_numpy()] == y[(df[col] == k).to_numpy()]).mean())
                                for k in sorted(df[col].unique())}
    res["confusion"] = pd.crosstab(pd.Series(y, name="true").map(dict(enumerate(CLASSES))),
                                   pd.Series(pred, name="pred").map(dict(enumerate(CLASSES)))).to_dict()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=64)          # 64 x 256 px fits a 6 GB GPU; more spills into system RAM
    a = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    dev = "cuda"
    df = pd.read_csv(DATA / "labels.csv", dtype={"id": str})
    df["y"] = df["label"].map(CLASSES.index)
    parts = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    t0 = time.time()
    X = {s: load(d, s) for s, d in parts.items()}
    Y = {s: torch.tensor(d["y"].to_numpy()) for s, d in parts.items()}
    print(f"loaded {sum(len(v) for v in X.values())} patches in {time.time() - t0:.0f} s", flush=True)
    sample = np.random.RandomState(0).choice(len(X["train"]), 1000, replace=False)   # channel stats from 1,000 patches
    xs = batch(X["train"], sample, "cpu")
    mean = xs.mean(dim=(0, 2, 3)).view(1, 3, 1, 1).to(dev)
    std = xs.std(dim=(0, 2, 3)).view(1, 3, 1, 1).to(dev)
    del xs

    model = RunwayCNN().to(dev)
    metrics = {}
    if START.exists():
        model.load_state_dict(torch.load(START, map_location=dev, weights_only=True))
        model.pool = nn.AdaptiveAvgPool2d(1)                  # as the CV dev trained it
        metrics["cv_dev_model_before_finetune_test"] = scores(parts["test"], predict(model, X["test"], mean, std, dev))
        print(f"CV dev's model (real photos) on Godot test patches: acc {metrics['cv_dev_model_before_finetune_test']['acc']:.3f}")
        model.pool = nn.AdaptiveMaxPool2d(1)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(X["train"]) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)
    scaler = torch.amp.GradScaler()
    best, best_state, log = -1.0, None, []
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(X["train"]))
        tl = 0.0
        for k in range(len(perm) // a.bs):
            idx = perm[k * a.bs:(k + 1) * a.bs]
            idx = idx.sort().values
            x = augment(batch(X["train"], idx.numpy(), dev))
            x = (x - mean) / std
            y = Y["train"][idx].to(dev)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(model(x), y, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item()
        pv = predict(model, X["val"], mean, std, dev)
        acc = float((pv.argmax(1) == Y["val"]).float().mean())
        log.append(dict(epoch=ep + 1, train_loss=tl / (len(perm) // a.bs), val_acc=acc))
        print(f"epoch {ep + 1:2d}  loss {log[-1]['train_loss']:.3f}  val acc {acc:.3f}", flush=True)
        if acc > best:
            best, best_state = acc, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    pt = predict(model, X["test"], mean, std, dev)
    metrics["godot_cnn_test"] = scores(parts["test"], pt)
    metrics["godot_cnn_val_acc"] = best
    metrics["train_log"] = log
    metrics["n"] = {s: len(d) for s, d in parts.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, OUT / "best.pt")
    (OUT / "stats.json").write_text(json.dumps(dict(mean=mean.flatten().tolist(), std=std.flatten().tolist(), size=SIZE, pool="max", classes=CLASSES)))
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=1))
    te = parts["test"].copy()
    te["pred_label"] = [CLASSES[i] for i in pt.argmax(1).tolist()]
    te["confidence"] = pt.max(1).values.numpy().round(4)
    te[["path", "label", "pred_label", "confidence", "split", "segment", "time_of_day", "weather", "object_model", "group"]].to_csv(
        OUT / "test_predictions.csv", index=False)
    m = metrics["godot_cnn_test"]
    print(f"test acc {m['acc']:.3f}  not-clear recall {m['not_clear_recall']:.3f}  precision {m['not_clear_precision']:.3f}")
    print("recall", m["recall"], "\nby time", m["acc_by_time_of_day"], "\nby weather", m["acc_by_weather"])


if __name__ == "__main__":
    main()
