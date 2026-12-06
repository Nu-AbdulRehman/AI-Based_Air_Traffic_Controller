"""Regression module: arrival-delay predictor (XGBoost quantile model, P10 / P50 / P90).

Ported from the dev-Saliha notebook (arrival-time-predictor.ipynb), trained on one airport only.
Train with:  python scripts/train_regression.py   (uses the GPU when there is one)
Inference prefers the GPU and falls back to the CPU:

    from atc.regression import Predictor
    p10, p50, p90 = Predictor().predict(df)      # df = BTS rows + weather columns, delays in minutes
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "regression"
QUANTILES = [0.1, 0.5, 0.9]
CATS = ["Origin", "Reporting_Airline"]
NUMS = ["arr_hour", "dow", "month", "Distance", "CRSElapsedTime", "DepDelay", "TaxiOut", "sknt", "gust", "vsby", "skyl1"]
FEATS = NUMS + CATS


def pick_device():
    """'cuda' if this XGBoost build has CUDA and a GPU answers, else 'cpu'."""
    if not xgb.build_info().get("USE_CUDA"):
        return "cpu"
    try:
        xgb.train({"device": "cuda", "tree_method": "hist"}, xgb.DMatrix(np.zeros((2, 1)), label=[0.0, 1.0]), 1)
        return "cuda"
    except xgb.core.XGBoostError:
        return "cpu"


def features(df, categories=None):
    """Model input table. `categories` (from training) fixes the category codes so train and inference match."""
    X = df.reindex(columns=FEATS).copy()
    for c in CATS:
        X[c] = pd.Categorical(X[c].astype(str), categories=categories[c] if categories else None)
    return X


class Predictor:
    def __init__(self, model_dir=MODEL_DIR, device=None):
        model_dir = Path(model_dir)
        self.meta = json.loads((model_dir / "meta.json").read_text())
        self.device = device or pick_device()
        self.booster = xgb.Booster()
        self.booster.load_model(model_dir / "model.ubj")
        self.booster.set_param({"device": self.device})

    def predict(self, df):
        """Returns (p10, p50, p90) arrival delay in minutes, with p10 <= p50 <= p90."""
        X = features(df, self.meta["categories"])
        P = self.booster.predict(xgb.DMatrix(X, enable_categorical=True))
        P = np.sort(P, axis=1)                     # quantile heads can cross; sorting keeps the band valid
        pad = self.meta.get("band_pad_min", 0.0)   # conformal calibration from the Nov validation month
        return np.minimum(P[:, 0] - pad, P[:, 1]), P[:, 1], np.maximum(P[:, 2] + pad, P[:, 1])
