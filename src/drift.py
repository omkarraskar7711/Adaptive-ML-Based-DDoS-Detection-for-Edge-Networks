"""Data-drift monitoring with the Population Stability Index (PSI).

PSI compares the distribution of one feature in a reference sample (training
data) with a new batch. Common rule of thumb: <0.1 stable, 0.1-0.25 moderate
shift, >0.25 major shift.

Important limits (be honest about them in your report):
  * PSI detects a change in INPUT distribution. It cannot tell whether the model
    got worse; for that you need labels (see the performance signal in adapt.py).
  * A batch that is 100% attack traffic will differ from a mixed reference
    simply because of the class mix, so PSI alone can over-trigger.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    ref = reference[~np.isnan(reference)]
    cur = current[~np.isnan(current)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0
    inner = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    r = np.bincount(np.searchsorted(inner, ref, side="right"), minlength=len(inner) + 1)
    c = np.bincount(np.searchsorted(inner, cur, side="right"), minlength=len(inner) + 1)
    eps = 1e-4
    r = np.clip(r / r.sum(), eps, None)
    c = np.clip(c / c.sum(), eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def top_features_by_importance(pipeline, features: list[str], k: int) -> list[str]:
    imp = getattr(pipeline.named_steps["clf"], "feature_importances_", None)
    if imp is None or len(imp) != len(features):
        return features[:k]
    order = np.argsort(imp)[::-1][:k]
    return [features[i] for i in order]


def feature_drift_report(reference: pd.DataFrame, batch: pd.DataFrame, features: list[str],
                         psi_threshold: float = 0.25) -> dict:
    scores = {f: psi(reference[f].to_numpy(float), batch[f].to_numpy(float)) for f in features}
    drifted = [f for f, s in scores.items() if s > psi_threshold]
    worst = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:5]
    return {
        "n_features_checked": len(features),
        "n_drifted": len(drifted),
        "fraction_drifted": len(drifted) / max(len(features), 1),
        "mean_psi": float(np.mean(list(scores.values()))) if scores else 0.0,
        "psi_threshold": psi_threshold,
        "worst_features": [{"feature": f, "psi": s} for f, s in worst],
    }
