"""Shared helpers for the Adaptive ML-Based DDoS Detection prototype.

Everything that more than one script needs lives here: paths, metric
calculation, model factory, and an inference benchmark (latency / CPU / memory).
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

SEED = 42
# Columns that are NOT model inputs in the processed CSV files.
META_COLS = ["Timestamp", "attack_type", "label"]
BENIGN_NAMES = {"BENIGN", "BENIGN TRAFFIC", "NORMAL", "0"}


def ensure_dirs() -> None:
    for d in (PROC_DIR, MODEL_DIR, REPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)


def is_benign_label(value) -> bool:
    return str(value).strip().upper() in BENIGN_NAMES


def find_csvs(folder: Path) -> list[Path]:
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() == ".csv")


def read_split(name: str) -> pd.DataFrame:
    path = PROC_DIR / f"{name}.csv"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run: python src/prepare_data.py first.")
    df = pd.read_csv(path, low_memory=False)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META_COLS]


def split_xy(df: pd.DataFrame, features: list[str] | None = None):
    features = features or feature_columns(df)
    return df.reindex(columns=features), df["label"].astype(int)


# --------------------------------------------------------------------- metrics
def binary_metrics(y_true, y_pred) -> dict:
    """Confusion-matrix based metrics. Values that are undefined (e.g. recall
    when the data has no attack rows) are returned as None, never faked."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    n = tp + tn + fp + fn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else None
    fpr = fp / (fp + tn) if (fp + tn) else None
    if recall is None:
        f1 = None
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    parts = [v for v in (recall, None if fpr is None else 1 - fpr) if v is not None]
    return {
        "rows": n, "n_attack": tp + fn, "n_benign": tn + fp,
        "accuracy": (tp + tn) / n if n else None,
        "precision": precision, "recall": recall, "f1": f1, "fpr": fpr,
        # mean of recall and specificity over the classes that are present
        "balanced_score": float(np.mean(parts)) if parts else None,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (pd.Timestamp, Path)):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    return obj


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(obj), indent=2))


# ---------------------------------------------------------------------- models
def make_models(seed: int = SEED) -> dict:
    """Three candidate models, each wrapped with a median imputer."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.tree import DecisionTreeClassifier

    clfs = {
        "DecisionTree": DecisionTreeClassifier(
            max_depth=18, min_samples_leaf=2, class_weight="balanced", random_state=seed),
        "RandomForest": RandomForestClassifier(
            n_estimators=60, max_depth=18, min_samples_leaf=2,
            class_weight="balanced", n_jobs=-1, random_state=seed),
    }
    try:
        from xgboost import XGBClassifier
        clfs["XGBoost"] = XGBClassifier(
            n_estimators=120, max_depth=6, learning_rate=0.2, tree_method="hist",
            n_jobs=-1, random_state=seed, eval_metric="logloss")
    except Exception as exc:  # xgboost missing or broken: continue without it
        print(f"[warn] XGBoost unavailable ({exc}); continuing without it.")
    return {
        name: Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("clf", clf)])
        for name, clf in clfs.items()
    }


def fit_pipeline(pipe, X, y):
    """Fit a pipeline; for XGBoost set scale_pos_weight to handle imbalance."""
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "scale_pos_weight"):
        pos, neg = int((y == 1).sum()), int((y == 0).sum())
        if pos and neg:
            clf.set_params(scale_pos_weight=neg / pos)
    pipe.fit(X, y)
    return pipe


def _single_thread(pipe):
    pipe = copy.deepcopy(pipe)
    try:
        pipe.named_steps["clf"].set_params(n_jobs=1)  # edge gateway ~ few cores
    except Exception:
        pass
    return pipe


def measure_inference(pipe, X: pd.DataFrame, y, n_single: int = 200) -> dict:
    """Predict on X and measure quality + latency + CPU time + memory.

    * batch_latency_ms_per_row : whole-set predict time / rows
    * single_latency_ms_*      : one-row-at-a-time predict (closer to per-flow use)
    * cpu_seconds              : process CPU time spent in the batch predict
    * rss_mb                   : resident memory of this Python process
    All numbers are measured on YOUR machine; nothing is pre-filled.
    """
    pipe = _single_thread(pipe)
    proc = psutil.Process()
    c0 = proc.cpu_times()
    t0 = time.perf_counter()
    pred = pipe.predict(X)
    wall = time.perf_counter() - t0
    c1 = proc.cpu_times()
    out = binary_metrics(y, pred)
    sample = X.sample(min(n_single, len(X)), random_state=SEED)
    lat = []
    for i in range(len(sample)):
        t = time.perf_counter()
        pipe.predict(sample.iloc[[i]])
        lat.append((time.perf_counter() - t) * 1000)
    out.update({
        "predict_seconds": wall,
        "batch_latency_ms_per_row": wall * 1000 / max(len(X), 1),
        "single_latency_ms_mean": float(np.mean(lat)) if lat else None,
        "single_latency_ms_p95": float(np.percentile(lat, 95)) if lat else None,
        "cpu_seconds": (c1.user + c1.system) - (c0.user + c0.system),
        "rss_mb": proc.memory_info().rss / 1e6,
    })
    return out
