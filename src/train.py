"""Step 3: train Decision Tree, Random Forest and XGBoost; pick the best on VALIDATION F1.

    python src/train.py

The test set is NOT touched here. The selected model is saved twice:
  models/best_model.joblib    (what the dashboard loads by default)
  models/static_model.joblib  (frozen baseline that the adaptive experiment compares against)
"""
import time

import joblib

from common import (MODEL_DIR, REPORT_DIR, ensure_dirs, feature_columns, fit_pipeline,
                    make_models, measure_inference, read_split, save_json, split_xy)


def main():
    ensure_dirs()
    train, val = read_split("train"), read_split("validation")
    features = feature_columns(train)
    Xtr, ytr = split_xy(train, features)
    Xva, yva = split_xy(val, features)
    print(f"train rows={len(train):,}  validation rows={len(val):,}  features={len(features)}")
    if ytr.nunique() < 2:
        raise SystemExit("Training data has one class only; cannot train a classifier.")

    results, fitted = {}, {}
    for name, pipe in make_models().items():
        t0 = time.perf_counter()
        fit_pipeline(pipe, Xtr, ytr)
        train_s = time.perf_counter() - t0
        m = measure_inference(pipe, Xva, yva, n_single=100)
        m["train_seconds"] = train_s
        results[name], fitted[name] = m, pipe
        joblib.dump({"pipeline": pipe, "features": features, "model_name": name},
                    MODEL_DIR / f"{name}.joblib")
        print(f"{name:13s} val  F1={m['f1']:.4f}  recall={m['recall']:.4f}  "
              f"FPR={m['fpr'] if m['fpr'] is None else round(m['fpr'], 4)}  "
              f"train={train_s:.1f}s  latency={m['batch_latency_ms_per_row']:.4f} ms/row")

    # Selection rule: highest validation F1; ties broken by lower false-positive rate.
    best = max(results, key=lambda n: (results[n]["f1"] or 0, -(results[n]["fpr"] or 0)))
    bundle = {"pipeline": fitted[best], "features": features, "model_name": best,
              "train_rows": len(train)}
    joblib.dump(bundle, MODEL_DIR / "best_model.joblib")
    joblib.dump(bundle, MODEL_DIR / "static_model.joblib")
    save_json({"selected": best, "selection_metric": "validation F1", "validation": results},
              REPORT_DIR / "model_comparison.json")
    print(f"\nSelected model: {best}  (saved as best_model.joblib and static_model.joblib)")
    print("Next: python src/evaluate.py")


if __name__ == "__main__":
    main()
