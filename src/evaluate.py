"""Step 4: evaluate a saved model on the held-out test sets.

    python src/evaluate.py
    python src/evaluate.py --model models/adaptive_model.joblib --out reports/test_metrics_adaptive.json

test        : later-in-time flows of the SAME families the model was trained on.
final_test  : the latest flows, including novel attack families that the initial
              model never saw. A static model is expected to do worse here.
"""
import argparse
from pathlib import Path

import joblib

from common import MODEL_DIR, REPORT_DIR, measure_inference, read_split, save_json, split_xy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODEL_DIR / "best_model.joblib"))
    ap.add_argument("--out", default=str(REPORT_DIR / "test_metrics.json"))
    args = ap.parse_args()

    path = Path(args.model)
    if not path.exists():
        raise SystemExit(f"{path} not found. Run python src/train.py first.")
    bundle = joblib.load(path)
    pipe, features = bundle["pipeline"], bundle["features"]

    payload = {"model_name": bundle["model_name"], "model_file": path.name,
               "model_size_mb": path.stat().st_size / 1e6, "splits": {}}
    for split in ("test", "final_test"):
        df = read_split(split)
        X, y = split_xy(df, features)
        res = measure_inference(pipe, X, y)
        payload["splits"][split] = res
        print(f"\n[{split}] rows={res['rows']:,} (attack={res['n_attack']:,}, benign={res['n_benign']:,})")
        for k in ("accuracy", "precision", "recall", "f1", "fpr"):
            v = res[k]
            print(f"  {k:10s}: {'n/a' if v is None else f'{v:.4f}'}")
        print(f"  confusion [[TN, FP], [FN, TP]]: {res['confusion_matrix']}")
        print(f"  latency  : {res['batch_latency_ms_per_row']:.4f} ms/row (batch), "
              f"{res['single_latency_ms_mean']:.3f} ms mean / {res['single_latency_ms_p95']:.3f} ms p95 (single row)")
        print(f"  cpu time : {res['cpu_seconds']:.3f} s   process memory: {res['rss_mb']:.0f} MB")
    save_json(payload, Path(args.out))
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
