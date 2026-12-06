"""Step 5: the adaptive-learning experiment (the core of the project).

    python src/adapt.py
    python src/adapt.py --n-batches 8 --poison-rate 0.10      (poisoning stress test)

Scenario (offline replay, NOT live traffic)
  The initial "static" model was trained on train.csv only. stream.csv holds LATER
  traffic that is replayed in chronological batches. It contains novel attack
  families the static model never saw.

For every batch, in order:
  1. TEST FIRST: score the batch with the static model and with the currently
     deployed model (test-then-train, so each batch is predicted before it is learned from).
  2. MONITOR: PSI feature drift against the training reference, plus a labelled
     performance signal (recall drop / false-positive rise vs validation baseline).
  3. TRIGGER: if drift or performance degradation is flagged, try a controlled update:
       - split the batch chronologically INSIDE each attack family into an
         adaptation part (older) and a guard part (newer, with a small gap);
       - retrain a candidate on  train.csv + buffer of previously received labelled data
         + adaptation part (new data capped at --max-new-fraction of train size);
       - the candidate is DEPLOYED ONLY IF it (a) beats the current model on the guard
         part by --min-gain and (b) does not regress on the frozen validation set
         (--val-tolerance on F1, --fpr-tolerance on false-positive rate). Otherwise the update is rejected.
  4. Labels are assumed TRUSTED and DELAYED (verified by analysts). --poison-rate flips a
     fraction of incoming adaptation labels to test how the guards cope; it is a stress
     test, not proof of poisoning resistance.

At the end static and adaptive models are compared on test.csv and final_test.csv.
final_test.csv is never used for any decision above.
"""
import argparse
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from common import (MODEL_DIR, REPORT_DIR, SEED, binary_metrics, ensure_dirs, fit_pipeline,
                    measure_inference, read_split, save_json, split_xy)
from drift import feature_drift_report, top_features_by_importance


def family_split(batch: pd.DataFrame, guard_fraction: float):
    """Chronological adapt/guard split inside each family, with a small gap."""
    adapt, guard = [], []
    for _, g in batch.groupby("attack_type"):
        g = g.sort_values("Timestamp", kind="stable")
        n = len(g)
        if n < 10:
            adapt.append(g)
            continue
        cut = int(n * (1 - guard_fraction))
        gap = max(1, int(0.02 * n))
        adapt.append(g.iloc[:cut])
        guard.append(g.iloc[cut + gap:])
    cat = lambda parts: pd.concat(parts) if parts else batch.iloc[0:0]
    return cat(adapt), cat(guard)


def rate(x):
    return None if x is None else round(float(x), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-batches", type=int, default=6)
    ap.add_argument("--trigger", choices=["either", "performance", "drift"], default="either")
    ap.add_argument("--psi-threshold", type=float, default=0.25)
    ap.add_argument("--drift-fraction", type=float, default=0.30,
                    help="flag drift if this fraction of top-k features exceed the PSI threshold")
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--perf-drop", type=float, default=0.05, help="recall drop vs validation that flags degradation")
    ap.add_argument("--fpr-rise", type=float, default=0.02, help="FPR rise vs validation that flags degradation")
    ap.add_argument("--min-gain", type=float, default=0.005, help="required guard-set gain to deploy")
    ap.add_argument("--val-tolerance", type=float, default=0.01, help="allowed validation F1 drop")
    ap.add_argument("--fpr-tolerance", type=float, default=0.03,
                    help="allowed absolute rise of validation false-positive rate (operational policy)")
    ap.add_argument("--guard-fraction", type=float, default=0.30)
    ap.add_argument("--max-new-fraction", type=float, default=0.50,
                    help="cap on new labelled rows as a fraction of train size (limits poisoning impact)")
    ap.add_argument("--min-guard-rows", type=int, default=30)
    ap.add_argument("--poison-rate", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    ensure_dirs()
    rng = np.random.default_rng(args.seed)
    static_path = MODEL_DIR / "static_model.joblib"
    if not static_path.exists():
        raise SystemExit("Run python src/train.py first (static_model.joblib is missing).")
    bundle = joblib.load(static_path)
    static_pipe, features, model_name = bundle["pipeline"], bundle["features"], bundle["model_name"]

    train, val = read_split("train"), read_split("validation")
    test, final = read_split("test"), read_split("final_test")
    stream = read_split("stream").sort_values("Timestamp", kind="stable").reset_index(drop=True)
    if len(stream) < args.n_batches * 100:
        print("[warn] stream is small; consider fewer --n-batches")
    Xtr, ytr = split_xy(train, features)
    Xva, yva = split_xy(val, features)

    base = binary_metrics(yva, static_pipe.predict(Xva))
    ref = Xtr.sample(min(20_000, len(Xtr)), random_state=args.seed)
    monitored = top_features_by_importance(static_pipe, features, args.top_k)
    print(f"Static model: {model_name} | validation F1={base['f1']:.4f} recall={base['recall']:.4f} "
          f"FPR={base['fpr']:.4f}")
    print(f"Monitoring {len(monitored)} features | {len(stream):,} stream rows in {args.n_batches} batches\n")

    deployed, version = static_pipe, 0
    buffer = stream.iloc[0:0]
    events = []
    for i, idx in enumerate(np.array_split(np.arange(len(stream)), args.n_batches), start=1):
        b = stream.iloc[idx]
        Xb, yb = split_xy(b, features)

        # 1) test first
        m_static = binary_metrics(yb, static_pipe.predict(Xb))
        m_dep = binary_metrics(yb, deployed.predict(Xb))

        # 2) monitor
        drift = feature_drift_report(ref, Xb, monitored, args.psi_threshold)
        drift_flag = drift["fraction_drifted"] >= args.drift_fraction
        perf_flag, perf_reasons = False, []
        if m_dep["n_attack"] >= 20 and m_dep["recall"] < base["recall"] - args.perf_drop:
            perf_flag = True
            perf_reasons.append(f"recall {m_dep['recall']:.3f} < baseline {base['recall']:.3f} - {args.perf_drop}")
        if m_dep["n_benign"] >= 20 and m_dep["fpr"] > base["fpr"] + args.fpr_rise:
            perf_flag = True
            perf_reasons.append(f"FPR {m_dep['fpr']:.3f} > baseline {base['fpr']:.3f} + {args.fpr_rise}")
        triggered = {"either": drift_flag or perf_flag, "performance": perf_flag,
                     "drift": drift_flag}[args.trigger]

        ev = {"batch": i, "rows": len(b), "time_start": str(b["Timestamp"].min()),
              "time_end": str(b["Timestamp"].max()),
              "families": b["attack_type"].value_counts().to_dict(),
              "drift": drift, "drift_flag": drift_flag, "performance_flag": perf_flag,
              "performance_reasons": perf_reasons, "triggered": triggered,
              "static_before": m_static, "deployed_before": m_dep,
              "model_version_before": version, "decision": "no update needed", "reason": ""}

        # 3) controlled update
        adapt_part, guard_part = family_split(b, args.guard_fraction)
        if triggered:
            if len(guard_part) < args.min_guard_rows:
                ev.update(decision="skipped", reason=f"guard set too small ({len(guard_part)} rows)")
            else:
                incoming = adapt_part.copy()
                if args.poison_rate > 0:  # stress test: corrupt a share of incoming labels
                    flip = rng.random(len(incoming)) < args.poison_rate
                    incoming.loc[flip, "label"] = 1 - incoming.loc[flip, "label"]
                    ev["poisoned_rows"] = int(flip.sum())
                pool = pd.concat([buffer, incoming])
                cap = int(args.max_new_fraction * len(train))
                if len(pool) > cap:
                    pool = pool.sample(cap, random_state=args.seed)
                Xn, yn = split_xy(pool, features)
                t0 = time.perf_counter()
                cand = fit_pipeline(clone(static_pipe), pd.concat([Xtr, Xn]), pd.concat([ytr, yn]))
                ev["retrain_seconds"] = time.perf_counter() - t0
                Xg, yg = split_xy(guard_part, features)
                g_cur = binary_metrics(yg, deployed.predict(Xg))
                g_new = binary_metrics(yg, cand.predict(Xg))
                v_cur = binary_metrics(yva, deployed.predict(Xva))
                v_new = binary_metrics(yva, cand.predict(Xva))
                gain = (g_new["balanced_score"] or 0) - (g_cur["balanced_score"] or 0)
                ok_gain = gain >= args.min_gain
                ok_f1 = v_new["f1"] >= v_cur["f1"] - args.val_tolerance
                ok_fpr = (v_new["fpr"] or 0) <= (v_cur["fpr"] or 0) + args.fpr_tolerance
                ev["guard"] = {"rows": len(guard_part), "current": g_cur, "candidate": g_new, "gain": gain}
                ev["validation_check"] = {"current_f1": v_cur["f1"], "candidate_f1": v_new["f1"],
                                          "current_fpr": v_cur["fpr"], "candidate_fpr": v_new["fpr"]}
                if ok_gain and ok_f1 and ok_fpr:
                    deployed, version = cand, version + 1
                    ev.update(decision="updated", reason=f"guard gain {gain:+.4f}; validation OK")
                else:
                    why = []
                    if not ok_gain: why.append(f"guard gain {gain:+.4f} < {args.min_gain}")
                    if not ok_f1: why.append("validation F1 regressed")
                    if not ok_fpr: why.append("validation FPR rose")
                    ev.update(decision="rejected", reason="; ".join(why))

        # labelled data becomes available to later batches (verified, clean) after the decision
        buffer = pd.concat([buffer, adapt_part, guard_part])
        ev["model_version_after"] = version
        events.append(ev)
        print(f"batch {i}: rows={len(b):5,} drift={drift['fraction_drifted']:.2f}{'*' if drift_flag else ' '} "
              f"perf_flag={perf_flag!s:5} | static F1={rate(m_static['f1'])} deployed F1={rate(m_dep['f1'])} "
              f"-> {ev['decision']}{(' (' + ev['reason'] + ')') if ev['reason'] else ''}")

    # 4) final comparison on data never used for decisions
    summary = {}
    for split_name, df in (("test", test), ("final_test", final)):
        X, y = split_xy(df, features)
        summary[split_name] = {"static": measure_inference(static_pipe, X, y, 50),
                               "adaptive": measure_inference(deployed, X, y, 50)}
        s, a = summary[split_name]["static"], summary[split_name]["adaptive"]
        print(f"\n[{split_name}] static  F1={rate(s['f1'])} recall={rate(s['recall'])} FPR={rate(s['fpr'])}"
              f"\n{' ' * len(split_name)}   adaptive F1={rate(a['f1'])} recall={rate(a['recall'])} FPR={rate(a['fpr'])}")

    n_updates = sum(e["decision"] == "updated" for e in events)
    if n_updates:
        joblib.dump({"pipeline": deployed, "features": features,
                     "model_name": f"{model_name} (adaptive v{version})"}, MODEL_DIR / "adaptive_model.joblib")
    else:
        (MODEL_DIR / "adaptive_model.joblib").unlink(missing_ok=True)
        print("\nNo update was accepted, so adaptive_model.joblib was not written.")
    save_json({"config": vars(args), "base_model": model_name, "baseline_validation": base,
               "monitored_features": monitored, "updates_accepted": n_updates,
               "events": events, "final_comparison": summary},
              REPORT_DIR / "adaptation_history.json")
    print(f"\nUpdates accepted: {n_updates}/{len(events)} batches. Saved reports/adaptation_history.json")


if __name__ == "__main__":
    main()
