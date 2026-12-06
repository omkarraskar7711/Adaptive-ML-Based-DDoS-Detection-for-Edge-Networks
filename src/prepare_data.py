"""Step 2: build a bounded, leakage-aware dataset from the raw CSV files.

    python src/prepare_data.py --folder data/raw/CSV-01-12 --max-per-class 20000

What it does
  1. Reads every CSV in chunks (never the whole file in memory).
  2. Removes identifier / shortcut columns (Flow ID, IPs, ports, SimillarHTTP, Inbound).
  3. Cleans inf / NaN values, parses Timestamp.
  4. Keeps a uniform random sample of at most --max-per-class rows per label
     (BENIGN and each attack family), via a bounded random-key reservoir.
  5. Removes exact duplicate flows and flows whose feature vector appears with
     conflicting labels.
  6. Splits CHRONOLOGICALLY inside each label (earlier flows -> train, later -> test),
     so related flows from the same attack burst do not sit on both sides of a boundary
     by chance as they would with a random split.

Split design (per label, ordered by Timestamp)
  known family : train 50% | validation 10% | test 10% | stream 20% | final_test 10%
  novel family : stream 70% | final_test 30%     (never seen during initial training)

  train/validation/test  -> build and select the initial ("static") model
  stream                 -> arrives later, in batches, for the adaptive experiment
  final_test             -> untouched until the end; compares static vs adaptive
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import PROC_DIR, RAW_DIR, SEED, ensure_dirs, find_csvs, is_benign_label, save_json

DROP_NAMES = {"flow id", "source ip", "source port", "destination ip", "destination port",
              "simillarhttp", "inbound"}


def clean_chunk(chunk: pd.DataFrame, path: Path):
    chunk.columns = [str(c).replace("\ufeff", "").strip() for c in chunk.columns]
    lower = {c.lower(): c for c in chunk.columns}
    if "label" not in lower or "timestamp" not in lower:
        raise ValueError(f"{path.name}: needs 'Label' and 'Timestamp' columns")
    chunk = chunk.rename(columns={lower["label"]: "Label", lower["timestamp"]: "Timestamp"})
    chunk = chunk.loc[:, ~chunk.columns.duplicated()]
    drop = [c for c in chunk.columns
            if c.lower() in DROP_NAMES or c.startswith("Unnamed") or c.endswith(".1")]
    chunk = chunk.drop(columns=drop)
    feats = [c for c in chunk.columns if c not in ("Label", "Timestamp")]
    chunk[feats] = chunk[feats].apply(pd.to_numeric, errors="coerce")
    chunk = chunk.replace([np.inf, -np.inf], np.nan)
    chunk["Timestamp"] = pd.to_datetime(chunk["Timestamp"], errors="coerce")
    chunk = chunk.dropna(subset=feats + ["Timestamp", "Label"])
    lab = chunk["Label"].astype(str).str.strip()
    chunk["Label"] = np.where(lab.map(is_benign_label), "BENIGN", lab)
    return chunk, feats


def update_pools(pools: dict, chunk: pd.DataFrame, cap: int, rng) -> None:
    chunk = chunk.copy()
    chunk["_key"] = rng.random(len(chunk))
    for lab, g in chunk.groupby("Label"):
        pool = pd.concat([pools[lab], g]) if lab in pools else g
        if len(pool) > 2 * cap:  # keep memory bounded: keep the cap smallest keys
            pool = pool.nsmallest(cap, "_key")
        pools[lab] = pool


def choose_novel(df: pd.DataFrame, arg: str) -> list[str]:
    attacks = sorted(a for a in df["attack_type"].unique() if a != "BENIGN")
    if arg.lower() == "none":
        return []
    if arg.lower() != "auto":
        wanted = [a.strip() for a in arg.split(",") if a.strip()]
        missing = [a for a in wanted if a not in attacks]
        if missing:
            raise SystemExit(f"--novel-families {missing} not found. Available: {attacks}")
        return wanted
    k = 2 if len(attacks) >= 4 else (1 if len(attacks) == 3 else 0)
    med = df[df["attack_type"].isin(attacks)].groupby("attack_type")["Timestamp"].median()
    return list(med.sort_values().index[-k:]) if k else []


def chronological_split(df: pd.DataFrame, novel: list[str]) -> dict:
    parts = {k: [] for k in ["train", "validation", "test", "stream", "final_test"]}
    for fam, g in df.groupby("attack_type"):
        g = g.sort_values("Timestamp", kind="stable")
        n = len(g)
        if fam in novel:
            cuts = {"stream": (0, int(n * 0.7)), "final_test": (int(n * 0.7), n)}
        else:
            b = [0, int(n * .5), int(n * .6), int(n * .7), int(n * .9), n]
            cuts = dict(zip(["train", "validation", "test", "stream", "final_test"],
                            zip(b[:-1], b[1:])))
        for name, (a, z) in cuts.items():
            parts[name].append(g.iloc[a:z])
    return {k: pd.concat(v).sort_values("Timestamp", kind="stable").reset_index(drop=True)
            for k, v in parts.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default=str(RAW_DIR))
    ap.add_argument("--max-per-class", type=int, default=20000)
    ap.add_argument("--chunk-size", type=int, default=100_000)
    ap.add_argument("--min-rows", type=int, default=200,
                    help="drop labels with fewer rows than this after cleaning")
    ap.add_argument("--novel-families", default="auto",
                    help="'auto', 'none', or comma list of attack labels held out of initial training")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    ensure_dirs()
    rng = np.random.default_rng(args.seed)
    files = find_csvs(Path(args.folder))
    if not files:
        raise SystemExit(f"No CSV files under {args.folder}")

    pools, feat_sets = {}, []
    for f in files:
        total = 0
        try:
            for chunk in pd.read_csv(f, chunksize=args.chunk_size, low_memory=False):
                chunk, feats = clean_chunk(chunk, f)
                total += len(chunk)
                update_pools(pools, chunk, args.max_per_class, rng)
            feat_sets.append(set(feats))
            print(f"read {f.name}: {total:,} clean rows")
        except Exception as exc:
            print(f"[skip] {f.name}: {exc}")
    if not pools:
        raise SystemExit("Nothing could be read.")

    features = sorted(set.intersection(*feat_sets))
    frames = []
    for lab, pool in pools.items():
        pool = pool.nsmallest(args.max_per_class, "_key")
        frames.append(pool[["Timestamp", "Label"] + features])
    df = pd.concat(frames, ignore_index=True).rename(columns={"Label": "attack_type"})

    n0 = len(df)
    df = df.drop_duplicates(subset=features)
    h = pd.util.hash_pandas_object(df[features], index=False)
    conflict = df.groupby(h)["attack_type"].transform("nunique") > 1
    df = df[~conflict]
    print(f"\nremoved {n0 - len(df):,} duplicate / label-conflicting rows")

    keep = df["attack_type"].value_counts()
    small = keep[keep < args.min_rows].index.tolist()
    if small:
        print(f"dropping labels with < {args.min_rows} rows: {small}")
        df = df[~df["attack_type"].isin(small)]
    const = [c for c in features if df[c].nunique() <= 1]
    features = [c for c in features if c not in const]
    df = df[["Timestamp", "attack_type"] + features]
    df.insert(2, "label", (df["attack_type"] != "BENIGN").astype(int))

    if "BENIGN" not in set(df["attack_type"]):
        raise SystemExit("No BENIGN rows survived. Check the dataset files.")
    if df["label"].sum() == 0:
        raise SystemExit("No attack rows found.")

    novel = choose_novel(df, args.novel_families)
    print(f"novel families held out of initial training: {novel or 'none'}")
    splits = chronological_split(df, novel)

    summary = {"features": len(features), "novel_families": novel,
               "max_per_class": args.max_per_class, "splits": {}}
    for name, part in splits.items():
        part.to_csv(PROC_DIR / f"{name}.csv", index=False)
        summary["splits"][name] = {
            "rows": len(part), "benign": int((part["label"] == 0).sum()),
            "attack": int((part["label"] == 1).sum()),
            "families": part["attack_type"].value_counts().to_dict(),
            "time_start": str(part["Timestamp"].min()), "time_end": str(part["Timestamp"].max())}
        print(f"{name:11s} rows={len(part):7,}  benign={summary['splits'][name]['benign']:7,}  "
              f"attack={summary['splits'][name]['attack']:7,}")
    for need in ("train", "validation", "test"):
        if splits[need]["label"].nunique() < 2:
            print(f"[warn] {need}.csv has only one class; metrics will be limited. "
                  "Use files that contain BENIGN rows.")
    save_json(summary, PROC_DIR / "split_summary.json")
    print(f"\nSaved splits to {PROC_DIR}")


if __name__ == "__main__":
    main()
