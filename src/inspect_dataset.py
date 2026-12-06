"""Step 1: look at the raw CIC-DDoS2019 CSV files WITHOUT loading them fully.

    python src/inspect_dataset.py --folder data/raw/CSV-01-12
    python src/inspect_dataset.py --folder data/raw/CSV-01-12 --full   (slow: scans every row)
"""
import argparse
from pathlib import Path

import pandas as pd

from common import RAW_DIR, find_csvs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default=str(RAW_DIR))
    ap.add_argument("--nrows", type=int, default=200_000,
                    help="rows to read per file (ignored with --full)")
    ap.add_argument("--full", action="store_true", help="count labels over the whole file")
    args = ap.parse_args()

    files = find_csvs(Path(args.folder))
    if not files:
        raise SystemExit(f"No CSV files found under {args.folder}")
    print(f"Found {len(files)} CSV files under {args.folder}\n")

    last_cols = None
    for f in files:
        print("=" * 70)
        print(f"{f.name}   ({f.stat().st_size / 1e9:.2f} GB)")
        counts = pd.Series(dtype="int64")
        try:
            if args.full:
                for chunk in pd.read_csv(f, usecols=lambda c: c.strip().lower() == "label",
                                         chunksize=500_000):
                    chunk.columns = ["Label"]
                    counts = counts.add(chunk["Label"].astype(str).str.strip().value_counts(),
                                        fill_value=0)
                cols = pd.read_csv(f, nrows=0).columns
            else:
                df = pd.read_csv(f, nrows=args.nrows, low_memory=False)
                df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
                counts = df["Label"].astype(str).str.strip().value_counts()
                cols = df.columns
            last_cols = [str(c).strip() for c in cols]
        except Exception as exc:
            print(f"  could not read: {exc}")
            continue
        print(f"  columns: {len(last_cols)}")
        print(counts.astype(int).to_string())
        if "BENIGN" not in counts.index:
            print("  note: no BENIGN rows in the part read (common for single-attack files)")

    if last_cols:
        print("\nColumn names (last file):")
        print(last_cols)
        print("\nIdentifier columns removed before training: Flow ID, Source/Destination IP, "
              "Source/Destination Port, SimillarHTTP, Inbound, Unnamed:*  (Timestamp is used "
              "only for ordering the split).")


if __name__ == "__main__":
    main()
