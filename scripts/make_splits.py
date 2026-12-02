"""Add a train/val/test `split` column to the index, keeping every assembly group together.

Photos of the same physical assembly (same gate + layout + session) are near-duplicates,
so they must never be spread across train and test.

  python scripts/make_splits.py                      # ~70/15/15 grouped split
  python scripts/make_splits.py --test-layout L3     # hold out a whole layout as the test set
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import CLASSES  # noqa: E402


def grouped_holdout(df, frac, seed):
    """Pick ~frac of the rows (whole groups only), stratified by label."""
    n_splits = max(2, round(1 / frac))
    n_groups = df.group.nunique()
    if n_groups < n_splits:
        raise SystemExit(f"Only {n_groups} assembly groups; need at least {n_splits}. "
                         "Collect more sessions or lower the split fraction.")
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    _, hold_idx = next(sgkf.split(df, df.label, df.group))
    return df.index[hold_idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--test-layout", default=None, help="e.g. L3: use this layout only as the test set")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.index)
    df["split"] = "train"

    if args.test_layout:
        test_mask = df.layout.str.upper() == args.test_layout.upper()
        if not test_mask.any():
            raise SystemExit(f"No images with layout {args.test_layout}")
        df.loc[test_mask, "split"] = "test"
    else:
        df.loc[grouped_holdout(df, args.test_frac, args.seed), "split"] = "test"

    rest = df[df.split == "train"]
    val_frac_of_rest = args.val_frac / (1 - (df.split == "test").mean())
    df.loc[grouped_holdout(rest, val_frac_of_rest, args.seed), "split"] = "val"

    df.to_csv(args.index, index=False)

    table = pd.crosstab(df.label, df.split).reindex(index=CLASSES, columns=["train", "val", "test"]).fillna(0).astype(int)
    print(table)
    print("\nGroups per split:", df.groupby("split").group.nunique().to_dict())
    leak = set(df[df.split == "train"].group) & set(df[df.split == "test"].group)
    assert not leak, f"group leakage: {leak}"
    missing = [(c, s) for c in CLASSES for s in ["val", "test"] if table.loc[c, s] == 0]
    if missing:
        print(f"\nWARNING: some classes have no images in val/test: {missing}. Collect more sessions.")


if __name__ == "__main__":
    main()
