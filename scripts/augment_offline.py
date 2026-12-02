"""Write augmented copies of the TRAINING images only, and an index that includes them.

Run this AFTER make_splits.py. Augmenting before splitting would put copies of the
same photo into both train and test, and the test score would be meaningless.

  python scripts/augment_offline.py --copies 5
  -> data/augmented/<group>/<name>_aug<k>.jpg  and  data/index_aug.csv

Training also applies random augmentation on the fly, so this step is optional; it is
useful when you want a fixed, inspectable augmented set (e.g. to show in the report).
"""
import argparse
import random
import sys
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load_rgb  # noqa: E402
from src.transforms import geometric_and_photometric  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--out-dir", default="data/augmented")
    ap.add_argument("--out-index", default="data/index_aug.csv")
    ap.add_argument("--copies", type=int, default=5)
    ap.add_argument("--size", type=int, default=640, help="saved image size (train later resizes)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    df = pd.read_csv(args.index)
    if "split" not in df:
        sys.exit("Run scripts/make_splits.py first.")
    df["augmented"] = 0
    aug = geometric_and_photometric(args.size)

    new_rows = []
    train = df[df.split == "train"]
    for _, row in tqdm(train.iterrows(), total=len(train), desc="augmenting"):
        img = load_rgb(row.path)
        out_dir = Path(args.out_dir) / row.group
        out_dir.mkdir(parents=True, exist_ok=True)
        for k in range(args.copies):
            out = out_dir / f"{Path(row.path).stem}_aug{k}.jpg"
            aug(img).save(out, quality=92)
            new_rows.append({**row.to_dict(), "path": str(out.resolve()), "augmented": 1})

    full = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
    full.to_csv(args.out_index, index=False)
    print(f"Added {len(new_rows)} augmented training images -> {args.out_index}")
    print(full.groupby(["split", "augmented"]).size())


if __name__ == "__main__":
    main()
