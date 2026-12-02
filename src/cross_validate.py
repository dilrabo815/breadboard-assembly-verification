"""K-fold cross-validation by build: every build is used as test data exactly once.

With only ~10 builds, a single train/test split leaves ~2 builds (~40 photos) for testing,
so one lucky or unlucky split can swing accuracy a lot. Cross-validation trains K models,
each tested on different builds, and reports mean +/- std across folds.

  python -m src.cross_validate --folds 5 --arch resnet18 --epochs 30 --out runs/cv_resnet18

Takes every training option of src.train (e.g. --no-augment, --img-size). Each fold:
  test = one fold of builds, val = the next fold, train = the rest.
Offline augmented copies (index_aug.csv) are not used here; on-the-fly augmentation is.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

from .common import CLASSES
from .evaluate import plot_confusion
from .train import build_parser, run


def main():
    ap = build_parser()
    ap.add_argument("--folds", type=int, default=5)
    ap.set_defaults(out="runs/cv")
    args = ap.parse_args()

    df = pd.read_csv(args.index)
    if "augmented" in df:
        df = df[df.augmented == 0]
    df = df.drop(columns=["split"], errors="ignore").reset_index(drop=True)
    n_groups = df.group.nunique()
    if n_groups < args.folds:
        raise SystemExit(f"Only {n_groups} builds/groups; use --folds {n_groups} or fewer.")

    sgkf = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_of = np.empty(len(df), dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(df, df.label, df.group)):
        fold_of[idx] = k

    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    rows, preds = [], []
    for k in range(args.folds):
        val_k = (k + 1) % args.folds
        fold_df = df.copy()
        fold_df["split"] = np.where(fold_of == k, "test", np.where(fold_of == val_k, "val", "train"))
        fold_dir = root / f"fold{k}"
        fold_dir.mkdir(exist_ok=True)
        fold_index = fold_dir / "index.csv"
        fold_df.to_csv(fold_index, index=False)

        test_groups = sorted(fold_df[fold_df.split == "test"].group.unique())
        print(f"\n######## fold {k + 1}/{args.folds}  test builds: {test_groups} ########")
        fold_args = argparse.Namespace(**{**vars(args), "index": str(fold_index), "out": str(fold_dir)})
        m = run(fold_args)

        row = {"fold": k, "test_builds": " ".join(test_groups), "n_test": m["n"],
               "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}
        row.update({f"f1_{c}": m["per_class"][c]["f1-score"] for c in CLASSES})
        rows.append(row)
        preds.append(pd.read_csv(fold_dir / "test_predictions.csv").assign(fold=k))

    folds = pd.DataFrame(rows)
    folds.to_csv(root / "cv_folds.csv", index=False)
    allp = pd.concat(preds, ignore_index=True)
    allp.to_csv(root / "cv_predictions.csv", index=False)

    metric_cols = ["accuracy", "macro_f1"] + [f"f1_{c}" for c in CLASSES]
    summary = {c: {"mean": float(folds[c].mean()), "std": float(folds[c].std(ddof=1))} for c in metric_cols}
    summary["accuracy_by_gate"] = allp.groupby("gate").correct_pred.mean().to_dict()
    summary["n_folds"], summary["n_images"] = args.folds, int(len(allp))
    (root / "cv_summary.json").write_text(json.dumps(summary, indent=2))

    cm = confusion_matrix(allp.label.map(CLASSES.index), allp.pred.map(CLASSES.index),
                          labels=list(range(len(CLASSES))))
    plot_confusion(cm, CLASSES, root / "cv_confusion.png",
                   f"{args.folds}-fold CV (all builds): acc {summary['accuracy']['mean']:.3f}"
                   f" ± {summary['accuracy']['std']:.3f}")

    print(f"\n======== {args.folds}-fold cross-validation ({len(allp)} test predictions) ========")
    print(folds[["fold", "test_builds", "accuracy", "macro_f1"]].round(3).to_string(index=False))
    for c in metric_cols:
        print(f"{c:>20}: {summary[c]['mean']:.3f} ± {summary[c]['std']:.3f}")
    print("accuracy by gate:", {g: round(v, 3) for g, v in summary["accuracy_by_gate"].items()})
    print(f"Saved cv_summary.json, cv_folds.csv, cv_predictions.csv, cv_confusion.png to {root}/")


if __name__ == "__main__":
    main()
