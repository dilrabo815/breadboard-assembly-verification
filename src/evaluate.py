"""Evaluate a trained checkpoint on a split (default: test).

  python -m src.evaluate --ckpt runs/exp1/best.pt --split test
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report,  # noqa: E402
                             confusion_matrix, f1_score)
from torch.utils.data import DataLoader  # noqa: E402

from .dataset import BreadboardDataset  # noqa: E402
from .models import build_model  # noqa: E402
from .transforms import eval_transform  # noqa: E402


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        probs.append(torch.softmax(model(x.to(device)), 1).cpu())
        ys.append(y)
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


def plot_confusion(cm, classes, path, title):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=35, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(ckpt_path, index=None, split="test", batch_size=16, num_workers=2, out_dir=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg, classes = ckpt["config"], ckpt["classes"]
    model, _ = build_model(cfg["arch"], len(classes), pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device)

    ds = BreadboardDataset(index or cfg["index"], split, eval_transform(cfg["img_size"]),
                           include_augmented=False)
    if len(ds) == 0:
        print(f"No images in split '{split}'")
        return None
    loader = DataLoader(ds, batch_size=batch_size, num_workers=num_workers)
    probs, y = predict(model, loader, device)
    pred = probs.argmax(1)

    out = Path(out_dir or Path(ckpt_path).parent)
    labels = list(range(len(classes)))
    cm = confusion_matrix(y, pred, labels=labels)
    report = classification_report(y, pred, labels=labels, target_names=classes,
                                   zero_division=0, output_dict=True)
    metrics = {
        "split": split,
        "n": int(len(y)),
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, labels=labels, average="macro", zero_division=0),
        "per_class": {c: report[c] for c in classes},
    }
    df = ds.df.copy()
    df["pred"] = [classes[p] for p in pred]
    df["confidence"] = probs.max(1)
    df["correct_pred"] = df.pred == df.label
    metrics["accuracy_by_gate"] = df.groupby("gate").correct_pred.mean().to_dict()
    metrics["accuracy_by_layout"] = df.groupby("layout").correct_pred.mean().to_dict()

    (out / f"{split}_metrics.json").write_text(json.dumps(metrics, indent=2))
    df.to_csv(out / f"{split}_predictions.csv", index=False)
    plot_confusion(cm, classes, out / f"{split}_confusion.png",
                   f"{split}: acc {metrics['accuracy']:.3f}, macro-F1 {metrics['macro_f1']:.3f}")

    print(f"\n=== {split} ({len(y)} images) ===")
    print(classification_report(y, pred, labels=labels, target_names=classes, zero_division=0))
    print("Accuracy by gate:", {k: round(v, 3) for k, v in metrics["accuracy_by_gate"].items()})
    print("Accuracy by layout:", {k: round(v, 3) for k, v in metrics["accuracy_by_layout"].items()})
    print(f"Saved confusion matrix, metrics and predictions to {out}/")
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--index", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=2)
    a = ap.parse_args()
    run(a.ckpt, a.index, a.split, a.batch_size, a.num_workers)
