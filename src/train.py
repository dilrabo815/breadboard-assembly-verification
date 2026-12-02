"""Train a breadboard-assembly classifier with train/val splits, then evaluate on test.

  python -m src.train --arch resnet18 --epochs 30 --out runs/resnet18
  python -m src.train --index data/index_aug.csv ...   # also use offline augmented copies

Stage 1 trains only the new head (backbone frozen) for --freeze-epochs; stage 2
fine-tunes the whole network with a lower learning rate. The checkpoint with the best
validation macro-F1 is kept, and training stops early if it stops improving.
"""
import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from . import evaluate  # noqa: E402
from .common import CLASSES  # noqa: E402
from .dataset import BreadboardDataset  # noqa: E402
from .models import ARCHS, build_model  # noqa: E402
from .transforms import eval_transform, train_transform  # noqa: E402


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, device, criterion, optimizer=None, scaler=None):
    train = optimizer is not None
    model.train(train)
    total_loss, preds, ys = 0.0, [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(train), torch.autocast(device_type=device, enabled=scaler is not None):
            logits = model(x)
            loss = criterion(logits, y)
        if train:
            optimizer.zero_grad(set_to_none=True)
            if scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * len(y)
        preds.append(logits.argmax(1).cpu())
        ys.append(y.cpu())
    preds, ys = torch.cat(preds).numpy(), torch.cat(ys).numpy()
    return (total_loss / len(ys), (preds == ys).mean(),
            f1_score(ys, preds, labels=list(range(len(CLASSES))), average="macro", zero_division=0))


def make_optimizer(model, head, lr, wd, backbone_frozen):
    head_params = list(head.parameters())
    head_ids = {id(p) for p in head_params}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    for p in backbone:
        p.requires_grad = not backbone_frozen
    groups = [{"params": head_params, "lr": lr}]
    if not backbone_frozen:
        groups.append({"params": backbone, "lr": lr * 0.1})
    return torch.optim.AdamW(groups, weight_decay=wd)


def plot_history(hist, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(hist.epoch, hist.train_loss, label="train")
    axes[0].plot(hist.epoch, hist.val_loss, label="val")
    axes[0].set_title("Loss")
    axes[1].plot(hist.epoch, hist.train_f1, label="train macro-F1")
    axes[1].plot(hist.epoch, hist.val_f1, label="val macro-F1")
    axes[1].plot(hist.epoch, hist.val_acc, label="val accuracy", linestyle="--")
    axes[1].set_title("Scores")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--arch", default="resnet18", choices=list(ARCHS))
    ap.add_argument("--img-size", type=int, default=448,
                    help="wire-placement errors are small; keep this high (384-512)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--freeze-epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="runs/exp")
    ap.add_argument("--no-augment", action="store_true",
                    help="baseline: train without augmentation (for comparison in the report)")
    return ap


def run(args):
    """Train, keep the best checkpoint, evaluate on val and test. Returns the test metrics."""
    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    tf = eval_transform(args.img_size) if args.no_augment else train_transform(args.img_size)
    train_ds = BreadboardDataset(args.index, "train", tf, include_augmented=not args.no_augment)
    val_ds = BreadboardDataset(args.index, "val", eval_transform(args.img_size), include_augmented=False)
    print(f"device={device}  train={len(train_ds)}  val={len(val_ds)}")
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise SystemExit("Empty train or val split. Run scripts/make_splits.py first.")

    kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=device == "cuda")
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=len(train_ds) > args.batch_size, **kw)
    val_loader = DataLoader(val_ds, **kw)

    # Class weights so a rarer class still counts in the loss
    counts = np.bincount(train_ds.targets, minlength=len(CLASSES)).astype(float)
    weights = counts.sum() / (len(CLASSES) * np.maximum(counts, 1))
    print("train class counts:", dict(zip(CLASSES, counts.astype(int))))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device),
                                    label_smoothing=args.label_smoothing)

    model, head = build_model(args.arch, len(CLASSES), pretrained=not args.no_pretrained)
    model.to(device)
    scaler = torch.amp.GradScaler() if device == "cuda" else None

    frozen = args.freeze_epochs > 0
    optimizer = make_optimizer(model, head, args.lr, args.weight_decay, backbone_frozen=frozen)
    scheduler = None

    best_f1, best_epoch, bad, history = -1.0, 0, 0, []
    for epoch in range(1, args.epochs + 1):
        if frozen and epoch == args.freeze_epochs + 1:
            frozen = False
            optimizer = make_optimizer(model, head, args.lr * 0.3, args.weight_decay, backbone_frozen=False)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs - epoch + 1)
            print("-- unfroze backbone --")
        elif scheduler is None and not frozen:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

        t0 = time.time()
        tr_loss, tr_acc, tr_f1 = run_epoch(model, train_loader, device, criterion, optimizer, scaler)
        va_loss, va_acc, va_f1 = run_epoch(model, val_loader, device, criterion)
        if scheduler and not frozen:
            scheduler.step()

        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc, train_f1=tr_f1,
                            val_loss=va_loss, val_acc=va_acc, val_f1=va_f1))
        mark = ""
        if va_f1 > best_f1:
            best_f1, best_epoch, bad = va_f1, epoch, 0
            torch.save({"model": model.state_dict(), "config": vars(args), "classes": CLASSES,
                        "epoch": epoch, "val_f1": va_f1}, out / "best.pt")
            mark = "  * saved"
        else:
            bad += 1
        print(f"ep {epoch:3d} | train loss {tr_loss:.3f} acc {tr_acc:.3f} f1 {tr_f1:.3f} | "
              f"val loss {va_loss:.3f} acc {va_acc:.3f} f1 {va_f1:.3f} | {time.time() - t0:.0f}s{mark}")
        if bad >= args.patience and not frozen:
            print(f"Early stopping: no val improvement for {args.patience} epochs.")
            break

    hist = pd.DataFrame(history)
    hist.to_csv(out / "history.csv", index=False)
    plot_history(hist, out / "curves.png")
    print(f"\nBest val macro-F1 {best_f1:.3f} at epoch {best_epoch}. Checkpoint: {out / 'best.pt'}")
    gap = hist.train_f1.iloc[best_epoch - 1] - best_f1
    if gap > 0.15:
        print(f"Note: train F1 is {gap:.2f} above val F1 at the best epoch, a sign of overfitting. "
              "More sessions/layouts help more than more epochs.")

    evaluate.run(out / "best.pt", args.index, "val", args.batch_size, args.num_workers)
    return evaluate.run(out / "best.pt", args.index, "test", args.batch_size, args.num_workers)


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
