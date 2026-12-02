"""Grad-CAM heatmaps: which part of the photo made the model decide?

  python -m src.gradcam --ckpt runs/resnet18/best.pt --split test --n 16

Saves one overlay per image plus a grid (gradcam_grid.png) into <run>/gradcam_<split>/.
Mistakes are shown first. A good model should light up the LED, resistor or wire ends,
not the table, the background or the loose wire loops.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from .common import IMAGENET_MEAN, IMAGENET_STD, load_rgb  # noqa: E402
from .models import build_model  # noqa: E402
from .transforms import eval_transform  # noqa: E402


def target_layer(model, arch):
    if arch.startswith("resnet"):
        return model.layer4
    return model.features[-1]  # efficientnet / convnext / mobilenet


class GradCAM:
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        layer.register_forward_hook(self._hook)

    def _hook(self, _module, _inp, out):
        self.acts = out
        out.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, x, class_idx=None):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        probs = torch.softmax(logits, 1)[0]
        c = int(probs.argmax()) if class_idx is None else class_idx
        logits[0, c].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.detach().cpu().numpy(), c, float(probs[c].detach())


def denorm(x):
    img = x[0].cpu().permute(1, 2, 0).numpy() * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
    return np.clip(img, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--index", default=None, help="defaults to the index used for training")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=16, help="how many images to explain")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg, classes = ckpt["config"], ckpt["classes"]
    model, _ = build_model(cfg["arch"], len(classes), pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    cam = GradCAM(model, target_layer(model, cfg["arch"]))
    tf = eval_transform(cfg["img_size"])

    run_dir = Path(args.ckpt).parent
    pred_csv = run_dir / f"{args.split}_predictions.csv"
    if pred_csv.exists():  # mistakes first, then a spread of correct ones per class
        df = pd.read_csv(pred_csv)
        wrong = df[~df.correct_pred]
        right = df[df.correct_pred].groupby("label", group_keys=False).apply(
            lambda g: g.sample(min(len(g), 3), random_state=args.seed))
        df = pd.concat([wrong, right]).head(args.n)
    else:
        df = pd.read_csv(args.index or cfg["index"])
        df = df[(df.split == args.split) & (df.get("augmented", 0) == 0)]
        df = df.sample(min(len(df), args.n), random_state=args.seed)

    out = run_dir / f"gradcam_{args.split}"
    out.mkdir(exist_ok=True)
    panels = []
    for _, row in df.iterrows():
        x = tf(load_rgb(row.path)).unsqueeze(0).to(device).requires_grad_(True)
        heat, c, p = cam(x)
        img = denorm(x.detach())
        title = f"true: {row.label}\npred: {classes[c]} ({p:.2f})"
        ok = row.label == classes[c]
        fig, ax = plt.subplots(1, 2, figsize=(8, 4.3))
        ax[0].imshow(img)
        ax[1].imshow(img)
        ax[1].imshow(heat, cmap="jet", alpha=0.45)
        for a in ax:
            a.axis("off")
        fig.suptitle(title, color="black" if ok else "red")
        fig.tight_layout()
        fig.savefig(out / f"{Path(row.path).stem}.png", dpi=110)
        plt.close(fig)
        panels.append((img, heat, title, ok))

    cols = 4
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.6, rows * 3.9), squeeze=False)
    for a in axes.flat:
        a.axis("off")
    for a, (img, heat, title, ok) in zip(axes.flat, panels):
        a.imshow(img)
        a.imshow(heat, cmap="jet", alpha=0.45)
        a.set_title(title, fontsize=8, color="black" if ok else "red")
    fig.suptitle(f"Grad-CAM ({args.split}); red titles = wrong predictions")
    fig.tight_layout()
    fig.savefig(out / "gradcam_grid.png", dpi=130)
    plt.close(fig)
    print(f"Saved {len(panels)} Grad-CAM overlays and gradcam_grid.png to {out}/")


if __name__ == "__main__":
    main()
