# Visual Verification of Breadboard Circuit Assembly

Computer Vision course project, New Uzbekistan University.
Team: Dilrabo Orziqulova, Mumtozmahal Salimova.

From one photo of a breadboard, the model checks whether a logic-gate circuit (AND / OR,
built with push buttons, a resistor and an LED) is assembled correctly, or which mistake it has.

| Class | Meaning |
|---|---|
| `correct` | Matches the reference circuit for that layout |
| `missing_wire` | One jumper wire removed |
| `missing_led` | LED removed |
| `missing_resistor` | Resistor removed |
| `incorrect_wire` | A wire end moved to a row that breaks the circuit |

## Dataset

**Photos (Google Drive):** https://drive.google.com/drive/folders/1GbMSFpGeKMQyi7DiocoTalAlGKKm9YCp?usp=sharing

200 photos: 2 gates (AND, OR) × 5 builds (3 builds + 2 mirrored) × 5 classes × 4 views
(left, top, front, back). The Colab notebook downloads them from this link automatically.
To get them locally: `pip install gdown && gdown --folder "<link above>" -O data/raw`

## Data layout

```
data/raw/
  and/  correct/  missing_wire/  missing_led/  missing_resistor/  incorrect_wire/
  or/   correct/  missing_wire/  missing_led/  missing_resistor/  incorrect_wire/
```

File names: `{gate}_L{build}_{class}_{view}.jpg`, e.g. `and_L5_incorrect_wire_left.jpg`
(views: `left`, `top`, `front`, `back`). All photos of one build stay in the same split, so
near-identical views never appear in both train and test. If a build is photographed again in a
second sitting, add a session: `and_L5_s02_incorrect_wire_left.jpg`.

## Pipeline

```bash
pip install -r requirements.txt
python scripts/build_index.py                 # scan photos -> data/index.csv
python scripts/make_splits.py                 # grouped train/val/test (~70/15/15)
#   or: python scripts/make_splits.py --test-layout L3   (hold out an unseen layout)
python scripts/augment_offline.py --copies 5  # optional: augmented copies of TRAIN images only
python -m src.train --index data/index_aug.csv --arch resnet18 --out runs/resnet18
python -m src.evaluate --ckpt runs/resnet18/best.pt --split test
python -m src.gradcam --ckpt runs/resnet18/best.pt --split test     # heatmaps

# 5-fold cross-validation by build (each build tested once; mean ± std)
python -m src.cross_validate --folds 5 --arch resnet18 --out runs/cv_resnet18
python -m src.cross_validate --folds 5 --arch resnet18 --no-augment --out runs/cv_noaug   # ablation
```

On Colab, use `notebooks/colab_train.ipynb`.

### Against overfitting
- **Split by assembly session**, not by photo, so the test score is honest.
- **Augmentation only after splitting**, train set only: flips, small rotation, shift, scale and
  perspective, brightness, contrast and saturation changes, blur and noise. No large crops, colour
  removal or erasing, because those could change the true label (for example, cut off a wire).
- On-the-fly augmentation every epoch, plus optional fixed offline copies.
- ImageNet-pretrained backbone, head-only warm-up, then fine-tuning at a lower learning rate.
- Dropout, weight decay, label smoothing, class-weighted loss.
- Early stopping on validation macro-F1; the best checkpoint is kept.

### Evaluation
- **Cross-validation by build**: with ~10 builds a single test split holds only ~2 builds, so
  results are reported as mean ± std over 5 folds, each testing on different builds.
- **Grad-CAM** shows which image regions drove each prediction, to check the model looks at the
  components rather than the background.
- **Ablations**: with vs. without augmentation, ResNet-18 vs. EfficientNet-B0.

### Outputs (`runs/<name>/`)
`best.pt`, `history.csv`, `curves.png`, and for val and test: `*_metrics.json` (accuracy, macro-F1,
per-class scores, accuracy by gate and by layout), `*_confusion.png`, `*_predictions.csv`,
`gradcam_<split>/`. Cross-validation adds `cv_summary.json`, `cv_folds.csv`, `cv_confusion.png`.
