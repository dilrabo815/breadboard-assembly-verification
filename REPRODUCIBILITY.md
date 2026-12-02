# Experimental Reproducibility

**Mumtozmahal Salimova — 230004**  
**Dilrabo Orziqulova — 230005**  
Computer Vision Course Project, New Uzbekistan University.

## Project structure

| Location | Contents |
|---|---|
| `notebooks/CV_project_train.ipynb` | Experiment notebook with saved training logs, plots, and predictions |
| `notebooks/train.ipynb` | Notebook for running the complete training and evaluation workflow |
| `src/pipeline.py` | Board localization, preprocessing, classification, evaluation, and visualization |
| `results/` | Dataset audit, experiment summaries, predictions, training histories, and figures |
| `results/crops/` | 200 processed photographs, organized by gate, layout, and assembly state |
| `results/cv/*/oof_predictions.csv` | Five-class probabilities and one held-out prediction per photograph |
| `results/cv/*/folds.csv` | Training/validation/test layout schedule, selected epochs, and fold metrics |
| `results/cv/*/fold*/history.csv` | All five fold training histories for each experiment |
| `results/cv/*/fold1/best.pt` | Fold-1 checkpoint for each of the three experiments |
| `scripts/verify_results.py` | CPU audit of image integrity, fold membership, and saved metrics |
| `artifact_manifest.json` | SHA-256 checksums of the experiment notebook and result files |
| `results_verification.json` | Results of the artifact and metric verification |
| `report/` | Four-page research report, editable manuscript, figures, and PDF build script |

## Dataset access

The full-resolution photographs are available in the
[dataset collection](https://drive.google.com/drive/folders/1GbMSFpGeKMQyi7DiocoTalAlGKKm9YCp?usp=sharing).
The repository contains all 200 processed board photographs and their metadata.

The dataset contains 2 gates, 5 layouts per gate, 5 states per layout, and 4 views
per state. There are 50 assembly states, with 40 photographs per class. The five
layout families are shared across both gates when forming evaluation groups.
L4 and L5 are physically rebuilt mirrored layouts.

Use the index's `relative_path` field to locate photographs. For example:

```python
from pathlib import Path

relative_path = 'and gate/L1/correct/and_L1_correct_top.jpg'
crop = (Path('results/crops') / relative_path).with_suffix('.jpg')
```

The saved tables also record absolute Colab paths from the experiment runtime.
Those paths are provenance records and need not exist on a new machine.

## Run the training workflow

1. Open `notebooks/train.ipynb` in a fresh Google Colab GPU runtime.
2. Run the settings and dependency cells. The default dataset source is the
   shared collection. If automatic download is unavailable, set `DATA_DIR` to
   the mounted folder containing `and gate/` and `or gate/`, or choose the ZIP
   dataset source.
3. Run the dataset audit and board localization cells. Review the crop sheet
   before training to confirm that the board and component endpoints are visible.
4. Run experiments A, B, and C using the same five layout-held-out folds.
5. Export the new run's summaries, predictions, and plots, and compare them with
   `results/comparison.csv`.

Model weights are downloaded for board localization and ImageNet initialization,
so an internet connection is required. The dependency list is in
`requirements.txt`; the experiment runtime inventory is in `results/environment.txt`.
GPU operations and library differences can cause a new training run to produce
different results. Saved scores are computed from the experiment logs and out-of-fold prediction
files included in the repository.

## Shared experiment settings

| Setting | Value |
|---|---|
| Backbone | ImageNet-pretrained ResNet-18 |
| Trainable encoder stages | Last two residual stages |
| Classifier input | Image features and a two-element gate indicator |
| Optimizer | AdamW |
| Learning rates | Head: 0.001; trainable encoder: 0.0001 |
| Weight decay | 0.0001 |
| Batch size | 16 |
| Maximum epochs / early-stopping patience | 30 / 8 |
| Checkpoint selection | Validation macro-F1, with validation loss breaking ties |
| Label smoothing / dropout | 0.1 / 0.3 |
| Learning-rate schedule | Cosine annealing |
| Seed | 42 |
| Full-photo input | 448 × 448, letterboxed |
| Board-crop input | 448 × 323 |
| Crop margin | 12% on each side |

Training-only augmentation uses horizontal/vertical flips, color jitter, and
occasional blur. Cropped inputs additionally use small affine transformations.
Validation and test images use deterministic preprocessing.

## Evaluation

Each fold tests one complete layout family, validates on the next family
cyclically, and trains on the remaining three. This gives 120 training,
40 validation, and 40 test photographs per fold. Both gates and all four views
of an assembly stay together. Every photograph is tested once.

For four-view evaluation, average the class probabilities of the known views
of each assembly and select the highest-probability class. This produces
50 assembly decisions. It is a different input setting from single-photo
classification and assumes that assembly IDs are available.

| Experiment | Correct photo predictions | Correct assembly predictions |
|---|---:|---:|
| A: full photograph | 68/200 | 23/50 |
| B: cropped board | 96/200 | 27/50 |
| C: crop with reference | 95/200 | 27/50 |

Accuracy standard deviations are computed across the five fold accuracies with
`ddof=1`. Macro-F1 is computed over pooled out-of-fold predictions. The folds use
overlapping training sets, and the study uses one seed; fold deviations are
therefore descriptive rather than confidence intervals.

C receives a known-correct reference from the same gate and layout but a different
viewpoint, including references from the held-out layout at evaluation. It uses
additional labelled reference information. A/B also differ in aspect-ratio
normalization and crop-specific augmentation, so their difference evaluates a
preprocessing configuration rather than an isolated localization ablation.

## Check the saved results

From the repository root:

```bash
python -m pip install -r requirements-verify.txt
python scripts/verify_results.py
```

The audit verifies file hashes, readable crops, image labels and views,
out-of-fold coverage, group membership, probability sums, argmax predictions,
photo and assembly metrics, and the fold means and sample standard deviations.
The audit runs on CPU without loading PyTorch. It checks the saved evidence;
it does not retrain the models or independently validate physical circuit labels.

The repository includes three fold-1 checkpoints and all 15 fold training
histories. The other 12 checkpoints and an all-data final model are not included.
A saved checkpoint should be loaded using the matching architecture and
configuration in `src/pipeline.py`.

## Generate the report

```bash
python -m pip install reportlab matplotlib numpy pandas Pillow
python report/build_report.py
```

This creates `report/Breadboard_Assembly_Verification_Report.pdf` and updates the
editable manuscript. Tables and figures use the saved experiment results.
