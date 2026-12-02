# Visual Verification of Breadboard Circuit Assembly

**A small-data computer vision study of visible assembly errors in AND and OR breadboard circuits.**

Computer Vision Course Project · New Uzbekistan University

| Student | Student ID |
|---|---|
| Mumtozmahal Salimova | **230004** |
| Dilrabo Orziqulova | **230005** |

We collected our own circuit photographs and investigated three practical questions:
Does focusing on the breadboard improve recognition? Does a correct reference help?
Can several views produce a better assembly decision?

Our strongest configuration reaches **54% five-class assembly accuracy** using four
views, compared with a **20% balanced-class baseline**. At the individual-photo level,
board-focused preprocessing improves accuracy from **34% to 48%**. The clearest
class-specific result is **92.5% recall for missing LEDs**. These scores come from
layout-held-out evaluation: photographs of a tested assembly are never used to train
that fold's model.

**[Read the four-page report](report/Breadboard_Assembly_Verification_Report.pdf)** ·
**[Explore the experiments](notebooks/CV_project_train.ipynb)** ·
**[Train the models](notebooks/train.ipynb)** ·
**[Download the original dataset](https://drive.google.com/drive/folders/1GbMSFpGeKMQyi7DiocoTalAlGKKm9YCp?usp=sharing)**

## Task

Given a circuit photograph and the intended gate type (AND or OR), predict its
assembly state. The circuits use push buttons, jumper wires, an LED, and a resistor.

| Label | Assembly condition |
|---|---|
| `correct` | Matches the intended circuit for that layout |
| `missing_wire` | One jumper wire is removed |
| `missing_led` | The LED is removed |
| `missing_resistor` | The resistor is removed |
| `incorrect_wire` | A wire end is placed in an incorrect breadboard row |

This is **five-class image classification**. Gate type is supplied as an input.
Component localization and electrical truth-table verification are outside the
completed experiment.

## Self-collected dataset

![Actual collected examples of the five assembly states](report/assets/dataset_examples.jpg)

*Top-view examples from AND/L1: correct, missing wire, missing LED, missing resistor,
and incorrect wire. These are actual saved board crops.*

| Property | Collection |
|---|---|
| Original photographs | **200** |
| Circuit types | AND and OR; 100 photographs each |
| Layouts | L1-L5 for each gate |
| Assembly states | 5 per gate/layout; **50 states** in total |
| Views per state | Back, front, left, top |
| Class balance | **40 photographs per class** |
| Evaluation groups | **5 layout families**, shared across both gates |

The collection follows **2 gates × 5 layouts × 5 states × 4 views = 200 photographs**.
L4 and L5 are physically rebuilt mirrored circuits, not digitally flipped copies.
The four views of one state are correlated observations, so we keep them together
when splitting data.

- **Original photographs:** [Google Drive collection](https://drive.google.com/drive/folders/1GbMSFpGeKMQyi7DiocoTalAlGKKm9YCp?usp=sharing).
- **Processed dataset:** [all 200 cached board crops](results/crops/).
- **Image metadata and labels:** [image index](results/index_with_crops.csv).
- **Collection audit:** [dataset summary](results/dataset_summary.json) and [counts](results/dataset_counts.csv).

Each cached image is under `results/crops/<gate folder>/<layout>/<class>/`.
The index records the relative image path, label, gate, layout, view, and crop metadata.
Most original photos are 12 megapixels; four OR/L1/correct photos have lower resolution.
No exact duplicate files were removed by the saved audit. The labels are image-level;
we did not collect component bounding-box or connectivity annotations.

## Method

All experiments use an **ImageNet-pretrained ResNet-18** with a five-class head.
The model receives the intended gate type as a two-element one-hot vector.
The last two residual stages and classification head are fine-tuned; earlier
encoder layers stay frozen.

| Experiment | Image input | Additional information |
|---|---|---|
| **A — full photograph** | Complete image, letterboxed to 448 × 448 | Intended gate type |
| **B — cropped board** | Detected breadboard, resized to 448 × 323 | Intended gate type |
| **C — crop + reference** | Query crop and a correct reference crop | Intended gate type and a correct photo of that layout |

For B and C, a pretrained **OWLv2** detector locates the board. We add a 12% margin
on every side, normalize landscape crops to portrait, and cache the results.
All 200 saved crops used detector boxes; no fallback crops were used. This is not
a measured detector accuracy because we do not have ground-truth boxes.

C uses a shared encoder and concatenates the query features, their absolute
difference from the reference features, and the gate indicator. References come
from the same gate/layout but a different view. At evaluation, this includes a
known-correct reference from the held-out layout, so C is a separate,
reference-assisted setting.

Training uses AdamW, separate learning rates for the head and backbone, cosine
learning-rate decay, dropout, weight decay, label smoothing, and validation-based
early stopping. Training-only augmentation includes flips, color jitter, and blur;
cropped inputs also use small affine perturbations. The report and source provide
the exact settings. A/B differ in resizing and crop-specific augmentation as well
as localization, so this is a comparison of preprocessing configurations rather
than an isolated crop-only ablation.

## Evaluation protocol

We use **five-fold leave-one-layout-family-out evaluation**:

- Test on one complete layout family, validate on the next family cyclically,
  and train on the remaining three.
- Keep both gates, every assembly state, and all views of a layout together.
- Use **120 training / 40 validation / 40 test photographs** per fold.
- Select the epoch by validation macro-F1, with validation loss breaking ties.
- Obtain exactly one out-of-fold prediction for each of the 200 original photos.

This evaluates transfer to a held-out layout rather than recognition of another
view of a training assembly. We also average the four views' class probabilities
to obtain one decision for each of the 50 assembly states. Assembly IDs are known
from the collection; automatic grouping of new incoming images is not evaluated.

The reported standard deviations describe the five fold accuracies. They are not
confidence intervals or repeated-seed uncertainty estimates. Macro-F1 is computed
from all pooled out-of-fold predictions.

## Results

### Overall comparison

| Experiment | Photo accuracy | Photo macro-F1 | Four-view assembly accuracy |
|---|---:|---:|---:|
| Balanced-class baseline | 20.0% | — | 20.0% |
| A — full photograph | 34.0% ± 8.6 pp | 0.337 | 46.0% ± 23.0 pp |
| **B — cropped board** | **48.0% ± 6.5 pp** | **0.450** | **54.0% ± 11.4 pp** |
| C — crop + reference | 47.5% ± 4.7 pp | 0.411 | 54.0% ± 8.9 pp |

The baseline is the exact majority-class accuracy on this balanced dataset;
uniform random guessing has the same expected accuracy. `pp` means percentage
points. Assembly evaluation uses four images, so it is a different input setting
from single-photo evaluation. C additionally receives correct reference images.

**Main findings**

1. **Board-focused inputs give the strongest single-photo result.** B correctly
   classifies 96/200 photos versus 68/200 for A: a **14 percentage-point gain**.
2. **Several views improve assembly decisions.** B reaches **27/50 correct
   assemblies (54%)**, versus 23/50 (46%) for A. B's assembly score is 2.7 times
   the 20% balanced-class baseline; this is a descriptive ratio, not a significance test.
3. **Missing LEDs are the best-recognized fault.** B detects **37/40 missing-LED
   photos**, giving **92.5% recall** and **0.881 F1**. With four views it recognizes
   all 10 missing-LED assemblies, although that subgroup is small.
4. **A reference alone does not resolve wiring errors.** C ties B's assembly
   accuracy but has slightly lower photo accuracy and macro-F1. The experiment
   identifies viewpoint alignment and component correspondence as useful next steps.

### Class-specific performance of B

| Assembly state | Precision | Recall | F1 |
|---|---:|---:|---:|
| Correct | 0.375 | 0.075 | 0.125 |
| Missing wire | 0.513 | 0.500 | 0.506 |
| **Missing LED** | **0.841** | **0.925** | **0.881** |
| Missing resistor | 0.407 | 0.275 | 0.328 |
| Incorrect wire | 0.305 | 0.625 | 0.410 |

![Confusion counts for the cropped-board classifier](report/assets/B_confusion.png)

*C = correct; MW = missing wire; ML = missing LED; MR = missing resistor;
IW = incorrect wire. Rows are true classes; columns are predictions.*

The model is stronger at recognizing an absent LED than verifying the exact row
of a connection. It recognizes only 3/40 correct-circuit photos, and 24/40 are
classified as incorrect wire. C recognizes no correct-circuit photos. Consequently,
a low rate of accepting faulty circuits should not be interpreted as reliable
verification: the model also rejects most correct circuits.

These are exploratory results from five layout families and one seed. The completed
project demonstrates the benefit of board-focused inputs under grouped evaluation,
while identifying fine connection reasoning and correct-circuit recognition as
remaining challenges.

## Reproduce and verify

### Inspect the submitted run

Open the [experiment notebook](notebooks/CV_project_train.ipynb)
for the saved experiment outputs. Saved numerical evidence is available in:

- [Experiment comparison](results/comparison.csv).
- [All summary metrics](results/all_summaries.json).
- [Per-photo probabilities for B](results/cv/B_cropped/oof_predictions.csv).
- [Per-fold results for B](results/cv/B_cropped/folds.csv).
- [Saved Grad-CAM visualization](results/gradcam_B_fold1.png).

Grad-CAM is a qualitative view of model attention, not a component-level fault
annotation or proof of correct localization.

### Check the numbers without a GPU

From the repository root:

```bash
python -m pip install -r requirements-verify.txt
python scripts/verify_results.py
```

The audit checks all supplied result-file hashes, the experiment notebook checksum,
readability of all 200 crops, labels and view counts, out-of-fold coverage, layout
membership, class probabilities, predictions, photo/assembly metrics, and fold
means and standard deviations. Its [saved output](results_verification.json)
records the verified results. It does not retrain the models or load checkpoints.

### Train the models in Colab

1. Open [the training notebook](notebooks/train.ipynb)
   in a fresh Google Colab GPU runtime.
2. Run cells in order. If automatic dataset download fails, set `DATA_DIR` to the
   mounted Drive folder containing both gate folders, or use a dataset ZIP.
3. Keep the five layout families and default settings to reproduce the protocol.

The repository includes **one fold-1 checkpoint per experiment**, all 15 training
histories, and every out-of-fold prediction. The other 12 checkpoints and an
all-data final model are not included. Absolute Colab paths in saved CSVs are
provenance records; use `relative_path` to locate local data. Detailed instructions
are in [the reproduction guide](REPRODUCIBILITY.md).

## Submission contents

| Required deliverable | Location |
|---|---|
| Implementation and code | [Notebook](notebooks/train.ipynb), [standalone pipeline](src/pipeline.py) |
| Self-collected dataset | [Original photo collection](https://drive.google.com/drive/folders/1GbMSFpGeKMQyi7DiocoTalAlGKKm9YCp?usp=sharing), [200 processed photos](results/crops/) |
| Experimental results | [Results directory](results/), [verification](results_verification.json) |
| Four-page research report | [PDF](report/Breadboard_Assembly_Verification_Report.pdf), [editable manuscript](report/manuscript.md) |

## References

1. K. He et al. *Deep Residual Learning for Image Recognition.* CVPR, 2016.
   [Paper](https://arxiv.org/abs/1512.03385).
2. M. Minderer, A. Gritsenko, and N. Houlsby. *Scaling Open-Vocabulary Object Detection.*
   NeurIPS, 2023. [Paper](https://arxiv.org/abs/2306.09683).
3. R. R. Selvaraju et al. *Grad-CAM: Visual Explanations from Deep Networks via
   Gradient-Based Localization.* ICCV, 2017. [Paper](https://arxiv.org/abs/1610.02391).
