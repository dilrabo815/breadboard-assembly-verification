"""Self-contained breadboard classification pipeline. See the companion Colab notebook."""
from pathlib import Path
import csv
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
import random
import re
import shutil
import textwrap
import time
import zipfile

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

CLASSES = ['correct', 'missing_wire', 'missing_led', 'missing_resistor', 'incorrect_wire']
GATES = ['and', 'or']
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.heic', '.heif'}
ALIASES = {
    'correct': 'correct', 'ok': 'correct', 'no_error': 'correct',
    'missing_wire': 'missing_wire', 'missingwire': 'missing_wire', 'missing_wirre': 'missing_wire',
    'no_wire': 'missing_wire', 'missing_led': 'missing_led', 'missingled': 'missing_led',
    'missng_led': 'missing_led', 'no_led': 'missing_led',
    'missing_resistor': 'missing_resistor', 'missingresistor': 'missing_resistor',
    'no_resistor': 'missing_resistor', 'incorrect_wire': 'incorrect_wire',
    'incorrect_wire_placed': 'incorrect_wire', 'incorrect_wire_placement': 'incorrect_wire',
    'wrong_wire': 'incorrect_wire', 'wrong_wire_row': 'incorrect_wire',
    'misplaced_wire': 'incorrect_wire', 'wrong_connection': 'incorrect_wire',
}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding='utf-8')


def key(s):
    return re.sub(r'[\s-]+', '_', str(s).strip().lower())


def label_of(parts, stem):
    for part in reversed(parts):
        if key(part) in ALIASES:
            return ALIASES[key(part)]
    s = '_' + key(stem) + '_'
    for alias in sorted(ALIASES, key=len, reverse=True):
        if '_' + alias + '_' in s:
            return ALIASES[alias]
    return None


def gate_of(parts, stem):
    for part in list(parts) + [stem]:
        m = re.match(r'^(and|or)(?:$|[\s_-]|gate)', str(part), re.I)
        if m:
            return m.group(1).lower()
    return None


def rgb(path):
    if Path(path).suffix.lower() in {'.heic', '.heif'}:
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
        except ImportError as e:
            raise ValueError('HEIC image needs pillow-heif; install it or convert to JPEG.') from e
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert('RGB')


def build_token(stem, parents):
    # L<n> filenames used by this project, or B<n>/build<n>/round<n> folders.
    pattern = r'(?:^|[_\s-])(L\d+|B\d+|build[_ -]?\d+|round[_ -]?\d+)(?=$|[_\s.-])'
    for s in [stem] + list(reversed(parents)):
        m = re.search(pattern, str(s), re.I)
        if m:
            token = re.sub(r'[_\s-]', '', m.group(1)).upper()
            prefix = re.match(r'[A-Z]+', token).group()
            return prefix + str(int(re.search(r'\d+', token).group()))
    return None


def scan_dataset(root, output, family_map=None):
    """Validate images; preserve build groups, merge exact duplicate/flip families."""
    root, output = Path(root).expanduser().resolve(), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if not root.is_dir():
        raise ValueError(f'Dataset directory does not exist: {root}')
    family_map = {str(k).upper(): str(v).upper() for k, v in (family_map or {}).items()}
    def family(b):
        seen = set()
        while b in family_map:
            if b in seen:
                raise ValueError('Cycle in FAMILY_MAP. Map related builds to one parent without cycles.')
            seen.add(b)
            b = family_map[b]
        return b
    rows, issues = [], []
    for path in sorted(root.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS or '__MACOSX' in path.parts:
            continue
        rel = path.relative_to(root)
        label = label_of(rel.parts[:-1], path.stem)
        gate = gate_of(rel.parts[:-1], path.stem)
        build = build_token(path.stem, rel.parts[:-1])
        if not label or not gate or not build:
            issues.append({'path': str(rel), 'issue': f'missing label/gate/build: {label}/{gate}/{build}'})
            continue
        try:
            im = rgb(path)
            width, height = im.size
            if min(width, height) < 32:
                raise ValueError('image is smaller than 32 pixels')
            # Invariant to exact digital flips. Lossy recompressions require FAMILY_MAP.
            small = im.resize((256, 256), Image.Resampling.BILINEAR)
            variants = [small, ImageOps.mirror(small), ImageOps.flip(small),
                        small.transpose(Image.Transpose.ROTATE_180)]
            visual_hash = min(hashlib.sha256(v.tobytes()).hexdigest() for v in variants)
            byte_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        except Exception as e:
            issues.append({'path': str(rel), 'issue': f'unreadable image: {e}'})
            continue
        view = next((v for v in ['left', 'top', 'front', 'back', 'right', 'overhead']
                     if re.search(r'(?:^|[_\s-])' + v + r'(?:$|[_\s-])', path.stem, re.I)), 'unknown')
        rows.append(dict(path=str(path), relative_path=rel.as_posix(), gate=gate, label=label,
                         build=build, family=family(build), view=view, width=width, height=height,
                         byte_hash=byte_hash, visual_hash=visual_hash))
    pd.DataFrame(issues, columns=['path', 'issue']).to_csv(output / 'dataset_issues.csv', index=False)
    if issues:
        preview = '\n'.join(str(x) for x in issues[:8])
        raise ValueError(f'{len(issues)} images need correction. See dataset_issues.csv.\n{preview}\n'
                         'Use and/<class>/and_L1_correct_top.jpg or B01/AND/<class>/<original name>. '
                         'HEIC files may need pillow-heif or conversion to JPEG.')
    if not rows:
        raise ValueError(f'No labeled images under {root}. Select the parent of both and/ and or/ folders.')
    df = pd.DataFrame(rows)
    # Identical pixels must not have contradictory labels for the same intended gate.
    conflicts = df.groupby(['gate', 'visual_hash'])['label'].nunique()
    if (conflicts > 1).any():
        bad = set(conflicts[conflicts > 1].index)
        df[[tuple(x) in bad for x in df[['gate', 'visual_hash']].to_numpy()]].to_csv(
            output / 'conflicting_labels.csv', index=False)
        raise ValueError('Identical/flipped images have contradictory labels. See conflicting_labels.csv.')
    parent = {x: x for x in df.family.unique()}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for _, same in df.groupby('visual_hash'):
        families = same.family.unique()
        for f in families[1:]:
            parent[find(f)] = find(families[0])
    df['group'] = df.family.map(find)
    duplicate_mask = df.duplicated(['gate', 'label', 'byte_hash'], keep='first')
    df[duplicate_mask].to_csv(output / 'removed_exact_duplicates.csv', index=False)
    df = df[~duplicate_mask].reset_index(drop=True)
    missing = [(g, c) for g in GATES for c in CLASSES if not ((df.gate == g) & (df.label == c)).any()]
    if missing:
        raise ValueError(f'Missing gate/category combinations: {missing}. Fix collection or folder labels.')
    df.to_csv(output / 'index_before_split.csv', index=False)
    pd.crosstab([df.gate, df.label], df.build).to_csv(output / 'dataset_counts.csv')
    summary = {'n_images': len(df), 'n_build_families': int(df.group.nunique()),
               'n_gate_builds': int(df[['gate', 'build']].drop_duplicates().shape[0]),
               'class_counts': df.label.value_counts().to_dict(),
               'gate_counts': df.gate.value_counts().to_dict(), 'family_map': family_map,
               'removed_exact_duplicates': int(duplicate_mask.sum()),
               'grouping': 'build family shared across gates; repeat sessions kept together; exact flip families merged'}
    write_json(output / 'dataset_summary.json', summary)
    return df, summary


def split_dataset(df, output, seed=42, val_frac=.2, test_frac=.2):
    """Search group assignments; never fall back to splitting individual images."""
    groups = sorted(df.group.unique())
    n = len(groups)
    if n < 3:
        raise ValueError(f'Only {n} independent build families. At least 3 are needed for train/val/test. '
                         'Do not split related photographs to bypass this check.')
    nt = max(1, min(round(n * test_frac), n - 2))
    nv = max(1, min(round(n * val_frac), n - nt - 1))
    rng = np.random.default_rng(seed)
    best, best_score = None, float('inf')
    for _ in range(1500):
        order = rng.permutation(groups)
        tests, vals = set(order[:nt]), set(order[nt:nt + nv])
        split = df.group.map(lambda g: 'test' if g in tests else 'val' if g in vals else 'train')
        score = 0
        for s, target in [('train', 1-val_frac-test_frac), ('val', val_frac), ('test', test_frac)]:
            part = df[split == s]
            score += abs(len(part)/len(df) - target)
            score += 100 * len(set(CLASSES) - set(part.label))
            score += 10 * len(set(GATES) - set(part.gate))
        if score < best_score:
            best, best_score = split.copy(), score
    result = df.copy()
    result['split'] = best
    for s in ['train', 'val', 'test']:
        absent = set(CLASSES) - set(result.loc[result.split == s, 'label'])
        if absent:
            raise ValueError(f'Cannot form grouped splits with all classes: {s} lacks {absent}. Collect more builds.')
    assert result.groupby('group').split.nunique().max() == 1
    assert result.groupby('visual_hash').split.nunique().max() == 1
    result.to_csv(Path(output) / 'index.csv', index=False)
    result[['relative_path', 'gate', 'label', 'build', 'group', 'split']].to_csv(
        Path(output) / 'split_manifest.csv', index=False)
    return result


def contact_sheet(df, path, n=15, title='Dataset examples', prediction=False):
    if df.empty:
        fig, ax = plt.subplots(figsize=(7, 2))
        ax.text(.5, .5, 'No misclassifications in this split.', ha='center', va='center')
        ax.axis('off')
    else:
        sample = df.head(n)
        cols, nr = min(4, len(sample)), math.ceil(len(sample)/4)
        fig, axes = plt.subplots(nr, cols, figsize=(cols*3.2, nr*3.1), squeeze=False)
        for a in axes.flat:
            a.axis('off')
        for a, (_, row) in zip(axes.flat, sample.iterrows()):
            a.imshow(rgb(row.path))
            caption = f'{row.gate} / {row.label}\n{row.build} / {row['view']}'
            if prediction:
                caption = f'true: {row.label}\npred: {row.prediction} ({row.score:.2f})\n{row.gate} / {row.build}'
            a.set_title(caption, fontsize=8)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def torch_imports():
    import torch
    import torch.nn as nn
    from torchvision import models, transforms
    return torch, nn, models, transforms


class Letterbox:
    def __init__(self, size):
        self.size = int(size)
    def __call__(self, im):
        w, h = im.size
        scale = self.size / max(w, h)
        resized = im.resize((max(1, round(w*scale)), max(1, round(h*scale))), Image.Resampling.BILINEAR)
        canvas = Image.new('RGB', (self.size, self.size), (124, 116, 104))
        canvas.paste(resized, ((self.size-resized.width)//2, (self.size-resized.height)//2))
        return canvas


def seed_all(seed):
    torch, _, _, _ = torch_imports()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def confusion_figure(cm, path, title):
    fig, ax = plt.subplots(figsize=(7, 5.6))
    ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30, ha='right')
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    ax.set_xlabel('Predicted class'); ax.set_ylabel('True class'); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path,dpi=150); plt.close(fig)



# =====================================================================================
# v2 additions: breadboard cropping, image cache, reference comparison, cross-validation,
# view aggregation. Everything below is new relative to the first notebook.
# =====================================================================================

def _save_jpg(im, path, max_side):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = im.size
    s = min(1.0, max_side / max(w, h))
    if s < 1:
        im = im.resize((round(w * s), round(h * s)), Image.Resampling.LANCZOS)
    im.save(path, quality=93)
    return im.size


def cache_full_photos(df, out_dir, max_side=1024):
    """Downsized copies of the whole photos (for the uncropped baseline). Decoding 12 MP
    JPEGs every epoch was the main cost in the first notebook (~37 s/epoch)."""
    df = df.copy()
    paths = []
    for _, r in df.iterrows():
        p = Path(out_dir) / r.relative_path
        p = p.with_suffix('.jpg')
        if not p.exists():
            _save_jpg(rgb(r.path), p, max_side)
        paths.append(str(p))
    df['full_path'] = paths
    return df


class BoardDetector:
    """Zero-shot breadboard detector (OWLv2). Boxes are returned in original pixels."""

    def __init__(self, device=None, model_id='google/owlv2-base-patch16-ensemble',
                 queries=('a white solderless breadboard with many holes', 'a breadboard',
                          'an electronic breadboard')):
        import torch
        from transformers import Owlv2Processor, Owlv2ForObjectDetection
        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.proc = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id).to(self.device).eval()
        self.queries = list(queries)

    def __call__(self, im, work_side=1024):
        torch = self.torch
        w, h = im.size
        s = min(1.0, work_side / max(w, h))
        small = im.resize((round(w * s), round(h * s))) if s < 1 else im
        inp = self.proc(text=[self.queries], images=small, return_tensors='pt').to(self.device)
        with torch.no_grad():
            out = self.model(**inp)
        side = max(small.size)  # OWLv2 pads to a square; boxes refer to the padded square
        post = getattr(self.proc, 'post_process_object_detection', None) or \
            self.proc.image_processor.post_process_object_detection
        r = post(out, threshold=0.0, target_sizes=torch.tensor([[side, side]]))[0]
        boxes = r['boxes'].cpu().numpy() / s
        scores = r['scores'].cpu().numpy()
        return boxes, scores


def _plausible(box, w, h):
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    if bw <= 0 or bh <= 0:
        return False
    area = bw * bh / (w * h)
    aspect = max(bw, bh) / min(bw, bh)
    return 0.02 <= area <= 0.85 and aspect <= 3.0


def crop_boards(df, out_dir, margin=0.12, max_side=768, min_score=0.10,
                manual_boxes=None, detector=None):
    """Crop every photo to the breadboard (+margin), rotate so the board is portrait,
    save downsized crops. Returns df with crop_path, crop_box, crop_score, crop_method.

    manual_boxes: {file name: (x0, y0, x1, y1) as fractions of the photo} overrides detection.
    """
    manual_boxes = {Path(k).name: v for k, v in (manual_boxes or {}).items()}
    df = df.copy()
    det = detector or BoardDetector()
    rows = []
    for i, r in df.reset_index(drop=True).iterrows():
        im = rgb(r.path)
        w, h = im.size
        name = Path(r.path).name
        if name in manual_boxes:
            fx0, fy0, fx1, fy1 = manual_boxes[name]
            box, score, method = (fx0 * w, fy0 * h, fx1 * w, fy1 * h), 1.0, 'manual'
        else:
            boxes, scores = det(im)
            order = np.argsort(-scores)
            box, score, method = None, 0.0, 'center_fallback'
            for j in order[:10]:
                if scores[j] < min_score:
                    break
                if _plausible(boxes[j], w, h):
                    box, score, method = tuple(float(v) for v in boxes[j]), float(scores[j]), 'owlv2'
                    break
            if box is None:  # keep the middle 70% rather than failing
                box = (0.15 * w, 0.15 * h, 0.85 * w, 0.85 * h)
        x0, y0, x1, y1 = box
        mx, my = margin * (x1 - x0), margin * (y1 - y0)
        x0, y0 = max(0, x0 - mx), max(0, y0 - my)
        x1, y1 = min(w, x1 + mx), min(h, y1 + my)
        crop = im.crop((round(x0), round(y0), round(x1), round(y1)))
        if crop.width > crop.height:  # board long axis vertical for every photo
            crop = crop.transpose(Image.Transpose.ROTATE_90)
        p = (Path(out_dir) / r.relative_path).with_suffix('.jpg')
        size = _save_jpg(crop, p, max_side)
        rows.append(dict(crop_path=str(p), crop_box=[round(x0), round(y0), round(x1), round(y1)],
                         crop_score=round(score, 3), crop_method=method,
                         crop_frac=round((x1 - x0) * (y1 - y0) / (w * h), 3), crop_size=size))
        if (i + 1) % 20 == 0:
            print(f'  cropped {i + 1}/{len(df)}', flush=True)
    extra = pd.DataFrame(rows, index=df.index)
    return pd.concat([df, extra], axis=1)


def crop_review_sheet(df, path, cols=10, thumb=150):
    """All crops on one page, so wrong crops are easy to spot. Red border = fallback."""
    from PIL import ImageDraw
    df = df.sort_values(['gate', 'build', 'label', 'view']).reset_index(drop=True)
    th = int(thumb * 1.45)
    rows = math.ceil(len(df) / cols)
    sheet = Image.new('RGB', (cols * thumb, rows * (th + 14)), 'white')
    d = ImageDraw.Draw(sheet)
    for i, r in df.iterrows():
        im = Image.open(r.crop_path).convert('RGB')
        im.thumbnail((thumb - 4, th - 4))
        x, y = (i % cols) * thumb, (i // cols) * (th + 14)
        sheet.paste(im, (x + 2, y + 2))
        if r.crop_method != 'owlv2':
            d.rectangle([x, y, x + thumb - 1, y + th - 1], outline='red', width=4)
        d.text((x + 3, y + th), f'{r.gate} {r.build} {r.label[:10]} {r['view'][:1]}', fill='black')
    sheet.save(path, quality=90)
    return path


# ---------------------------------- training -----------------------------------------

def _tf(kind, size, augment):
    import torch
    from torchvision.transforms import v2 as T
    if kind == 'crop':
        resize = [T.Resize((size, round(size * 0.72)), antialias=True)]
    else:
        resize = [Letterbox(size)]
    ops = list(resize)
    if augment:
        ops += [T.RandomHorizontalFlip(0.5), T.RandomVerticalFlip(0.5)]
        if kind == 'crop':  # crops have a margin, so small shifts cannot cut a component off
            ops += [T.RandomAffine(degrees=7, translate=(0.04, 0.04), scale=(0.94, 1.08), fill=124)]
        ops += [T.ColorJitter(0.25, 0.25, 0.15, 0.02),
                T.RandomApply([T.GaussianBlur(5, (0.1, 1.2))], p=0.2)]
    ops += [T.ToImage(), T.ToDtype(torch.float32, scale=True),
            T.Normalize((.485, .456, .406), (.229, .224, .225))]
    return T.Compose(ops)


def add_reference_candidates(df, col):
    """For each photo, the CORRECT photos of the same gate+build taken from OTHER views.
    A different view is used on purpose: a separately taken golden-reference photo is never
    pixel-identical, and an identical pair would let the model cheat on the 'correct' class."""
    df = df.copy()
    correct = df[df.label == 'correct']
    lut = {}
    for (g, b), part in correct.groupby(['gate', 'build']):
        lut[(g, b)] = list(zip(part['view'], part[col]))
    refs = []
    for _, r in df.iterrows():
        cands = [p for v, p in sorted(lut.get((r.gate, r.build), [])) if v != r['view']]
        if not cands:
            raise ValueError(f'No correct reference photo from another view for {r.gate} {r.build}')
        refs.append(cands)
    df['ref_candidates'] = refs
    return df


class _DS:
    def __init__(self, df, col, kind, size, augment, pair, seed=0):
        self.df = df.reset_index(drop=True)
        self.col, self.pair, self.augment = col, pair, augment
        self.tf = _tf(kind, size, augment)
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        x = self.tf(Image.open(r[self.col]).convert('RGB'))
        y, g = CLASSES.index(r.label), GATES.index(r.gate)
        if not self.pair:
            return x, x[:0], y, g
        cands = r.ref_candidates
        ref = self.rng.choice(cands) if self.augment else cands[0]
        return x, self.tf(Image.open(ref).convert('RGB')), y, g


def make_net(pair=False, pretrained=True):
    import torch
    import torch.nn as nn
    from torchvision import models

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
            f = self.encoder.fc.in_features
            self.encoder.fc = nn.Identity()
            self.pair = pair
            self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(f * (2 if pair else 1) + len(GATES), len(CLASSES)))

        def forward(self, x, gate, ref=None):
            fx = self.encoder(x)
            parts = [fx]
            if self.pair:
                parts.append((fx - self.encoder(ref)).abs())
            parts.append(torch.nn.functional.one_hot(gate, len(GATES)).to(fx.dtype))
            return self.head(torch.cat(parts, 1))
    return Net()


def train_fold(df, out, col, kind, pair, cfg, verbose=True):
    """Train on split=='train', pick the epoch with the best validation macro-F1, then
    predict split=='test'. Returns (test_predictions, training_summary)."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    seed_all(cfg['seed'])
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tr, va, te = (df[df.split == s] for s in ('train', 'val', 'test'))
    mk = lambda part, aug: DataLoader(_DS(part, col, kind, cfg['image_size'], aug, pair, cfg['seed']),
                                      batch_size=cfg['batch_size'], shuffle=aug,
                                      num_workers=cfg.get('workers', 2), drop_last=aug and len(part) > cfg['batch_size'])
    tl, vl, el = mk(tr, True), mk(va, False), mk(te, False)
    net = make_net(pair, cfg.get('pretrained', True)).to(dev)
    for p in net.encoder.parameters():
        p.requires_grad = False
    train_blocks = [net.encoder.layer3, net.encoder.layer4]
    for b in train_blocks:
        for p in b.parameters():
            p.requires_grad = True
    opt = torch.optim.AdamW([{'params': net.head.parameters(), 'lr': cfg['lr_head']},
                             {'params': [p for b in train_blocks for p in b.parameters()], 'lr': cfg['lr_backbone']}],
                            weight_decay=cfg['weight_decay'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg['epochs'])
    crit = nn.CrossEntropyLoss(label_smoothing=cfg['label_smoothing'])
    scaler = torch.amp.GradScaler(enabled=dev == 'cuda')

    def run(loader, train):
        net.eval()
        if train:
            net.head.train()
            for b in train_blocks:
                b.train()
        tot, ys, ps, probs = 0.0, [], [], []
        for x, ref, y, g in loader:
            x, y, g = x.to(dev), y.to(dev), g.to(dev)
            ref = ref.to(dev) if pair else None
            with torch.set_grad_enabled(train), torch.autocast(dev, enabled=dev == 'cuda'):
                logits = net(x, g, ref)
                loss = crit(logits, y)
            if train:
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            tot += loss.item() * len(y)
            ys += y.tolist()
            ps += logits.argmax(1).tolist()
            probs.append(logits.float().softmax(1).detach().cpu().numpy())
        f1 = f1_score(ys, ps, labels=list(range(len(CLASSES))), average='macro', zero_division=0)
        return tot / len(ys), accuracy_score(ys, ps), f1, np.concatenate(probs)

    best, best_key, bad, hist = None, (-1, 0), 0, []
    t0 = time.time()
    for ep in range(1, cfg['epochs'] + 1):
        tr_loss, tr_acc, tr_f1, _ = run(tl, True)
        va_loss, va_acc, va_f1, _ = run(vl, False)
        sched.step()
        hist.append(dict(epoch=ep, train_loss=tr_loss, train_acc=tr_acc, val_loss=va_loss,
                         val_acc=va_acc, val_macro_f1=va_f1))
        key = (round(va_f1, 6), -va_loss)
        if key > best_key:
            best_key, bad = key, 0
            best = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            best_ep = ep
        else:
            bad += 1
        if verbose:
            print(f'    ep {ep:02d} train loss {tr_loss:.3f} acc {tr_acc:.2f} | val acc {va_acc:.2f} '
                  f'F1 {va_f1:.2f}' + (' *' if bad == 0 else ''), flush=True)
        if bad >= cfg['patience']:
            break
    net.load_state_dict(best)
    if cfg.get('save_models', True):
        torch.save({'state_dict': best, 'pair': pair, 'kind': kind, 'col': col, 'cfg': cfg}, out / 'best.pt')
    pd.DataFrame(hist).to_csv(out / 'history.csv', index=False)
    _, _, _, probs = run(el, False)
    pred = te.reset_index(drop=True).copy()
    for i, c in enumerate(CLASSES):
        pred['p_' + c] = probs[:, i]
    pred['prediction'] = [CLASSES[i] for i in probs.argmax(1)]
    pred['score'] = probs.max(1)
    pred['is_correct'] = pred.prediction == pred.label
    pred = pred.drop(columns=['ref_candidates'], errors='ignore')
    summary = dict(best_epoch=best_ep, epochs_run=len(hist), best_val_macro_f1=best_key[0],
                   train_acc_at_best=hist[best_ep - 1]['train_acc'], seconds=round(time.time() - t0))
    del net, opt
    if dev == 'cuda':
        torch.cuda.empty_cache()
    return pred, summary


def aggregate_views(pred):
    """One decision per physical assembly (gate + build + class): average the probabilities
    of its photos (the 4 views)."""
    pcols = ['p_' + c for c in CLASSES]
    keys = ['gate', 'build', 'label'] + (['fold'] if 'fold' in pred else [])
    agg = pred.groupby(keys, as_index=False)[pcols].mean()
    agg['prediction'] = [CLASSES[i] for i in agg[pcols].to_numpy().argmax(1)]
    agg['is_correct'] = agg.prediction == agg.label
    return agg


def _metrics(df):
    y = df.label.map(CLASSES.index)
    p = df.prediction.map(CLASSES.index)
    labels = list(range(len(CLASSES)))
    faulty = df.label != 'correct'
    rep = classification_report(y, p, labels=labels, target_names=CLASSES, output_dict=True, zero_division=0)
    return dict(n=int(len(df)), accuracy=float(accuracy_score(y, p)),
                macro_f1=float(f1_score(y, p, labels=labels, average='macro', zero_division=0)),
                false_accept_rate=float((faulty & (df.prediction == 'correct')).sum() / max(1, faulty.sum())),
                per_class_f1={c: rep[c]['f1-score'] for c in CLASSES},
                confusion=confusion_matrix(y, p, labels=labels).tolist())


def run_cv(df, name, out, col, kind, pair, cfg):
    """Leave-one-build-out cross-validation: each build family is the test set once, the next
    one is validation, the rest is training. Every photo gets exactly one out-of-fold prediction."""
    out = Path(out) / name
    out.mkdir(parents=True, exist_ok=True)
    if pair:
        df = add_reference_candidates(df, col)
    groups = sorted(df.group.unique())
    k = len(groups)
    if k < 3:
        raise ValueError('Need at least 3 build families for train/val/test.')
    preds, folds = [], []
    for i, test_g in enumerate(groups):
        val_g = groups[(i + 1) % k]
        fold = df.copy()
        fold['split'] = np.where(fold.group == test_g, 'test', np.where(fold.group == val_g, 'val', 'train'))
        print(f'[{name}] fold {i + 1}/{k}: test={test_g} val={val_g} '
              f'train={sorted(set(groups) - {test_g, val_g})}', flush=True)
        pr, s = train_fold(fold, out / f'fold{i + 1}', col, kind, pair, cfg, verbose=cfg.get('verbose', False))
        pr['fold'] = i + 1
        preds.append(pr)
        m, ma = _metrics(pr), _metrics(aggregate_views(pr))
        folds.append(dict(fold=i + 1, test_build=test_g, val_build=val_g, photo_accuracy=m['accuracy'],
                          photo_macro_f1=m['macro_f1'], assembly_accuracy=ma['accuracy'], **s))
        print(f'    -> test photo acc {m["accuracy"]:.3f} | assembly acc {ma["accuracy"]:.3f} | '
              f'best epoch {s["best_epoch"]} (train acc {s["train_acc_at_best"]:.2f}) | {s["seconds"]}s', flush=True)
    pred = pd.concat(preds, ignore_index=True)
    folds = pd.DataFrame(folds)
    pred.to_csv(out / 'oof_predictions.csv', index=False)
    folds.to_csv(out / 'folds.csv', index=False)
    photo, assembly = _metrics(pred), _metrics(aggregate_views(pred))
    summary = dict(experiment=name, input=kind, reference=pair, folds=k, photo=photo, assembly=assembly,
                   fold_photo_acc_mean=float(folds.photo_accuracy.mean()),
                   fold_photo_acc_std=float(folds.photo_accuracy.std(ddof=1)),
                   fold_assembly_acc_mean=float(folds.assembly_accuracy.mean()),
                   fold_assembly_acc_std=float(folds.assembly_accuracy.std(ddof=1)),
                   accuracy_by_gate=pred.groupby('gate').is_correct.mean().to_dict(),
                   accuracy_by_view=pred.groupby('view').is_correct.mean().to_dict(), config=cfg)
    write_json(out / 'summary.json', summary)
    confusion_figure(np.array(photo['confusion']), out / 'confusion_photos.png',
                     f'{name}: per photo, acc {photo["accuracy"]:.3f} ({k}-fold CV)')
    confusion_figure(np.array(assembly['confusion']), out / 'confusion_assemblies.png',
                     f'{name}: per assembly (4 views), acc {assembly["accuracy"]:.3f}')
    print(f'[{name}] DONE  photo acc {summary["fold_photo_acc_mean"]:.3f} ± {summary["fold_photo_acc_std"]:.3f}'
          f' | macro-F1 {photo["macro_f1"]:.3f} | assembly acc {summary["fold_assembly_acc_mean"]:.3f}'
          f' ± {summary["fold_assembly_acc_std"]:.3f}', flush=True)
    return summary, pred


def comparison_table(summaries):
    rows = []
    for s in summaries:
        rows.append({'experiment': s['experiment'],
                     'photo accuracy': f"{s['fold_photo_acc_mean']:.3f} ± {s['fold_photo_acc_std']:.3f}",
                     'photo macro-F1': round(s['photo']['macro_f1'], 3),
                     'assembly accuracy (4 views)': f"{s['fold_assembly_acc_mean']:.3f} ± {s['fold_assembly_acc_std']:.3f}",
                     'faulty accepted as correct': f"{s['photo']['false_accept_rate']:.1%}",
                     **{f'F1 {c}': round(s['photo']['per_class_f1'][c], 2) for c in CLASSES}})
    return pd.DataFrame(rows)


def comparison_chart(summaries, path):
    names = [s['experiment'] for s in summaries]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(1.9 * len(names) + 3, 4))
    for off, key, lab in [(-0.18, 'photo', 'per photo'), (0.18, 'assembly', 'per assembly (4 views)')]:
        m = [s[f'fold_{key}_acc_mean'] for s in summaries]
        e = [s[f'fold_{key}_acc_std'] for s in summaries]
        ax.bar(x + off, m, 0.36, yerr=e, capsize=4, label=lab)
    ax.axhline(1 / len(CLASSES), color='gray', ls='--', lw=1, label='chance (20%)')
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1)
    ax.set_ylabel('accuracy (mean ± std over folds)')
    ax.legend(loc='upper left')
    ax.grid(axis='y', alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def gradcam_fold(fold_dir, pred, path, n=12):
    """Grad-CAM for a single-image model of one fold, on that fold's test photos."""
    import torch
    ck = torch.load(Path(fold_dir) / 'best.pt', map_location='cpu', weights_only=False)
    if ck['pair']:
        raise ValueError('Grad-CAM here is for single-image models.')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = make_net(False, pretrained=False)
    net.load_state_dict(ck['state_dict'])
    net.to(dev).eval()
    tf = _tf(ck['kind'], ck['cfg']['image_size'], False)
    sel = pd.concat([pred[~pred.is_correct], pred[pred.is_correct]]).head(n)
    st = {}

    def hook(m, i, o):
        st['a'] = o
        o.register_hook(lambda g: st.update(g=g))
    h = net.encoder.layer4.register_forward_hook(hook)
    cols = 4
    rows = math.ceil(len(sel) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.9, rows * 3.9), squeeze=False)
    for a in axes.flat:
        a.axis('off')
    try:
        for a, (_, r) in zip(axes.flat, sel.iterrows()):
            x = tf(Image.open(r[ck['col']]).convert('RGB')).unsqueeze(0).to(dev).requires_grad_(True)
            g = torch.tensor([GATES.index(r.gate)], device=dev)
            net.zero_grad(set_to_none=True)
            logits = net(x, g)
            c = int(logits.argmax(1))
            logits[0, c].backward()
            w = st['g'].mean((2, 3), keepdim=True)
            cam = (w * st['a']).sum(1, keepdim=True).relu()
            cam = torch.nn.functional.interpolate(cam, size=x.shape[-2:], mode='bilinear')[0, 0]
            cam = cam.detach().cpu().numpy()
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
            im = x.detach().cpu()[0].permute(1, 2, 0).numpy() * np.array([.229, .224, .225]) + np.array([.485, .456, .406])
            a.imshow(np.clip(im, 0, 1))
            a.imshow(cam, cmap='jet', alpha=.4)
            ok = CLASSES[c] == r.label
            a.set_title(f'true: {r.label}\npred: {CLASSES[c]}', fontsize=8, color='black' if ok else 'red')
        fig.suptitle('Grad-CAM (red = wrong prediction)')
        fig.tight_layout()
        fig.savefig(path, dpi=130)
    finally:
        h.remove()
        plt.close(fig)


def predict_photo(model_path, image_path, gate, detector=None, margin=0.12):
    """Crop a new photo to the breadboard and classify it with a saved single-image model."""
    import torch
    ck = torch.load(model_path, map_location='cpu', weights_only=False)
    if ck['pair']:
        raise ValueError('Use a single-image model (experiment B) for one-photo prediction.')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = make_net(False, pretrained=False)
    net.load_state_dict(ck['state_dict'])
    net.to(dev).eval()
    im = rgb(image_path)
    if ck['kind'] == 'crop':
        det = detector or BoardDetector()
        boxes, scores = det(im)
        w, h = im.size
        good = [b for b, s in sorted(zip(boxes, scores), key=lambda t: -t[1]) if _plausible(b, w, h)]
        x0, y0, x1, y1 = good[0] if good else (0.15 * w, 0.15 * h, 0.85 * w, 0.85 * h)
        mx, my = margin * (x1 - x0), margin * (y1 - y0)
        im = im.crop((max(0, round(x0 - mx)), max(0, round(y0 - my)), min(w, round(x1 + mx)), min(h, round(y1 + my))))
        if im.width > im.height:
            im = im.transpose(Image.Transpose.ROTATE_90)
    x = _tf(ck['kind'], ck['cfg']['image_size'], False)(im).unsqueeze(0).to(dev)
    with torch.no_grad():
        p = net(x, torch.tensor([GATES.index(gate.lower())], device=dev)).softmax(1)[0].cpu().numpy()
    return {'prediction': CLASSES[int(p.argmax())], 'probabilities': {c: round(float(v), 3) for c, v in zip(CLASSES, p)}}, im
