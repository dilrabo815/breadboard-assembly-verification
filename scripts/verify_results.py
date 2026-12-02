"""Audit the submitted artifacts and recompute metrics without PyTorch or a GPU.
Run: python scripts/verify_results.py  (or python verify_results.py from this folder).
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['correct', 'missing_wire', 'missing_led', 'missing_resistor', 'incorrect_wire']
PCOLS = ['p_' + c for c in CLASSES]


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def metrics(df):
    faulty = df.label != 'correct'
    return dict(n=len(df), accuracy=float(accuracy_score(df.label, df.prediction)),
                macro_f1=float(f1_score(df.label, df.prediction, labels=CLASSES,
                                        average='macro', zero_division=0)),
                false_accept_rate=float(((df.prediction == 'correct') & faulty).sum() / faulty.sum()),
                per_class_f1=dict(zip(CLASSES, f1_score(df.label, df.prediction, labels=CLASSES,
                                                     average=None, zero_division=0).tolist())),
                confusion=confusion_matrix(df.label, df.prediction, labels=CLASSES).tolist())


def assert_same(actual, saved, location):
    for k in ('n', 'accuracy', 'macro_f1', 'false_accept_rate'):
        check(np.isclose(actual[k], saved[k]), f'{location}: mismatched {k}')
    check(actual['confusion'] == saved['confusion'], f'{location}: mismatched confusion matrix')
    for c in CLASSES:
        check(np.isclose(actual['per_class_f1'][c], saved['per_class_f1'][c]),
              f'{location}: mismatched F1 for {c}')


def main():
    result_dir = ROOT / 'results'
    provenance = json.loads((ROOT / 'artifact_manifest.json').read_text())
    for rel, digest in provenance['results'].items():
        p = result_dir / rel
        check(p.is_file(), f'Missing submitted file: {p}')
        check(hashlib.sha256(p.read_bytes()).hexdigest() == digest, f'File changed: {p}')
    executed = ROOT / 'notebooks' / 'CV_project_train.ipynb'
    check(hashlib.sha256(executed.read_bytes()).hexdigest() == provenance['experiment_notebook_sha256'],
          'Experiment notebook checksum mismatch')
    index = pd.read_csv(result_dir / 'index_with_crops.csv')
    check(len(index) == 200 and index.relative_path.nunique() == 200, 'Expected 200 distinct photo paths')
    check(index.label.value_counts().to_dict() == dict.fromkeys(CLASSES, 40), 'Class counts')
    check(index.groupby(['gate', 'build', 'label']).size().eq(4).all(), 'Four views per assembly')
    check(index.groupby(['gate', 'build', 'label'])['view'].nunique().eq(4).all(), 'Distinct view labels')
    for rel in index.relative_path:
        crop = (result_dir / 'crops' / rel).with_suffix('.jpg')
        with Image.open(crop) as im:
            im.verify()
    groups = sorted(index.group.unique())
    verified = {}
    expected_order = set(index.relative_path)
    for name in ('A_full_photo', 'B_cropped', 'C_cropped_reference'):
        directory = result_dir / 'cv' / name
        x = pd.read_csv(directory / 'oof_predictions.csv')
        saved = json.loads((directory / 'summary.json').read_text())
        fold_info = pd.read_csv(directory / 'folds.csv')
        check(len(x) == 200 and x.relative_path.nunique() == 200, f'{name}: OOF coverage')
        check(set(x.relative_path) == expected_order, f'{name}: OOF image IDs')
        joined = x.merge(index[['relative_path', 'gate', 'label', 'build', 'group', 'view']],
                         on='relative_path', suffixes=('', '_index'), validate='one_to_one')
        for col in ('gate', 'label', 'build', 'group', 'view'):
            check(joined[col].eq(joined[col + '_index']).all(), f'{name}: metadata mismatch {col}')
        prob = x[PCOLS].to_numpy()
        check(np.isfinite(prob).all() and (prob >= 0).all() and (prob <= 1).all(), f'{name}: invalid probabilities')
        check(np.allclose(prob.sum(1), 1, atol=1e-5), f'{name}: probability sums')
        check((x.prediction.to_numpy() == np.asarray(CLASSES)[prob.argmax(1)]).all(), f'{name}: argmax predictions')
        check(x.groupby(['gate', 'build', 'label']).fold.nunique().eq(1).all(), f'{name}: assembly split across folds')
        photo = metrics(x)
        a = x.groupby(['gate', 'build', 'label', 'fold'], as_index=False)[PCOLS].mean()
        a['prediction'] = np.asarray(CLASSES)[a[PCOLS].to_numpy().argmax(1)]
        check(len(a) == 50, f'{name}: expected 50 assemblies')
        assembly = metrics(a)
        assert_same(photo, saved['photo'], name + '/photo')
        assert_same(assembly, saved['assembly'], name + '/assembly')
        photo_acc, assembly_acc = [], []
        for i, group in enumerate(groups):
            fold = i + 1
            p = x[x.fold == fold]
            check(len(p) == 40 and set(p.group) == {group}, f'{name}: fold {fold} group membership')
            record = fold_info[fold_info.fold == fold].iloc[0]
            check(record.test_build == group and record.val_build == groups[(i+1) % len(groups)],
                  f'{name}: fold {fold} schedule')
            train_groups = set(groups) - {record.test_build, record.val_build}
            check(len(train_groups) == 3, f'{name}: group overlap')
            pa = accuracy_score(p.label, p.prediction)
            aa = accuracy_score(a[a.fold == fold].label, a[a.fold == fold].prediction)
            check(np.isclose(pa, record.photo_accuracy) and np.isclose(aa, record.assembly_accuracy),
                  f'{name}: fold {fold} accuracy')
            photo_acc.append(pa)
            assembly_acc.append(aa)
        for key, values in [('photo', photo_acc), ('assembly', assembly_acc)]:
            check(np.isclose(np.mean(values), saved['fold_' + key + '_acc_mean']), f'{name}: mean')
            check(np.isclose(np.std(values, ddof=1), saved['fold_' + key + '_acc_std']), f'{name}: sample std')
        verified[name] = {'photo': photo, 'assembly': assembly, 'fold_photo_accuracies': photo_acc,
                          'fold_assembly_accuracies': assembly_acc}
        print(f'{name}: photo {photo["accuracy"]:.1%}, macro-F1 {photo["macro_f1"]:.4f}; '
              f'assembly {assembly["accuracy"]:.1%} -- VERIFIED')
    out = ROOT / 'results_verification.json'
    out.write_text(json.dumps({'status': 'passed', 'files_hash_verified': len(provenance['results']),
                               'crops_readable': len(index), 'experiments': verified,
                               'scope': 'Artifact integrity, saved predictions and reported metrics; '
                                        'does not rerun training or load saved PyTorch weights.'}, indent=2) + '\n')
    print('All checks passed. Wrote', out)


if __name__ == '__main__':
    main()
