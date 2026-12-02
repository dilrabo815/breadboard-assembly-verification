"""Scan the labeled photo folders and write data/index.csv.

Expected layout (gate folder, then class folder):

    data/raw/
      and/
        correct/          and_L1_s01_correct_01.jpg ...
        missing_wire/
        missing_led/
        missing_resistor/
        incorrect_wire/
      or/
        correct/ ...

Layout (L<n>) is read from the file name, e.g. and_L5_incorrect_wire_left.jpg.
All photos of one build stay together in the same split. If you photograph the same
build again in another sitting, add a session too (and_L5_s02_correct_left.jpg) so
the two shoots are treated as separate groups.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import IMAGE_EXTS, normalize_gate, normalize_label  # noqa: E402

LAYOUT_RE = re.compile(r"(?:^|[_\-\s])L(\d+)(?=[_\-\s.]|$)", re.IGNORECASE)
SESSION_RE = re.compile(r"(?:^|[_\-\s])s(\d+)(?=[_\-\s.]|$)", re.IGNORECASE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--out", default="data/index.csv")
    args = ap.parse_args()

    root = Path(args.root)
    rows, skipped, no_group = [], [], []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in IMAGE_EXTS or not path.is_file():
            continue
        rel = path.relative_to(root)
        parts = rel.parts
        gate = next((normalize_gate(p) for p in parts[:-1] if normalize_gate(p)), None)
        label = next((normalize_label(p) for p in reversed(parts[:-1]) if normalize_label(p)), None)
        if label is None:
            skipped.append(str(rel))
            continue
        stem = path.stem
        lm, sm = LAYOUT_RE.search(stem), SESSION_RE.search(stem)
        layout = f"L{int(lm.group(1))}" if lm else "L?"
        session = f"s{int(sm.group(1)):02d}" if sm else None
        if session is None and lm:
            group = f"{gate}_{layout}"  # one photo shoot per build: the build is the group
        elif session is None:
            no_group.append(str(rel))
            group = f"{gate}_{layout}_{stem}"  # fallback: photo is its own group
        else:
            group = f"{gate}_{layout}_{session}"
        rows.append(dict(path=str(path.resolve()), gate=gate or "unknown", label=label,
                         layout=layout, session=session or "", group=group))

    df = pd.DataFrame(rows)
    if df.empty:
        found = sorted(str(p.relative_to(root)) for p in root.rglob("*"))[:20] if root.exists() else []
        sys.exit(f"No labeled images found under {root}.\n"
                 f"Expected folders like and/correct/ and or/missing_led/ (any depth).\n"
                 f"What is there: {found if found else 'nothing (folder missing or empty)'}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"Wrote {len(df)} images to {args.out}\n")
    print(pd.crosstab([df.gate, df.label], df.layout, margins=True))
    print(f"\nAssembly groups (gate+layout+session): {df.group.nunique()}")
    if skipped:
        print(f"\nSkipped {len(skipped)} files in unrecognised class folders, e.g. {skipped[:3]}")
    if no_group:
        print(f"\nWARNING: {len(no_group)} files have no session (s<n>) in the name, e.g. {no_group[:3]}."
              "\n  They are treated as independent photos, which can leak near-duplicates into the test set.")


if __name__ == "__main__":
    main()
