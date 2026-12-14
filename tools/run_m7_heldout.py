#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--package-root', type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument('--output-dir', type=Path, required=True)
    args = ap.parse_args()
    root = args.package_root.resolve()
    src = root / 'countermodels/bounded_search/source/M7/heldout_mechanism_validation.py'
    text = src.read_text(encoding='utf-8')
    text = text.replace("PACKAGE_ROOT = Path(__file__).resolve().parents[4]", f"PACKAGE_ROOT = Path({str(root)!r})")
    
    text = text.replace("OUT = PACKAGE_ROOT / '_reproduced_m7'", f"OUT = Path({str(args.output_dir.resolve())!r})")
    ns = {'__name__': '__main__', '__file__': str(src)}
    exec(compile(text, str(src), 'exec'), ns, ns)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
