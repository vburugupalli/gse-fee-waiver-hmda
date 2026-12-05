"""Compare two folders of result tables, matching rows by their labels rather than their order.

  python src/compare_results.py <reference tables folder> <new tables folder>

Used to check that a fresh run reproduces the published tables (relative tolerance 1e-5).
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

KEY_COLS = ("year", "activity_year", "k", "h", "cutoff", "code", "high_cost")


def same(a, b):
    keys = [c for c in a.columns if not pd.api.types.is_numeric_dtype(a[c]) or c in KEY_COLS]
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return False
    if keys:
        a, b = (x.sort_values(keys).reset_index(drop=True) for x in (a, b))
        if not a[keys].astype(str).equals(b[keys].astype(str)):
            return False
    num = [c for c in a.columns if c not in keys and pd.api.types.is_numeric_dtype(a[c])]
    return all(np.allclose(a[c], b[c], rtol=1e-5, atol=1e-8, equal_nan=True) for c in num)


def main(ref, new):
    bad = 0
    for f in sorted(glob.glob(os.path.join(ref, "*.csv"))):
        g = os.path.join(new, os.path.basename(f))
        ok = os.path.exists(g) and same(pd.read_csv(f), pd.read_csv(g))
        print("same    " if ok else "DIFFERS ", os.path.basename(f))
        bad += not ok
    print("ALL TABLES MATCH" if not bad else f"{bad} table(s) differ")
    return bad


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(1 if main(sys.argv[1], sys.argv[2]) else 0)
