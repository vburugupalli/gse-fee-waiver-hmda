"""Descriptive statistics for the manuscript's sample table (Section 3).

  python src/run_descriptives.py --root .     # needs work/analysis_ami2/ (step 4) and work/pudb/ (step 3)

Sample: non-high-cost areas (100% AMI threshold), applications with income within +/-10% of the
threshold (|X| <= 0.10), pre period (2019-2021) and post period (2023-2025); 2022 is excluded.
Cells are means and standard deviations by period and by side of the threshold
(below = eligible, X <= 0; above = not eligible).

  Panel A  all applications        income / AMI, loan amount, DTI, CLTV, Black, Hispanic, age < 35,
                                   conventional share, approval (share of decisions)
  Panel B  conventional originations  sold to an Enterprise, total loan costs, discount points,
                                   interest rate, effective rate
  Panel C  Enterprise loans (PUDB) first-time buyer, interest rate, discount points (Fannie Mae), LTV

Writes results/tables/revision/R9_descriptives.csv (long format: panel, variable, period, side,
mean, sd, n). A variable missing from the analysis files is skipped with a message.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

import hmda_gse as hg

H = 0.10
PANEL_A = [("R", "income_ratio"), ("loan_amount", "loan_amount_k"), ("dti", "dti"), ("cltv", "cltv"),
           ("black", "black"), ("hispanic", "hispanic"), ("age_lt35", "age_lt35"),
           ("conventional", "conventional"), ("approved", "approved")]
PANEL_B = [("gse_sold", "gse_sold"), ("total_loan_costs", "total_loan_costs"),
           ("discount_points", "discount_points"), ("interest_rate", "interest_rate"),
           ("effective_rate", "effective_rate")]
PANEL_C = [("fthb", "fthb"), ("rate", "rate"), ("points", "points"), ("ltv", "ltv")]
BASE = ["activity_year", "X", "high_cost", "period", "loan_type"]


def load_window(files, want):
    """Read each year with only the needed columns and keep the estimation window, to bound memory."""
    import pyarrow.parquet as pq
    out = []
    for f in files:
        cols = set(pq.read_schema(f).names)
        use = [c for c in dict.fromkeys(BASE + want) if c in cols]
        d = pd.read_parquet(f, columns=use)
        d = d[(d.high_cost == 0) & (d.X.abs() <= H)]
        d = d[d.period.astype(str).isin(["pre", "post"])]
        out.append(d)
    return pd.concat(out, ignore_index=True)


def cells(d, panel, spec, rows):
    side = np.where(d.X <= 0, "below", "above")
    period = d.period.astype(str).to_numpy()
    for src, name in spec:
        if src not in d:
            print(f"  [skip] {name}: column '{src}' not in the analysis files")
            continue
        v = pd.to_numeric(d[src], errors="coerce").astype(float)
        if name == "loan_amount_k":
            v = v / 1000.0
        for p in ("pre", "post"):
            for s in ("below", "above"):
                x = v[(period == p) & (side == s)].dropna()
                rows.append({"panel": panel, "variable": name, "period": p, "side": s,
                             "mean": x.mean(), "sd": x.std(), "n": int(x.size)})
    for p in ("pre", "post"):
        for s in ("below", "above"):
            rows.append({"panel": panel, "variable": "N", "period": p, "side": s, "mean": np.nan,
                         "sd": np.nan, "n": int(((period == p) & (side == s)).sum())})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--no-pudb", action="store_true")
    a = ap.parse_args()
    cfg = hg.Config.from_root(a.root)
    odir = os.path.join(cfg.out_dir, "tables", "revision")
    os.makedirs(odir, exist_ok=True)
    rows = []

    files = sorted(glob.glob(os.path.join(cfg.work_dir, "analysis_ami2", "analysis_*.parquet")))
    if not files:
        raise SystemExit(f"no analysis files in {cfg.work_dir}/analysis_ami2 (run step 4 first)")
    want = [s for s, _ in PANEL_A + PANEL_B] + ["action_taken"]
    d = load_window(files, want)
    if "R" not in d:
        d["R"] = d.X + 1.0                     # non-high-cost sample: cutoff is 1.00
    print(f"[hmda] {len(d):,} applications within |X| <= {H} (non-high-cost, pre and post)")
    cells(d, "A", PANEL_A, rows)
    orig = d[(d.loan_type == 1) & d.gse_sold.notna()] if "gse_sold" in d else d.iloc[0:0]
    print(f"[hmda] {len(orig):,} conventional originations")
    cells(orig, "B", PANEL_B, rows)
    del d, orig

    if not a.no_pudb:
        pf = sorted(glob.glob(os.path.join(cfg.work_dir, "pudb", "pudb_*.parquet")))
        if pf:
            p = pd.concat([pd.read_parquet(f) for f in pf], ignore_index=True)
            p = p[(p.high_cost == 0) & (p.X.abs() <= H) & p.period.astype(str).isin(["pre", "post"])]
            p["loan_type"] = 1
            print(f"[pudb] {len(p):,} Enterprise loans within |X| <= {H}")
            cells(p, "C", PANEL_C, rows)
        else:
            print("[pudb] no files in work/pudb; Panel C skipped")

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(odir, "R9_descriptives.csv"), index=False)
    print(f"[write] R9_descriptives: {len(out)} rows")


if __name__ == "__main__":
    main()
