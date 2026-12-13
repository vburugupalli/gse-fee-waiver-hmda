"""R6 lender type, second specification: carry the 2023 lender classification forward to 2024-2025.

  python src/run_r6_carryforward.py --root .     # after run_revision.py (needs work/analysis_ami2/, data/panel/)

Why: the CFPB has not published an HMDA Reporter Panel for 2024 or 2025 (only LAR, MSA/MD and
Transmittal Sheet files; the TS has no other_lender_code). Under the original R6 those years have no
lender type, so the post period is 2023 only. Here each LEI's 2023 classification
(other_lender_code == 3, independent mortgage company) is applied to its 2024 and 2025 applications.
LEIs that first appear after 2023 remain unclassified and drop out, as in the original specification.

Both specifications are estimated with the same code (load_panel, subset, did_disc, ddd_disc from
run_revision.py / hmda_gse.py), so they differ only in the panel used:
  original         panel years 2019-2023 as published; 2024-2025 unmatched
  carry-forward    as original, plus 2023 panel rows relabelled 2024 and 2025

Writes to results/tables/revision/ (R6_lender_type.csv from run_revision.py is left unchanged):
  R6_lender_type_original_rerun.csv   original specification re-estimated here (check: equals R6_lender_type.csv)
  R6b_lender_type_carryforward.csv    carry-forward specification, same layout as R6
  R6_match_rates.csv                  LEI match rate by specification x year x sample
"""
import argparse
import gc
import os

import numpy as np
import pandas as pd

import hmda_gse as hg
from run_revision import COLS, CUTS, load_panel, row, safe, subset

OUTCOMES = ["total_loan_costs", "discount_points", "effective_rate", "gse_sold", "approved"]
CARRY_FROM, CARRY_TO = 2023, [2024, 2025]


def carry_forward(panel):
    """Append the CARRY_FROM panel rows relabelled to each CARRY_TO year (only years with no panel)."""
    have = set(panel.activity_year.unique())
    base = panel[panel.activity_year == CARRY_FROM]
    extra = [base.assign(activity_year=y) for y in CARRY_TO if y not in have]
    return pd.concat([panel, *extra], ignore_index=True)


def match_rates(df, spec):
    """Share of rows whose LEI-year is in the panel, by year, for the samples R6 uses."""
    out = []
    samples = [("all rows in analysis file", df)]
    for name, hc in CUTS:
        s = df[df.high_cost == hc]
        samples.append((f"{name}: all applications", s))
        samples.append((f"{name}: conventional (pricing outcomes)", s[s.loan_type == 1]))
    for label, s in samples:
        for y, g in s.groupby("activity_year", observed=True):
            m = g.nonbank.notna()
            out.append({"specification": spec, "sample": label, "activity_year": int(y), "rows": len(g),
                        "rows_matched": int(m.sum()), "match_rate": m.mean(),
                        "leis": g.lei.nunique(), "leis_matched": g.loc[m, "lei"].nunique(),
                        "nonbank_share_of_matched_rows": g.loc[m, "nonbank"].mean() if m.any() else np.nan})
    return out


def estimate(df, h):
    r6 = []
    for name, hc in CUTS:
        s = df[(df.high_cost == hc) & df.nonbank.notna()]
        for y in OUTCOMES:
            b = subset(s, y)
            for grp, v in [("nonbank", 1.0), ("bank or affiliate", 0.0)]:
                r6.append(row(grp, name, y, safe(hg.did_disc, b[b.nonbank == v], y, h=h)))
            r6.append(row("nonbank minus bank", name, y,
                          safe(hg.ddd_disc, b, y, group="nonbank", cluster="ami_area", h=h)))
        gc.collect()
    return pd.DataFrame(r6)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--h", type=float, default=0.10)
    a = ap.parse_args()
    cfg = hg.Config.from_root(a.root)
    odir = os.path.join(cfg.out_dir, "tables", "revision")
    os.makedirs(odir, exist_ok=True)

    base = hg.load_analysis(cfg.work_dir, "analysis_ami2", columns=COLS)
    base["lei"] = base.lei.astype(str)
    years = sorted(base.activity_year.unique())
    panel = load_panel(cfg, years, download=False)          # cached files from run_revision.py
    print(f"[panel] years available: {sorted(panel.activity_year.unique())}")

    rates = []
    for spec, p in [("original", panel), ("carry-forward 2023", carry_forward(panel))]:
        df = base.merge(p, on=["lei", "activity_year"], how="left")
        print(f"\n=== {spec}: LEI match {df.nonbank.notna().mean():.1%} overall; by year:\n"
              f"{df.groupby('activity_year').nonbank.apply(lambda v: v.notna().mean()).round(3).to_string()}")
        rates += match_rates(df, spec)
        res = estimate(df, a.h)
        fn = "R6_lender_type_original_rerun.csv" if spec == "original" else "R6b_lender_type_carryforward.csv"
        res.to_csv(os.path.join(odir, fn), index=False)
        print(f"[write] {fn}: {len(res)} rows")
        del df
        gc.collect()

    pd.DataFrame(rates).to_csv(os.path.join(odir, "R6_match_rates.csv"), index=False)
    print("[write] R6_match_rates.csv")

    # check: the original specification re-estimated here reproduces run_revision.py's R6
    ref = os.path.join(odir, "R6_lender_type.csv")
    if os.path.exists(ref):
        r0 = pd.read_csv(ref)
        r1 = pd.read_csv(os.path.join(odir, "R6_lender_type_original_rerun.csv"))
        ok = np.allclose(r0.tau, r1.tau, equal_nan=True) and np.allclose(r0.tau_se, r1.tau_se, equal_nan=True)
        print(f"[check] original rerun equals R6_lender_type.csv: {ok}")


if __name__ == "__main__":
    main()
