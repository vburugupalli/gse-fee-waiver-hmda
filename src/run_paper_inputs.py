"""Step 8 - remaining inputs to the manuscript that are not in tables T0-T19 or R1-R9.

  python src/run_paper_inputs.py --root .     # needs work/analysis_ami2/ (step 4) and work/pudb/ (step 3)

Sample: 100% AMI cutoff, non-high-cost areas. Writes to results/tables/revision/:
  R10_binned_costs.csv       binned means of total loan costs by period (manuscript Figure 1)
  R11_points_bandwidth.csv   discount points at h = 0.05 and 0.15 (robustness table)
  R12_fthb_rate_gap.csv      first-time minus repeat buyer interest rate just above the cutoff, pre-policy
                             (composition term in the pass-through section)
  R13_enterprise_share.csv   Enterprise share of conventional originations measured two ways: HMDA purchaser
                             code (loans sold directly, in the year of origination) and PUDB acquisitions per HMDA
                             origination. HMDA records loans first sold to another institution under that
                             buyer, so its share is too low. The PUDB ratio can be too high, because the
                             PUDB includes loans from lenders that do not report to HMDA.
"""
import argparse
import os

import pandas as pd

import hmda_gse as hg

COLS = ["activity_year", "ami_area", "period", "post", "X", "X_lag", "high_cost", "loan_type",
        "discount_points", "total_loan_costs", "gse_sold"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    a = ap.parse_args()
    cfg = hg.Config.from_root(a.root)
    odir = os.path.join(cfg.out_dir, "tables", "revision")
    os.makedirs(odir, exist_ok=True)

    def save(d, name):
        d.to_csv(os.path.join(odir, name), index=False)
        print(f"[write] {name}: {len(d)} rows")

    df = hg.load_analysis(cfg.work_dir, "analysis_ami2", columns=COLS)
    conv = df[(df.high_cost == 0) & (df.loan_type == 1)]
    del df

    b = hg.binned(conv, "total_loan_costs", "X", 0.20, 0.01)
    save(b[b.period.isin(["pre", "post"])], "R10_binned_costs.csv")

    save(pd.DataFrame([{"outcome": "discount_points", "sample": "c100_nonhighcost",
                        **hg.did_disc(conv, "discount_points", h=h)} for h in (0.05, 0.15)]),
         "R11_points_bandwidth.csv")

    p = hg.load_pudb(cfg.work_dir)
    p = p[(p.high_cost == 0) & (p.X.abs() <= 0.10)]
    q = p[(p.period.astype(str) == "pre") & (p.X > 0)].groupby("fthb").rate.agg(["mean", "size"])
    save(pd.DataFrame([{"rate_fthb": q["mean"][1], "rate_repeat": q["mean"][0],
                        "gap_bp": (q["mean"][1] - q["mean"][0]) * 100,
                        "n_fthb": q["size"][1], "n_repeat": q["size"][0]}]), "R12_fthb_rate_gap.csv")

    o = conv[(conv.X.abs() <= 0.10) & conv.gse_sold.notna()]
    rows = []
    for per in ("pre", "post"):
        for side in ("below", "above"):
            h_ = o[(o.period.astype(str) == per) & ((o.X <= 0) == (side == "below"))]
            n_p = int(((p.period.astype(str) == per) & ((p.X <= 0) == (side == "below"))).sum())
            rows.append({"period": per, "side": side, "hmda_originations": len(h_),
                         "hmda_sold_to_enterprise": int(h_.gse_sold.sum()), "pudb_acquisitions": n_p,
                         "share_hmda": h_.gse_sold.mean(), "share_pudb": n_p / len(h_)})
    save(pd.DataFrame(rows), "R13_enterprise_share.csv")


if __name__ == "__main__":
    main()
