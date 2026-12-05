"""Step 3 - first-time vs repeat buyers in the FHFA Enterprise Public Use Database (PUDB).

HMDA has no first-time-buyer flag, but the waiver applies only to first-time buyers. The PUDB
single-family Census Tract File (2019-2025) records first-time-buyer status, the Enterprises' own
income/AMI ratio, the interest rate and discount points for every loan Fannie Mae and Freddie Mac
acquired. This script compares first-time and repeat buyers at the same cutoffs (triple difference).

  python src/run_pudb_analysis.py --root .                          # all years (needs step 2 first)
  python src/run_pudb_analysis.py --root . --years 2023 --build-only   # read one year, print filter counts

Tables (results/tables/)
  T12   diff-in-disc for first-time and repeat buyers and the triple difference, both cutoffs;
        samples: main, 2019 dropped, LTV <= 80, LTV > 80 (T12b: year by year)
  T13   first-time-buyer share just below each cutoff; HMDA estimates scaled by it
  T14   PUDB area median income vs FHFA MI(year) and MI(year - 1)
  T14a  rows left after each sample filter      T14b  value counts of the filter fields
  T14c  income/AMI distribution, PUDB vs HMDA loans sold to Fannie Mae / Freddie Mac
Figures (results/figures/): F8 (rate around the cutoff by buyer type), F9 (yearly triple difference)
"""
import argparse

import numpy as np
import pandas as pd

import hmda_gse as hg
import plots

CUTS = [("c100_nonhighcost", 0, "100% AMI (non-high-cost)"), ("c120_highcost", 1, "120% AMI (high-cost)")]
# discount points use Fannie Mae loans only: Freddie Mac reports most loans as 999999 (missing)
# and almost never 0, so its zeros and missing values cannot be told apart
OUTCOMES = [("rate", "all"), ("points", "fannie")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--years", default=",".join(map(str, hg.ALL_YEARS)))
    ap.add_argument("--h", type=float, default=0.10)
    ap.add_argument("--build-only", action="store_true", help="build the PUDB files and print filter counts")
    ap.add_argument("--skip-build", action="store_true", help="reuse work/pudb/*.parquet")
    a = ap.parse_args()
    h = a.h
    cfg = hg.Config.from_root(a.root)
    years = [int(y) for y in a.years.split(",")]

    # ---- read the raw PUDB files, apply the sample filters, attach high-cost status
    if not a.skip_build:
        steps, codes = [], []
        for y in years:
            _, s, c = hg.build_pudb(cfg, y, hg.load_loan_limits(cfg, y))
            steps.append(s)
            codes.append(c)
            print(c.to_string(index=False))
            print(s.to_string(index=False))
        tag = "" if len(years) == len(hg.ALL_YEARS) else "_" + "_".join(map(str, years))
        pd.concat(steps).to_csv(cfg.table(f"T14a_pudb_filters{tag}.csv"), index=False)
        pd.concat(codes).to_csv(cfg.table(f"T14b_pudb_codes{tag}.csv"), index=False)
    if a.build_only:
        return

    pu = hg.load_pudb(cfg.work_dir)
    print(f"[pudb] {len(pu):,} loans, years {sorted(pu.activity_year.unique())}")

    # ---- data checks: does the PUDB use the same AMI, and does its income ratio match HMDA's?
    t14 = hg.pudb_ami_check(cfg, pu)
    t14.to_csv(cfg.table("T14_pudb_ami_check.csv"), index=False)
    print(t14.to_string(index=False))
    income_ratio_vs_hmda(cfg, pu).to_csv(cfg.table("T14c_income_ratio_pudb_vs_hmda.csv"), index=False)

    # ---- diff-in-disc by buyer type and the triple difference (T12, F8, F9)
    rows, yearly = [], []
    samples = [("main", None), ("drop_2019", None), ("ltv_le80", 0.0), ("ltv_gt80", 1.0)]
    for name, hc, lab in CUTS:
        cut = pu[pu.high_cost == hc]
        for sname, ltv in samples:
            s = cut
            if sname == "drop_2019":
                s = s[s.activity_year != 2019]
            if ltv is not None:
                s = s[s.ltv_gt80 == ltv]
            for y, ent in OUTCOMES:
                for grp, val in [("fthb", 1.0), ("repeat", 0.0)]:
                    r = hg.did_disc(s[s.fthb == val], y, h=h, cluster="county_code")
                    rows.append({"cutoff": name, "sample": sname, "enterprise": ent, "group": grp, **r})
                r = hg.ddd_disc(s, y, "fthb", h=h)
                rows.append({"cutoff": name, "sample": sname, "enterprise": ent, "group": "fthb_minus_repeat", **r})
                print(pd.DataFrame(rows[-3:])[["cutoff", "sample", "outcome", "group", "N", "tau", "tau_se"]]
                      .to_string(index=False, header=len(rows) == 3))
        for y, ent in OUTCOMES:
            t = hg.yearly_ddd(cut, y, "fthb", h=h)
            yearly.append(t.assign(cutoff=name, outcome=y, enterprise=ent))
            if y == "rate":
                plots.yearly_plot(t, f"Year-by-year triple difference, interest rate at {lab}\n"
                                  "(jump for first-time buyers minus jump for repeat buyers)", "Difference in jump (pct. pts)",
                                  cfg.figure(f"F9_pudb_ddd_yearly_{name[:4]}.png"))
        plots.group_rd_plot(cut, "rate", "fthb", {1.0: "First-time buyers", 0.0: "Repeat buyers"},
                            f"Interest rate at {lab}, Enterprise acquisitions (PUDB)",
                            "Interest rate, net of area x year mean (pct. pts)",
                            cfg.figure(f"F8_pudb_rate_fthb_{name[:4]}.png"))
    pd.DataFrame(rows).to_csv(cfg.table("T12_pudb_fthb.csv"), index=False)
    pd.concat(yearly).to_csv(cfg.table("T12b_pudb_fthb_yearly.csv"), index=False)

    # ---- first-time-buyer share just below each cutoff, and the HMDA estimates scaled by it (T13)
    t1 = pd.read_csv(cfg.table("T1_did_disc.csv"))
    t13 = []
    for name, hc, lab in CUTS:
        cut = pu[pu.high_cost == hc]
        comp = hg.did_disc(cut, "fthb", h=h, cluster="county_code")
        for per in ["pre", "2022", "post"]:
            s = cut[cut.period == per]
            r = {"cutoff": name, "period": per}
            for lo in (0.10, 0.05):
                b = s[(s.X > -lo) & (s.X <= 0)]
                r[f"fthb_share_below_{int(lo * 100)}"] = b.fthb.mean()
                r[f"n_below_{int(lo * 100)}"] = int(b.fthb.notna().sum())
            r["fthb_share_above_10"] = s[(s.X > 0) & (s.X <= 0.10)].fthb.mean()
            t13.append(r)
        share = t13[-1]["fthb_share_below_10"]
        for y in ["total_loan_costs", "discount_points", "interest_rate"]:
            m = t1[(t1["sample"] == name) & (t1.subset == "conventional") & (t1.outcome == y) & (t1.h == h)]
            if len(m):
                m = m.iloc[0]
                t13.append({"cutoff": name, "period": f"HMDA {y}: tau / post FTHB share",
                            "hmda_tau": m.tau, "hmda_tau_se": m.tau_se, "fthb_share_post": share,
                            "implied_fthb_effect": m.tau / share, "implied_fthb_effect_se": m.tau_se / share})
        t13.append({"cutoff": name, "period": "diff-in-disc in FTHB share (composition check)",
                    "hmda_tau": np.nan, "fthb_comp_tau": comp["tau"], "fthb_comp_tau_se": comp["tau_se"],
                    "fthb_comp_pre_jump": comp["pre_jump"], "fthb_comp_N": comp["N"]})
    t13 = pd.DataFrame(t13)
    t13.to_csv(cfg.table("T13_fthb_share.csv"), index=False)
    print(t13.to_string(index=False))


def income_ratio_vs_hmda(cfg, pu):
    """Income/AMI of PUDB loans vs HMDA conventional originations sold to Fannie/Freddie in the same year,
    over the window the HMDA analysis file keeps (R within 0.25 of 1.00 or 1.20)."""
    hm = hg.load_analysis(cfg.work_dir)
    hm = hm[(hm.gse_sold == 1) & (hm.loan_type == 1)][["activity_year", "high_cost", "R", "purchaser_type"]]
    keep = lambda d: ((d.R - 1.0).abs() <= cfg.window) | ((d.R - 1.2).abs() <= cfg.window)
    qs = [0.10, 0.25, 0.50, 0.75, 0.90]
    rows = []
    for src, d in [("PUDB", pu[keep(pu)].assign(ent=pu.enterprise)),
                   ("HMDA GSE-sold", hm[keep(hm)].assign(ent=hm.purchaser_type.map({1: 1, 3: 2})))]:
        for (y, hc), s in d.groupby(["activity_year", "high_cost"], observed=True):
            c = 1.2 if hc == 1 else 1.0
            rows.append({"source": src, "year": int(y), "high_cost": int(hc), "n": len(s),
                         "share_fannie": (s.ent == 1).mean(),
                         **{f"R_p{int(q * 100)}": s.R.quantile(q) for q in qs},
                         "share_within_5pct_below_cutoff": ((s.R > c - 0.05) & (s.R <= c)).mean(),
                         "share_within_5pct_above_cutoff": ((s.R > c) & (s.R <= c + 0.05)).mean(),
                         "share_at_exact_cutoff": np.isclose(s.R, c, atol=5e-4).mean()})
    out = pd.DataFrame(rows).sort_values(["high_cost", "year", "source"])
    print(out.to_string(index=False))
    return out


if __name__ == "__main__":
    main()
