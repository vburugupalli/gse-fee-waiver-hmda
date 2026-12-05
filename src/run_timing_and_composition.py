"""Step 4 - AMI timing and composition checks.

AMI timing. GSE eligibility uses the area median income in effect when the loan is made, and new AMI
values take effect each June (2022: June 8 at Fannie Mae, June 24 at Freddie Mac; 2023: June 8 and
June 12). Public HMDA records only the year, so for part of every year some applications are assigned
the wrong eligibility. This script rebuilds the analysis file with both MI(t) and MI(t-1) and
re-estimates the main outcomes on applications whose eligibility does not depend on the AMI vintage.
The motivation follows Bhutta, Keys and Raajkumar (2026, NBER Working Paper 35907).

Composition. Whether applications or GSE-sold loans move across the cutoff after the policy (log
counts per 0.01 bin), and whether approval results change with borrower controls.

  python src/run_timing_and_composition.py --root .                 # needs step 2 first
  python src/run_timing_and_composition.py --root . --skip-build    # reuse work/analysis_ami2/

Tables (results/tables/)
  T1b   conventional originations dropped from the rate outcomes by the rate cleaning rule
  T17   main outcomes at both cutoffs: baseline (MI t); unambiguous eligibility (eligibility the same
        under MI(t) and MI(t-1)); the same with a symmetric donut (an equal band just above the
        cutoff also dropped); and a fuzzy version with expected eligibility
        5/12 x 1{eligible under MI(t-1)} + 7/12 x 1{eligible under MI(t)} (assumed weights)
  T17b  share of applications near each cutoff whose eligibility depends on the AMI vintage
  T18   diff-in-disc and year-by-year jumps in log counts per 0.01 bin (T18b: the bin counts)
  T19   approval and denial with and without borrower controls
Figures (results/figures/): F10 (year-by-year jump in log counts, GSE-sold loans vs applications)
"""
import argparse
import gc

import numpy as np
import pandas as pd

import hmda_gse as hg
import plots
from hmda_gse import ACCESS, MECH

OUTCOMES = [(y, "conventional") for y, _ in MECH] + [("effective_rate", "conventional")] \
    + [(y, "all") for y, _ in ACCESS] + [("approved", "conventional")]
CONTROLS = ["dti", "cltv", "log_loan", "black", "hispanic", "age_lt35",
            "tract_minority_population_percent", "tract_to_msa_income_percentage"]
CUTS = [("c100_nonhighcost", 0, "1.00 AMI (non-high-cost areas)"), ("c120_highcost", 1, "1.20 AMI (high-cost areas)")]
COLS = list(dict.fromkeys(
    ["activity_year", "ami_area", "period", "post", "X", "X_lag", "high_cost", "loan_type", "gse_sold",
     "loan_amount", "interest_rate", "discount_points", "rate_dropped"]
    + sorted({y for y, _ in OUTCOMES} - {"effective_rate"}) + CONTROLS))


def subset(s, sub):
    return s[s.loan_type == 1] if sub == "conventional" else s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--h", type=float, default=0.10)
    ap.add_argument("--skip-build", action="store_true")
    a = ap.parse_args()
    h = a.h
    cfg = hg.Config.from_root(a.root)

    # ---- analysis file with R under MI(t) and R_lag under MI(t-1)
    if not a.skip_build:
        parquets = {y: f"{cfg.work_dir}/hmda/hmda_{y}.parquet" for y in cfg.years}
        ami = pd.concat([hg.load_ami(cfg, y) for y in parquets])
        ami1 = pd.concat([hg.load_ami(cfg, y, lag=1) for y in parquets])
        lim = pd.concat([hg.load_loan_limits(cfg, y) for y in parquets])
        hg.build_analysis(cfg, parquets, ami, lim, save_dir=f"{cfg.work_dir}/analysis_ami2", ami_lag=ami1)
        del ami, ami1, lim
        gc.collect()
    df = hg.add_effective_rate(hg.load_analysis(cfg.work_dir, "analysis_ami2", columns=COLS))

    # rows removed from the rate outcomes by the cleaning rule in hg.clean_rates (T1b)
    near = df[(df.loan_type == 1) & (df.interest_rate.notna() | (df.rate_dropped == 1)) & (df.X.abs() <= h)]
    rc = near.groupby(["high_cost", "activity_year"]).rate_dropped.agg(["size", "sum"]).reset_index()
    rc.columns = ["high_cost", "activity_year", "conv_originations_with_rate", "dropped"]
    rc.to_csv(cfg.table("T1b_rate_cleaning.csv"), index=False)
    print(f"[rates] dropped {rc.dropped.sum():,} of {rc.conv_originations_with_rate.sum():,} conventional "
          f"originations with a rate within |X| <= {h}")
    del near

    # eligibility under each AMI vintage
    d, dl = (df.X <= 0), (df.X_lag <= 0)
    df["E_elig"] = (5 / 12 * dl + 7 / 12 * d).where(df.X_lag.notna())
    df["unambiguous"] = (d == dl) & df.X_lag.notna()
    # symmetric donut: the ambiguous band is (-w, 0] when AMI rose (and (0, w] when it fell), with
    # w = c |1 - MI(t-1)/MI(t)| = c |1 - R/R_lag|; drop (-w, w] using the median w per area and year
    c = np.where(df.high_cost == 1, 1.20, 1.00)
    df["donut_w"] = c * np.abs(1 - (df.X + c) / (df.X_lag + c))
    df["donut_w"] = df.groupby(["ami_area", "activity_year"], observed=True).donut_w.transform("median")
    df["unambiguous_sym"] = df.unambiguous & ~((df.X > -df.donut_w) & (df.X <= df.donut_w))
    # controls: missing values set to 0 plus a missing indicator, so both specifications use one sample
    for c in CONTROLS:
        df[f"{c}_na"] = df[c].isna().astype("float32")
        df[c] = df[c].fillna(0)
    ctrl = CONTROLS + [f"{c}_na" for c in CONTROLS]
    print(f"[load] {len(df):,} rows")

    t17, amb, t18, counts, t19 = [], [], [], [], []
    for name, hc, lab in CUTS:
        s = df[df.high_cost == hc]

        # ---- AMI timing (T17, T17b)
        near = s[s.X.abs() <= h]
        amb.append(near.groupby("activity_year").agg(n=("X", "size"), ambiguous=("unambiguous", lambda v: 1 - v.mean()),
                                                     dropped_symmetric=("unambiguous_sym", lambda v: 1 - v.mean()),
                                                     median_band_width=("donut_w", "median"))
                   .reset_index().assign(sample=name))
        for y, sub in OUTCOMES:
            base = subset(s, sub)
            t17.append({"sample": name, "subset": sub, "spec": "baseline (MI t)", **hg.did_disc(base, y, h=h)})
            t17.append({"sample": name, "subset": sub, "spec": "unambiguous eligibility",
                        **hg.did_disc(base[base.unambiguous], y, h=h)})
            t17.append({"sample": name, "subset": sub, "spec": "unambiguous + symmetric donut",
                        **hg.did_disc(base[base.unambiguous_sym], y, h=h)})
            t17.append({"sample": name, "subset": sub,
                        "spec": "fuzzy (assumed 5/12-7/12 weights; mechanical rescaling)",
                        **hg.did_disc_fuzzy(base, y, "E_elig", h=h)})
            print(pd.DataFrame(t17[-4:])[["sample", "subset", "spec", "outcome", "N", "tau", "tau_se"]]
                  .round(4).to_string(index=False, header=False))

        # ---- log counts per 0.01 bin (T18, T18b, F10)
        conv = s[s.loan_type == 1]
        groups = {"all applications": s, "conventional originations": conv[conv.gse_sold.notna()],
                  "conventional GSE-sold originations": conv[conv.gse_sold == 1]}
        for bw in (h, 0.20):
            cs = {g: hg.bin_counts(v, h=bw) for g, v in groups.items()}
            rel = cs["conventional GSE-sold originations"].merge(cs["all applications"], on=["activity_year", "k", "mid"],
                                                                 suffixes=("", "_app"))
            cs["GSE-sold relative to applications"] = rel.assign(n=rel.n / rel.n_app)[["activity_year", "k", "mid", "n"]]
            for g, cnt in cs.items():
                t18.append({"sample": name, "group": g, "period": "post vs pre",
                            **hg.count_disc(cnt, h=bw, years=hg.PRE_YEARS + hg.POST_YEARS)})
                for yr in hg.ALL_YEARS:
                    t18.append({"sample": name, "group": g, "period": str(yr), **hg.count_disc(cnt, h=bw, years=[yr])})
                if bw == h:
                    counts.append(cnt.assign(sample=name, group=g))
        t = pd.DataFrame([r for r in t18 if r["sample"] == name and r["h"] == h and r["period"] != "post vs pre"
                          and r["group"] in ("all applications", "conventional GSE-sold originations")])
        plots.yearly_groups_plot(t, "group", f"Year-by-year jump in log counts per 0.01 bin at {lab}",
                                 "Jump in log count", cfg.figure(f"F10_density_yearly_{name[:4]}.png"))

        # ---- approval and denial with and without borrower controls (T19)
        for y, sub in [("approved", "all"), ("denied", "all"), ("approved", "conventional"), ("denied", "conventional")]:
            base = subset(s, sub)
            for spec, cc in [("no controls", ()), ("borrower controls", ctrl)]:
                t19.append({"sample": name, "subset": sub, "spec": spec, **hg.did_disc(base, y, h=h, controls=cc)})
        del s, near, conv, groups
        gc.collect()

    pd.DataFrame(t17).to_csv(cfg.table("T17_ami_timing_eligibility.csv"), index=False)
    pd.concat(amb).to_csv(cfg.table("T17b_ambiguous_share.csv"), index=False)
    pd.DataFrame(t18).to_csv(cfg.table("T18_density_counts.csv"), index=False)
    pd.concat(counts).to_csv(cfg.table("T18b_bin_counts.csv"), index=False)
    pd.DataFrame(t19).to_csv(cfg.table("T19_approval_controls.csv"), index=False)
    print("\nresults in", cfg.out_dir)


if __name__ == "__main__":
    main()
