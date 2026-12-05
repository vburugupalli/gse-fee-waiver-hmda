"""Step 2 - main HMDA analysis.

Downloads and filters HMDA 2019-2025, builds the analysis file, and estimates the effect of the
GSE upfront-fee waiver at the 100% AMI cutoff (non-high-cost areas) and the 120% AMI cutoff
(high-cost areas) with a local linear difference-in-discontinuities design.

  python src/run_hmda_analysis.py --root . --download --cleanup

Tables (results/tables/)
  T0   FHFA AMI relative to HMDA's FFIEC median family income, by year
  T1   main difference-in-discontinuities estimates, with placebo-threshold estimates
  T2   year-by-year discontinuities
  T3   covariate balance
  T4   density tests
  T5   applications in the analysis window, by year and area type
  T6   bandwidth sensitivity (h = 0.05, 0.10, 0.15)
  T7   robustness: donut hole, CLTV split, 2019 dropped, 120% cutoff without high-balance loans
  T8   current-year vs prior-year AMI (T8b: year by year)
  T10  placebo-cutoff distribution for total loan costs at the 100% cutoff
  T11  robust bias-corrected RD (rdrobust)
Figures (results/figures/): F1-F7
"""
import argparse
import dataclasses
import gc
import glob
import os

import duckdb
import numpy as np
import pandas as pd

import hmda_gse as hg
import plots
from hmda_gse import ACCESS, MECH

CUTS = {"c100_nonhighcost": "1.00 AMI (non-high-cost areas)", "c120_highcost": "1.20 AMI (high-cost areas)"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".", help="project folder (data/, work/ and results/ live here)")
    ap.add_argument("--download", action="store_true", help="download HMDA years that are not yet ingested")
    ap.add_argument("--raw", default="", help="folder for the large HMDA CSVs (default <root>/data/hmda_raw)")
    ap.add_argument("--cleanup", action="store_true", help="delete each HMDA CSV after it is converted to parquet")
    ap.add_argument("--h", type=float, default=0.10, help="bandwidth in units of income / AMI")
    ap.add_argument("--min-rows", type=int, default=300_000, help="minimum filtered rows expected per HMDA year")
    a = ap.parse_args()
    cfg = hg.Config.from_root(a.root, raw_dir=a.raw)

    # ---- 1. HMDA: download, filter to the study population, save one parquet per year
    parquets = {}
    for y in cfg.years:
        out = f"{cfg.work_dir}/hmda/hmda_{y}.parquet"
        if os.path.exists(out):
            parquets[y] = out
            continue
        rawdir = cfg.raw_dir or f"{cfg.data_dir}/hmda_raw"
        csvs = glob.glob(f"{rawdir}/{y}_public_lar*.csv")
        if not csvs and (a.download or os.path.exists(f"{rawdir}/{y}_public_lar_csv.zip")):
            csvs = [hg.download_hmda(cfg, y)]
        if not csvs:
            print(f"[skip] no HMDA CSV for {y}")
            continue
        parquets[y] = hg.ingest_hmda(cfg, csvs[0], y)
        if a.cleanup:
            os.remove(csvs[0])

    # every year must be present and of realistic size before anything is estimated
    counts = {y: duckdb.connect().execute(f"SELECT count(*) FROM '{p}'").fetchone()[0] for y, p in parquets.items()}
    for y, n in counts.items():
        print(f"[check] HMDA {y}: {n:,} applications in the study population")
    missing = [y for y in cfg.years if y not in parquets]
    small = [y for y, n in counts.items() if n < a.min_rows]
    if missing or small:
        raise SystemExit(f"STOP: HMDA years missing {missing} or implausibly small {small}. "
                         "Re-run the download before analysing.")
    with open(cfg.path(cfg.out_dir, "DATA_SOURCE.txt"), "w") as f:
        f.write("HMDA Snapshot LAR, applications in the study population per year:\n")
        f.writelines(f"{y}: {n}\n" for y, n in counts.items())

    # ---- 2. analysis file: join AMI and loan limits, build the running variable and outcomes
    ami = pd.concat([hg.load_ami(cfg, y) for y in parquets])
    lim = pd.concat([hg.load_loan_limits(cfg, y) for y in parquets])
    df = hg.build_analysis(cfg, parquets, ami, lim, save_dir=f"{cfg.work_dir}/analysis")
    del ami, lim
    df.groupby(["activity_year", "high_cost"]).size().unstack().to_csv(cfg.table("T5_sample_counts.csv"))
    df.groupby("activity_year").ami_ffiec_ratio.describe()[["mean", "25%", "50%", "75%"]].to_csv(
        cfg.table("T0_ami_vs_ffiec.csv"))
    samples = {"c100_nonhighcost": df[df.high_cost == 0], "c120_highcost": df[df.high_cost == 1]}
    del df
    gc.collect()

    # ---- 3. main estimates, figures and falsification tests, separately for each cutoff
    results, yearly, balance, dens = [], [], [], []
    for name, s in samples.items():
        lab = CUTS[name]
        conv_orig = s[s.loan_type == 1]
        plots.rd_plot(conv_orig, "total_loan_costs", f"Total loan costs at {lab}, conventional originations",
                      "Mean total loan costs ($)", cfg.figure(f"F1_costs_{name}.png"))
        plots.rd_plot(conv_orig, "gse_sold", f"Sold to Fannie/Freddie at {lab}, conventional originations",
                      "Share", cfg.figure(f"F2_gse_{name}.png"))
        plots.rd_plot(s, "conventional", f"Conventional share of applications at {lab}",
                      "Share", cfg.figure(f"F3_conventional_{name}.png"))
        plots.rd_plot(s, "approved", f"Approval rate at {lab}", "Approval rate", cfg.figure(f"F4_approval_{name}.png"))
        plots.density_plot(s, f"Distribution of income/AMI around {lab}", cfg.figure(f"F5_density_{name}.png"))

        # pricing outcomes on conventional originations, access outcomes on all applications
        for y, _ in MECH:
            results.append({"sample": name, "subset": "conventional", **hg.did_disc(conv_orig, y, h=a.h)})
        results.append({"sample": name, "subset": "conventional", **hg.did_disc(conv_orig, "effective_rate", h=a.h)})
        for y, _ in ACCESS:
            results.append({"sample": name, "subset": "all", **hg.did_disc(s, y, h=a.h)})
        results.append({"sample": name, "subset": "conventional",
                        **hg.did_disc(s[s.loan_type == 1], "approved", h=a.h)})
        # placebo threshold: the cutoff that does not apply in this area type
        for y in ["total_loan_costs", "conventional", "approved"]:
            base = conv_orig if y == "total_loan_costs" else s
            results.append({"sample": name, "subset": "PLACEBO other cutoff",
                            **hg.did_disc(base, y, xcol="X_alt", h=a.h)})
        # year-by-year jumps (pre-trends)
        for y, sub in [("total_loan_costs", conv_orig), ("conventional", s), ("approved", s)]:
            t = hg.yearly_disc(sub, y, h=a.h).assign(sample=name, outcome=y)
            yearly.append(t)
            plots.yearly_plot(t, f"Year-by-year discontinuity: {y} at {lab}", "Jump at cutoff",
                              cfg.figure(f"F6_yearly_{y}_{name}.png"))
        balance.append(hg.balance_table(s, h=a.h).assign(sample=name))
        # the full-sample density test only at 120%: the 100% periods have 3-4 million applications
        dens += hg.density_tests(s, name, full=name.startswith("c120"))

    bw = []
    for name, s in samples.items():
        conv = s[s.loan_type == 1]
        for h in (0.05, 0.10, 0.15):
            bw.append({"sample": name, "subset": "conventional", **hg.did_disc(conv, "total_loan_costs", h=h)})
            for y in ("conventional", "approved"):
                bw.append({"sample": name, "subset": "all", **hg.did_disc(s, y, h=h)})
    pd.DataFrame(bw).to_csv(cfg.table("T6_bandwidths.csv"), index=False)
    pd.DataFrame(results).to_csv(cfg.table("T1_did_disc.csv"), index=False)
    pd.concat(yearly).to_csv(cfg.table("T2_yearly_jumps.csv"), index=False)
    pd.concat(balance).to_csv(cfg.table("T3_covariate_balance.csv"), index=False)
    pd.DataFrame(dens).to_csv(cfg.table("T4_density.csv"), index=False)
    print(pd.DataFrame(results)[["sample", "subset", "outcome", "N", "pre_jump", "tau", "tau_se"]]
          .round(4).to_string(index=False))

    # ---- 4. robustness (T7)
    rob = []
    for name, s in samples.items():
        conv = s[s.loan_type == 1]
        # donut hole: income is reported in $1,000s and heaps at multiples of $5,000
        for y in ("total_loan_costs", "discount_points", "gse_sold"):
            rob.append({"check": "donut |X|<0.01 dropped", "sample": name, "subset": "conventional",
                        **hg.did_disc(conv, y, h=a.h, donut=0.01)})
        for y in ("conventional", "approved"):
            rob.append({"check": "donut |X|<0.01 dropped", "sample": name, "subset": "all",
                        **hg.did_disc(s, y, h=a.h, donut=0.01)})
        # CLTV split: the waived fees grow with LTV, so the cost effect should be larger above 80.
        # This conditions on GSE sale, itself an outcome, so it is descriptive.
        gse = conv[conv.gse_sold == 1]
        for lab, sub in [("CLTV<=80", gse[gse.cltv <= 80]), ("CLTV>80", gse[gse.cltv > 80])]:
            rob.append({"check": "CLTV dose-response", "sample": name,
                        "subset": f"conventional GSE-sold, {lab}", **hg.did_disc(sub, "total_loan_costs", h=a.h)})
        # pre-period 2020-2021 only: until July 2019 HomeReady and Home Possible used a 100% AMI
        # income limit, so part of 2019 already carried a pricing benefit at the 100% cutoff
        s20 = s[s.activity_year != 2019]
        c20 = s20[s20.loan_type == 1]
        for y, _ in MECH:
            rob.append({"check": "pre = 2020-2021 (2019 dropped)", "sample": name, "subset": "conventional",
                        **hg.did_disc(c20, y, h=a.h)})
        for y, _ in ACCESS:
            rob.append({"check": "pre = 2020-2021 (2019 dropped)", "sample": name, "subset": "all",
                        **hg.did_disc(s20, y, h=a.h)})
        del s20, c20
    # 120% cutoff without high-balance loans (amount above the national baseline limit), which carry
    # their own GSE pricing. HMDA loan_amount is the midpoint of a $10,000 bin.
    s = samples["c120_highcost"]
    s = s[s.loan_amount <= s.activity_year.astype(int).map(hg.BASELINE_LIMIT)]
    conv = s[s.loan_type == 1]
    for y in ("total_loan_costs", "discount_points", "interest_rate", "gse_sold"):
        rob.append({"check": "no high-balance loans", "sample": "c120_highcost", "subset": "conventional",
                    **hg.did_disc(conv, y, h=a.h)})
    for y in ("conventional", "approved"):
        rob.append({"check": "no high-balance loans", "sample": "c120_highcost", "subset": "all",
                    **hg.did_disc(s, y, h=a.h)})
    pd.DataFrame(rob).to_csv(cfg.table("T7_robustness.csv"), index=False)
    print(pd.DataFrame(rob)[["check", "sample", "subset", "outcome", "N", "tau", "tau_se"]]
          .round(4).to_string(index=False))
    del samples, s, conv, gse, sub
    gc.collect()

    # ---- 5. AMI timing (T8): the GSEs switch to the new AMI partway through the year and HMDA records
    #      only the year, so rebuild with the prior year's AMI (MI t-1) and compare the two versions
    ami1 = pd.concat([hg.load_ami(cfg, y, lag=1) for y in parquets])
    lim = pd.concat([hg.load_loan_limits(cfg, y) for y in parquets])
    df1 = hg.build_analysis(cfg, parquets, ami1, lim, save_dir=f"{cfg.work_dir}/analysis_amilag1")
    del ami1, lim
    timing, tyearly = [], []
    for name, hc in [("c100_nonhighcost", 0), ("c120_highcost", 1)]:
        s1 = df1[df1.high_cost == hc]
        for y, subset in [("total_loan_costs", "conventional"), ("approved", "all")]:
            sub = s1[s1.loan_type == 1] if subset == "conventional" else s1
            cur = next(r for r in results if (r["sample"], r["subset"], r["outcome"]) == (name, subset, y))
            timing.append({"ami": "current year (MI t)", "sample": name, "subset": subset, **cur})
            timing.append({"ami": "prior year (MI t-1)", "sample": name, "subset": subset,
                           **hg.did_disc(sub, y, h=a.h)})
            tyearly.append(hg.yearly_disc(sub, y, h=a.h).assign(ami="prior year (MI t-1)", sample=name, outcome=y))
        del s1, sub
    del df1
    gc.collect()
    cur_y = pd.concat(yearly)
    cur_y = cur_y[cur_y.outcome.isin(["total_loan_costs", "approved"])].assign(ami="current year (MI t)")
    pd.DataFrame(timing).to_csv(cfg.table("T8_ami_timing.csv"), index=False)
    pd.concat([cur_y, *tyearly]).to_csv(cfg.table("T8b_ami_timing_yearly.csv"), index=False)
    print(pd.DataFrame(timing)[["ami", "sample", "outcome", "N", "pre_jump", "post_jump", "post_jump_se", "tau", "tau_se"]]
          .round(4).to_string(index=False))

    # ---- 6. wider analysis file (|R - c| <= 0.40) for the placebo grid and rdrobust, which need
    #      data further from the cutoff than the main window of 0.25
    ami = pd.concat([hg.load_ami(cfg, y) for y in parquets])
    lim = pd.concat([hg.load_loan_limits(cfg, y) for y in parquets])
    wide = hg.build_analysis(dataclasses.replace(cfg, window=0.40), parquets, ami, lim)
    del ami, lim
    wide = wide[["X", "R", "high_cost", "loan_type", "period", "post", "activity_year", "ami_area",
                 "total_loan_costs", "discount_points", "approved"]]
    gc.collect()

    # placebo cutoffs 0.70-1.40 for total loan costs at the 100% cutoff (T10, F7). Each placebo uses
    # one side of the true cutoff only, so the real jump at 1.00 never enters a placebo window;
    # 0.80 is skipped because it was the HomeReady / Home Possible income limit.
    conv = wide[(wide.high_cost == 0) & (wide.loan_type == 1)]
    plac = []
    for c in np.round(np.arange(0.70, 1.401, 0.02), 2):
        true = abs(c - 1.0) < 1e-9
        if (not true and abs(c - 1.0) <= 0.04 + 1e-9) or abs(c - 0.80) < 1e-9:
            continue
        side = conv if true else conv[conv.R <= 1.0] if c < 1 else conv[conv.R > 1.0]
        side = side.assign(Xp=side.R - c)
        plac.append({"cutoff": c, "is_true": true, **hg.did_disc(side, "total_loan_costs", xcol="Xp", h=a.h)})
    plac = pd.DataFrame(plac)
    plac.to_csv(cfg.table("T10_placebo_cutoffs.csv"), index=False)
    plots.placebo_plot(plac, "Total loan costs: diff-in-disc at placebo cutoffs vs the true 100% AMI cutoff",
                       "Change in jump ($)", cfg.figure("F7_placebo_cutoffs_c100.png"))
    t0 = plac[plac.is_true].iloc[0]
    fk = plac[~plac.is_true]
    print(f"[placebo] true tau {t0.tau:.1f}; {(fk.tau.abs() >= abs(t0.tau)).sum()} of {len(fk)} placebo "
          f"|tau| >= |true|; {(fk.tau_hi < 0).sum() + (fk.tau_lo > 0).sum()} placebo CIs exclude 0")
    del conv, side

    # robust bias-corrected inference (T11): rdrobust in each period with an MSE-optimal bandwidth;
    # post - pre difference with an SE that treats the two periods as independent
    rbc = []
    for name, hc in [("c100_nonhighcost", 0), ("c120_highcost", 1)]:
        s = wide[wide.high_cost == hc]
        for y, subset in [("total_loan_costs", "conventional"), ("discount_points", "conventional"),
                          ("approved", "all")]:
            sub = s[s.loan_type == 1] if subset == "conventional" else s
            for fe in (False, True):
                pre, post = (hg.rdrobust_bc(sub, y, per, fe=fe) for per in ("pre", "post"))
                diff, se = post["bc"] - pre["bc"], np.hypot(post["rb_se"], pre["rb_se"])
                rbc.append({"sample": name, "subset": subset, "outcome": y, "area_year_demeaned": fe,
                            **{f"pre_{k}": v for k, v in pre.items() if k not in ("outcome", "period", "area_year_demeaned")},
                            **{f"post_{k}": v for k, v in post.items() if k not in ("outcome", "period", "area_year_demeaned")},
                            "diff_bc": diff, "diff_se": se, "diff_lo": diff - 1.96 * se, "diff_hi": diff + 1.96 * se})
    del wide, s, sub
    gc.collect()
    rbc = pd.DataFrame(rbc)
    rbc.to_csv(cfg.table("T11_rdrobust.csv"), index=False)
    print(rbc[["sample", "outcome", "area_year_demeaned", "pre_h", "pre_bc", "post_h", "post_bc", "diff_bc", "diff_se"]]
          .round(4).to_string(index=False))
    print("\nresults in", cfg.out_dir)


if __name__ == "__main__":
    main()
