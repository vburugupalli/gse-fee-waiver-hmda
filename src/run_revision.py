"""Step 5 - analyses added for the journal version (run after steps 1-4).

  python src/run_revision.py --root .            # needs work/analysis_ami2/ (step 4) and work/pudb/ (step 3)
  python src/run_revision.py --root . --no-panel # skip the lender-type split (no HMDA panel download)

All estimates reuse the estimators in hmda_gse.py (did_disc, did_disc_fuzzy, ddd_disc, rdrobust_bc), so
they are directly comparable with tables T1-T19. Main sample: 100% AMI cutoff, non-high-cost areas;
the 120% cutoff is run alongside. Tables go to results/tables/revision/.

  R1  tract-matched sample: 2019-2021 HMDA uses 2010 tracts, so ~31% of pre-period rows take AMI from
      the county (modal value); post-period rows match by tract ~99%. Re-estimate on tract-matched rows.
  R2  fuzzy diff-in-disc under alternative AMI-vintage weights w = share of a year's actions whose
      eligibility uses the prior-year AMI (5/12 = calendar months before June; 0.50 and 7/12 allow for
      the application-to-action lag, since Fannie Mae assigns AMI by application date).
  R3  effective rate under alternative points-to-rate factors k in {1/8, 1/6, 1/4, 0.35}.
  R4  bandwidth sweep h in {0.04, ..., 0.20} for costs, points and the effective rate (baseline and
      unambiguous eligibility).
  R5  rdrobust (CCT) with and without area-by-year demeaning, explicit mass-point adjustment.
  R6  lender type: independent mortgage companies vs depositories and affiliates (HMDA Reporter
      Panel, other_lender_code == 3), separate diff-in-discs and their difference.
  R7  PUDB triple difference on loans whose eligibility does not depend on the AMI vintage
      (income / MI(t) and income / MI(t-1) on the same side of the cutoff).
  R8  tract-matched + unambiguous eligibility, the most conservative HMDA sample.
"""
import argparse
import gc
import glob
import io
import os
import zipfile

import numpy as np
import pandas as pd

import hmda_gse as hg

CUTS = [("c100_nonhighcost", 0), ("c120_highcost", 1)]
PRICE = ["total_loan_costs", "discount_points", "interest_rate", "effective_rate", "gse_sold"]
ACCESS = ["approved", "conventional"]
K_FACTORS = [0.125, 1 / 6, 0.25, 0.35]
W_GRID = [5 / 12, 0.50, 7 / 12]
H_GRID = [0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20]
PANEL_URL = "https://files.ffiec.cfpb.gov/static-data/snapshot/{y}/{y}_public_panel_csv.zip"
COLS = ["activity_year", "ami_area", "period", "post", "X", "X_lag", "high_cost", "loan_type", "lei",
        "tract_match", "loan_amount", "interest_rate", "discount_points", "total_loan_costs", "gse_sold",
        "approved", "conventional", "effective_rate"]


def subset(s, y):
    """Access outcomes on all applications, pricing outcomes on conventional originations."""
    return s if y in ACCESS else s[s.loan_type == 1]


def row(tag, name, y, res, **kw):
    return {**res, "check": tag, "sample": name, "outcome": y, **kw}


def safe(fn, *args, **kw):
    """Run an estimator; return NaNs (with the reason) when the sample cannot identify the jump,
    e.g. a narrow bandwidth inside which unambiguous eligibility leaves no rows below the cutoff."""
    try:
        return fn(*args, **kw)
    except Exception as e:  # noqa: BLE001
        print(f"  [skip] {fn.__name__} {args[1] if len(args) > 1 else ''}: {type(e).__name__} {e}")
        return {"tau": np.nan, "tau_se": np.nan, "note": f"{type(e).__name__}"}


def add_k(df):
    amt = df.loan_amount.where(df.loan_amount > 0)
    pts_pct = df.discount_points / amt * 100
    for k in K_FACTORS:
        df[f"eff_k{k:.3f}"] = (df.interest_rate + k * pts_pct).astype("float32")
    return df


# --------------------------------------------------------------------------- HMDA panel (lender type)
def load_panel(cfg, years, download=True):
    """LEI -> nonbank flag (other_lender_code == 3, independent mortgage company), one row per LEI-year."""
    out = []
    pdir = os.path.join(cfg.data_dir, "panel")
    os.makedirs(pdir, exist_ok=True)
    for y in years:
        files = glob.glob(os.path.join(pdir, f"{y}*panel*"))
        if not files and download:
            import urllib.request
            dest = os.path.join(pdir, f"{y}_public_panel_csv.zip")
            try:
                urllib.request.urlretrieve(PANEL_URL.format(y=y), dest)
                files = [dest]
            except Exception as e:  # noqa: BLE001
                print(f"[panel {y}] download failed ({e}); place the {y} Reporter Panel in {pdir}")
                continue
        if not files:
            continue
        f = files[0]
        if f.endswith(".zip"):
            with zipfile.ZipFile(f) as z:
                name = [n for n in z.namelist() if n.lower().endswith((".csv", ".txt"))][0]
                raw = z.read(name).decode("utf-8", errors="replace")
        else:
            raw = open(f, encoding="utf-8", errors="replace").read()
        first = raw.split("\n", 1)[0]
        sep = "|" if first.count("|") > first.count(",") else ","   # the Reporter Panel has used both
        p = pd.read_csv(io.StringIO(raw), sep=sep, dtype=str)
        p.columns = [c.strip().lower() for c in p.columns]
        lei = next(c for c in p.columns if c in ("lei", "respondent_lei"))
        olc = next(c for c in p.columns if "other_lender_code" in c)
        q = pd.DataFrame({"lei": p[lei].str.strip(), "activity_year": y,
                          "nonbank": (pd.to_numeric(p[olc], errors="coerce") == 3).astype(float)})
        print(f"[panel {y}] {len(q):,} LEIs, nonbank share {q.nonbank.mean():.1%}")
        out.append(q.drop_duplicates(["lei", "activity_year"]))
    return pd.concat(out, ignore_index=True) if out else None


# --------------------------------------------------------------------------- PUDB with prior-year AMI
def pudb_unambiguous(cfg, pudb):
    """Attach MI(t-1) by county from the FHFA AMI history file; R_lag = income / MI(t-1)."""
    f = sorted(glob.glob(os.path.join(cfg.data_dir, "ami", "*")), reverse=True)
    a = None
    for g in f:
        try:
            a = hg._read_any(g)
            a.columns = [str(c).strip().upper() for c in a.columns]
            if {"STATE", "CNTY"} <= set(a.columns):
                break
        except Exception:  # noqa: BLE001
            continue
    a["county_code"] = a.STATE.astype(str).str.zfill(2) + a.CNTY.astype(str).str.zfill(3)
    rows = []
    for y in sorted(pudb.activity_year.unique()):
        mi = f"MI{int(y) - 1}"
        if mi not in a.columns:
            continue
        v = pd.to_numeric(a[mi], errors="coerce")
        m = (a.assign(v=v)[v > 0].groupby("county_code").v.agg(lambda s: s.mode().iloc[0])
               .rename("ami_lag").reset_index().assign(activity_year=y))
        rows.append(m)
    lag = pd.concat(rows)
    d = pudb.copy()
    d["county_code"] = d.county_code.astype(str)
    d = d.merge(lag, on=["county_code", "activity_year"], how="left")
    d["X_lag"] = d.income_annual / d.ami_lag - d.cutoff
    d["unambiguous"] = ((d.X <= 0) == (d.X_lag <= 0)) & d.X_lag.notna()
    for c in ["county_code", "ami_area", "period"]:
        d[c] = d[c].astype("category")
    print(f"[pudb] MI(t-1) matched for {d.ami_lag.notna().mean():.1%} of loans; "
          f"ambiguous within |X|<=0.10: {1 - d.loc[d.X.abs() <= 0.1, 'unambiguous'].mean():.1%}")
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--h", type=float, default=0.10)
    ap.add_argument("--no-panel", action="store_true")
    ap.add_argument("--no-pudb", action="store_true")
    a = ap.parse_args()
    h = a.h
    cfg = hg.Config.from_root(a.root)
    odir = os.path.join(cfg.out_dir, "tables", "revision")
    os.makedirs(odir, exist_ok=True)

    df = hg.load_analysis(cfg.work_dir, "analysis_ami2", columns=COLS)
    df = add_k(df)
    df["unambiguous"] = (df.X <= 0) == (df.X_lag <= 0)
    df.loc[df.X_lag.isna(), "unambiguous"] = False
    d_, dl_ = (df.X <= 0).astype(float), (df.X_lag <= 0).astype(float)
    for w in W_GRID:
        df[f"E_w{w:.3f}"] = (w * dl_ + (1 - w) * d_).where(df.X_lag.notna())
    df["tract_match"] = df.tract_match.astype(bool)
    print(f"[load] {len(df):,} rows; tract-matched share by year:\n"
          f"{df.groupby('activity_year').tract_match.mean().round(3).to_string()}")

    r1, r2, r3, r4, r5, r6, r8 = [], [], [], [], [], [], []
    for name, hc in CUTS:
        s = df[df.high_cost == hc]
        for y in PRICE + ACCESS:
            b = subset(s, y)
            # R1 tract-matched rows only (all years) and pre-period-only restriction
            r1.append(row("baseline", name, y, safe(hg.did_disc, b, y, h=h)))
            r1.append(row("tract-matched, all years", name, y, safe(hg.did_disc, b[b.tract_match], y, h=h)))
            keep = b.tract_match | (b.post == 1) | (b.period.astype(str) == "2022")
            r1.append(row("tract-matched pre-period only", name, y, safe(hg.did_disc, b[keep], y, h=h)))
            # R8 most conservative: tract-matched and unambiguous
            r8.append(row("tract-matched + unambiguous", name, y,
                          safe(hg.did_disc, b[b.tract_match & b.unambiguous], y, h=h)))
            # R2 fuzzy, alternative weights
            for w in W_GRID:
                r2.append(row("fuzzy", name, y, safe(hg.did_disc_fuzzy, b, y, f"E_w{w:.3f}", h=h), w=w))
            gc.collect()
        # R3 points-to-rate factor
        conv = s[s.loan_type == 1]
        for k in K_FACTORS:
            y = f"eff_k{k:.3f}"
            r3.append(row("baseline", name, "effective_rate", safe(hg.did_disc, conv, y, h=h), k=k))
            r3.append(row("unambiguous", name, "effective_rate", safe(hg.did_disc, conv[conv.unambiguous], y, h=h), k=k))
            r3.append(row("fuzzy w=5/12", name, "effective_rate",
                          safe(hg.did_disc_fuzzy, conv, y, "E_w0.417", h=h), k=k))
        # R4 bandwidth sweep
        for y in ["total_loan_costs", "discount_points", "effective_rate"]:
            for hh in H_GRID:
                r4.append(row("baseline", name, y, safe(hg.did_disc, conv, y, h=hh)))
                r4.append(row("unambiguous", name, y, safe(hg.did_disc, conv[conv.unambiguous], y, h=hh)))
        # R5 rdrobust, both versions, per period
        for y in ["total_loan_costs", "discount_points", "effective_rate"]:
            for fe in (False, True):
                pre, post = (hg.rdrobust_bc(conv, y, p, fe=fe) for p in ("pre", "post"))
                diff, se = post["bc"] - pre["bc"], np.hypot(post["rb_se"], pre["rb_se"])
                r5.append({"sample": name, "outcome": y, "area_year_demeaned": fe,
                           **{f"pre_{k}": v for k, v in pre.items() if k not in ("outcome", "period", "area_year_demeaned")},
                           **{f"post_{k}": v for k, v in post.items() if k not in ("outcome", "period", "area_year_demeaned")},
                           "diff_bc": diff, "diff_se": se, "diff_lo": diff - 1.96 * se, "diff_hi": diff + 1.96 * se})
        del s, conv
        gc.collect()

    for tab, nm in [(r1, "R1_tract_matched"), (r2, "R2_fuzzy_weights"), (r3, "R3_points_factor"),
                    (r4, "R4_bandwidth_sweep"), (r5, "R5_rdrobust"), (r8, "R8_tract_unambiguous")]:
        pd.DataFrame(tab).to_csv(os.path.join(odir, f"{nm}.csv"), index=False)
        print(f"[write] {nm}: {len(tab)} rows")

    # R6 lender type
    if not a.no_panel:
        panel = load_panel(cfg, sorted(df.activity_year.unique()))
        if panel is not None:
            df["lei"] = df.lei.astype(str)
            df = df.merge(panel, on=["lei", "activity_year"], how="left")
            print(f"[panel] LEI match {df.nonbank.notna().mean():.1%}")
            for name, hc in CUTS:
                s = df[(df.high_cost == hc) & df.nonbank.notna()]
                for y in ["total_loan_costs", "discount_points", "effective_rate", "gse_sold", "approved"]:
                    b = subset(s, y)
                    for grp, v in [("nonbank", 1.0), ("bank or affiliate", 0.0)]:
                        r6.append(row(grp, name, y, safe(hg.did_disc, b[b.nonbank == v], y, h=h)))
                    r6.append(row("nonbank minus bank", name, y,
                                  safe(hg.ddd_disc, b, y, group="nonbank", cluster="ami_area", h=h)))
            pd.DataFrame(r6).to_csv(os.path.join(odir, "R6_lender_type.csv"), index=False)
            print(f"[write] R6_lender_type: {len(r6)} rows")

    # R7 PUDB on unambiguous eligibility
    if not a.no_pudb:
        del df
        gc.collect()
        p = pudb_unambiguous(cfg, hg.load_pudb(cfg.work_dir))
        r7 = []
        for name, hc in CUTS:
            s = p[p.high_cost == hc]
            for y, ent in [("rate", "all"), ("points", "fannie")]:
                b = s if ent == "all" else s[s.fannie == 1]
                for lab, bb in [("all loans", b), ("unambiguous eligibility", b[b.unambiguous])]:
                    r7.append(row(lab, name, y, safe(hg.ddd_disc, bb, y, group="fthb", h=h)))
        pd.DataFrame(r7).to_csv(os.path.join(odir, "R7_pudb_unambiguous.csv"), index=False)
        print(f"[write] R7_pudb_unambiguous: {len(r7)} rows")


if __name__ == "__main__":
    main()
