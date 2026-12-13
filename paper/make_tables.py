"""Build the LaTeX tables and figures for the manuscript from results/tables/*.csv.

  python paper/make_tables.py            # from the project root; writes paper/overleaf/{tables,figures}

Every number in the tables is read from a results CSV. Two kinds of derived quantities are computed
here and flagged in the table notes:
  * fuzzy diff-in-disc under other AMI-vintage weights w: the estimator is linear in the treatment
    variable, so the first stage is fs(w) = (1 - w) + w J, where J is the jump in eligibility under the
    prior-year AMI; J is recovered from the reported first stage at w = 5/12. The estimate is the
    sharp reduced form divided by fs(w) (first-stage sampling error ignored; its SE is 0.007).
  * pass-through per eligible borrower: tau / (s_GSE x s_FTHB), shares taken from T1 and T13. The main
    specification takes s_GSE from the HMDA purchaser code; the sensitivity analysis takes it from the
    ratio of PUDB acquisitions to HMDA originations (R13).
If results/tables/revision/ exists (run_revision.py), its estimates replace the [PENDING] cells.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
T = os.path.join(ROOT, "results", "tables")
REV = os.path.join(T, "revision")
OUT = os.path.join(ROOT, "paper", "overleaf")
os.makedirs(f"{OUT}/tables", exist_ok=True)
os.makedirs(f"{OUT}/figures", exist_ok=True)
C100, C120 = "c100_nonhighcost", "c120_highcost"
PENDING = r"\pending{}"
NUMS = {}     # macros for numbers quoted in the text -> numbers.tex


def rd(f):
    return pd.read_csv(os.path.join(T, f))


def fmt(x, kind):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    if kind == "usd":
        return f"{x:,.0f}".replace("-", "$-$")
    if kind == "pp":       # percentage points of rate -> 3 decimals
        return f"{x:.3f}".replace("-", "$-$")
    if kind == "share":
        return f"{x:.3f}".replace("-", "$-$")
    if kind == "bp":
        return f"{x:.1f}".replace("-", "$-$")
    if kind == "pp2":
        return f"{x:.2f}".replace("-", "$-$")
    return f"{x}"


def est(tau, se, kind):
    if tau is None or np.isnan(tau):
        return "--", ""
    t = abs(tau / se) if se else 0
    star = "^{***}" if t > 2.576 else "^{**}" if t > 1.96 else "^{*}" if t > 1.645 else ""
    a = fmt(tau, kind)
    return (f"${a.replace('$', '')}{star}$" if star else a), f"({fmt(se, kind).replace('$-$', '')})"


KIND = {"total_loan_costs": "usd", "discount_points": "usd", "interest_rate": "pp", "rate_spread": "pp",
        "effective_rate": "pp", "gse_sold": "share", "conventional": "share", "approved": "share",
        "denied": "share", "originated": "share", "rate": "pp", "points": "usd"}
LABEL = {"total_loan_costs": "Total loan costs (\\$)", "discount_points": "Discount points (\\$)",
         "interest_rate": "Interest rate (pp)", "rate_spread": "Rate spread (pp)",
         "effective_rate": "Effective rate (pp)", "gse_sold": "Sold to an Enterprise (share)",
         "conventional": "Conventional (share of applications)", "approved": "Approved (share of decisions)",
         "denied": "Denied (share of decisions)", "originated": "Originated (share of applications)",
         "rate": "Interest rate (pp)", "points": "Discount points (\\$, Fannie Mae)"}


def num(name, value, kind):
    """Signed macro \\n<name> (true minus sign) and absolute-value macro \\na<name> for 'fell by' phrasing."""
    if kind == "raw":
        NUMS[name] = value
        return
    NUMS[name] = fmt(value, kind).replace("$-$", "\\ensuremath{-}")
    NUMS["a" + name] = fmt(abs(value), kind)


def write(name, body):
    with open(f"{OUT}/tables/{name}.tex", "w") as f:
        f.write(body)


def pick(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).to_numpy()
    r = df[m]
    assert len(r) == 1, (kw, len(r))
    return r.iloc[0]


# =========================================================================== Table: main estimates
t1 = rd("T1_did_disc.csv")
rows = []
for y, sub in [("total_loan_costs", "conventional"), ("discount_points", "conventional"),
               ("interest_rate", "conventional"), ("rate_spread", "conventional"),
               ("effective_rate", "conventional"), ("gse_sold", "conventional"),
               ("conventional", "all"), ("approved", "all"), ("denied", "all"), ("originated", "all")]:
    cells = []
    for s in (C100, C120):
        r = pick(t1, sample=s, subset=sub, outcome=y)
        a, b = est(r.tau, r.tau_se, KIND[y])
        p, q = est(r.pre_jump, r.pre_jump_se, KIND[y])
        cells.append((p, q, a, b, int(r.N)))
    rows.append((y, cells))
body = [r"\begin{tabular}{lcccccc}", r"\toprule",
        r" & \multicolumn{3}{c}{100\% AMI cutoff (non-high-cost)} & \multicolumn{3}{c}{120\% AMI cutoff (high-cost)} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Outcome & Pre jump $\gamma_0$ & Change $\tau$ & $N$ & Pre jump $\gamma_0$ & Change $\tau$ & $N$ \\", r"\midrule",
        r"\multicolumn{7}{l}{\emph{Pricing (conventional originations)}} \\"]
for i, (y, cells) in enumerate(rows):
    if i == 6:
        body.append(r"\multicolumn{7}{l}{\emph{Loan type and access (all applications)}} \\")
    (p1, q1, a1, b1, n1), (p2, q2, a2, b2, n2) = cells
    body.append(f"{LABEL[y]} & {p1} & {a1} & {n1:,} & {p2} & {a2} & {n2:,} \\\\")
    body.append(f" & {q1} & {b1} & & {q2} & {b2} & \\\\")
body += [r"\bottomrule", r"\end{tabular}"]
write("tab_main", "\n".join(body))
r = pick(t1, sample=C100, subset="conventional", outcome="total_loan_costs")
num("costTau", r.tau, "usd"); num("costSE", r.tau_se, "usd"); num("costPre", r.pre_jump, "usd")
num("costPreSE", r.tau_se * 0 + r.pre_jump_se, "usd"); num("costMean", r.dep_mean_pre, "usd")
num("costLo", r.tau_lo, "usd"); num("costHi", r.tau_hi, "usd")
r = pick(t1, sample=C100, subset="conventional", outcome="discount_points")
num("ptsTau", r.tau, "usd"); num("ptsSE", r.tau_se, "usd"); num("ptsMean", r.dep_mean_pre, "usd")
r = pick(t1, sample=C100, subset="conventional", outcome="effective_rate")
num("effTau", r.tau * 100, "bp"); num("effSE", r.tau_se * 100, "bp")
r = pick(t1, sample=C100, subset="conventional", outcome="interest_rate")
num("rateTau", r.tau * 100, "bp"); num("rateSE", r.tau_se * 100, "bp")
r = pick(t1, sample=C120, subset="conventional", outcome="gse_sold")
num("gseTauHC", r.tau * 100, "bp"); num("gseSEHC", r.tau_se * 100, "bp")
r = pick(t1, sample=C120, subset="conventional", outcome="total_loan_costs")
num("costTauHC", r.tau, "usd"); num("costSEHC", r.tau_se, "usd")
gse_share = pick(t1, sample=C100, subset="conventional", outcome="gse_sold").dep_mean_pre

# =========================================================================== Table: eligibility correction
t17 = rd("T17_ami_timing_eligibility.csv")
fz = "fuzzy (assumed 5/12-7/12 weights; mechanical rescaling)"
outs = ["total_loan_costs", "discount_points", "interest_rate", "effective_rate", "gse_sold", "approved"]
subs = {"approved": "all"}
rev2 = pd.read_csv(f"{REV}/R2_fuzzy_weights.csv") if os.path.exists(f"{REV}/R2_fuzzy_weights.csv") else None
colnames = ["Baseline ($MI_t$)", "Unambiguous", "Unambig.\\ + sym.\\ donut",
            "Fuzzy, $w=5/12$", "Fuzzy, $w=1/2$", "Fuzzy, $w=7/12$"]
body = [r"\begin{tabular}{l" + "c" * 6 + "}", r"\toprule",
        "Outcome & " + " & ".join(colnames) + r" \\", r"\midrule"]
derived_used = False
FUZZY = {}
for y in outs:
    sub = subs.get(y, "conventional")
    base = pick(t17, sample=C100, subset=sub, spec="baseline (MI t)", outcome=y)
    un = pick(t17, sample=C100, subset=sub, spec="unambiguous eligibility", outcome=y)
    sym = pick(t17, sample=C100, subset=sub, spec="unambiguous + symmetric donut", outcome=y)
    f5 = pick(t17, sample=C100, subset=sub, spec=fz, outcome=y)
    J = (f5.first_stage - 7 / 12) / (5 / 12)
    cells = [est(base.tau, base.tau_se, KIND[y]), est(un.tau, un.tau_se, KIND[y]),
             est(sym.tau, sym.tau_se, KIND[y]), est(f5.tau, f5.tau_se, KIND[y])]
    FUZZY[(y, 5 / 12)] = (f5.tau, f5.tau_se)
    for w in (0.5, 7 / 12):
        if rev2 is not None:
            rr = rev2[(rev2["sample"] == C100) & (rev2.outcome == y) & np.isclose(rev2.w, w)].iloc[0]
            t_, s_ = rr.tau, rr.tau_se
            cells.append(est(t_, s_, KIND[y]))
        else:
            fs = (1 - w) + w * J
            t_, s_ = base.tau / fs, base.tau_se / fs
            a, b = est(t_, s_, KIND[y])
            cells.append((a + r"$^{\dagger}$", b))
            derived_used = True
        FUZZY[(y, w)] = (t_, s_)
    body.append(LABEL[y] + " & " + " & ".join(c[0] for c in cells) + r" \\")
    body.append(" & " + " & ".join(c[1] for c in cells) + r" \\")
pre_sym = pick(t17, sample=C100, subset="conventional", spec="unambiguous + symmetric donut", outcome="total_loan_costs")
num("symPre", pre_sym.pre_jump, "usd"); num("symPreSE", pre_sym.pre_jump_se, "usd")
f5c = pick(t17, sample=C100, subset="conventional", spec=fz, outcome="total_loan_costs")
num("fsFive", f5c.first_stage, "share")
num("Jhat", (f5c.first_stage - 7 / 12) / (5 / 12), "share")
for y, nm in [("total_loan_costs", "cost"), ("discount_points", "pts")]:
    for w, tag in [(5 / 12, "Five"), (0.5, "Half"), (7 / 12, "Seven")]:
        num(f"{nm}Fz{tag}", FUZZY[(y, w)][0], "usd"); num(f"{nm}Fz{tag}SE", FUZZY[(y, w)][1], "usd")
un = pick(t17, sample=C100, subset="conventional", spec="unambiguous eligibility", outcome="total_loan_costs")
num("costUn", un.tau, "usd"); num("costUnSE", un.tau_se, "usd")
num("costSym", pre_sym.tau, "usd"); num("costSymSE", pre_sym.tau_se, "usd")
un = pick(t17, sample=C100, subset="conventional", spec="unambiguous eligibility", outcome="discount_points")
num("ptsUn", un.tau, "usd"); num("ptsUnSE", un.tau_se, "usd")
body += [r"\bottomrule", r"\end{tabular}"]
write("tab_eligibility", "\n".join(body))
NUMS["fuzzyDerived"] = "1" if derived_used else "0"
amb = rd("T17b_ambiguous_share.csv")
a100 = amb[amb["sample"] == C100]
num("ambMin", a100.ambiguous.min() * 100, "raw"); num("ambMax", a100.ambiguous.max() * 100, "raw")
NUMS["ambMin"] = f"{a100.ambiguous.min() * 100:.0f}"; NUMS["ambMax"] = f"{a100.ambiguous.max() * 100:.0f}"

post_amb = a100[a100.activity_year >= 2023].ambiguous * 100
NUMS["ambPostMin"], NUMS["ambPostMax"] = f"{post_amb.min():.0f}", f"{post_amb.max():.0f}"
NUMS["ambTwentyTwo"] = f"{a100[a100.activity_year == 2022].ambiguous.iloc[0] * 100:.0f}"

# =========================================================================== Table: PUDB
t12 = rd("T12_pudb_fthb.csv")
body = [r"\begin{tabular}{lcccccc}", r"\toprule",
        r" & \multicolumn{3}{c}{100\% AMI cutoff} & \multicolumn{3}{c}{120\% AMI cutoff} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Outcome & First-time & Repeat & Difference & First-time & Repeat & Difference \\", r"\midrule"]
for y, ent in [("rate", "all"), ("points", "fannie")]:
    for samp, lab in [("main", "All years"), ("drop_2019", "2019 dropped")]:
        cells = []
        for s in (C100, C120):
            for g in ("fthb", "repeat", "fthb_minus_repeat"):
                r = pick(t12, cutoff=s, sample=samp, enterprise=ent, group=g, outcome=y)
                cells.append(est(r.tau, r.tau_se, KIND[y]))
        body.append(f"{LABEL[y]}, {lab.lower()} & " + " & ".join(c[0] for c in cells) + r" \\")
        body.append(" & " + " & ".join(c[1] for c in cells) + r" \\")
body += [r"\bottomrule", r"\end{tabular}"]
write("tab_pudb", "\n".join(body))
r = pick(t12, cutoff=C100, sample="main", enterprise="all", group="fthb_minus_repeat", outcome="rate")
num("ddRate", r.tau * 100, "bp"); num("ddRateSE", r.tau_se * 100, "bp")
r = pick(t12, cutoff=C120, sample="main", enterprise="all", group="fthb_minus_repeat", outcome="rate")
num("ddRateHC", r.tau * 100, "bp"); num("ddRateHCSE", r.tau_se * 100, "bp")
t13 = rd("T13_fthb_share.csv")
fr = t13[(t13.cutoff == C100) & (t13.period == "post")].iloc[0]
s_fthb = fr.fthb_share_below_10
comp = t13[(t13.cutoff == C100) & t13.period.str.contains("composition")].iloc[0]
num("fthbShare", s_fthb, "share"); num("gseShare", gse_share, "share")
num("fthbComp", comp.fthb_comp_tau * 100, "bp"); num("fthbCompSE", comp.fthb_comp_tau_se * 100, "bp")

# =========================================================================== Table: pass-through
elig = gse_share * s_fthb
num("eligShare", elig, "share")
eff_rows = [("Baseline (current-year AMI)", *est_vals) for est_vals in []]
cands = []
b = pick(t17, sample=C100, subset="conventional", spec="baseline (MI t)", outcome="effective_rate")
cands.append(("Baseline, current-year AMI", b.tau, b.tau_se, ""))
u = pick(t17, sample=C100, subset="conventional", spec="unambiguous eligibility", outcome="effective_rate")
cands.append(("Unambiguous eligibility", u.tau, u.tau_se, ""))
for w, lab in [(5 / 12, "Fuzzy, $w=5/12$"), (0.5, "Fuzzy, $w=1/2$"), (7 / 12, "Fuzzy, $w=7/12$")]:
    t_, s_ = FUZZY[("effective_rate", w)]
    cands.append((lab, t_, s_, r"$^{\dagger}$" if (w != 5 / 12 and derived_used) else ""))
s_fthb_pre = t13[(t13.cutoff == C100) & (t13.period == "pre")].iloc[0].fthb_share_below_10
elig_pre = gse_share * s_fthb_pre
NUMS["fthbSharePre"] = f"{s_fthb_pre:.3f}"; NUMS["eligSharePre"] = f"{elig_pre:.3f}"
NUMS["fthbRatio"] = f"{(1 - s_fthb_pre / s_fthb) * 100:.0f}"
gap = pd.read_csv(os.path.join(REV, "R12_fthb_rate_gap.csv")).gap_bp.iloc[0]
NUMS["rateGap"] = f"{gap:.1f}"; NUMS["compBias"] = f"{comp.fthb_comp_tau * gse_share * gap:.2f}"
r13 = pd.read_csv(os.path.join(REV, "R13_enterprise_share.csv"))
pudb_share = pick(r13, period="pre", side="above").share_pudb
NUMS["gseSharePudb"] = f"{pudb_share:.3f}"
NUMS["compBiasPudb"] = f"{comp.fthb_comp_tau * pudb_share * gap:.2f}"
body = [r"\begin{tabular}{lccccc}", r"\toprule",
        r" & & Naive scaling & \multicolumn{2}{c}{Per eligible borrower (bp)} & Share of 33 bp \\", r"\cmidrule(lr){4-5}",
        r"Specification & $\hat\tau$, all loans (bp) & $\hat\tau / s^{\mathrm{post}}_{\mathrm{FTHB}}$ & post-policy $s_{\mathrm{FTHB}}$ & pre-policy $s_{\mathrm{FTHB}}$ & waived \\"]


def scaled(share, first):
    """Append one panel of per-eligible-borrower effects for a given Enterprise share."""
    post, pre = {}, {}
    for lab, t_, s_, dag in cands:
        a, bb = est(t_ * 100, s_ * 100, "bp") if first else ("", "")
        n1, n1s = est(t_ * 100 / s_fthb, s_ * 100 / s_fthb, "bp") if first else ("", "")
        for D, sf in ((post, s_fthb), (pre, s_fthb_pre)):
            e = share * sf
            D[lab] = (t_ * 100 / e, s_ * 100 / e, -t_ * 100 / e / 33 * 100)
        p1, p1s = est(*post[lab][:2], "bp")
        q1, q1s = est(*pre[lab][:2], "bp")
        body.append(f"{lab}{dag} & {a} & {n1} & {p1} & {q1} & {post[lab][2]:.0f}--{pre[lab][2]:.0f}\\% \\\\")
        body.append(f" & {bb} & {n1s} & {p1s} & {q1s} & \\\\")
    return post, pre


def ci_range(post, pre):
    """Lowest and highest 95% bounds of the fuzzy pass-through rates, in percent of 33 bp."""
    c = [((-t - 1.96 * e) / 33 * 100, (-t + 1.96 * e) / 33 * 100)
         for D in (post, pre) for k, (t, e, _) in D.items() if k.startswith("Fuzzy")]
    return [f"{f(x[k] for x in c):.0f}" for k in (0, 1) for f in (min, max)]


body += [r"\midrule", f"\\multicolumn{{6}}{{l}}{{\\textit{{Panel A. Main: HMDA Enterprise share, $s_{{\\mathrm{{GSE}}}} = {gse_share:.3f}$}}}} \\\\"]
PT, PTpre = scaled(gse_share, True)
body += [r"\midrule", f"\\multicolumn{{6}}{{l}}{{\\textit{{Panel B. Sensitivity: PUDB-based Enterprise share, $s_{{\\mathrm{{GSE}}}} = {pudb_share:.3f}$}}}} \\\\"]
PB, PBpre = scaled(pudb_share, False)
body += [r"\midrule", r"\multicolumn{6}{l}{For reference: Bhutta, Keys and Raajkumar (2026), confidential data: $-$12.9 bp, pass-through 39\%} \\",
         r"\bottomrule", r"\end{tabular}"]
write("tab_passthrough", "\n".join(body))
f5, f7 = "Fuzzy, $w=5/12$", "Fuzzy, $w=7/12$"
for lab, tag in [(f5, "Five"), (f7, "Seven")]:
    num(f"ptFz{tag}Pre", PTpre[lab][0], "bp"); NUMS[f"ptFz{tag}PreSE"] = f"{PTpre[lab][1]:.1f}"
    NUMS[f"ptShareFz{tag}Pre"] = f"{PTpre[lab][2]:.0f}"
NUMS["ptCILoMin"], NUMS["ptCILoMax"], NUMS["ptCIHiMin"], NUMS["ptCIHiMax"] = ci_range(PT, PTpre)
NUMS["ptbCILoMin"], NUMS["ptbCILoMax"], NUMS["ptbCIHiMin"], NUMS["ptbCIHiMax"] = ci_range(PB, PBpre)
b0 = "Baseline, current-year AMI"
NUMS["ptShareBasePre"] = f"{PTpre[b0][2]:.0f}"
NUMS["ptbShareBase"] = f"{PB[b0][2]:.0f}"; NUMS["ptbShareBasePre"] = f"{PBpre[b0][2]:.0f}"
NUMS["ptbLo"] = f"{-PB[f5][0]:.1f}"; NUMS["ptbLoSE"] = f"{PB[f5][1]:.1f}"
NUMS["ptbHi"] = f"{-PBpre[f7][0]:.1f}"; NUMS["ptbHiSE"] = f"{PBpre[f7][1]:.1f}"
NUMS["ptbShareLo"] = f"{PB[f5][2]:.0f}"; NUMS["ptbShareHi"] = f"{PBpre[f7][2]:.0f}"
NUMS["costRatioPudbLo"] = f"{33 / -PBpre[f7][0]:.1f}"; NUMS["costRatioPudbHi"] = f"{33 / -PB[f5][0]:.1f}"
NUMS["costRatioLo"] = f"{33 / -PTpre[f7][0]:.1f}"; NUMS["costRatioHi"] = f"{33 / -PT[f5][0]:.1f}"
num("ptBase", PT["Baseline, current-year AMI"][0], "bp")
num("ptUn", PT["Unambiguous eligibility"][0], "bp"); num("ptUnSE", PT["Unambiguous eligibility"][1], "bp")
num("ptFzFive", PT["Fuzzy, $w=5/12$"][0], "bp"); num("ptFzFiveSE", PT["Fuzzy, $w=5/12$"][1], "bp")
num("ptFzSeven", PT["Fuzzy, $w=7/12$"][0], "bp"); num("ptFzSevenSE", PT["Fuzzy, $w=7/12$"][1], "bp")
NUMS["ptShareLo"] = f"{min(v[2] for v in PT.values() if True):.0f}"
NUMS["ptShareFzFive"] = f"{PT['Fuzzy, $w=5/12$'][2]:.0f}"
NUMS["ptShareFzSeven"] = f"{PT['Fuzzy, $w=7/12$'][2]:.0f}"
NUMS["ptShareUn"] = f"{PT['Unambiguous eligibility'][2]:.0f}"
NUMS["ptShareBase"] = f"{PT['Baseline, current-year AMI'][2]:.0f}"

# =========================================================================== Table: robustness (100%)
t6, t7, t11 = rd("T6_bandwidths.csv"), rd("T7_robustness.csv"), rd("T11_rdrobust.csv")
lines = []
def addline(lab, rc, rp):
    a, b = est(rc[0], rc[1], "usd") if rc else ("--", "")
    c, d = est(rp[0], rp[1], "usd") if rp else ("--", "")
    lines.append(f"{lab} & {a} & {c} \\\\")
    lines.append(f" & {b} & {d} \\\\")
r = pick(t1, sample=C100, subset="conventional", outcome="total_loan_costs")
p = pick(t1, sample=C100, subset="conventional", outcome="discount_points")
addline("Baseline ($h=0.10$)", (r.tau, r.tau_se), (p.tau, p.tau_se))
r11 = pd.read_csv(os.path.join(REV, "R11_points_bandwidth.csv"))
for hh in (0.05, 0.15):
    rr = pick(t6, sample=C100, subset="conventional", outcome="total_loan_costs", h=hh)
    rp = pick(r11, h=hh)
    addline(f"Bandwidth $h={hh:.2f}$", (rr.tau, rr.tau_se), (rp.tau, rp.tau_se))
    tag = "Narrow" if hh == 0.05 else "Wide"
    num(f"ptsH{tag}", rp.tau, "usd"); num(f"ptsH{tag}SE", rp.tau_se, "usd")
d1 = pick(t7, check="donut |X|<0.01 dropped", sample=C100, outcome="total_loan_costs")
d2 = pick(t7, check="donut |X|<0.01 dropped", sample=C100, outcome="discount_points")
addline("Donut, $|X|<0.01$ dropped", (d1.tau, d1.tau_se), (d2.tau, d2.tau_se))
d1 = pick(t7, check="pre = 2020-2021 (2019 dropped)", sample=C100, outcome="total_loan_costs")
d2 = pick(t7, check="pre = 2020-2021 (2019 dropped)", sample=C100, outcome="discount_points")
addline("2019 dropped (HomeReady limit change)", (d1.tau, d1.tau_se), (d2.tau, d2.tau_se))
for fe, lab in [(True, "rdrobust, area-by-year demeaned"), (False, "rdrobust, not demeaned")]:
    a1 = pick(t11, sample=C100, subset="conventional", outcome="total_loan_costs", area_year_demeaned=fe)
    a2 = pick(t11, sample=C100, subset="conventional", outcome="discount_points", area_year_demeaned=fe)
    addline(lab + " (bias-corr.)", (a1.diff_bc, a1.diff_se), (a2.diff_bc, a2.diff_se))
pl = pick(t1, sample=C100, subset="PLACEBO other cutoff", outcome="total_loan_costs")
addline("Placebo: 120\\% threshold in non-high-cost areas", (pl.tau, pl.tau_se), None)
lo = pick(t7, check="CLTV dose-response", sample=C100, subset="conventional GSE-sold, CLTV<=80")
hi = pick(t7, check="CLTV dose-response", sample=C100, subset="conventional GSE-sold, CLTV>80")
addline("Enterprise-sold, CLTV $\\le 80$", (lo.tau, lo.tau_se), None)
addline("Enterprise-sold, CLTV $> 80$", (hi.tau, hi.tau_se), None)
body = [r"\begin{tabular}{lcc}", r"\toprule", r"Specification & Total loan costs (\$) & Discount points (\$) \\",
        r"\midrule"] + lines + [r"\bottomrule", r"\end{tabular}"]
write("tab_robust", "\n".join(body))
a1 = pick(t11, sample=C100, subset="conventional", outcome="total_loan_costs", area_year_demeaned=True)
num("rdCost", a1.diff_bc, "usd"); num("rdCostSE", a1.diff_se, "usd"); num("rdCostLo", a1.diff_lo, "usd"); num("rdCostHi", a1.diff_hi, "usd")
a1 = pick(t11, sample=C100, subset="conventional", outcome="total_loan_costs", area_year_demeaned=False)
num("rdCostNoFELo", a1.diff_lo, "usd"); num("rdCostNoFEHi", a1.diff_hi, "usd")
a2 = pick(t11, sample=C100, subset="conventional", outcome="discount_points", area_year_demeaned=True)
num("rdPts", a2.diff_bc, "usd"); num("rdPtsSE", a2.diff_se, "usd")
num("cltvHi", hi.tau, "usd"); num("cltvHiSE", hi.tau_se, "usd"); num("cltvLo", lo.tau, "usd"); num("cltvLoSE", lo.tau_se, "usd")
t10 = rd("T10_placebo_cutoffs.csv")
t10["t"] = (t10.tau / t10.tau_se).abs()
pl_ = t10[~t10.is_true]
num("nPlacebo", len(pl_), "raw"); NUMS["nPlacebo"] = str(len(pl_))
NUMS["nPlaceboReject"] = str(int(((pl_.tau_lo > 0) | (pl_.tau_hi < 0)).sum()))
NUMS["tTrue"] = f"{t10[t10.is_true].t.iloc[0]:.2f}"; NUMS["tPlaceboMax"] = f"{pl_.t.max():.2f}"

# =========================================================================== Table: 120% cutoff
t8 = rd("T8_ami_timing.csv")
lines = []
def add2(lab, rc, rg):
    a, b = est(*rc, "usd") if rc else ("--", "")
    c, d = est(rg[0] * 100, rg[1] * 100, "bp") if rg else ("--", "")
    lines.append(f"{lab} & {a} & {c} \\\\"); lines.append(f" & {b} & {d} \\\\")
r = pick(t1, sample=C120, subset="conventional", outcome="total_loan_costs")
g = pick(t1, sample=C120, subset="conventional", outcome="gse_sold")
add2("Baseline", (r.tau, r.tau_se), (g.tau, g.tau_se))
r = pick(t7, check="no high-balance loans", sample=C120, outcome="total_loan_costs")
g = pick(t7, check="no high-balance loans", sample=C120, outcome="gse_sold")
add2("No high-balance loans", (r.tau, r.tau_se), (g.tau, g.tau_se))
r = pick(t7, check="donut |X|<0.01 dropped", sample=C120, outcome="total_loan_costs")
g = pick(t7, check="donut |X|<0.01 dropped", sample=C120, outcome="gse_sold")
add2("Donut, $|X|<0.01$ dropped", (r.tau, r.tau_se), (g.tau, g.tau_se))
r = pick(t8, ami="prior year (MI t-1)", sample=C120, subset="conventional", outcome="total_loan_costs")
add2("Prior-year AMI", (r.tau, r.tau_se), None)
r = pick(t17, sample=C120, subset="conventional", spec="unambiguous eligibility", outcome="total_loan_costs")
g = pick(t17, sample=C120, subset="conventional", spec="unambiguous eligibility", outcome="gse_sold")
add2("Unambiguous eligibility", (r.tau, r.tau_se), (g.tau, g.tau_se))
r = pick(t6, sample=C120, subset="conventional", outcome="total_loan_costs", h=0.15)
add2("Bandwidth $h=0.15$", (r.tau, r.tau_se), None)
body = [r"\begin{tabular}{lcc}", r"\toprule", r"Specification & Total loan costs (\$) & Sold to an Enterprise (pp) \\",
        r"\midrule"] + lines + [r"\bottomrule", r"\end{tabular}"]
write("tab_hc", "\n".join(body))
g = pick(t7, check="no high-balance loans", sample=C120, outcome="gse_sold"); num("gseHCnoHB", g.tau * 100, "bp"); num("gseHCnoHBSE", g.tau_se * 100, "bp")
r = pick(t7, check="no high-balance loans", sample=C120, outcome="total_loan_costs"); num("costHCnoHB", r.tau, "usd"); num("costHCnoHBSE", r.tau_se, "usd")
r = pick(t8, ami="prior year (MI t-1)", sample=C120, subset="conventional", outcome="total_loan_costs"); num("costHCprior", r.tau, "usd"); num("costHCpriorSE", r.tau_se, "usd")

# =========================================================================== Table: access and sorting
t18, t19 = rd("T18_density_counts.csv"), rd("T19_approval_controls.csv")
lines = []
def add3(lab, r, scale=100, k="pp2", mde=True):
    a, b = est(r[0] * scale, r[1] * scale, k)
    m = f"{2.8 * r[1] * scale:.2f}" if mde else "--"
    lines.append(f"{lab} & {a} & {m} \\\\"); lines.append(f" & {b} & \\\\")
r = pick(t1, sample=C100, subset="all", outcome="approved"); add3("Approval, baseline", (r.tau, r.tau_se))
num("apprTau", r.tau * 100, "raw"); NUMS["apprTau"] = f"{r.tau*100:.2f}"; NUMS["apprSE"] = f"{r.tau_se*100:.2f}"
NUMS["apprMDE"] = f"{2.8*r.tau_se*100:.2f}"; NUMS["apprLo"] = f"{r.tau_lo*100:.2f}".replace("-", "\\ensuremath{-}"); NUMS["apprHi"] = f"{r.tau_hi*100:.2f}"
NUMS["apprBase"] = f"{r.dep_mean_pre*100:.0f}"
r = pick(t19, sample=C100, subset="all", spec="borrower controls", outcome="approved"); add3("Approval, borrower controls", (r.tau, r.tau_se))
r = pick(t17, sample=C100, subset="all", spec="unambiguous eligibility", outcome="approved"); add3("Approval, unambiguous eligibility", (r.tau, r.tau_se))
NUMS["apprUn"] = f"{r.tau*100:.2f}"; NUMS["apprUnSE"] = f"{r.tau_se*100:.2f}"
r = pick(t17, sample=C100, subset="all", spec="unambiguous + symmetric donut", outcome="approved"); add3("Approval, unambig.\\ + sym.\\ donut", (r.tau, r.tau_se))
NUMS["apprSym"] = f"{r.tau*100:.2f}"; NUMS["apprSymSE"] = f"{r.tau_se*100:.2f}"
NUMS["apprSymPre"] = f"{r.pre_jump*100:.2f}".replace("-", "\\ensuremath{-}"); NUMS["apprSymPreSE"] = f"{r.pre_jump_se*100:.2f}"
NUMS["apprSymHi"] = f"{r.tau_hi*100:.2f}"
r = pick(t17, sample=C100, subset="all", spec=fz, outcome="approved"); add3("Approval, fuzzy $w=5/12$", (r.tau, r.tau_se))
NUMS["apprFz"] = f"{r.tau*100:.2f}"; NUMS["apprFzSE"] = f"{r.tau_se*100:.2f}"; NUMS["apprFzMDE"] = f"{2.8*r.tau_se*100:.2f}"
r = pick(t1, sample=C100, subset="all", outcome="conventional"); add3("Conventional share, baseline", (r.tau, r.tau_se))
lines.append(r"\midrule")
r = pick(t18, sample=C100, group="all applications", period="post vs pre", h=0.1)
a, b = est(r.tau, r.tau_se, "share"); lines += [f"Log application count per 0.01 bin, $h=0.10$ & {a} & -- \\\\", f" & {b} & \\\\"]
NUMS["densTau"] = f"{r.tau:.3f}"; NUMS["densSE"] = f"{r.tau_se:.3f}"
r = pick(t18, sample=C100, group="GSE-sold relative to applications", period="post vs pre", h=0.2)
a, b = est(r.tau, r.tau_se, "share"); lines += [f"Log Enterprise-sold loans relative to applications, $h=0.20$ & {a} & -- \\\\", f" & {b} & \\\\"]
NUMS["gseRelTau"] = f"{r.tau:.3f}"; NUMS["gseRelSE"] = f"{r.tau_se:.3f}"
body = [r"\begin{tabular}{lcc}", r"\toprule", r"Outcome & Change in discontinuity & MDE (80\% power) \\", r"\midrule"] \
    + lines + [r"\bottomrule", r"\end{tabular}"]
write("tab_access", "\n".join(body))
yr = t18[(t18["sample"] == C100) & (t18.group == "all applications") & (t18.h == 0.1) & (t18.period != "post vs pre")]
NUMS["densYrMin"] = f"{yr.tau.min()*100:.0f}"; NUMS["densYrMax"] = f"{yr.tau.max()*100:.0f}"

# =========================================================================== Table: balance (appendix)
t3 = rd("T3_covariate_balance.csv")
lab3 = {"dti": "Debt-to-income ratio (\\%)", "dti_ge50": "DTI $\\ge 50$\\% (share)", "cltv": "Combined LTV (\\%)",
        "log_loan": "Log loan amount", "black": "Black (share)", "hispanic": "Hispanic (share)",
        "age_lt35": "Age under 35 (share)", "tract_minority_population_percent": "Tract minority share (\\%)",
        "tract_to_msa_income_percentage": "Tract income / MSA income (\\%)"}
body = [r"\begin{tabular}{lcccc}", r"\toprule", r" & \multicolumn{2}{c}{100\% cutoff} & \multicolumn{2}{c}{120\% cutoff} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"Covariate & $\tau$ & (SE) & $\tau$ & (SE) \\", r"\midrule"]
nrej = 0
for y in lab3:
    cs = []
    for s in (C100, C120):
        r = pick(t3, sample=s, outcome=y)
        nrej += int(abs(r.tau / r.tau_se) > 1.96)
        cs += [f"{r.tau:.4f}".replace("-", "$-$"), f"({r.tau_se:.4f})"]
    body.append(lab3[y] + " & " + " & ".join(cs) + r" \\")
body += [r"\bottomrule", r"\end{tabular}"]
write("tab_balance", "\n".join(body))
NUMS["balReject"] = str(nrej); NUMS["balTests"] = str(2 * len(lab3))

# =========================================================================== Table: pending / revision analyses
def rev_cell(f, **kw):
    p_ = os.path.join(REV, f)
    if not os.path.exists(p_):
        return PENDING, ""
    d = pd.read_csv(p_)
    m = np.ones(len(d), bool)
    for k, v in kw.items():
        m &= np.asarray(np.isclose(d[k].astype(float), v) if isinstance(v, float) else (d[k] == v))
    if m.sum() != 1:
        return PENDING, ""
    r = d[m].iloc[0]
    return est(r.tau, r.tau_se, KIND.get(kw.get("outcome"), "usd"))
lines = []
for lab, f, kw in [
        ("Tract-matched rows only, all years", "R1_tract_matched.csv", {"check": "tract-matched, all years"}),
        ("Tract-matched and unambiguous eligibility", "R8_tract_unambiguous.csv", {"check": "tract-matched + unambiguous"}),
        ("Independent mortgage companies", "R6b_lender_type_carryforward.csv", {"check": "nonbank"}),
        ("Depositories and affiliates", "R6b_lender_type_carryforward.csv", {"check": "bank or affiliate"}),
        ("Difference (nonbank $-$ bank)", "R6b_lender_type_carryforward.csv", {"check": "nonbank minus bank"})]:
    c1 = rev_cell(f, sample=C100, outcome="total_loan_costs", **kw)
    c2 = rev_cell(f, sample=C100, outcome="discount_points", **kw)
    c3 = rev_cell(f, sample=C100, outcome="effective_rate", **kw)
    lines += [f"{lab} & {c1[0]} & {c2[0]} & {c3[0]} \\\\", f" & {c1[1]} & {c2[1]} & {c3[1]} \\\\"]
body = [r"\begin{tabular}{lccc}", r"\toprule", r"Sample & Total loan costs (\$) & Discount points (\$) & Effective rate (pp) \\",
        r"\midrule"] + lines + [r"\bottomrule", r"\end{tabular}"]
write("tab_revision", "\n".join(body))
lines = []
for k in [0.125, 1 / 6, 0.25, 0.35]:
    cs = [rev_cell("R3_points_factor.csv", sample=C100, check=c, k=k, outcome="effective_rate") for c in ("baseline", "unambiguous", "fuzzy w=5/12")]
    kl = {0.125: "1/8", 1 / 6: "1/6", 0.25: "1/4", 0.35: "0.35"}[k]
    lines += [f"$k={kl}$ & " + " & ".join(c[0] for c in cs) + r" \\", " & " + " & ".join(c[1] for c in cs) + r" \\"]
for y, ent in [("rate", "all"), ("points", "fannie")]:
    pass
body = [r"\begin{tabular}{lccc}", r"\toprule", r"Points-to-rate factor & Baseline & Unambiguous & Fuzzy, $w=5/12$ \\", r"\midrule"] \
    + lines + [r"\bottomrule", r"\end{tabular}"]
write("tab_kfactor", "\n".join(body))
lines = []
for s, sl in [(C100, "100\\%"), (C120, "120\\%")]:
    for y in ["rate", "points"]:
        cs = [rev_cell("R7_pudb_unambiguous.csv", sample=s, outcome=y, check=c) for c in ("all loans", "unambiguous eligibility")]
        lines += [f"{LABEL[y]}, {sl} cutoff & " + " & ".join(c[0] for c in cs) + r" \\", " & " + " & ".join(c[1] for c in cs) + r" \\"]
body = [r"\begin{tabular}{lcc}", r"\toprule", r"Outcome & All loans & Unambiguous eligibility \\", r"\midrule"] \
    + lines + [r"\bottomrule", r"\end{tabular}"]
write("tab_pudb_unamb", "\n".join(body))

# =========================================================================== Table: descriptive statistics
DESC = [("A", "Panel A: All applications", [
            ("income_ratio", "Income / AMI", 3), ("loan_amount_k", "Loan amount (\\$000)", 1),
            ("dti", "Debt-to-income ratio (\\%)", 1), ("cltv", "Combined loan-to-value (\\%)", 1),
            ("black", "Black (share)", 3), ("hispanic", "Hispanic (share)", 3),
            ("age_lt35", "Age under 35 (share)", 3), ("conventional", "Conventional (share)", 3),
            ("approved", "Approved (share of decisions)", 3)]),
        ("B", "Panel B: Conventional originations", [
            ("gse_sold", "Sold to an Enterprise (share)", 3), ("total_loan_costs", "Total loan costs (\\$)", 0),
            ("discount_points", "Discount points (\\$)", 0), ("interest_rate", "Interest rate (\\%)", 3),
            ("effective_rate", "Effective rate (\\%)", 3)]),
        ("C", "Panel C: Enterprise loans (PUDB)", [
            ("fthb", "First-time buyer (share)", 3), ("rate", "Interest rate (\\%)", 3),
            ("points", "Discount points (\\$, Fannie Mae)", 0), ("ltv", "Loan-to-value (\\%)", 1)])]
DCOLS = [("pre", "below"), ("pre", "above"), ("post", "below"), ("post", "above")]
p_ = os.path.join(REV, "R9_descriptives.csv")
dd = pd.read_csv(p_) if os.path.exists(p_) else None


def dcell(panel, var, per, side, dec):
    if dd is None:
        return PENDING, ""
    r = dd[(dd.panel == panel) & (dd.variable == var) & (dd.period == per) & (dd.side == side)]
    if len(r) != 1:
        return "--", ""
    r = r.iloc[0]
    if var == "N":
        return f"{int(r.n):,}", ""
    if np.isnan(r["mean"]):
        return "--", ""
    return f"{r['mean']:,.{dec}f}", f"({r['sd']:,.{dec}f})"


body = [r"\begin{tabular}{lcccc}", r"\toprule",
        r" & \multicolumn{2}{c}{Pre (2019--2021)} & \multicolumn{2}{c}{Post (2023--2025)} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r" & Below & Above & Below & Above \\", r"\midrule"]
for k, (panel, title, spec) in enumerate(DESC):
    if k:
        body.append(r"\addlinespace")
    body.append(rf"\multicolumn{{5}}{{l}}{{\textit{{{title}}}}} \\")
    for var, lab, dec in spec + [("N", "Observations", 0)]:
        cs = [dcell(panel, var, p, s, dec) for p, s in DCOLS]
        body.append(f"{lab} & " + " & ".join(c[0] for c in cs) + r" \\")
        if any(c[1] for c in cs) and "(share" not in lab:      # SD of a share is sqrt(p(1-p))
            body.append(" & " + " & ".join(c[1] for c in cs) + r" \\")
body += [r"\bottomrule", r"\end{tabular}"]
write("tab_desc", "\n".join(body))

# =========================================================================== numbers quoted from the revision tables
def rv(f, **kw):
    return pick(pd.read_csv(os.path.join(REV, f)), sample=C100, **kw)


for y, tag, k, sc in [("total_loan_costs", "Cost", "usd", 1), ("discount_points", "Pts", "usd", 1), ("effective_rate", "Eff", "bp", 100)]:
    r = rv("R1_tract_matched.csv", outcome=y, check="tract-matched, all years")
    NUMS[f"tm{tag}"], NUMS[f"tm{tag}SE"] = fmt(abs(r.tau) * sc, k), fmt(r.tau_se * sc, k)
    NUMS[f"tmu{tag}"] = fmt(abs(rv("R8_tract_unambiguous.csv", outcome=y).tau) * sc, k)
    r = rv("R6_lender_type.csv", outcome=y, check="nonbank minus bank")
    kk = "usd" if k == "usd" else "share"
    NUMS[f"rsix{tag}"], NUMS[f"rsix{tag}SE"] = fmt(r.tau, kk).replace("$-$", "\\ensuremath{-}"), fmt(r.tau_se, kk)
r3 = pd.read_csv(os.path.join(REV, "R3_points_factor.csv")); r3 = r3[r3["sample"] == C100]
for c, tag in [("baseline", "Base"), ("fuzzy w=5/12", "Fz")]:
    v = r3[r3.check == c].tau.abs() * 100
    NUMS[f"k{tag}Lo"], NUMS[f"k{tag}Hi"] = f"{v.min():.1f}", f"{v.max():.1f}"
mr = pd.read_csv(os.path.join(REV, "R6_match_rates.csv"))
mr = mr[mr.specification.str.startswith("carry") & (mr.activity_year >= 2024) & (mr["sample"] == "all rows in analysis file")].match_rate * 100
NUMS["matchLo"], NUMS["matchHi"] = f"{mr.min():.1f}", f"{mr.max():.1f}"
r7 = pd.read_csv(os.path.join(REV, "R7_pudb_unambiguous.csv"))
for s, tag in [(C100, ""), (C120, "HC")]:
    r = pick(r7, sample=s, outcome="rate", check="unambiguous eligibility")
    NUMS[f"pudbUnRate{tag}"], NUMS[f"pudbUnRate{tag}SE"] = f"{-r.tau * 100:.1f}", f"{r.tau_se * 100:.1f}"


def m9(panel, var, per, side):
    return pick(dd, panel=panel, variable=var, period=per, side=side)["mean"]


for per, tag in [("pre", "Pre"), ("post", "Post")]:
    NUMS[f"descConvGap{tag}"] = f"{(m9('A', 'conventional', per, 'above') - m9('A', 'conventional', per, 'below')) * 100:.1f}"
    NUMS[f"descPts{tag}"] = f"{round(np.mean([m9('B', 'discount_points', per, q) for q in ('below', 'above')]), -1):,.0f}"
rise = {q: {v: m9(pn, v, "post", q) - m9(pn, v, "pre", q) for pn, v in [("B", "interest_rate"), ("B", "discount_points"), ("C", "fthb")]} for q in ("below", "above")}
NUMS["descRateRise"] = f"{np.mean([rise[q]['interest_rate'] for q in rise]):.1f}"
NUMS["descPtsGap"] = f"{round(rise['above']['discount_points'] - rise['below']['discount_points'], -2):.0f}"
NUMS["descFthbBelow"], NUMS["descFthbAbove"] = (f"{rise[q]['fthb'] * 100:.1f}" for q in ("below", "above"))

# =========================================================================== numbers.tex
with open(f"{OUT}/tables/numbers.tex", "w") as f:
    for k, v in NUMS.items():
        f.write(f"\\newcommand{{\\n{k}}}{{{v}}}\n")

# =========================================================================== figures
def fit_line(ax, b, color, h=0.20):
    """Local linear fit to the binned means on each side (triangular kernel x bin count, as in src/plots.py)."""
    for s in (b[b.bin <= 0], b[b.bin > 0]):
        w = np.clip(1 - s.bin.abs() / h, 0, None) * s["count"]
        c = np.polyfit(s.bin, s["mean"], 1, w=np.sqrt(w))
        ax.plot(s.bin, np.polyval(c, s.bin), color=color, lw=1.3)


plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
def yearly(ax, d, ylab, scale=1.0):
    d = d.sort_values("year")
    col = ["#555555" if y < 2022 else ("#999999" if y == 2022 else "#1f4e79") for y in d.year]
    for x, j, s, c in zip(d.year, d.jump * scale, d.se * scale, col):
        ax.errorbar(x, j, yerr=1.96 * s, fmt="o", color=c, capsize=3, ms=4, lw=1)
    ax.axhline(0, color="black", lw=0.6); ax.axvline(2022, color="#999999", lw=0.6, ls=":")
    ax.set_xticks(d.year); ax.set_ylabel(ylab)
b10 = pd.read_csv(os.path.join(REV, "R10_binned_costs.csv"))
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
for ax, per, lab in zip(axs, ("pre", "post"), ("(a) Pre-policy (2019\u20132021)", "(b) Post-policy (2023\u20132025)")):
    b = b10[(b10.period == per) & (b10.bin.abs() < 0.2)]
    ax.scatter(b.bin, b["mean"], s=10, color="#1f4e79" if per == "post" else "#555555")
    fit_line(ax, b, "#1f4e79" if per == "post" else "#555555")
    ax.axvline(0, color="#999999", lw=0.8, ls="--"); ax.set_title(lab, fontsize=9)
    ax.set_xlabel("Income / AMI minus threshold")
axs[0].set_ylabel("Mean total loan costs (\\$)")
fig.tight_layout(); fig.savefig(f"{OUT}/figures/fig_binned_costs.pdf"); plt.close(fig)

t2 = rd("T2_yearly_jumps.csv")
yb = rd("T12b_pudb_fthb_yearly.csv")
for part, d, ylab, scale in [   # one file per panel, as the journal asks
        ("a", t2[(t2["sample"] == C100) & (t2.outcome == "total_loan_costs")], "Jump in total loan costs (\\$)", 1.0),
        ("b", yb[(yb.cutoff == C100) & (yb.outcome == "rate")], "First-time minus repeat (bp)", 100)]:
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    yearly(ax, d, ylab, scale)
    ax.set_title(f"({part})", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{OUT}/figures/fig_yearly_{part}.pdf"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.0, 2.6))
d = t10.sort_values("cutoff")
for _, r in d.iterrows():
    c = "#b22222" if r.is_true else "#777777"
    ax.errorbar(r.cutoff, r.tau, yerr=1.96 * r.tau_se, fmt="D" if r.is_true else "o", color=c, ms=5 if r.is_true else 3, capsize=2, lw=1)
ax.axhline(0, color="black", lw=0.6); ax.set_xlabel("Cutoff (income / AMI)"); ax.set_ylabel("Change in jump (\\$)")
fig.tight_layout(); fig.savefig(f"{OUT}/figures/fig_placebo.pdf"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.0, 2.6))
for grp, c, off in [("all applications", "#555555", -0.12), ("conventional GSE-sold originations", "#1f4e79", 0.12)]:
    d = t18[(t18["sample"] == C100) & (t18.group == grp) & (t18.h == 0.1) & (t18.period != "post vs pre")].copy()
    d["year"] = d.period.astype(int)
    ax.errorbar(d.year + off, d.tau, yerr=1.96 * d.tau_se, fmt="o", color=c, capsize=2, ms=3.5, lw=1,
                label="All applications" if grp.startswith("all") else "Enterprise-sold originations")
ax.axhline(0, color="black", lw=0.6); ax.axvline(2022, color="#999999", lw=0.6, ls=":")
ax.set_ylabel("Jump in log count per 0.01 bin"); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/figures/fig_density.pdf"); plt.close(fig)
print(f"wrote tables and figures to {OUT}; fuzzy derived analytically: {derived_used}")
print("\n".join(f"{k} = {v}" for k, v in NUMS.items()))
