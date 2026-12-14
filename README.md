# Did Waiving GSE Upfront Fees Lower Mortgage Costs for First-Time Homebuyers?

**Evidence from a difference-in-discontinuities design using HMDA 2019–2025**

Vineetha Burugupalli and Dhrubajyoti Ghosh · School of Data Science and Analytics, Kennesaw State University

Code and results for the manuscript "Mortgage Fee Waivers and First-Time Homebuyers: A Difference-in-Discontinuities Analysis."

---

## Overview

In late 2022 the Federal Housing Finance Agency (FHFA) told Fannie Mae and Freddie Mac (the GSEs) to stop charging their upfront fees, the loan-level price adjustments (LLPAs), to first-time homebuyers whose income is at or below 100% of the area median income (AMI), or 120% of AMI in high-cost areas. Because eligibility switches on and off at a sharp income threshold, the policy creates a natural experiment: borrowers just below the threshold became eligible, while otherwise similar borrowers just above it did not.

In this project we estimate what the waiver did to mortgage pricing (total loan costs, discount points, interest rates), to how loans were financed (conventional share, sale to the GSEs), and to access to credit (approval and denial). We compare the discontinuity at each eligibility threshold before the policy (2019–2021) with the discontinuity after it (2023–2025), a local linear **difference-in-discontinuities** design. Any feature of the threshold that existed before the waiver is differenced out.

The analysis uses only public data: about 32.7 million mortgage applications from the Home Mortgage Disclosure Act (HMDA) data, FHFA's area median income and loan-limit files, and 11.7 million loans from FHFA's Enterprise Public Use Database (PUDB), which identifies first-time buyers.

## Key findings

| | Estimate (SE) | Interpretation |
|---|---|---|
| **Total loan costs, 100% AMI cutoff** (designated primary estimate) | −$49 (23) | Costs fall just below the cutoff after the waiver, against a pre-policy mean of about $4,170. |
| Same, keeping only applications whose eligibility does not depend on the AMI vintage | −$102 (34) | Correcting for the timing of AMI updates roughly doubles the estimate. |
| Discount points, 100% cutoff | −$72 (20) | Points, where an upfront-fee saving would show up, fall clearly; −$111 (31) with unambiguous eligibility. |
| Effective rate (rate + 0.35 × points), 100% cutoff, unambiguous eligibility | −0.043 pp (0.008) | About 4 basis points per loan. |
| Pass-through of the waived fee (33 bp), fuzzy correction | 30–47% (main, HMDA Enterprise share); 20–32% (sensitivity, PUDB-based share) | Borrowers received less than half of the fee at the point estimates under both measures. |
| Interest rate, first-time minus repeat buyers (PUDB), 100% cutoff | −0.021 pp (0.009) | The rate falls for first-time buyers only, the group the waiver targets. |
| Share of loans sold to Fannie Mae / Freddie Mac, 120% cutoff | +2.2 pp (0.9) | Eligible loans move toward the GSEs, the only channel where the fee is waived. |
| Applications around the cutoff (log-count diff-in-disc) | +0.02 (0.03) | No sign that borrowers sorted below the threshold. |
| Approval rate, 100% cutoff | +0.06 pp (0.14) | Approval effects are small and not robust across specifications. |

In short, the waiver lowered upfront costs for eligible borrowers, mainly through discount points, and shifted eligible loans toward the GSEs. Because public HMDA records only the year of an application while GSE eligibility switches to new AMI values every June, the simple estimates understate the effect; restricting to applications with unambiguous eligibility roughly doubles them. We find no evidence that the waiver changed who applied or who was approved.

---

## 1. Policy background

- **LLPAs.** Fannie Mae and Freddie Mac charge upfront fees on the loans they buy. The fees depend on the borrower's credit score and loan-to-value ratio and are quoted as a percentage of the loan amount. Lenders pass them on to borrowers through discount points, closing costs or a higher interest rate.
- **The waiver.** FHFA announced in October 2022 that these fees would be eliminated for first-time homebuyers with income at or below 100% of AMI (120% in high-cost areas), along with several affordable-lending programs. We treat December 2022 as the policy date and 2022 as a transition year, so 2022 is shown but left out of the pre/post comparison.
- **High-cost areas.** We classify a county as high-cost when its one-unit conforming loan limit is above the national baseline limit for that year. The relevant cutoff is 120% of AMI there and 100% elsewhere.
- **Programs with earlier income limits.** Until July 2019, Fannie Mae's HomeReady and Freddie Mac's Home Possible programs, which already carried lower fees, used a 100% AMI income limit; after that the limit was 80%. Part of 2019 therefore already had a pricing advantage at the 100% cutoff, which we address by re-estimating without 2019.

## 2. Research question and hypotheses

**Question.** Did the waiver change the price, form and availability of mortgage credit for borrowers just below the eligibility threshold?

If the waiver passed through to borrowers, we expect, just below the cutoff and only after the policy:

1. lower total loan costs and discount points, the most direct channels for an upfront fee;
2. a small fall in the interest rate and in the rate spread, if part of the saving is taken through the rate;
3. a higher share of loans sold to Fannie Mae and Freddie Mac, because the fee is waived only on loans they buy;
4. larger effects at loan-to-value ratios above 80%, where the waived fees are largest;
5. effects concentrated among first-time buyers, since repeat buyers are not eligible.

We designate total loan costs at the 100% cutoff with bandwidth 0.10 as the primary estimate. Everything else is a secondary outcome or a robustness check.

## 3. Data

| Source | Years | Use |
|---|---|---|
| [HMDA Snapshot National Loan/Application Register](https://ffiec.cfpb.gov/data-publication/snapshot-national-loan-level-dataset/) | 2019–2025 | Applications, income, loan terms, costs, rates, action taken, purchaser |
| [FHFA Area Median Income file](https://sf.freddiemac.com/working-with-us/affordable-lending/area-median-income-and-property-eligibility-tool) (2025 release, with yearly values back to 1990) | 2019–2025 | AMI by census tract and year; the denominator of the running variable |
| [FHFA conforming loan limits by county](https://www.fhfa.gov/data/conforming-loan-limit) | 2019–2025 | High-cost classification, which decides whether the 100% or 120% cutoff applies |
| [FHFA Enterprise Public Use Database](https://www.fhfa.gov/data/pudb), single-family Census Tract File | 2019–2025 | First-time-buyer status, the GSEs' own income/AMI ratio, rate and points for every loan the GSEs bought |

**HMDA study population.** Closed-end, first-lien, owner-occupied, site-built, one-to-four-unit home-purchase applications that are not for business purposes and are within the conforming loan limit, across all loan types. Purchased loans and preapproval requests are excluded. This leaves 3.8–5.8 million applications per year (32.7 million in total). Within 0.25 of a cutoff, the analysis file has 11.4 million applications in non-high-cost areas and 2.3 million in high-cost areas.

**PUDB sample.** Purchase loans that are conventional, first-lien, owner-occupied, one to four units and not manufactured housing, originated in the year the GSE acquired them (so years line up with HMDA's origination year), with income and AMI reported: 1.3–2.3 million loans per year. The 2019–2024 files are fixed-width text with no header, so we read them by the byte positions in each year's data dictionary; the 2025 file is a CSV.

**Data rules we set after inspecting the data.**
- HMDA leaves discount points blank when none were paid, so a blank is coded as zero for originations; "NA" and "Exempt" stay missing.
- Rate outcomes use originations with an interest rate of 1–15% and a rate spread of −5 to +10 points, which removes keying errors such as a rate of 5,125%. This drops 1,193 of 1.9 million conventional originations near the cutoffs (table T1b) and affects only the rate outcomes.
- In the PUDB, Freddie Mac reports discount points as missing (999999) for 50–70% of loans and almost never as zero, so its zeros and missing values cannot be separated. We use discount points from Fannie Mae loans only and the interest rate from both GSEs.

## 4. Identification strategy

**Running variable.** For each application, R = (HMDA income × 1,000) / AMI for the property's census tract and year. The distance to the cutoff is X = R − c, with c = 1.20 in high-cost counties and 1.00 elsewhere, and the borrower is income-eligible when X ≤ 0 (D = 1).

**Estimator.** Within a bandwidth |X| ≤ h (h = 0.10, triangular kernel) we estimate

$$
y_{iat} = \beta X_i + D_i(\gamma_0 + \gamma_1 X_i) + \text{Post}_t\left[\delta X_i + D_i(\tau + \lambda X_i)\right] + \alpha_{at} + \varepsilon_{iat}
$$

where $\alpha_{at}$ are AMI-area-by-year fixed effects and standard errors are clustered by AMI area. $\gamma_0$ is the jump at the cutoff before the policy, $\gamma_0 + \tau$ the jump after it, and **$\tau$, the change in the jump, is the effect of the waiver**. The two cutoffs are estimated separately.

**Why this design.** A simple regression discontinuity after 2022 would attribute to the waiver any pre-existing feature of the threshold, such as other programs that use 100% of AMI or round-number income reporting. Differencing the jump before and after the policy removes everything about the threshold that did not change in 2022. The key assumption is that, absent the waiver, the jump at the cutoff would have stayed the same; the year-by-year jumps and the placebo tests below are designed to check this.

**First-time buyers.** HMDA does not identify first-time buyers, so the HMDA estimates are intention-to-treat effects averaged over eligible first-time buyers and ineligible repeat buyers. In the PUDB we estimate the same model separately for first-time and repeat buyers and take the difference (a triple difference, clustered by county).

## 5. How we carried out the analysis

We built the project in stages, each answering a question raised by the one before.

1. **Data pipeline.** We wrote a pipeline that downloads each HMDA year, keeps the study population with DuckDB (so a 2 GB file never has to fit in memory), joins FHFA AMI by census tract (by county for the 2019–2021 files, which use 2010 tract codes) and loan limits by county, and builds the running variable and outcomes. Before estimating anything, it stops if any year is missing or implausibly small.
2. **Main estimates and design checks.** We estimated the difference-in-discontinuities for pricing, financing and access outcomes at both cutoffs, and checked the design with year-by-year jumps, the placebo threshold that does not apply in each area type, covariate balance, density tests and bandwidth sensitivity.
3. **Robustness.** We added the checks the setting calls for: a donut hole for income heaping at round numbers, dropping 2019 because of the earlier HomeReady/Home Possible limit, the 120% cutoff without high-balance loans, a split by loan-to-value ratio, a distribution of 30 placebo cutoffs, and robust bias-corrected inference with `rdrobust`.
4. **First-time buyers.** To see whether the effects fall on the group the waiver targets, we wrote a reader for the PUDB fixed-width files, checked that its AMI matches FHFA's AMI for 99.8–100% of loans and that its income ratio matches HMDA's distribution, and estimated the triple difference.
5. **AMI timing.** GSE eligibility uses the AMI in effect when the loan is made, and new AMI values take effect each June, but HMDA records only the year. We rebuilt the analysis file with both the current and the prior year's AMI and re-estimated the main outcomes on applications whose eligibility is the same under both, which turned out to matter a great deal.
6. **Composition and access.** We tested whether applications or GSE-sold loans moved across the cutoff (log counts per 0.01 bin) and whether approval results change with borrower controls.
7. **Reproducibility.** The whole pipeline runs with one command (`run_all.sh`). We ran it from a clean copy on a Linux server, with fresh downloads, and confirmed that every table in `results/tables` is reproduced.

## 6. Results

All estimates use bandwidth h = 0.10; τ is the post-minus-pre change in the jump at the cutoff. Full estimates are in `results/tables`.

### 6.1 Main estimates

| Outcome | 100% cutoff (non-high-cost) | 120% cutoff (high-cost) |
|---|---|---|
| Total loan costs ($) | **−49.1 (22.8)** | +204.6 (79.5)* |
| Discount points ($) | **−71.6 (20.4)** | −53.3 (49.4) |
| Interest rate (pp) | −0.011 (0.005) | −0.016 (0.009) |
| Rate spread (pp) | −0.013 (0.005) | −0.017 (0.007) |
| Effective rate (pp) | −0.018 (0.005) | −0.027 (0.010) |
| Share sold to Fannie Mae / Freddie Mac | +0.005 (0.004) | **+0.022 (0.009)** |
| Share conventional (all applications) | +0.002 (0.003) | +0.004 (0.006) |
| Approval rate (all applications) | +0.001 (0.001) | +0.003 (0.003) |

Pricing outcomes are measured on conventional originations, access outcomes on all applications. \*The 120% cost increase is not robust: it shrinks to +$127 (81) without high-balance loans, +$52 (118) in the donut check and +$1 (127) with the prior year's AMI, so we do not treat it as a policy effect.

At the 100% cutoff the pre-policy jump in costs is essentially zero ($2, SE 17), and the year-by-year jumps turn negative only from 2023 (figure F6). The discount-point reduction is the clearest single result: it survives every robustness check, including robust bias-corrected inference (−$68, SE 21).

![Total loan costs around the 100% AMI cutoff, before and after the waiver](results/figures/F1_costs_c100_nonhighcost.png)

![Year-by-year discontinuity in total loan costs at the 100% AMI cutoff](results/figures/F6_yearly_total_loan_costs_c100_nonhighcost.png)

### 6.2 Correcting for the timing of AMI updates

Because the AMI changes every June and HMDA reports only the year, 14–49% of applications within 0.10 of the 100% cutoff (depending on the year) are eligible under one year's AMI and not under the other (table T17b). Misclassified eligibility biases the estimates toward zero. Keeping only applications whose eligibility is the same under both AMI values (table T17):

| Outcome, 100% cutoff | Baseline | Unambiguous eligibility | Unambiguous, symmetric donut |
|---|---|---|---|
| Total loan costs ($) | −49 (23) | **−102 (34)** | −80 (45) |
| Discount points ($) | −72 (20) | **−111 (31)** | −127 (46) |
| Effective rate (pp) | −0.018 (0.005) | **−0.043 (0.008)** | −0.042 (0.011) |

Dropping ambiguous applications removes observations just below the cutoff, so as a check we also drop a band of the same width just above it (symmetric donut); the conclusions hold. Only Enterprise-acquired loans to first-time buyers can receive the waiver, so the effective-rate estimate is scaled by both shares (tables T13 and R13). The Enterprise share is 0.567 in HMDA, which is likely too low because HMDA records only the first purchaser, and 0.836 as PUDB acquisitions per HMDA origination, a ratio of two files that cannot be matched. The manuscript reports both (Table 5).

### 6.3 First-time versus repeat buyers (PUDB)

| PUDB, 100% cutoff | First-time buyers | Repeat buyers | Difference |
|---|---|---|---|
| Interest rate (pp) | −0.021 (0.007) | 0.000 (0.007) | **−0.021 (0.009)** |
| Discount points ($, Fannie Mae) | **−97 (33)** | −19 (45) | −78 (56) |

The rate falls only for first-time buyers, and the yearly differences are near zero in 2019–2021 and about −0.03 in 2024–2025 (figure F9). The result is the same without 2019 (−0.022, SE 0.009) and at the 120% cutoff (−0.042, SE 0.020). The first-time-buyer points estimate (−$97) is close to the HMDA points estimate divided by the first-time-buyer share (−$72 / 0.57 ≈ −$125).

One caution: after the policy, the first-time-buyer share of GSE purchases rises just below the cutoff by 1.7 points (SE 0.4) at 100% and 3.1 points (SE 1.1) at 120%. That fits the mechanism, but it means the comparison is made within a sample the policy changed, so we read the triple difference as evidence that pricing fell for first-time buyers rather than as an exact per-borrower effect.

![PUDB interest rate around the 100% AMI cutoff, first-time vs repeat buyers](results/figures/F8_pudb_rate_fthb_c100.png)

![Year-by-year triple difference in the interest-rate jump at the 100% AMI cutoff](results/figures/F9_pudb_ddd_yearly_c100.png)

### 6.4 Sorting and composition

If borrowers or lenders had shifted reported income to fall below the threshold, applications would bunch just below it after the policy. They do not: the post-minus-pre change in log application counts at the cutoff is +0.020 (SE 0.030) at 100% and +0.052 (SE 0.071) at 120% (tables T4 and T18). Applications are about 1–8% more numerous just below the cutoff in every year, before and after the policy. Because this excess predates the waiver, it is differenced out; possible sources include programs with limits at 100% of AMI and the rounding of HMDA income to $1,000. GSE-sold loans, by contrast, rise relative to applications on the eligible side at the wider bandwidth (+0.025, SE 0.012 at 100%; +0.040, SE 0.020 at 120%; h = 0.20), consistent with the higher GSE share.

![Year-by-year jump in log counts at the 100% AMI cutoff](results/figures/F10_density_yearly_c100.png)

### 6.5 Access to credit

Approval effects are small, at most about one percentage point on a base of about 93%, and are not robust across specifications: zero in the baseline (+0.06 points, SE 0.14), unchanged with borrower controls (+0.10, SE 0.14; table T19), and positive but below one point when eligibility is measured precisely (symmetric donut +0.75 points, SE 0.30). Denial and origination rates show no change.

## 7. Validity and robustness

| Check | What it tests | Result |
|---|---|---|
| Year-by-year jumps (T2, F6) | Pre-trends at the cutoff | Cost jumps near zero in 2019–2021, negative from 2023 |
| Placebo threshold (T1) | Effect at the cutoff that does not apply in each area type | No effect |
| Placebo-cutoff distribution (T10, F7) | Whether a jump this large appears at 30 fake cutoffs (0.70–1.40) | The true cutoff has the largest t-statistic (2.15 vs a largest placebo of 2.05) |
| Covariate balance (T3) | Changes in predetermined borrower characteristics at the cutoff | One small DTI shift at 100% in 18 tests, about what chance gives |
| Density comparison (T4, T18) | Sorting across the threshold | No change in applications at either cutoff |
| Bandwidth (T6) | Sensitivity to h | Costs −$50 (20) at h = 0.15; imprecise at h = 0.05 (−$30, 35) |
| Donut hole (T7) | Income heaping at round amounts | Larger effects: costs −$73 (30), points −$116 (28) |
| 2019 dropped (T7) | Earlier HomeReady / Home Possible limit at 100% AMI | Unchanged: costs −$52 (24), points −$70 (21) |
| CLTV split (T7) | Larger waived fees above 80% LTV | Cost effect concentrated at CLTV > 80: −$91 (45) vs +$15 (50) |
| Prior-year AMI (T8) | Which AMI lenders used | Post-policy cost jump slightly sharper with the prior year's AMI |
| Robust bias-corrected RD (T11) | Inference with `rdrobust` | Points survive (−$68, 21); costs do not (−$46, 29) |
| AMI-timing samples (T17) | Misclassified eligibility | Estimates roughly double |

**Density test.** The single-period density test of Cattaneo, Jansson and Ma is unstable on this data because HMDA reports income in $1,000 units, which creates mass points in income/AMI; at 120% its subsample results vary in sign both before and after the policy (table T4). We therefore base conclusions about sorting on the pre/post density comparisons, which difference out heaping that is common across years. On the full 120% samples the single-period test rejects before the policy (t = 4.38) but not after (t = 1.49, p = 0.14).

## 8. Limitations

- **No first-time-buyer flag in HMDA.** The HMDA estimates average over eligible first-time buyers and ineligible repeat buyers. The PUDB analysis addresses this, but only for loans the GSEs bought.
- **Year-only timing in HMDA.** The application date is not public, so AMI timing can only be handled by bounding eligibility (section 6.2), not by assigning the exact AMI.
- **No credit scores in public HMDA**, and debt-to-income is reported in bins, so the fee grid cannot be reconstructed loan by loan.
- **Fewer observations at 120%.** The high-cost sample is about a quarter the size, so its estimates are much noisier.
- **Multiple testing.** About two dozen HMDA estimates and as many PUDB estimates are reported. One estimate is designated as primary; single secondary estimates near p = 0.05 should be read with that in mind.
- **The primary estimate is borderline under bias-corrected inference** (−$46, 95% CI −$104 to +$12), while the discount-point result is not.

## 9. Reproducing the results

**Requirements.** Python 3.10 or later (we used 3.13), `wget`, about 15 GB of free disk space, 16 GB of memory and an internet connection.

```bash
git clone https://github.com/vburugupalli/gse-fee-waiver-hmda.git && cd gse-fee-waiver-hmda
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # or requirements-lock.txt for the exact versions we used
bash run_all.sh
```

`run_all.sh` runs nine steps in order, writes a log for each into `logs/`, and stops at the first failure:

| Step | Script | Produces | Time |
|---|---|---|---|
| 1 | `src/download_data.py --pudb` | FHFA AMI file, loan limits, PUDB files in `data/` | a few minutes |
| 2 | `src/run_hmda_analysis.py --download --cleanup` | HMDA download and filtering, analysis file, T0–T11, F1–F7 | 20 min to 1.5 h (mostly downloading) |
| 3 | `src/run_pudb_analysis.py` | PUDB analysis, T12–T14, F8–F9 | about 6 min |
| 4 | `src/run_timing_and_composition.py` | AMI-timing and composition checks, T1b, T17–T19, F10 | about 7 min |
| 5 | `src/run_revision.py` | Journal-version checks, R1–R8 (downloads the HMDA Reporter Panel) | about 8 min |
| 6 | `src/run_descriptives.py` | Descriptive statistics, R9 | under 1 min |
| 7 | `src/run_r6_carryforward.py` | Lender type with 2023 classifications carried to 2024–2025, R6b and match rates | a few minutes |
| 8 | `src/run_paper_inputs.py` | Binned means, points bandwidths, rate gap, Enterprise share, R10–R13 | about 1 min |
| 9 | `paper/make_tables.py` | Every LaTeX table, quoted number and figure in the manuscript, `paper/overleaf/` | seconds |

On a server with a fast connection the full run takes about 45 minutes. To check a new run against the published tables, copy `results/tables` somewhere first and then run

```bash
python src/compare_results.py <copy of published tables> results/tables
```

which matches rows by their labels and reports `ALL TABLES MATCH` when every table is reproduced.

## 10. Repository layout

```
.
├── README.md
├── run_all.sh                       one command for the whole pipeline
├── requirements.txt                 package requirements
├── requirements-lock.txt            exact package versions used for the results
├── src/
│   ├── hmda_gse.py                  data pipeline and estimators (shared library)
│   ├── plots.py                     figures
│   ├── download_data.py             step 1: FHFA and PUDB downloads
│   ├── run_hmda_analysis.py         step 2: main HMDA analysis
│   ├── run_pudb_analysis.py         step 3: first-time vs repeat buyers (PUDB)
│   ├── run_timing_and_composition.py   step 4: AMI timing and composition checks
│   ├── run_revision.py              step 5: journal-version checks
│   ├── run_descriptives.py          step 6: descriptive statistics
│   ├── run_r6_carryforward.py       step 7: lender type, 2023 classifications carried forward
│   ├── run_paper_inputs.py          step 8: remaining manuscript inputs
│   └── compare_results.py           checks a new run against the published tables
├── paper/
│   ├── make_tables.py               step 9: manuscript tables, numbers and figures
│   └── overleaf/                    its output (tables/ and figures/)
├── tests/make_synthetic.py          synthetic inputs with known effects, to test step 5
├── results/
│   ├── tables/                      T0–T19 (CSV); revision/ holds R1–R13
│   ├── figures/                     F1–F10 (PNG)
│   └── DATA_SOURCE.txt              HMDA applications per year
└── logs/                            logs of the run that produced the results
```

`data/` (downloads, about 10 GB) and `work/` (intermediate parquet files) are created by the pipeline and are not part of the repository.

**Tables.** File names ending in `_c100_nonhighcost` refer to the 100% AMI cutoff in non-high-cost areas and `_c120_highcost` to the 120% cutoff in high-cost areas.

| Table | Content |
|---|---|
| T0 | FHFA AMI relative to HMDA's FFIEC median family income, by year |
| T1 | Main difference-in-discontinuities estimates, with placebo-threshold estimates |
| T1b | Originations removed from the rate outcomes by the cleaning rule |
| T2 | Year-by-year discontinuities |
| T3 | Covariate balance |
| T4 | Density tests: binned pre/post comparison and the Cattaneo–Jansson–Ma test (10-subsample range; full sample at 120%) |
| T5 | Applications in the analysis window, by year and area type |
| T6 | Bandwidth sensitivity (h = 0.05, 0.10, 0.15) |
| T7 | Robustness: donut hole, CLTV split, 2019 dropped, 120% cutoff without high-balance loans |
| T8, T8b | Current-year vs prior-year AMI, pooled and by year |
| T10 | Placebo-cutoff distribution for total loan costs at the 100% cutoff |
| T11 | Robust bias-corrected RD estimates (`rdrobust`) by period and their difference |
| T12, T12b | PUDB: first-time and repeat buyers and the triple difference; by year |
| T13 | First-time-buyer share just below each cutoff; HMDA estimates scaled by it |
| T14 | PUDB AMI vs FHFA AMI by year |
| T14a, T14b | PUDB rows left after each filter; value counts of the filter fields |
| T14c | Income/AMI distribution, PUDB vs HMDA loans sold to the GSEs |
| T17 | AMI timing: baseline, unambiguous eligibility, symmetric donut, and a fuzzy version with assumed 5/12–7/12 weights (a mechanical rescaling, reported for transparency) |
| T17b | Share of applications whose eligibility depends on the AMI vintage, by year |
| T18, T18b | Log counts per 0.01 bin: diff-in-disc and year-by-year jumps; the bin counts |
| T19 | Approval and denial with and without borrower controls |
| R1, R8 | Tract-matched samples; tract-matched with unambiguous eligibility |
| R2 | Fuzzy estimates at w = 5/12, 1/2 and 7/12 |
| R3 | Effective rate under other points-to-rate factors |
| R4, R11 | Bandwidth sweep; discount points at h = 0.05 and 0.15 |
| R5 | rdrobust with and without area-by-year demeaning |
| R6, R6b | Lender type: Reporter Panel years only; 2023 classifications carried to 2024–2025 (the panel is not published for those years) |
| R7 | PUDB triple difference on unambiguous eligibility |
| R9 | Descriptive statistics |
| R10, R12, R13 | Binned means for Figure 1; first-time vs repeat buyer rate gap; Enterprise share measured in HMDA and in the PUDB |

**Figures.**

| Figure | Content |
|---|---|
| F1 | Total loan costs around the cutoff, before vs after |
| F2 | Share sold to Fannie Mae / Freddie Mac |
| F3 | Conventional share of applications |
| F4 | Approval rate |
| F5 | Distribution of applications around the cutoff |
| F6 | Year-by-year discontinuities (costs, conventional share, approval) |
| F7 | Placebo-cutoff estimates with the true cutoff highlighted |
| F8 | PUDB interest rate around the cutoff, first-time vs repeat buyers |
| F9 | Year-by-year triple difference in the interest rate |
| F10 | Year-by-year jump in log counts, GSE-sold loans vs all applications |

## 11. References

- Bhutta, N., Keys, B. J., and Raajkumar, A. (2026). Pricing power in the mortgage market: Evidence from GSE fee waivers. NBER Working Paper 35907.
- Calonico, S., Cattaneo, M. D., and Titiunik, R. (2014). Robust nonparametric confidence intervals for regression-discontinuity designs. *Econometrica*, 82(6), 2295–2326.
- Cattaneo, M. D., Jansson, M., and Ma, X. (2020). Simple local polynomial density estimators. *Journal of the American Statistical Association*, 115(531), 1449–1455.
- Grembi, V., Nannicini, T., and Troiano, U. (2016). Do fiscal rules matter? *American Economic Journal: Applied Economics*, 8(3), 1–30.
- Consumer Financial Protection Bureau / FFIEC. HMDA Snapshot National Loan-Level Dataset, 2019–2025.
- Federal Housing Finance Agency. Enterprise Public Use Database; Conforming Loan Limits; Area Median Income files.
