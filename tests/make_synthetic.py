"""Synthetic inputs with a known effect, to test run_revision.py end to end (not real data).
True effects (post x eligible, conventional): costs -100, points -120, rate -0.02. Eligibility for the
waiver uses MI(t-1) with probability 0.5 near the cutoff, so baseline estimates are attenuated."""
import os, sys
import numpy as np, pandas as pd
rng = np.random.default_rng(1)
root = sys.argv[1]
os.makedirs(f"{root}/work/analysis_ami2", exist_ok=True); os.makedirs(f"{root}/work/pudb", exist_ok=True)
os.makedirs(f"{root}/data/ami", exist_ok=True); os.makedirs(f"{root}/data/panel", exist_ok=True)
areas = [f"A{i}" for i in range(60)]; leis = [f"L{i:03d}" for i in range(80)]
counties = [f"{13:02d}{i:03d}" for i in range(60)]
ami_rows = []
for i, c in enumerate(counties):
    base = 70000 + 500 * i
    ami_rows.append({"STATE": c[:2], "CNTY": c[2:], "TRACT": "0101.00",
                     **{f"MI{y}": int(base * 1.04 ** (y - 2018)) for y in range(2018, 2026)}})
pd.DataFrame(ami_rows).to_csv(f"{root}/data/ami/2025-mfi-raw-file.csv", index=False)
for y in [2019, 2020, 2021, 2022, 2023, 2024, 2025]:
    n = 40000
    hc = (rng.random(n) < 0.2).astype(int); c = np.where(hc == 1, 1.2, 1.0)
    X = rng.uniform(-0.25, 0.25, n); X_lag = X + 0.04 * (1 + X + c)   # AMI rose ~4%
    post = int(y >= 2023); per = "pre" if y <= 2021 else ("post" if y >= 2023 else "2022")
    elig_true = np.where(rng.random(n) < 0.5, X_lag <= 0, X <= 0)
    conv = (rng.random(n) < 0.6).astype(int); orig = rng.random(n) < 0.8
    lei = rng.choice(leis, n); nonbank = np.array([int(l[1:]) % 2 for l in lei])
    eff = post * elig_true * conv
    amt = rng.normal(250000, 50000, n).clip(50000)
    costs = 4000 + 3000 * X - 100 * eff * (1 + 0.5 * nonbank) + rng.normal(0, 800, n)
    pts = (500 + 400 * X - 120 * eff + rng.normal(0, 300, n)).clip(0)
    rate = 3.5 + 0.3 * X - 0.02 * eff + rng.normal(0, 0.3, n)
    df = pd.DataFrame({"activity_year": y, "ami_area": rng.choice(areas, n), "period": per, "post": post,
        "X": X, "X_lag": X_lag, "high_cost": hc, "loan_type": np.where(conv == 1, 1, 2), "lei": lei,
        "tract_match": (rng.random(n) < (0.68 if y <= 2021 else 0.99)), "loan_amount": amt,
        "interest_rate": np.where(orig, rate, np.nan), "discount_points": np.where(orig, pts, np.nan),
        "total_loan_costs": np.where(orig, costs, np.nan),
        "gse_sold": np.where(orig, (rng.random(n) < 0.57 + 0.02 * eff).astype(float), np.nan),
        "approved": (rng.random(n) < 0.93).astype(float), "conventional": conv.astype(float)})
    df["effective_rate"] = df.interest_rate + 0.35 * df.discount_points / df.loan_amount * 100
    for col in ["lei", "ami_area", "period"]: df[col] = df[col].astype("category")
    df.to_parquet(f"{root}/work/analysis_ami2/analysis_{y}.parquet")
    pd.DataFrame({"lei": leis, "other_lender_code": [3 if int(l[1:]) % 2 else 0 for l in leis],
                  "agency_code": 7}).to_csv(f"{root}/data/panel/{y}_public_panel.csv", index=False, sep="|")
    # PUDB
    m = 20000
    cty = rng.choice(counties, m); i = np.array([counties.index(k) for k in cty])
    ami = (70000 + 500 * i) * 1.04 ** (y - 2018); hcp = (rng.random(m) < 0.2).astype(int)
    cp = np.where(hcp == 1, 1.2, 1.0); Rp = cp + rng.uniform(-0.25, 0.25, m)
    inc = Rp * ami; fthb = (rng.random(m) < 0.55).astype(float)
    Rlag = inc / ((70000 + 500 * i) * 1.04 ** (y - 2019))
    el = np.where(rng.random(m) < 0.5, Rlag - cp <= 0, Rp - cp <= 0)
    pd.DataFrame({"activity_year": y, "enterprise": rng.choice([1, 2], m), "fannie": (rng.random(m) < .5).astype("int8"),
        "county_code": cty, "ami_area": cty, "high_cost": hcp, "cutoff": cp, "income_annual": inc, "ami_hud": ami,
        "R": Rp, "X": Rp - cp, "post": post, "period": per, "fthb": fthb,
        "rate": 3.4 - 0.03 * post * el * fthb + rng.normal(0, .3, m),
        "points": 480 - 100 * post * el * fthb + rng.normal(0, 200, m), "ltv": 85.0, "ltv_gt80": 1.0
        }).to_parquet(f"{root}/work/pudb/pudb_{y}.parquet")
print("synthetic inputs written to", root)
