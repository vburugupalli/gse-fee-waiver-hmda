"""
hmda_gse.py - shared data pipeline and estimators for the project
"Do Lower Upfront Fees Change Mortgage Pricing? Evidence from the 2022 GSE Fee Waiver
for First-Time Homebuyers" (STAT 7900 Causal Analysis, Kennesaw State University).

Pipeline
  1. ingest_hmda()       HMDA Snapshot LAR CSV -> study population, one parquet per year (DuckDB)
  2. load_ami()          FHFA Area Median Income file -> AMI per census tract and year
  3. load_loan_limits()  FHFA county conforming loan limits -> high-cost flag per county and year
  4. build_analysis()    join, running variable (income / AMI), cutoffs, outcomes, covariates
  5. estimators          difference-in-discontinuities (sharp and fuzzy), year-by-year jumps,
                         robust bias-corrected RD, density tests, covariate balance
  6. PUDB                fixed-width reader for the FHFA Enterprise Public Use Database and the
                         first-time vs repeat buyer triple difference

The run_*.py scripts in this folder call these functions; paths are set through Config.
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field

import duckdb
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- config
BASELINE_LIMIT = {  # FHFA national baseline one-unit conforming loan limit
    2018: 453100, 2019: 484350, 2020: 510400, 2021: 548250,
    2022: 647200, 2023: 726200, 2024: 766550, 2025: 806500,
}
PRE_YEARS = [2019, 2020, 2021]
POST_YEARS = [2023, 2024, 2025]
ALL_YEARS = PRE_YEARS + [2022] + POST_YEARS

# HMDA snapshot download pattern. Verify on
# https://ffiec.cfpb.gov/data-publication/snapshot-national-loan-level-dataset
HMDA_URL = "https://files.ffiec.cfpb.gov/static-data/snapshot/{y}/{y}_public_lar_csv.zip"

HMDA_COLS = [
    "activity_year", "lei", "derived_msa_md", "state_code", "county_code", "census_tract",
    "conforming_loan_limit", "derived_ethnicity", "derived_race", "derived_sex",
    "action_taken", "purchaser_type", "preapproval", "loan_type", "loan_purpose",
    "lien_status", "reverse_mortgage", "open_end_line_of_credit",
    "business_or_commercial_purpose", "loan_amount", "combined_loan_to_value_ratio",
    "interest_rate", "rate_spread", "total_loan_costs", "origination_charges",
    "discount_points", "lender_credits", "loan_term", "property_value",
    "construction_method", "occupancy_type", "total_units", "income",
    "debt_to_income_ratio", "applicant_age", "applicant_credit_score_type",
    "aus_1", "ffiec_msa_md_median_family_income", "tract_to_msa_income_percentage",
    "tract_minority_population_percent",
]

DTI_MAP = {"<20%": 15, "20%-<30%": 25, "30%-<36%": 33, "50%-60%": 55, ">60%": 65}

# Outcomes. Pricing outcomes are measured on conventional originations, access outcomes on all
# applications in the study population.
MECH = [("total_loan_costs", "Total loan costs ($)"), ("discount_points", "Discount points ($)"),
        ("interest_rate", "Interest rate (%)"), ("gse_sold", "Share sold to Fannie/Freddie"),
        ("rate_spread", "Rate spread, APR minus APOR (pct. pts)")]
ACCESS = [("conventional", "Share conventional"), ("approved", "Approval rate"),
          ("denied", "Denial rate"), ("originated", "Origination rate")]


@dataclass
class Config:
    data_dir: str = "data"                      # downloaded inputs (AMI, loan limits, PUDB)
    raw_dir: str = ""                           # temporary HMDA CSVs (default data/hmda_raw)
    work_dir: str = "work"                      # intermediate parquet files
    out_dir: str = "results"                    # tables/ and figures/
    years: list = field(default_factory=lambda: list(ALL_YEARS))
    ami_glob: str = "data/ami/*{y}*"            # FHFA AMI file per year
    limits_glob: str = "data/loan_limits/*{y}*" # FHFA loan-limit file per year
    window: float = 0.25                        # keep |R - c| <= window (both cutoffs)

    @classmethod
    def from_root(cls, root: str = ".", **kw) -> "Config":
        return cls(data_dir=f"{root}/data", work_dir=f"{root}/work", out_dir=f"{root}/results",
                   ami_glob=f"{root}/data/ami/*{{y}}*", limits_glob=f"{root}/data/loan_limits/*{{y}}*", **kw)

    def path(self, *p):
        os.makedirs(os.path.dirname(os.path.join(*p)) or ".", exist_ok=True)
        return os.path.join(*p)

    def table(self, name: str) -> str:
        return self.path(self.out_dir, "tables", name)

    def figure(self, name: str) -> str:
        return self.path(self.out_dir, "figures", name)


# --------------------------------------------------------------------------- 1. HMDA
def download_hmda(cfg: Config, year: int) -> str:
    """Download + unzip one HMDA snapshot year into cfg.raw_dir (zip deleted right after
    extraction to keep disk use low). Returns the CSV path."""
    import subprocess, zipfile
    raw = cfg.raw_dir or os.path.join(cfg.data_dir, "hmda_raw")
    os.makedirs(raw, exist_ok=True)
    zpath = os.path.join(raw, f"{year}_public_lar_csv.zip")
    if not (os.path.exists(zpath) and zipfile.is_zipfile(zpath)):   # reuse a pre-downloaded zip
        subprocess.run(["wget", "-q", "-O", zpath, HMDA_URL.format(y=year)], check=True)
    with zipfile.ZipFile(zpath) as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        z.extract(name, raw)
    os.remove(zpath)
    return os.path.join(raw, name)


def ingest_hmda(cfg: Config, csv_path: str, year: int) -> str:
    """Filter one HMDA year to the study population and save as parquet.

    Population: home purchase, first lien, principal residence, closed-end,
    not reverse, not business purpose, site-built, 1-4 units, all loan types.
    Action codes kept: 1,2,3,4,5 (purchased loans 6 and preapprovals 7,8 dropped).
    """
    out = cfg.path(cfg.work_dir, "hmda", f"hmda_{year}.parquet")
    con = duckdb.connect()
    # HMDA headers use hyphens in some names (derived_msa-md, open-end_line_of_credit,
    # aus-1). Map each wanted column to the actual header by a normalized key.
    norm = lambda c: re.sub(r"[^a-z0-9]", "", c.lower())
    header = con.execute(f"SELECT * FROM read_csv('{csv_path}', all_varchar=true, header=true) LIMIT 0").description
    actual = {norm(d[0]): d[0] for d in header}
    sel = []
    for c in HMDA_COLS:
        src = actual.get(norm(c)) or actual.get({"applicantage": "ageapplicant"}.get(norm(c), "~"))
        if src is None:
            print(f"[hmda {year}] WARNING column {c} not found; filled with NULL")
            sel.append(f"NULL AS {c}")
        else:
            sel.append(f'"{src}" AS {c}')
    con.execute(f"""
        COPY (
          SELECT * FROM (
            SELECT {", ".join(sel)}
            FROM read_csv('{csv_path}', all_varchar=true, header=true, ignore_errors=true)
          )
          WHERE loan_purpose = '1' AND lien_status = '1' AND occupancy_type = '1'
            AND open_end_line_of_credit = '2' AND reverse_mortgage = '2'
            AND business_or_commercial_purpose = '2' AND construction_method = '1'
            AND total_units IN ('1','2','3','4')
            AND action_taken IN ('1','2','3','4','5')
        ) TO '{out}' (FORMAT parquet, COMPRESSION zstd)
    """)
    n = con.execute(f"SELECT count(*) FROM '{out}'").fetchone()[0]
    print(f"[hmda {year}] kept {n:,} rows -> {out}")
    return out


# --------------------------------------------------------------------------- 2. AMI
def _read_any(path: str) -> pd.DataFrame:
    """Read a CSV, Excel or zipped table as strings."""
    p = path.lower()
    if p.endswith((".xlsx", ".xls")):
        return pd.read_excel(path, dtype=str)
    if p.endswith(".zip"):
        import zipfile
        with zipfile.ZipFile(path) as z:
            inner = [n for n in z.namelist() if not n.endswith("/") and not n.lower().endswith(".pdf")][0]
            with z.open(inner) as f:
                if inner.lower().endswith((".xlsx", ".xls")):
                    return pd.read_excel(f, dtype=str)
                return pd.read_csv(f, dtype=str, sep=None, engine="python")
    return pd.read_csv(path, dtype=str, sep=None, engine="python")


def load_ami(cfg: Config, year: int, lag: int = 0) -> pd.DataFrame:
    """Read FHFA Area Median Income File for `year` (fields STATE, CNTY, TRACT, MI<year>).

    Returns columns: census_tract (11-digit), ami (dollars), activity_year.
    The FHFA file of year t uses the tract vintage that HMDA uses in year t.
    lag=1 attaches MI<year-1> to HMDA year `year` (AMI-timing check: the GSEs switch to the
    new AMI partway through the year, and HMDA records only the year).
    """
    mi = f"MI{year - lag}"
    # 1) a file for this exact year; 2) otherwise any AMI file that carries the MI<year>
    #    history column (e.g. the 2025 FHFA raw file has MI1990-MI2025).
    own = [f for f in glob.glob(cfg.ami_glob.format(y=year - lag)) if f.lower().endswith((".csv", ".txt", ".zip", ".xlsx"))]
    every = sorted(glob.glob(os.path.join(os.path.dirname(cfg.ami_glob), "*")), reverse=True)
    df = None
    for f in own + [f for f in every if f not in own and f.lower().endswith((".csv", ".txt", ".zip"))]:
        try:
            cand = _read_any(f)
        except Exception:
            continue
        cand.columns = [str(c).strip().upper() for c in cand.columns]
        if mi in cand.columns and {"STATE", "CNTY", "TRACT"} <= set(cand.columns):
            df = cand
            print(f"[ami {year}] using {mi} from {os.path.basename(f)}")
            break
    if df is None:
        raise FileNotFoundError(f"No AMI file with column {mi} in {os.path.dirname(cfg.ami_glob)}")
    tract = (df["STATE"].str.zfill(2) + df["CNTY"].str.zfill(3)
             + df["TRACT"].str.replace(".", "", regex=False).str.zfill(6))
    out = pd.DataFrame({"census_tract": tract,
                        "ami": pd.to_numeric(df[mi], errors="coerce"),
                        "ami_area": df.filter(regex=r"^MSA\d{4}$").iloc[:, 0] if
                        df.filter(regex=r"^MSA\d{4}$").shape[1] else "NA",
                        "activity_year": year})
    out["county_code"] = out.census_tract.str[:5]
    out = out[out.ami > 0]
    # nonmetro areas share code 99999 across states -> make area id state-specific
    out["ami_area"] = np.where(out.ami_area.astype(str) == "99999",
                               "NM" + out.census_tract.str[:2], out.ami_area.astype(str))
    # Missouri split tracts appear twice; keep the first record
    return out.drop_duplicates("census_tract")


# --------------------------------------------------------------------------- 3. loan limits
def load_loan_limits(cfg: Config, year: int) -> pd.DataFrame:
    """Read FHFA county loan-limit file; flag high-cost counties (one-unit limit > baseline)."""
    files = glob.glob(cfg.limits_glob.format(y=year))
    if not files:
        raise FileNotFoundError(f"No loan-limit file matching {cfg.limits_glob.format(y=year)}")
    raw = pd.read_excel(files[0], header=None, dtype=str) if files[0].lower().endswith(("xlsx", "xls")) \
        else pd.read_csv(files[0], header=None, dtype=str)
    hdr = raw.index[raw.apply(lambda r: r.astype(str).str.contains("One-Unit", case=False).any(), axis=1)][0]
    df = raw.iloc[hdr + 1:].copy()
    df.columns = [str(c).strip() for c in raw.iloc[hdr]]
    st = [c for c in df.columns if re.search(r"state code", c, re.I)][0]
    ct = [c for c in df.columns if re.search(r"county code", c, re.I)][0]
    one = [c for c in df.columns if re.search(r"one.unit", c, re.I)][0]
    lim = pd.to_numeric(df[one].str.replace(r"[$,]", "", regex=True), errors="coerce")
    out = pd.DataFrame({"county_code": df[st].str.zfill(2) + df[ct].str.zfill(3),
                        "loan_limit": lim, "activity_year": year})
    out["high_cost"] = (out.loan_limit > BASELINE_LIMIT[year]).astype(int)
    return out.dropna(subset=["loan_limit"])


# --------------------------------------------------------------------------- 4. analysis file
NUMERIC = ["income", "loan_amount", "combined_loan_to_value_ratio", "interest_rate",
           "rate_spread", "total_loan_costs", "origination_charges", "discount_points",
           "lender_credits", "property_value", "ffiec_msa_md_median_family_income",
           "tract_to_msa_income_percentage", "tract_minority_population_percent"]


def _prep_hmda(df: pd.DataFrame) -> pd.DataFrame:
    """Types and recodes for the raw HMDA columns."""
    # HMDA filing rule: discount points / lender credits are left blank when none were paid,
    # so blank -> 0. "NA" and "Exempt" stay missing; _finish keeps these for originations only.
    for c in ["discount_points", "lender_credits"]:
        if c in df:
            blank = df[c].isna() | df[c].astype(str).str.strip().eq("")
            df[c] = df[c].where(~blank, "0")
    for c in NUMERIC:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["activity_year", "action_taken", "loan_type", "purchaser_type"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    dti = df["debt_to_income_ratio"].astype(str)
    df["dti"] = pd.to_numeric(dti, errors="coerce").fillna(dti.map(DTI_MAP)).astype(float)
    df["dti_ge50"] = (df.dti >= 50).astype(float).where(df.dti.notna())
    return df


KEEP_COLS = ["activity_year", "lei", "county_code", "census_tract", "conforming_loan_limit",
             "derived_race", "derived_ethnicity", "action_taken", "purchaser_type", "loan_type",
             "loan_amount", "combined_loan_to_value_ratio", "interest_rate", "rate_spread",
             "total_loan_costs", "origination_charges", "discount_points", "income",
             "debt_to_income_ratio", "applicant_age", "ffiec_msa_md_median_family_income",
             "tract_to_msa_income_percentage", "tract_minority_population_percent"]


CAT_COLS = ["lei", "county_code", "census_tract", "ami_area", "derived_race",
            "derived_ethnicity", "applicant_age", "conforming_loan_limit"]


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    """Per-year: running variable, outcomes, covariates, compact dtypes."""
    for c in CAT_COLS:
        df[c] = df[c].astype("category")

    df["cutoff"] = np.where(df.high_cost == 1, 1.20, 1.00)
    df["X"] = df.R - df.cutoff                                     # policy threshold distance
    df["X_alt"] = df.R - np.where(df.high_cost == 1, 1.00, 1.20)  # placebo threshold
    df["D"] = (df.X <= 0).astype("int8")
    if "R_lag" in df:                                              # prior-year AMI (build with ami_lag)
        df["X_lag"] = df.R_lag - df.cutoff
    df["post"] = df.activity_year.isin(POST_YEARS).astype("int8")
    df["period"] = pd.Categorical(np.select([df.activity_year.isin(PRE_YEARS),
                                             df.activity_year.isin(POST_YEARS)], ["pre", "post"], "2022"))
    # outcomes
    dec = df.action_taken.isin([1, 2, 3])
    df["approved"] = np.where(dec, df.action_taken.isin([1, 2]).astype(float), np.nan)
    df["denied"] = np.where(dec, (df.action_taken == 3).astype(float), np.nan)
    df["originated"] = (df.action_taken == 1).astype(float)
    df["conventional"] = (df.loan_type == 1).astype(float)
    orig = df.action_taken == 1
    df["gse_sold"] = np.where(orig, df.purchaser_type.isin([1, 3]).astype(float), np.nan)
    for c in ["total_loan_costs", "discount_points", "interest_rate", "rate_spread", "origination_charges"]:
        df[c] = df[c].where(orig)
    df = add_effective_rate(clean_rates(df))
    # covariates
    race, eth = df.derived_race.astype(str), df.derived_ethnicity.astype(str)
    df["black"] = np.where(race.eq("Race Not Available"), np.nan, race.eq("Black or African American").astype(float))
    df["hispanic"] = np.where(eth.isin(["Ethnicity Not Available", "Free Form Text Only"]), np.nan,
                              eth.eq("Hispanic or Latino").astype(float))
    age = df.applicant_age.astype(str)
    df["age_lt35"] = np.where(age.isin(["8888", "9999", "nan"]), np.nan, age.isin(["<25", "25-34"]).astype(float))
    df["cltv"] = df.combined_loan_to_value_ratio.where(df.combined_loan_to_value_ratio.between(1, 150))
    df["log_loan"] = np.log(df.loan_amount)
    ffiec = df.ffiec_msa_md_median_family_income
    df["ami_ffiec_ratio"] = df.ami / ffiec.where(ffiec > 0)   # FFIEC income is 0 on some 2019 rows
    df = df.drop(columns=["combined_loan_to_value_ratio", "debt_to_income_ratio"])
    f32 = df.select_dtypes("float64").columns
    df[f32] = df[f32].astype("float32")
    for c in CAT_COLS:
        df[c] = df[c].astype("category")
    return df


RATE_BOUNDS = {"interest_rate": (1, 15), "rate_spread": (-5, 10)}


def clean_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Keep rate outcomes (interest rate, rate spread, and so the effective rate) only for originations
    with interest_rate in [1, 15] and rate_spread in [-5, 10] (rate spread may be missing). HMDA has
    keying errors such as rates of 0 or 5,125. Costs, points and the other outcomes are unaffected."""
    ok = df.interest_rate.between(*RATE_BOUNDS["interest_rate"]) & (
        df.rate_spread.isna() | df.rate_spread.between(*RATE_BOUNDS["rate_spread"]))
    df["rate_dropped"] = (df.interest_rate.notna() & ~ok).astype("int8")   # reported in table T1b
    for c in RATE_BOUNDS:
        df[c] = df[c].where(ok)
    return df


EFFECTIVE_RATE_FACTOR = 0.35   # rate-equivalent of one discount point (pct. pts per 1% of the loan)


def add_effective_rate(df: pd.DataFrame) -> pd.DataFrame:
    """effective_rate = interest_rate + 0.35 x discount points as % of the loan amount (originations)."""
    amt = df.loan_amount.where(df.loan_amount > 0)
    df["effective_rate"] = df.interest_rate + EFFECTIVE_RATE_FACTOR * df.discount_points / amt * 100
    return df


def build_analysis(cfg: Config, hmda_parquets: dict, ami: pd.DataFrame,
                   limits: pd.DataFrame, save_dir: str = "", ami_lag: pd.DataFrame | None = None) -> pd.DataFrame:
    """Join HMDA with FHFA AMI + loan limits; create running variable and outcomes.

    Memory-safe: each year is joined and cut to the analysis window inside DuckDB,
    so only rows within +/- cfg.window of either threshold reach pandas.
    ami_lag (the load_ami(lag=1) table) adds R_lag / X_lag, the running variable under the
    prior year's AMI; rows then stay if either R or R_lag is in the window.
    """
    frames = []
    w = cfg.window
    for y, p in hmda_parquets.items():
        con = duckdb.connect()
        a = ami[ami.activity_year == y][["census_tract", "county_code", "ami", "ami_area"]]
        cty = (a.groupby("county_code")[["ami", "ami_area"]]
                 .agg(lambda v: v.mode().iloc[0]).reset_index())
        lim = limits[limits.activity_year == y][["county_code", "high_cost", "loan_limit"]]
        con.register("a", a.drop(columns="county_code"))
        con.register("cty", cty)
        con.register("lim", lim)
        cols = ", ".join(f"h.{c}" for c in KEEP_COLS)
        lag_sel, lag_join, lag_win = "", "", ""
        if ami_lag is not None:
            a1 = ami_lag[ami_lag.activity_year == y][["census_tract", "county_code", "ami"]]
            con.register("a1", a1.drop(columns="county_code"))
            con.register("cty1", a1.groupby("county_code").ami.agg(lambda v: v.mode().iloc[0]).reset_index())
            lag_sel = ", TRY_CAST(h.income AS DOUBLE) * 1000 / COALESCE(a1.ami, c1.ami) AS R_lag"
            lag_join = ("LEFT JOIN a1 ON h.census_tract = a1.census_tract "
                        "LEFT JOIN cty1 c1 ON h.county_code = c1.county_code")
            lag_win = (f"OR abs(R_lag - CASE WHEN high_cost = 1 THEN 1.20 ELSE 1.00 END) <= {w} "
                       f"OR abs(R_lag - CASE WHEN high_cost = 1 THEN 1.00 ELSE 1.20 END) <= {w}")
        q = f"""
          WITH j AS (
            SELECT {cols},
                   a.ami IS NOT NULL AS tract_match,
                   COALESCE(a.ami, c.ami) AS ami,
                   COALESCE(a.ami_area, c.ami_area) AS ami_area,
                   l.high_cost, l.loan_limit,
                   TRY_CAST(h.income AS DOUBLE) * 1000 / COALESCE(a.ami, c.ami) AS R {lag_sel}
            FROM '{p}' h
            LEFT JOIN a   ON h.census_tract = a.census_tract
            LEFT JOIN cty c ON h.county_code = c.county_code
            LEFT JOIN lim l ON h.county_code = l.county_code
            {lag_join}
          )"""
        stats = con.execute(q + """
            SELECT count(*), avg(tract_match::INT), avg((ami IS NOT NULL)::INT),
                   avg((high_cost IS NOT NULL)::INT) FROM j""").fetchone()
        print(f"[build {y}] {stats[0]:,} rows | AMI tract match {stats[1]:.1%}, "
              f"with county fallback {stats[2]:.1%} | loan-limit match {stats[3]:.1%}")
        df = con.execute(q + f"""
            SELECT * FROM j
            WHERE R > 0 AND high_cost IS NOT NULL AND conforming_loan_limit <> 'NC'
              AND (abs(R - CASE WHEN high_cost = 1 THEN 1.20 ELSE 1.00 END) <= {w}
                OR abs(R - CASE WHEN high_cost = 1 THEN 1.00 ELSE 1.20 END) <= {w} {lag_win})""").df()
        con.close()
        df = _finish(_prep_hmda(df))
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            df.to_parquet(os.path.join(save_dir, f"analysis_{y}.parquet"), compression="zstd")
        frames.append(df)
        print(f"[build {y}] kept {len(df):,} rows in the analysis window |X| <= {w}")
    df = pd.concat(frames, ignore_index=True)
    del frames
    import gc; gc.collect()
    for c in CAT_COLS + ["period"]:
        df[c] = df[c].astype("category")
    print(f"[build] analysis file: {len(df):,} rows, {df.memory_usage(deep=True).sum() / 1e9:.2f} GB in memory")
    return df


# --------------------------------------------------------------------------- 5. estimators
def tri_w(x, h):
    """Triangular kernel weight."""
    return np.clip(1 - np.abs(x) / h, 0, None)


def binned(df, y, xcol="X", h=0.20, width=0.01, by="period"):
    """Binned means of y by X bins within +/-h, separately by `by`."""
    d = df.loc[(df[xcol].abs() <= h) & df[y].notna(), [by, xcol, y]]
    d = d.assign(bin=(np.floor(d[xcol] / width) + 0.5) * width)
    d[by] = d[by].astype(str)
    return d.groupby([by, "bin"])[y].agg(["mean", "count"]).reset_index()


def _codes(s):
    return s.cat.codes.to_numpy() if hasattr(s, "cat") else pd.factorize(s)[0]


def _slim(df, y, xcol, h, donut=0.0, cluster="ami_area", extra=()):
    """Only the columns a regression needs, as compact numeric arrays (keeps memory low).
    donut > 0 drops observations with |X| < donut (income heaping at round amounts).
    cluster names the column for clustered SEs ("cl"); extra columns are carried along."""
    m = (df[xcol].abs() <= h).to_numpy() & df[y].notna().to_numpy()
    for c in extra:
        m &= df[c].notna().to_numpy()
    if donut > 0:
        m &= (df[xcol].abs() >= donut).to_numpy()
    d = pd.DataFrame({
        "yv": df[y].to_numpy()[m].astype("float64"),
        "Xc": df[xcol].to_numpy()[m].astype("float64"),
        "post": df["post"].to_numpy()[m].astype("int8"),
        "yr": df["activity_year"].to_numpy()[m].astype("int16"),
        "area": _codes(df["ami_area"])[m],
        "cl": _codes(df[cluster])[m],
        "period": np.asarray(df["period"].astype(str))[m],
        **{c: df[c].to_numpy()[m].astype("float64") for c in extra},
    })
    d["Dc"] = (d.Xc <= 0).astype("int8")
    d["w"] = tri_w(d.Xc, h)
    d = d[d.w > 0]
    d["g"] = pd.factorize(d.area.astype("int64") * 10000 + d.yr)[0]   # area x year id
    return d


def did_disc(df, y, xcol="X", h=0.10, periods=("pre", "post"), donut=0.0, cluster="ami_area", controls=()):
    """Local linear difference-in-discontinuities (Grembi et al. 2016) with pyfixest.

    y = b1 X + D(g0 + g1 X) + Post[d1 X + D(tau + d2 X)] + FE(AMI area x year), SE clustered by
    `cluster` (AMI area for HMDA, county for PUDB). controls: extra regressors (no missing values).
    Returns dict with tau, se, pre-period jump g0, post-period jump g0 + tau, N.
    D = 1 below the cutoff (eligible).
    """
    import gc
    import pyfixest as pf
    d = _slim(df, y, xcol, h, donut, cluster, extra=tuple(controls))
    d = d[d.period.isin(periods)]
    rhs = " + ".join(["Xc", "Dc", "Dc:Xc", "post:Xc", "post:Dc", "post:Dc:Xc", *controls])
    m = pf.feols(f"yv ~ {rhs} | g", data=d, weights="w", vcov={"CRV1": "cl"})
    co, se = m.coef(), m.se()
    V = pd.DataFrame(m._vcov, index=co.index, columns=co.index)
    out = {"outcome": y, "h": h, "donut": donut, "N": int(m._N),
           "pre_jump": co["Dc"], "pre_jump_se": se["Dc"],
           "post_jump": co["Dc"] + co["post:Dc"],
           "post_jump_se": np.sqrt(V.loc["Dc", "Dc"] + V.loc["post:Dc", "post:Dc"] + 2 * V.loc["Dc", "post:Dc"]),
           "tau": co["post:Dc"], "tau_se": se["post:Dc"],
           "tau_lo": co["post:Dc"] - 1.96 * se["post:Dc"],
           "tau_hi": co["post:Dc"] + 1.96 * se["post:Dc"],
           "dep_mean_pre": d.loc[(d.post == 0) & (d.Dc == 0), "yv"].mean()}
    del m, d; gc.collect()
    return out


def did_disc_fuzzy(df, y, treat="E_elig", xcol="X", h=0.10, periods=("pre", "post"), cluster="ami_area"):
    """Fuzzy difference-in-discontinuities: post x treat instrumented by post x D (2SLS).

    treat is expected eligibility in [0, 1] (e.g. a mix of eligibility under two AMI vintages), so the
    jump in treat at X = 0 is below one. Same controls, kernel, fixed effects and clustering as
    did_disc; the estimate equals the did_disc tau divided by the post-period jump in treat.
    """
    import gc
    import pyfixest as pf
    d = _slim(df, y, xcol, h, cluster=cluster, extra=(treat,))
    d = d[d.period.isin(periods)]
    d = d.assign(XD=d.Dc * d.Xc, pX=d.post * d.Xc, pD=d.post * d.Dc, pDX=d.post * d.Dc * d.Xc,
                 pT=d.post * d[treat])
    fs = pf.feols("pT ~ Xc + Dc + XD + pX + pD + pDX | g", data=d, weights="w", vcov={"CRV1": "cl"})
    iv = pf.feols("yv ~ Xc + Dc + XD + pX + pDX | g | pT ~ pD", data=d, weights="w", vcov={"CRV1": "cl"})
    b, se = iv.coef()["pT"], iv.se()["pT"]
    out = {"outcome": y, "h": h, "N": int(iv._N), "first_stage": fs.coef()["pD"],
           "first_stage_se": fs.se()["pD"], "tau": b, "tau_se": se,
           "tau_lo": b - 1.96 * se, "tau_hi": b + 1.96 * se}
    del fs, iv, d; gc.collect()
    return out


def bin_counts(df, xcol="X", h=0.10, width=0.01):
    """Observations per width-bin of X within +/-h, by year; bins are (k-1)w < X <= kw, so the
    eligible side (X <= 0) is k <= 0 and no bin straddles the cutoff."""
    d = df.loc[df[xcol].abs() <= h, [xcol, "activity_year"]]
    k = np.ceil(np.round(d[xcol].to_numpy("float64") / width, 6)).astype(int)
    out = (pd.DataFrame({"k": k, "activity_year": d.activity_year.to_numpy()})
             .groupby(["activity_year", "k"]).size().rename("n").reset_index())
    out["mid"] = (out.k - 0.5) * width
    return out[out.mid.abs() < h]


def count_disc(counts, h=0.10, years=None):
    """Discontinuity in log bin counts at X = 0. With pre and post years: difference-in-discontinuities
    (year fixed effects); with one year: the jump. Triangular weights by bin midpoint, HC1 SEs."""
    import pyfixest as pf
    d = counts if years is None else counts[counts.activity_year.isin(years)]
    d = d.assign(ly=np.log(d.n), Xc=d.mid, Dc=(d.k <= 0).astype(int), w=tri_w(d.mid, h),
                 post=d.activity_year.isin(POST_YEARS).astype(int))
    d = d[(d.w > 0) & (d.n > 0)]
    if d.post.nunique() == 2:
        m = pf.feols("ly ~ Xc + Dc + Dc:Xc + post:Xc + post:Dc + post:Dc:Xc | activity_year", data=d,
                     weights="w", vcov="HC1")
        k = "post:Dc"
    else:
        m = pf.feols("ly ~ Xc + Dc + Dc:Xc | activity_year", data=d, weights="w", vcov="HC1")
        k = "Dc"
    return {"h": h, "bins": len(d), "obs": int(d.n.sum()), "tau": m.coef()[k], "tau_se": m.se()[k],
            "tau_lo": m.coef()[k] - 1.96 * m.se()[k], "tau_hi": m.coef()[k] + 1.96 * m.se()[k]}


def yearly_disc(df, y, xcol="X", h=0.10):
    """Discontinuity at the cutoff estimated separately for each year (event-study style)."""
    import gc
    import pyfixest as pf
    rows = []
    for yr, d in _slim(df, y, xcol, h).groupby("yr"):
        m = pf.feols("yv ~ Xc + Dc + Dc:Xc | area", data=d, weights="w", vcov={"CRV1": "area"})
        rows.append({"year": int(yr), "jump": m.coef()["Dc"], "se": m.se()["Dc"], "N": int(m._N)})
        del m; gc.collect()
    return pd.DataFrame(rows)


def rdrobust_bc(df, y, period, xcol="X", fe=False, h_max=0.40):
    """Robust bias-corrected RD (Calonico-Cattaneo-Titiunik) at X = 0 for one period, MSE-optimal
    bandwidth, SEs clustered by AMI area. rdrobust treats x >= c as treated, so x = -X keeps the
    eligible side (X <= 0) as treated and the sign matches did_disc.
    fe=True first removes AMI-area x year means of y (within |X| <= h_max), mirroring the
    fixed effects in did_disc; fe=False is the plain pooled RD.
    """
    from rdrobust import rdrobust
    d = df.loc[(df.period.astype(str) == period) & (df[xcol].abs() <= h_max) & df[y].notna(),
               [y, xcol, "ami_area", "activity_year"]]
    yv = d[y].to_numpy("float64")
    area = pd.factorize(d.ami_area)[0]
    if fe:
        g = pd.factorize(area.astype("int64") * 10000 + d.activity_year.to_numpy("int64"))[0]
        yv = yv - pd.Series(yv).groupby(g).transform("mean").to_numpy() + yv.mean()
    r = rdrobust(y=yv, x=-d[xcol].to_numpy("float64"), c=0, cluster=area)
    return {"outcome": y, "period": period, "area_year_demeaned": fe,
            "h": float(r.bws.iloc[0, 0]), "b": float(r.bws.iloc[1, 0]), "N_h": int(sum(r.N_h)),
            "conv": float(r.coef.iloc[0, 0]), "conv_se": float(r.se.iloc[0, 0]),
            "bc": float(r.coef.iloc[1, 0]), "rb_se": float(r.se.iloc[2, 0]),
            "rb_lo": float(r.ci.iloc[2, 0]), "rb_hi": float(r.ci.iloc[2, 1])}


def density_bins(df, xcol="X", h=0.20, width=0.005):
    """Application counts per X bin, by period - input for density plots / binned density DiD."""
    d = df.loc[df[xcol].abs() <= h, ["period", "activity_year", xcol]]
    d = d.assign(bin=np.round((np.floor(d[xcol] / width) + 0.5) * width, 4))
    d["period"] = d["period"].astype(str)
    d["activity_year"] = d["activity_year"].astype(int)
    return d.groupby(["period", "activity_year", "bin"]).size().rename("n").reset_index()


def density_did(df, xcol="X", h=0.15, width=0.005):
    """Binned difference-in-discontinuities in log application counts (share-normalized by year)."""
    import pyfixest as pf
    b = density_bins(df, xcol, h, width)
    b = b[b.period.isin(["pre", "post"])].copy()
    b["share"] = b.n / b.groupby("activity_year").n.transform("sum")
    b["ly"] = np.log(b.share)
    b["Xc"], b["Dc"] = b.bin, (b.bin <= 0).astype(int)
    b["post"] = (b.period == "post").astype(int)
    m = pf.feols("ly ~ Xc + Dc + Dc:Xc + post:Xc + post:Dc + post:Dc:Xc | activity_year",
                 data=b, vcov="hetero")
    return {"tau_logdensity": m.coef()["post:Dc"], "se": m.se()["post:Dc"], "bins": len(b)}


def rd_density_test(df, xcol="X", period="post", n_max=200_000, seed=7):
    """Cattaneo-Jansson-Ma density test (rddensity) on a random subsample of one period."""
    from rddensity import rddensity
    d = df.loc[(df.period.astype(str) == period) & (df[xcol].abs() <= 0.25), xcol]
    if len(d) > n_max:   # sort first: DuckDB row order varies between runs, the values do not
        d = d.sort_values(kind="stable").reset_index(drop=True).sample(n_max, random_state=seed)
    # rddensity treats x >= c as "treated"; our eligibility is x <= 0, which only flips signs
    r = rddensity(X=d.values, c=0)
    return {"period": period, "N": len(d), "T_jk": float(r.test["t_jk"]),
            "p_jk": float(r.test["p_jk"])}


def density_tests(df, name, full=False, draws=10, xcol="X"):
    """Density tests for one cutoff (table T4). (1) Binned pre/post comparison of log density (density_did).
    (2) Cattaneo-Jansson-Ma test per period on a 200,000-row subsample (seed 7), with the spread of
    T over `draws` subsamples (seeds 0..draws-1): income is reported in $1,000s, so income/AMI has
    mass points and the single-period test can swing between draws. (3) full=True adds the test on
    the full sample of each period."""
    rows = [{"sample": name, "test": "binned pre/post log density", **density_did(df, xcol)}]
    for per in ["pre", "post"]:
        try:
            ts = np.array([rd_density_test(df, xcol, per, seed=k)["T_jk"] for k in range(draws)])
            rows.append({"sample": name, "test": "CJM, 200k subsample (seed 7)", **rd_density_test(df, xcol, per),
                         f"T_min_{draws}draws": ts.min(), f"T_median_{draws}draws": np.median(ts),
                         f"T_max_{draws}draws": ts.max(), f"share_abs_T_gt_1.96_{draws}draws": np.mean(np.abs(ts) > 1.96)})
            if full:
                rows.append({"sample": name, "test": "CJM, full sample", **rd_density_test(df, xcol, per, n_max=10**12)})
        except Exception as e:  # rddensity can fail on tiny samples
            rows.append({"sample": name, "period": per, "error": str(e)[:80]})
    return rows


COVARIATES = ["dti", "dti_ge50", "cltv", "log_loan", "black", "hispanic", "age_lt35",
              "tract_minority_population_percent", "tract_to_msa_income_percentage"]


def balance_table(df, h=0.10, xcol="X"):
    """Difference-in-discontinuities for each predetermined covariate."""
    return pd.DataFrame([did_disc(df, c, xcol=xcol, h=h) for c in COVARIATES if df[c].notna().any()])


# --------------------------------------------------------------------------- 6. PUDB
# FHFA Enterprise Public Use Database, single-family Census Tract File ("File C").
# 2019-2024: one fixed-width TXT per enterprise (fnma_sf{y}c_loans.txt, fhlmc_sf{y}c_loans.txt),
# no header, fields separated by one space and padded within their width (data dictionaries).
# 2022 has no field 64; from 2024 the record number is 8 wide. 2025: one CSV with a header.
PUDB_FIELDS = (
    ["enterprise", "record_num_sf_ctf", "state_fips", "cbsa_metro_code", "county_fips", "tract_fips",
     "tract_minority_pct", "tract_income_med", "ami_local", "tract_income_ratio", "income_annual",
     "ami_hud", "income_ratio", "upb_acq", "purpose_ctf", "fed_guarantee_ctf", "borr_num", "fthb"]
    + [f"race{i}_borr" for i in range(1, 6)] + ["ethnicity_borr"]
    + [f"race{i}_coborr" for i in range(1, 6)]
    + ["ethnicity_coborr", "sex_borr", "sex_coborr", "age_borr_cat", "age_coborr_cat",
       "occupancy_sf_ctf", "rate_spread", "hoepa", "property_type", "lien_status", "age_borr_62_cat",
       "age_coborr_62_cat", "ltv", "same_year_acq", "term_orig", "units_num", "rate_orig", "upb_orig",
       "preapproval", "channel_apply", "aus", "score_borr_model", "score_coborr_model", "dti_cat",
       "points", "period_intro_rate", "mh_land_interest", "property_value", "tract_rural",
       "county_lower_ms_delta", "county_mid_appalachia", "county_persistent_poverty",
       "area_concentrated_poverty", "area_high_opp", "tract_colonias"])
PUDB_WIDTHS = ([1, 7, 2, 5, 3, 6, 6, 6, 6, 8, 9, 6, 8, 9, 1, 1, 2, 1] + [1] * 12
               + [1, 1, 1, 1, 1, 5, 1, 1, 1, 1, 1, 6, 1, 3, 1, 6, 9, 1, 1, 1, 2, 2, 2, 6, 3, 1, 9]
               + [1] * 7)
# fields the loader keeps (dictionary field numbers in comments)
PUDB_KEEP = ["enterprise",          # 1  1 = Fannie Mae, 2 = Freddie Mac
             "state_fips",          # 3
             "cbsa_metro_code",     # 4  99999 = nonmetro
             "county_fips",         # 5
             "income_annual",       # 11 borrower income, nearest $1,000
             "ami_hud",             # 12 area median income (FHFA/HUD)
             "income_ratio",        # 13 income_annual / ami_hud; 9999.000 = missing
             "purpose_ctf",         # 15
             "fed_guarantee_ctf",   # 16
             "fthb",                # 18 1 = yes, 2 = no, 9 = n/a
             "occupancy_sf_ctf",    # 35
             "property_type",       # 38
             "lien_status",         # 39
             "ltv",                 # 42 999.00 = missing
             "same_year_acq",       # 43 1 = originated in the acquisition year
             "units_num",           # 45
             "rate_orig",           # 46 99.000 = missing
             "points"]              # 54 dollars; 999999 = missing (blank in the 2025 CSV)
PUDB_CODES = {  # dictionary labels of the fields that define the sample
    "purpose_ctf": ("15 Purpose of Loan", {1: "Purchase", 2: "Refinancing (not cash-out/unknown)",
                    4: "Home improvement/rehabilitation", 7: "Refinancing (cash-out)", 9: "N/A"}),
    "fed_guarantee_ctf": ("16 Federal Guarantee", {1: "Conventional/Other", 2: "FHA-insured",
                          3: "VA-guaranteed", 4: "FSA/RHS-guaranteed"}),
    "occupancy_sf_ctf": ("35 Occupancy Code", {1: "Principal residence/owner-occupied",
                         2: "Second home", 3: "Investment property", 9: "Not available"}),
    "property_type": ("38 Property Type", {1: "1-4 family (not manufactured)",
                      2: "Manufactured housing", 9: "Unknown"}),
    "lien_status": ("39 Lien Status", {1: "First lien", 2: "Subordinate lien", 3: "Not secured by a lien",
                    4: "Not applicable"}),
    "units_num": ("45 Number of Units", {1: "1", 2: "2", 3: "3", 4: "4"}),
}
# (label, condition) in the order applied
PUDB_FILTERS = [
    ("purchase (15 = 1)", lambda d: d.purpose_ctf == 1),
    ("conventional, no federal guarantee (16 = 1)", lambda d: d.fed_guarantee_ctf == 1),
    ("first lien (39 = 1)", lambda d: d.lien_status == 1),
    ("owner-occupied (35 = 1)", lambda d: d.occupancy_sf_ctf == 1),
    ("1-4 units (45 in 1-4)", lambda d: d.units_num.between(1, 4)),
    ("not manufactured (38 = 1)", lambda d: d.property_type == 1),
    ("originated in acquisition year (43 = 1)", lambda d: d.same_year_acq == 1),
    ("income ratio, income and AMI present", lambda d: (d.income_ratio < 9999) & d.ami_hud.between(1, 999998)
                                                    & (d.income_annual < 999999999)),
]


def pudb_layout(year: int) -> tuple[dict, int]:
    """{field: (start, end)} byte offsets and the record length implied by the dictionary."""
    w, names = list(PUDB_WIDTHS), list(PUDB_FIELDS)
    if year >= 2024:
        w[1] = 8                       # record number widened to 8
    if year == 2022:
        w, names = w[:-1], names[:-1]  # 2022 file stops at field 63
    pos, s = {}, 0
    for n, wi in zip(names, w):
        pos[n] = (s, s + wi)
        s += wi + 1
    return pos, s - 1


def _pudb_members(path: str) -> list[str]:
    import zipfile
    with zipfile.ZipFile(path) as z:
        return sorted(n for n in z.namelist() if re.search(r"(sf\d{4}c_loans\.txt|_sf_ctf\.csv)$", n))


def read_pudb_raw(path: str, year: int, chunk_rows: int = 1_000_000) -> pd.DataFrame:
    """All records of one PUDB year (both enterprises), PUDB_KEEP fields as numbers; no filtering."""
    import zipfile
    frames = []
    with zipfile.ZipFile(path) as z:
        for mem in _pudb_members(path):
            with z.open(mem) as f:
                if mem.endswith(".csv"):
                    d = pd.read_csv(f, usecols=PUDB_KEEP, dtype={c: "float64" for c in PUDB_KEEP})
                    frames.append(d)
                    print(f"[pudb {year}] {mem}: {len(d):,} records (CSV)")
                    continue
                pos, reclen = pudb_layout(year)
                first = f.readline()
                stride = len(first)
                if len(first.rstrip(b"\r\n")) != reclen:
                    raise ValueError(f"{mem}: record length {len(first.rstrip())} != dictionary {reclen}")
                buf, n = first + f.read(), 0
            rows = np.frombuffer(buf, dtype=np.uint8)
            if rows.size % stride:
                raise ValueError(f"{mem}: file size is not a multiple of the record length")
            rows = rows.reshape(-1, stride)
            for i in range(0, len(rows), chunk_rows):
                r = rows[i:i + chunk_rows]
                d = {}
                for c in PUDB_KEEP:
                    a, b = pos[c]
                    s = np.ascontiguousarray(r[:, a:b]).view(f"S{b - a}").ravel()
                    d[c] = pd.to_numeric(pd.Series(s).str.decode("ascii").str.strip(), errors="coerce")
                frames.append(pd.DataFrame(d))
                n += len(r)
            del rows, buf
            print(f"[pudb {year}] {mem}: {n:,} records (fixed width {reclen})")
    df = pd.concat(frames, ignore_index=True)
    for c in PUDB_KEEP:
        if c not in ("income_annual", "ami_hud", "income_ratio", "ltv", "rate_orig", "points"):
            df[c] = df[c].astype("Int32")
    return df


def pudb_code_counts(raw: pd.DataFrame, year: int) -> pd.DataFrame:
    """Value counts of the sample-defining fields next to their dictionary labels (all records)."""
    out = []
    for c, (field, labels) in PUDB_CODES.items():
        vc = raw[c].value_counts(dropna=False).sort_index()
        for code, n in vc.items():
            out.append({"year": year, "field": field, "code": code,
                        "label": labels.get(code, "(not in dictionary)") if pd.notna(code) else "(blank)",
                        "n": int(n), "share": n / len(raw)})
    return pd.DataFrame(out)


def build_pudb(cfg: Config, year: int, limits: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read one PUDB year, apply PUDB_FILTERS, attach high-cost status, build X and outcomes.

    Returns (analysis rows, filter counts, code counts) and writes work/pudb/pudb_{year}.parquet.
    rate = rate_orig (both enterprises); points = discount points in dollars, Fannie Mae only
    (Freddie Mac codes most loans 999999, so its zeros and missings cannot be told apart).
    """
    zips = [f for f in glob.glob(os.path.join(cfg.data_dir, "pudb_raw", f"{year}*.zip")) if _pudb_members(f)]
    raw = read_pudb_raw(zips[0], year)
    codes = pudb_code_counts(raw, year)
    steps = [{"year": year, "step": "all records", "n": len(raw)}]
    for lab, cond in PUDB_FILTERS:
        raw = raw[cond(raw).fillna(False).to_numpy(bool)]
        steps.append({"year": year, "step": lab, "n": len(raw)})
    df = raw.reset_index(drop=True)
    df["county_code"] = (df.state_fips.astype(int).astype(str).str.zfill(2)
                         + df.county_fips.astype(int).astype(str).str.zfill(3))
    lim = limits[limits.activity_year == year][["county_code", "high_cost"]].drop_duplicates("county_code")
    df = df.merge(lim, on="county_code", how="left")
    print(f"[pudb {year}] loan-limit match {df.high_cost.notna().mean():.2%}; unmatched states: "
          f"{df.loc[df.high_cost.isna(), 'state_fips'].value_counts().head(5).to_dict()}")
    df = df[df.high_cost.notna()].copy()
    steps.append({"year": year, "step": "county matched to loan-limit file", "n": len(df)})
    df["high_cost"] = df.high_cost.astype("int8")
    df["activity_year"] = year
    df["R"] = df.income_ratio
    df["cutoff"] = np.where(df.high_cost == 1, 1.20, 1.00)
    df["X"] = df.R - df.cutoff
    df["post"] = int(year in POST_YEARS)
    df["period"] = "pre" if year in PRE_YEARS else "post" if year in POST_YEARS else "2022"
    cbsa = df.cbsa_metro_code.fillna(99999).astype(int).astype(str)
    df["ami_area"] = np.where(cbsa == "99999", "NM" + df.county_code.str[:2], cbsa)
    df["fannie"] = (df.enterprise == 1).astype("int8")
    df["fthb"] = df.fthb.map({1: 1.0, 2: 0.0})                       # 9 (n/a) -> missing
    df["rate"] = df.rate_orig.where(df.rate_orig.between(1, 15))           # 99.000 = missing
    df["points"] = df.points.where((df.points < 999999) & (df.enterprise == 1))
    df["ltv"] = df.ltv.where(df.ltv < 999)
    df["ltv_gt80"] = (df.ltv > 80).astype(float).where(df.ltv.notna())
    keep = ["activity_year", "enterprise", "fannie", "county_code", "ami_area", "high_cost", "cutoff",
            "income_annual", "ami_hud", "R", "X", "post", "period", "fthb", "rate", "points", "ltv", "ltv_gt80"]
    df = df[keep]
    df.to_parquet(cfg.path(cfg.work_dir, "pudb", f"pudb_{year}.parquet"), compression="zstd")
    print(f"[pudb {year}] analysis rows {len(df):,}")
    return df, pd.DataFrame(steps), codes


def load_pudb(work_dir: str) -> pd.DataFrame:
    """Read the per-year PUDB analysis files written by build_pudb()."""
    files = sorted(glob.glob(os.path.join(work_dir, "pudb", "pudb_*.parquet")))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    for c in ["county_code", "ami_area", "period"]:
        df[c] = df[c].astype("category")
    return df


def pudb_ami_check(cfg: Config, pudb: pd.DataFrame) -> pd.DataFrame:
    """PUDB ami_hud vs FHFA MI<year> (and MI<year-1>) from the FHFA AMI history file, by county.

    A loan matches when its ami_hud equals one of the FHFA tract values in its county
    (AMI is set by metro/nonmetro area, so a county normally has one value).
    """
    f = sorted(glob.glob(cfg.ami_glob.format(y=max(ALL_YEARS))))[0]
    a = _read_any(f)
    a.columns = [str(c).strip().upper() for c in a.columns]
    a["county_code"] = a.STATE.str.zfill(2) + a.CNTY.str.zfill(3)
    rows = []
    for y, d in pudb.groupby("activity_year"):
        g = d.groupby(["county_code", "ami_hud"], observed=True).size().rename("n").reset_index()
        g["county_code"] = g.county_code.astype(str)
        r = {"year": int(y), "loans": int(g.n.sum()), "counties": g.county_code.nunique(),
             "counties_not_in_fhfa_file": int((~g.county_code.drop_duplicates().isin(a.county_code)).sum())}
        for tag, mi in [("MI_same_year", f"MI{y}"), ("MI_prior_year", f"MI{y - 1}")]:
            v = (a[["county_code"]].assign(ami_hud=pd.to_numeric(a[mi], errors="coerce"))
                  .dropna().drop_duplicates().assign(hit=True))
            m = g.merge(v, on=["county_code", "ami_hud"], how="left")
            hit = m.hit.notna()
            r[f"loan_match_{tag}"] = (m.n * hit).sum() / m.n.sum()
            r[f"county_match_{tag}"] = hit.groupby(m.county_code).all().mean()
        rows.append(r)
    return pd.DataFrame(rows)


def ddd_disc(df, y, group="fthb", xcol="X", h=0.10, periods=("pre", "post"), cluster="county_code"):
    """Triple difference: the diff-in-disc for group == 1 minus the diff-in-disc for group == 0.

    Every diff-in-disc term and the AMI area x year fixed effects are interacted with the group,
    so tau_ddd equals tau(group 1) - tau(group 0) exactly; SE clustered by `cluster`.
    """
    import gc
    import pyfixest as pf
    d = _slim(df, y, xcol, h, cluster=cluster, extra=(group,))
    d = d[d.period.isin(periods)].rename(columns={group: "f"})
    d["gf"] = d.g * 2 + d.f.astype(int)
    base = ["Xc", "Dc", "Dc:Xc", "post:Xc", "post:Dc", "post:Dc:Xc"]
    m = pf.feols("yv ~ " + " + ".join(base + [f"f:{t}" for t in base]) + " | gf", data=d,
                 weights="w", vcov={"CRV1": "cl"})
    co, se = m.coef(), m.se()
    k = next(c for c in co.index if set(c.split(":")) == {"f", "post", "Dc"})
    out = {"outcome": y, "h": h, "N": int(m._N), "tau": co[k], "tau_se": se[k],
           "tau_lo": co[k] - 1.96 * se[k], "tau_hi": co[k] + 1.96 * se[k]}
    del m, d; gc.collect()
    return out


def yearly_ddd(df, y, group="fthb", xcol="X", h=0.10, cluster="county_code"):
    """Year-by-year difference in the cutoff jump, group 1 minus group 0 (fixed effects area x group)."""
    import gc
    import pyfixest as pf
    rows = []
    for yr, d in _slim(df, y, xcol, h, cluster=cluster, extra=(group,)).groupby("yr"):
        d = d.rename(columns={group: "f"})
        d["af"] = d.area * 2 + d.f.astype(int)
        m = pf.feols("yv ~ Xc + Dc + Dc:Xc + f:Xc + f:Dc + f:Dc:Xc | af", data=d, weights="w",
                     vcov={"CRV1": "cl"})
        k = next(c for c in m.coef().index if set(c.split(":")) == {"f", "Dc"})
        rows.append({"year": int(yr), "jump": m.coef()[k], "se": m.se()[k], "N": int(m._N)})
        del m; gc.collect()
    return pd.DataFrame(rows)


def load_analysis(work_dir: str, subdir: str = "analysis", columns=None) -> pd.DataFrame:
    """Read the per-year analysis files written by build_analysis(save_dir=...)."""
    files = sorted(glob.glob(os.path.join(work_dir, subdir, "analysis_*.parquet")))
    df = pd.concat([pd.read_parquet(f, columns=columns) for f in files], ignore_index=True)
    for c in CAT_COLS + ["period"]:
        if c in df:
            df[c] = df[c].astype("category")
    return df
