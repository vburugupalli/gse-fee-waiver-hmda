"""Step 1 - download the public inputs other than HMDA into data/.

  python src/download_data.py --root .            # AMI file, loan limits, documentation
  python src/download_data.py --root . --pudb     # also the PUDB files (about 2 GB)

HMDA is downloaded year by year in step 2 (run_hmda_analysis.py --download), because each year is
1-2 GB and is filtered right after download. Requires wget.
"""
import argparse
import os
import subprocess
import sys

AMI = {
    "2025-mfi-raw-file.csv": "https://sf.freddiemac.com/docs/csv/2025-mfi-raw-file.csv",
}
LIMITS = {
    f"fullcountyloanlimitlist{y}_hera-based_final_flat.xlsx":
        f"https://www.fhfa.gov/document/d/cll/fullcountyloanlimitlist{y}_hera-based_final_flat"
        + (".xlsx" if y >= 2022 else "")
    for y in range(2019, 2026)
}
PUDB = {
    "2019_enterprise_pudb.zip": "https://www.fhfa.gov/document/d/pud/2019_enterprise_pudb.zip",
    "2020_enterprise_pudb_corrected.zip": "https://www.fhfa.gov/document/d/pud/2020_enterprise_pudb_corrected.zip",
    "2021_enterprise_pudb.zip": "https://www.fhfa.gov/document/d/pud/2021_enterprise_pudb.zip",
    "2022_enterprise_pudb.zip": "https://www.fhfa.gov/document/d/pud/2022_enterprise_pudb.zip",
    "2023_enterprise_pudb.zip": "https://www.fhfa.gov/document/d/pud/2023_enterprise_pudb.zip",
    "2024_enterprise_pudb.zip": "https://www.fhfa.gov/document/d/pud/2024_enterprise_pudb.zip",
    "2025_pudb_sf_ctf.zip": "https://www.fhfa.gov/document/d/pud/2025_pudb_sf_ctf.zip",
}
DOCS = {  # reference documents; not read by the code
    "medinc_readme_2025.pdf": "https://sf.freddiemac.com/docs/pdf/medinc_readme_2025.pdf",
    "fhfa_gfee_report_2022.pdf": "https://www.fhfa.gov/sites/default/files/2024-05/GFee-Report-2022.pdf",
    "pudb_2021_sf_census_tract_dictionary.pdf": "https://www.fhfa.gov/sites/default/files/2023-10/2021_Single_Family_Census_Tract_File.pdf",
}


def fetch(files, folder):
    """Download each file unless it is already there; return the names that failed."""
    os.makedirs(folder, exist_ok=True)
    failed = []
    for name, url in files.items():
        dest = os.path.join(folder, name)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            print("have   ", name)
            continue
        r = subprocess.run(["wget", "-q", "--tries=3", "-U", "Mozilla/5.0", "-O", dest, url])
        ok = r.returncode == 0 and os.path.getsize(dest) > 0
        print("OK     " if ok else "FAILED ", name, "" if ok else f"<- download by hand: {url}")
        if not ok:
            failed.append(name)
            if os.path.exists(dest):
                os.remove(dest)
    return failed


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--pudb", action="store_true", help="also download the PUDB zips (about 2 GB)")
    a = ap.parse_args()
    d = os.path.join(a.root, "data")
    required = fetch(AMI, f"{d}/ami") + fetch(LIMITS, f"{d}/loan_limits")
    if a.pudb:
        required += fetch(PUDB, f"{d}/pudb_raw")
    fetch(DOCS, f"{d}/docs")
    if required:
        sys.exit(f"STOP: required files failed to download: {', '.join(required)}")
