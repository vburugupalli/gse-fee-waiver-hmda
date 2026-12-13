#!/bin/bash
# Reproduce every table and figure from the public data, in order, with one log per step.
#
#   bash run_all.sh            (from the project folder, with the Python environment active)
#
#   1. src/download_data.py --pudb      FHFA AMI file, loan limits, documentation, PUDB files
#   2. src/run_hmda_analysis.py         HMDA download and filtering, analysis file, T0-T11, F1-F7
#   3. src/run_pudb_analysis.py         PUDB first-time vs repeat buyers, T12-T14, F8-F9
#   4. src/run_timing_and_composition.py   AMI timing and composition checks, T1b, T17-T19, F10
#   5. src/run_revision.py              journal-version checks, results/tables/revision/R1-R8
#   6. src/run_descriptives.py          sample means and SDs, R9
#   7. src/run_r6_carryforward.py       lender type with 2023 classifications carried to 2024-2025, R6b
#   8. src/run_paper_inputs.py          binned means, points bandwidths, rate gap, Enterprise share, R10-R13
#   9. paper/make_tables.py             LaTeX tables, quoted numbers and figures, paper/overleaf/
#
# Steps 3-9 read outputs of earlier steps. On a 16 GB machine the full run takes about 1-2.5 hours,
# mostly downloading; on a server with a fast connection it takes about 45 minutes.
set -euo pipefail
cd "$(dirname "$0")"
command -v wget >/dev/null || { echo "STOP: the download step needs wget (macOS: brew install wget)"; exit 1; }
mkdir -p logs
step() {  # step <log> <command...>
  local log=logs/$1; shift
  echo "[$(date '+%H:%M:%S')] $* -> $log"
  "$@" > "$log" 2>&1 || { echo "FAILED: $* (see $log)"; tail -20 "$log"; exit 1; }
}
step download.log              python src/download_data.py --root . --pudb
step hmda_analysis.log         python src/run_hmda_analysis.py --root . --download --cleanup
step pudb_analysis.log         python src/run_pudb_analysis.py --root .
step timing_composition.log    python src/run_timing_and_composition.py --root .
step revision.log              python src/run_revision.py --root .
step descriptives.log          python src/run_descriptives.py --root .
step r6_carryforward.log       python src/run_r6_carryforward.py --root .
step paper_inputs.log          python src/run_paper_inputs.py --root .
step make_tables.log           python paper/make_tables.py .
echo "[$(date '+%H:%M:%S')] done; tables in results/tables, figures in results/figures"
