#!/bin/bash
# Reproduce every table and figure from the public data, in order, with one log per step.
#
#   bash run_all.sh            (from the project folder, with the Python environment active)
#
#   1. src/download_data.py --pudb      FHFA AMI file, loan limits, documentation, PUDB files
#   2. src/run_hmda_analysis.py         HMDA download and filtering, analysis file, T0-T11, F1-F7
#   3. src/run_pudb_analysis.py         PUDB first-time vs repeat buyers, T12-T14, F8-F9
#   4. src/run_timing_and_composition.py   AMI timing and composition checks, T1b, T17-T19, F10
#
# Steps 3 and 4 read outputs of step 2. On a 16 GB machine the full run takes about 1-2.5 hours,
# mostly downloading; on a server with a fast connection it takes about 35 minutes.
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
echo "[$(date '+%H:%M:%S')] done; tables in results/tables, figures in results/figures"
