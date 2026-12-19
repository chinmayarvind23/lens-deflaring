#!/usr/bin/env bash
# Synthetic night pairs (MTSD + Argoverse 2) -> data/synthetic/train/{input,output,mask}, val/, locations.csv.
# Needs fetch/fetch_flare7k.sh, fetch/fetch_day2night.sh and fetch/fetch_mtsd.sh first. Every step resumes
# where it stopped, so the script can simply be run again after an interruption.
# Usage: run_synthetic.sh [first_stage]   e.g. run_synthetic.sh render
set -euo pipefail
cd "$(dirname "$0")/.."
# Runs in its own pinned environment (.venv-data, made by setup_env.sh), not the training one.
[ -x .venv-data/bin/python ] || bash data_pipeline/setup_env.sh
PY=".venv-data/bin/python data_pipeline/synthetic"
STAGES=(scan collect-mtsd collect-av2 lights verify render variants finalize geo)
START=${1:-scan}
run=0
for s in "${STAGES[@]}"; do
    [ "$s" = "$START" ] && run=1
    [ $run = 1 ] || continue
    echo "== $s"
    if [ "$s" = scan ]; then
        # Argoverse 2 sensor logs (public S3, no account): every train and val log, front-facing signs only.
        $PY/argoverse.py scan --split train --logs 700 --av2_dir data/argoverse
        $PY/argoverse.py scan --split val --logs 150 --av2_dir data/argoverse
    else
        $PY/build.py "$s" --data data
    fi
done
