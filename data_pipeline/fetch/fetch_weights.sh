#!/usr/bin/env bash
# Pretrained weights.
#   base:  SD-Turbo and LUCID from Hugging Face -> code/LUCID/checkpoints (needed for any LUCID run)
#   ours:  the four ControlNet branches in the report (Google Drive) -> checkpoints/{run2,run4,geo,run5}.pt
#          (about 1.46 GB each, sha256 checked; files already there with the right checksum are kept)
# Usage: fetch_weights.sh [base|ours|all]   (default all)
set -euo pipefail
cd "$(dirname "$0")/../.."
WHAT=${1:-all}
if [ "$WHAT" = base ] || [ "$WHAT" = all ]; then
    bash data_pipeline/fetch/fetch_lucid.sh
    # Same pinned revisions as training and the final evaluation.
    python3 scripts/download_checkpoints.py --output_dir code/LUCID/checkpoints \
        --sd_revision b261bac6fd2cf515557d5d0707481eafa0485ec2 --lucid_revision 7f6e930c46a6cae252a092a7d2245af17616b6f7
fi
if [ "$WHAT" = ours ] || [ "$WHAT" = all ]; then
    mkdir -p checkpoints
    while read -r name id sha; do
        f=checkpoints/$name.pt
        echo "$sha  $f" | sha256sum -c --status 2>/dev/null && { echo "$f ok"; continue; }
        curl -fL# --retry 3 -o "$f.part" "https://drive.usercontent.google.com/download?id=$id&export=download&confirm=t"
        echo "$sha  $f.part" | sha256sum -c --status || { echo "$f: checksum mismatch"; exit 1; }
        mv "$f.part" "$f" && echo "$f ok"
    done <<'IDS'
run2 11V8MyAx2xghnS3B42MHtdV32wrIWxR_z 9c835667e2a876b601607f6e6329cedb7f2de44e463fec20ef47b377c3d27a14
run4 1WMPeRVuNPSflwzbSZGYlFjlFvjF6ui1m 421afb21f74e7cac119d77582b1fca47db3c7f5a0b517be66cf3378161f0d78d
geo 1_DBBBsWEYdoFuoHTs0OvxxduvdF50MvJ 4fcf2e6876b550f7da91f9ab7fabf0d636e8ab9d69712e0410822d252f46ac18
run5 12eHpMFuua4PeI65EuzJ70qp5Bq0RzUL8 1cab24d43b66dac54ccd9d93e203e6e5fe14d66d4f8dd2ef2cba2351571ef5b2
IDS
fi
