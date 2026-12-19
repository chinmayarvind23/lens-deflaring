#!/usr/bin/env bash
# SamsungLabs/day-to-night (Punnappurath et al., CVPR 2022) at the commit we used -> data/day-to-night.
# Only its relighting code and measured night illuminants are used (data_pipeline/synthetic/day2night.py).
set -euo pipefail
cd "$(dirname "$0")/../.."
COMMIT=797ca956cc612588857c98a8038b9e17c1e8c470
DEST=data/day-to-night
[ -d "$DEST/.git" ] || git clone https://github.com/SamsungLabs/day-to-night.git "$DEST"
git -C "$DEST" checkout --quiet "$COMMIT"
echo "day-to-night at $(git -C "$DEST" rev-parse HEAD)"
