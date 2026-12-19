#!/usr/bin/env bash
# OSMGraphCLIP location encoder code at the commit the Geo run used -> data/osmgraphclip.
# Its weights (d-michail/OSMGraphCLIP-MS-L40, pinned revision and SHA-256) are fetched by
# scripts/prepare_geo_embeddings.py itself.
set -euo pipefail
cd "$(dirname "$0")/../.."
COMMIT=7c28143c7b9dfca8e490e5538d767823252aee89
DEST=data/osmgraphclip
[ -d "$DEST/.git" ] || git clone https://github.com/d-michail/osmgraphclip.git "$DEST"
git -C "$DEST" checkout --quiet "$COMMIT"
echo "osmgraphclip at $(git -C "$DEST" rev-parse HEAD)"
