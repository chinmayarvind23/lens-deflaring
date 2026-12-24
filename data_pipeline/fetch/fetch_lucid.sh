#!/usr/bin/env bash
# LUCID's code at the commit we used -> code/LUCID. In a git checkout of our repo this is the submodule;
# in a plain copy (the submitted zip) it is cloned.
set -euo pipefail
cd "$(dirname "$0")/../.."
COMMIT=5213434ed2d6a8e13c0fa4aeac416ab752061f3f
if [ -d .git ]; then
    git submodule update --init code/LUCID
elif [ ! -f code/LUCID/src/mixing_state.py ]; then
    rm -rf code/LUCID
    git clone --quiet https://github.com/frakenation/LUCID.git code/LUCID
    git -C code/LUCID checkout --quiet "$COMMIT"
fi
echo "LUCID at $(git -C code/LUCID rev-parse HEAD)"
