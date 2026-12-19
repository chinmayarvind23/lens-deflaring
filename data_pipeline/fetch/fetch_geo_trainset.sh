#!/usr/bin/env bash
# The exact Geo training set from the report (data_v4_geo: 1,185 train + 72 val Argoverse pairs, with
# locations.csv), as uploaded for the rented-GPU run -> data/data_v4_geo/train/{input,output,mask,val/}.
# build.py geo makes the same subset from a rebuilt data/synthetic; this copy is byte-exact.
set -euo pipefail
cd "$(dirname "$0")/../.."
DEST=data/data_v4_geo
ZIP=data/data_v4_geo.zip
SHA=32840d04981495381234c7de5f89546a9bdedc38aa82670b34ccdf33df818a7c
if [ -f "$DEST/train/locations.csv" ] && [ -f "$DEST/train/val/locations.csv" ]; then
    echo "$DEST already there"; exit 0
fi
mkdir -p data
if ! echo "$SHA  $ZIP" | sha256sum -c --status 2>/dev/null; then
    curl -fL# --retry 3 -o "$ZIP" \
        "https://drive.usercontent.google.com/download?id=1k28pzudqlBpBTGGQ3jGvVb4D4-G6RdpN&export=download&confirm=t"
    echo "$SHA  $ZIP" | sha256sum -c
fi
rm -rf "$DEST.tmp" && python3 -m zipfile -e "$ZIP" "$DEST.tmp" && mv "$DEST.tmp" "$DEST"
n=$(find "$DEST/train/input" -maxdepth 1 -name '*.png' | wc -l); v=$(find "$DEST/train/val/input" -name '*.png' | wc -l)
[ "$n" = 1185 ] && [ "$v" = 72 ] || { echo "unexpected pair counts: $n train, $v val"; exit 1; }
rm "$ZIP"
echo "$DEST: $n train + $v val pairs"
