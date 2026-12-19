#!/usr/bin/env bash
# Mapillary Traffic Sign Dataset v2 (fully annotated): annotations, sign list and remote zip index -> data/mtsd.
#
# MTSD needs a free Mapillary account. Open https://www.mapillary.com/dataset/trafficsign, copy every download
# link on the page in page order, one per line, into data/mtsd/urls.txt. The links are signed and expire after
# a few weeks; keep urls.txt private (data/ is git-ignored). Only the annotations zip (121 MB) is downloaded;
# images are later read one by one from the remote image zips with HTTP range requests.
set -euo pipefail
cd "$(dirname "$0")/../.."
DIR=data/mtsd
ZIP=$DIR/mtsd_v2_fully_annotated_annotation.zip
SIZE=121192877
[ -s "$DIR/urls.txt" ] || { echo "Put the MTSD download links in $DIR/urls.txt first (see the top of this script)"; exit 1; }
if [ "$(stat -c %s "$ZIP" 2>/dev/null || echo 0)" != "$SIZE" ]; then
    # The annotations zip is the link whose file is exactly SIZE bytes.
    while read -r url; do
        len=$(curl -sIL "$url" | tr -d '\r' | awk 'tolower($1)=="content-length:"{n=$2} END{print n}')
        if [ "$len" = "$SIZE" ]; then curl -L --fail -C - -o "$ZIP" "$url"; break; fi
    done < "$DIR/urls.txt"
    [ "$(stat -c %s "$ZIP" 2>/dev/null || echo 0)" = "$SIZE" ] || { echo "Annotations zip not found among the links"; exit 1; }
fi
python3 data_pipeline/synthetic/mtsd.py signs --mtsd_dir "$DIR"
python3 data_pipeline/synthetic/mtsd.py index --mtsd_dir "$DIR"
