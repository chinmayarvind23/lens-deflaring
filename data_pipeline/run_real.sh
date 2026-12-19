#!/usr/bin/env bash
# Real-photo pairs: our captured night photos -> data/real/targets/{input,output,mask} (+ val/), and the
# five-flares-per-photo training set data/real/variants. Several steps are by hand (marked HAND); each step is
# skipped when its output already exists.
#
# Put the original photos in data/real/photos/ first. Needs fetch/fetch_weights.sh base and
# fetch/fetch_flare7k.sh, plus OPENAI_API_KEY for the sign repair.
set -euo pipefail
cd "$(dirname "$0")/.."
R=data/real
P=data_pipeline/real
done_() { [ -e "$1" ] && echo "-- skip, $1 exists"; }

echo "== 1. photos into LUCID's 512x512 frame"
done_ $R/frames || python3 $P/lucid_frame.py $R/photos $R/frames

echo "== 2. plain LUCID on every photo (GPU recommended)"
done_ $R/lucid || python3 infer_controlnet.py --input_dir $R/frames --output_dir $R/lucid

echo "== 3a. HAND: write what each sign really says (open http://127.0.0.1:8765, Ctrl+C here when done)"
done_ $R/lucid/restored/sign_notes.txt || python3 $P/annotate_app.py --lucid_dir $R/lucid/restored --photo_dir $R/photos

echo "== 3b. HAND: repair the sign text with an image edit; give each photo its notes from sign_notes.txt"
python3 $P/restore_sign.py $R/lucid/restored $R/edited

echo "== 4. HAND: add one Flare7K++ flare per photo and approve each one in the review app"
done_ data/flare-reviewed/input || python3 scripts/augment_flares.py --input_dirs $R/photos \
    --flare_root data/Flare7Kpp --output_dir data/flare-reviewed

echo "== 5. flared photos into the same frame, with the fixed 11-photo validation split"
done_ $R/pairs || python3 $P/lucid_frame.py data/flare-reviewed/input $R/pairs --subdir input \
    --val_keys $P/val_keys.txt

echo "== 6. targets: LUCID output with only the repaired sign pasted in (check $R/targets/review.jpg)"
done_ $R/targets || python3 $P/prepare_targets.py --pairs $R/pairs --lucid_dir $R/lucid/restored \
    --edited_dir $R/edited --out $R/targets

echo "== 7. five extra flare versions of each training photo (the run 2 training set)"
done_ $R/variants || python3 scripts/make_flare_variants.py --raw_dir $R/photos --base $R/targets \
    --flare_root data/Flare7Kpp --out $R/variants
