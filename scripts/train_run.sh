#!/usr/bin/env bash
# Train one of the report's ControlNet branches with the exact settings stored in its checkpoint.
#   run2  real-photo pairs (data/real/variants: 46 photos x 6 flares = 276 + 10 val); report uses step 500
#   run4  synthetic pairs (data/synthetic/train); step 1000
#   geo   Argoverse-only synthetic pairs with OSMGraphCLIP location vectors; step 1000. Default data: the exact
#         training zip (data/data_v4_geo/train, fetched by data_pipeline/fetch/fetch_geo_trainset.sh); pass
#         data/synthetic_geo/train to use a rebuild from data_pipeline/run_synthetic.sh instead
#   run5  synthetic pairs, sign-edge loss + mask hint (data/synthetic/train); step 3000
# Usage: bash scripts/train_run.sh RUN [data_root]     -> runs/RUN/ (checkpoints, logs, validation)
# Needs: data_pipeline/fetch/fetch_weights.sh base, the run's dataset (data_pipeline/README.md), a CUDA GPU.
# The rented GPUs had 40-48 GB. An 8 GB GPU runs out of memory in the first step.
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=${1:?usage: train_run.sh run2|run4|geo|run5 [data_root]}
PY=${PYTHON:-python3}
case "$RUN" in
    run2) SRC=${2:-data/real/variants};      STEPS=1000; CKPT=250; VAL=50;  EXTRA=() ;;
    run4) SRC=${2:-data/synthetic/train};    STEPS=1000; CKPT=250; VAL=50;  EXTRA=() ;;
    geo)  SRC=${2:-data/data_v4_geo/train};  STEPS=1000; CKPT=250; VAL=50; EXTRA=() ;;
    run5) SRC=${2:-data/synthetic/train};    STEPS=3000; CKPT=500; VAL=100; EXTRA=(--lambda_sign_edge 5.0 --mask_hint) ;;
    *) echo "unknown run $RUN"; exit 1 ;;
esac
OUT=runs/$RUN
STAGED=runs/$RUN-staged
if ls "$OUT"/controlnet-*.pt >/dev/null 2>&1; then echo "$OUT already has checkpoints; move it away to retrain"; exit 1; fi
mkdir -p "$OUT"
[ "$SRC" = data/data_v4_geo/train ] && [ ! -d "$SRC" ] && bash data_pipeline/fetch/fetch_geo_trainset.sh
[ -d "$SRC" ] || { echo "no dataset at $SRC (see data_pipeline/README.md)"; exit 1; }

# Same staging as the GPU notebook: validated RGB PNG copies, targets renamed gt/, val/ next to train/.
[ -d "$STAGED" ] || $PY scripts/colab_prepare_data.py --source "$SRC" --destination "$STAGED" \
    --allow_single_pair_rename --resize_matching_aspect

GEO=()
if [ "$RUN" = geo ]; then
    [ -d data/osmgraphclip/.git ] || bash data_pipeline/fetch/fetch_osmgraphclip.sh
    for split in train val; do
        csv="$SRC/locations.csv"; [ $split = val ] && csv="$SRC/val/locations.csv"
        [ -f "$STAGED/geo/$split/manifest.json" ] || $PY scripts/prepare_geo_embeddings.py \
            --input_dir "$STAGED/$split/input" --locations_csv "$csv" --output_dir "$STAGED/geo/$split" \
            --repo_dir data/osmgraphclip
    done
    GEO=(--geo_embedding_dim 256 --geo_embeddings_dir "$STAGED/geo/train" --val_geo_embeddings_dir "$STAGED/geo/val")
fi

$PY -u train_controlnet.py --input_dir "$STAGED/train/input" --target_dir "$STAGED/train/gt" \
    --mask_dir "$STAGED/train/mask" --val_dir "$STAGED/val" --output_dir "$OUT" --resolution 512 \
    --batch_size 1 --gradient_accumulation_steps 4 --learning_rate 1e-05 --mixed_precision bf16 \
    --gradient_checkpointing --max_steps "$STEPS" --checkpointing_steps "$CKPT" --validation_steps "$VAL" \
    --max_validation_images 4 --num_workers 0 --lambda_l2 1 --lambda_lpips 1 \
    --prompt "enhance this low-light image" --seed 42 --local_files_only \
    --lambda_sign 5.0 --lambda_outside 0.0 ${GEO[@]+"${GEO[@]}"} ${EXTRA[@]+"${EXTRA[@]}"} "${@:3}" 2>&1 | tee "$OUT/train-console.log"
