#!/bin/bash
# Final evaluation: run base LUCID, run 2, run 4, the geographic run and run 5 on the 61 real photos,
# score every output with evaluate_restoration.py, aggregate, and pack the results for download.
#
# On a fresh GPU server, from the repository root:
#   1. The five Drive links below must stay shared as "Anyone with the link".
#   2. nohup bash scripts/final_evaluation.sh > final_evaluation.log 2>&1 &
#      tail -f final_evaluation.log
# The script is resumable: rerunning it skips finished downloads, model outputs and evaluations.
# Results: $WORK/final-eval-results.tar (reports, tables, figures, main-seed images, provenance).
set -euo pipefail

# ---------------- Drive links (fill in) ----------------
BUNDLE_URL="https://drive.google.com/file/d/1P5tOp8H5icdXdRhHBJzPBz08GFkzKQM8/view?usp=drive_link"   # eval61.zip            (photos, targets, sign + flare masks, location vectors, splits)
RUN2_URL="https://drive.google.com/file/d/11V8MyAx2xghnS3B42MHtdV32wrIWxR_z/view?usp=sharing"     # run 2, step 500       (signs-20261208-015213-138975, data_v3)
RUN4_URL="https://drive.google.com/file/d/1WMPeRVuNPSflwzbSZGYlFjlFvjF6ui1m/view?usp=sharing"     # run 4, step 1000      (signs-20261209-012918-382229, data_v4)
GEO_URL="https://drive.google.com/file/d/1_DBBBsWEYdoFuoHTs0OvxxduvdF50MvJ/view?usp=sharing"      # geographic, step 1000 (signs-geographic-20261209-034809-385995, data_v4_geo)
RUN5_URL="https://drive.google.com/file/d/12eHpMFuua4PeI65EuzJ70qp5Bq0RzUL8/view?usp=sharing"     # run 5, step 3000      (signs-v4-edge-mask-20261210-205352-017667, edge loss + mask hint)
# -------------------------------------------------------
SEEDS="42 43 44"            # first seed = main output; all seeds give the dispersion statistics
PRECISION="no"              # full fp32 inference for the final numbers
NR_METRICS="musiq niqe brisque"
WORK="${WORK:-/workspace/final-eval}"

# Expected files (sha256 of the copies on the laptop; the geographic checkpoint is checked by its metadata)
BUNDLE_SHA=5ddd806ab361cabef03a67734aea6f9c326168a453a9654413364336e6d37b76
RUN2_SHA=9c835667e2a876b601607f6e6329cedb7f2de44e463fec20ef47b377c3d27a14
RUN4_SHA=421afb21f74e7cac119d77582b1fca47db3c7f5a0b517be66cf3378161f0d78d
RUN5_SHA=1cab24d43b66dac54ccd9d93e203e6e5fe14d66d4f8dd2ef2cba2351571ef5b2

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
MODEL_ENV="$REPO/.lucid-work/python311"
EVAL_ENV="$REPO/.lucid-work/eval311"
MODEL_PY="$MODEL_ENV/bin/python"
EVAL_PY="$EVAL_ENV/bin/python"
mkdir -p "$WORK"/{checkpoints,outputs,eval,report}
step() { echo; echo "=== $(date -u +%H:%M:%S) $* ==="; }

for name in BUNDLE_URL RUN2_URL RUN4_URL GEO_URL RUN5_URL; do
    [ -n "${!name}" ] || { echo "Fill in $name at the top of $0"; exit 1; }
done

step "Repository and LUCID submodule"
git log --oneline -1
git submodule update --init --recursive

step "Python environments (uv; model env as in the GPU notebook, separate evaluation env)"
python3 -m pip install --quiet uv gdown==5.2.0
UV=(python3 -m uv)
"${UV[@]}" python install 3.11
if [ ! -x "$MODEL_PY" ] || ! "$MODEL_PY" -c "import torch, diffusers" 2>/dev/null; then
    rm -rf "$MODEL_ENV"
    "${UV[@]}" venv --python 3.11 "$MODEL_ENV"
    "${UV[@]}" pip install --python "$MODEL_PY" torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
    "${UV[@]}" pip install --python "$MODEL_PY" -r requirements-controlnet.txt
fi
if [ ! -x "$EVAL_PY" ] || ! "$EVAL_PY" -c "import pyiqa, lpips, torch" 2>/dev/null; then
    rm -rf "$EVAL_ENV"
    "${UV[@]}" venv --python 3.11 "$EVAL_ENV"
    "${UV[@]}" pip install --python "$EVAL_PY" torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
    "${UV[@]}" pip install --python "$EVAL_PY" -r requirements-evaluation.txt
fi
"${UV[@]}" pip freeze --python "$MODEL_PY" > "$WORK/report/environment-model.txt"
"${UV[@]}" pip freeze --python "$EVAL_PY" > "$WORK/report/environment-eval.txt"

fetch() {  # fetch URL DEST [SHA256]
    local url="$1" dest="$2" sha="${3:-}"
    if [ ! -s "$dest" ]; then
        python3 -m gdown --fuzzy "$url" -O "$dest.part" || \
            curl -L -o "$dest.part" "https://drive.usercontent.google.com/download?id=$(python3 -c "import re,sys; m=re.search(r'[-\w]{25,}', sys.argv[1]); print(m.group(0) if m else sys.argv[1])" "$url")&export=download&confirm=t"
        mv "$dest.part" "$dest"
    fi
    if [ -n "$sha" ]; then echo "$sha  $dest" | sha256sum -c; fi
}

step "Downloads"
fetch "$BUNDLE_URL" "$WORK/eval61.zip" "$BUNDLE_SHA"
[ -d "$WORK/eval61" ] || (cd "$WORK" && python3 -c "import zipfile; zipfile.ZipFile('eval61.zip').extractall('.')")
fetch "$RUN2_URL" "$WORK/checkpoints/run2.pt" "$RUN2_SHA"
fetch "$RUN4_URL" "$WORK/checkpoints/run4.pt" "$RUN4_SHA"
fetch "$GEO_URL"  "$WORK/checkpoints/geo.pt"
fetch "$RUN5_URL" "$WORK/checkpoints/run5.pt" "$RUN5_SHA"
BUNDLE="$WORK/eval61"
echo "Photos: $(ls "$BUNDLE/input" | wc -l)"

step "LUCID and SD-Turbo weights"
# Same pinned revisions as the GPU notebook used for training.
"$MODEL_PY" scripts/download_checkpoints.py --output_dir code/LUCID/checkpoints \
    --sd_revision b261bac6fd2cf515557d5d0707481eafa0485ec2 --lucid_revision 7f6e930c46a6cae252a092a7d2245af17616b6f7
cp code/LUCID/checkpoints/download_manifest.json "$WORK/report/weights_manifest.json"

step "Check each checkpoint is the expected run"
"$MODEL_PY" - "$WORK" <<'EOF' | tee "$WORK/report/checkpoints.json"
import json, sys, torch
from pathlib import Path
work = Path(sys.argv[1])
expected = {
    "run2": ("signs-20261208-015213-138975", 500, 0, False),
    "run4": ("signs-20261209-012918-382229", 1000, 0, False),
    "geo": ("signs-geographic-20261209-034809-385995", 1000, 256, False),
    "run5": ("signs-v4-edge-mask-20261210-205352-017667", 3000, 0, True),
}
report = {}
for name, (run, step, geo_dim, mask_hint) in expected.items():
    state = torch.load(work / "checkpoints" / f"{name}.pt", map_location="cpu", weights_only=True)
    metadata, config = state.get("metadata", {}), state["model_config"]
    found = {"output_dir": metadata.get("args", {}).get("output_dir"), "step": metadata.get("step"),
             "geo_embedding_dim": config.get("geo_embedding_dim", 0), "mask_hint": config.get("mask_hint", False)}
    problems = []
    if run not in str(found["output_dir"]): problems.append(f"run {found['output_dir']} is not {run}")
    if found["step"] != step: problems.append(f"step {found['step']} is not {step}")
    if found["geo_embedding_dim"] != geo_dim: problems.append("geo_embedding_dim differs")
    if found["mask_hint"] != mask_hint: problems.append("mask_hint differs")
    if problems:
        sys.exit(f"{name}: wrong checkpoint: {'; '.join(problems)}")
    report[name] = {"expected_run": run, **found}
print(json.dumps(report, indent=1))
EOF

step "Inference: 5 models x seeds ($SEEDS), $PRECISION precision, 512 px"
infer() {  # infer MODEL SEED [extra args]
    local model="$1" seed="$2"; shift 2
    local out="$WORK/outputs/$model/seed$seed"
    if [ "$(ls "$out/restored" 2>/dev/null | wc -l)" -eq "$(ls "$BUNDLE/input" | wc -l)" ]; then
        echo "$model seed $seed: done already"; return
    fi
    rm -rf "$out"
    "$MODEL_PY" infer_controlnet.py --input_dir "$BUNDLE/input" --output_dir "$out" --device cuda \
        --mixed_precision "$PRECISION" --resolution 512 --seed "$seed" --local_files_only "$@" \
        > "$WORK/outputs/$model-seed$seed.log" 2>&1 || { tail -20 "$WORK/outputs/$model-seed$seed.log"; exit 1; }
    echo "$model seed $seed: $(ls "$out/restored" | wc -l) images"
}
for seed in $SEEDS; do
    infer base "$seed"
    infer run2 "$seed" --controlnet_checkpoint "$WORK/checkpoints/run2.pt"
    infer run4 "$seed" --controlnet_checkpoint "$WORK/checkpoints/run4.pt"
    infer geo  "$seed" --controlnet_checkpoint "$WORK/checkpoints/geo.pt" \
        --geo_embedding_dim 256 --geo_embeddings_dir "$BUNDLE/geo"
    infer run5 "$seed" --controlnet_checkpoint "$WORK/checkpoints/run5.pt" \
        --mask_hint --mask_dir "$BUNDLE/sign_mask"
done

step "Evaluation (evaluate_restoration.py)"
TEXT_ARGS=()
if [ -f "$BUNDLE/annotations.json" ]; then
    command -v tesseract >/dev/null || (apt-get update -qq && apt-get install -y -qq tesseract-ocr)
    TEXT_ARGS=(--annotations "$BUNDLE/annotations.json" --ocr tesseract --text_normalization normalized)
    echo "Sign text: OCR against $BUNDLE/annotations.json"
else
    echo "Sign text: no annotations.json in the bundle, so CER/exact match are skipped"
fi
read -r -a SEED_LIST <<< "$SEEDS"
evaluate() {  # evaluate NAME GENERATED_DIR [extra args]
    local name="$1" generated="$2"; shift 2
    if [ -f "$WORK/eval/$name/completion.json" ]; then echo "$name: evaluated already"; return; fi
    rm -rf "$WORK/eval/$name"
    "$EVAL_PY" evaluate_restoration.py --ground_truth "$BUNDLE/target" --generated "$generated" \
        --input "$BUNDLE/input" --sign_mask "$BUNDLE/sign_mask" --flare_mask "$BUNDLE/flare_mask" \
        --nr_metrics $NR_METRICS --device cuda ${TEXT_ARGS[@]+"${TEXT_ARGS[@]}"} "$@" \
        --output_dir "$WORK/eval/$name" > "$WORK/eval/$name.log" 2>&1 || { tail -20 "$WORK/eval/$name.log"; exit 1; }
    echo "$name: $(python3 -c "import json,sys; s=json.load(open(sys.argv[1]))['metrics']; print(', '.join(f'{k} {v[\"mean\"]:.4f}' if isinstance(v['mean'], float) else f'{k} {v[\"mean\"]}' for k,v in s.items() if v['mean'] is not None and k in ('psnr','ssim','lpips_vgg','psnr_sign','musiq')))" "$WORK/eval/$name/summary.json")"
}
evaluate input "$BUNDLE/input"      # no restoration, as a lower reference
evaluate target "$BUNDLE/target"    # the targets themselves: their no-reference quality is the ceiling
for model in base run2 run4 geo run5; do
    extra=()
    for seed in "${SEED_LIST[@]:1}"; do extra+=("$WORK/outputs/$model/seed$seed/restored"); done
    evaluate "$model" "$WORK/outputs/$model/seed${SEED_LIST[0]}/restored" --ensemble "${extra[@]}" --save_flare_layers
done

step "Aggregate"
"$EVAL_PY" scripts/aggregate_evaluation.py --eval_dir "$WORK/eval" --models input base run2 run4 geo run5 target \
    --reference base --bundle "$BUNDLE" --outputs "$WORK/outputs" --seed_dir "seed${SEED_LIST[0]}" --out "$WORK/report"
cp "$BUNDLE/splits.json" "$BUNDLE/manifest.json" "$WORK/report/"
git rev-parse HEAD > "$WORK/report/repository_revision.txt"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader > "$WORK/report/gpu.txt"

step "Pack"
cd "$WORK"
# Signed residual .npy arrays are large; the PNG flare layers are kept.
tar cf final-eval-results.tar --exclude='*.npy' report eval outputs/*-seed*.log outputs/*/seed${SEED_LIST[0]}
tar cf final-eval-all-seeds.tar outputs
ls -la final-eval-results.tar final-eval-all-seeds.tar
echo "ALL_DONE"
