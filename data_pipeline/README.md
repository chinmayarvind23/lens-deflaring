# Data pipelines

Two pipelines make the training and test data used in the report. Run everything from the repository root.
All data goes under `data/`, which Git ignores.

There are two Python environments (both Python 3.12):

| Environment | For | Set up |
|---|---|---|
| training (`.venv`) | training, inference, evaluation and the real-photo pipeline | `pip install -r requirements-controlnet.txt openai` with a CUDA build of torch (the repository README) |
| data (`.venv-data`) | the synthetic pipeline, CPU only | `bash data_pipeline/setup_env.sh` (`run_synthetic.sh` runs it if needed) |

The data environment pins the exact versions the report's synthetic sets were built with, including torch 2.15.0
and torchvision 0.29.2 (CPU), transformers 5.27.0 and numpy 2.5.5. It is kept separate because OWLv2 finds
slightly different lights under other versions, and the rendered images change with them.

## Fetch the inputs

| Script | What it gets | Where |
|---|---|---|
| `fetch/fetch_flare7k.sh` | Flare7K++ compound flare patterns (about 4 GB) | `data/Flare7Kpp/` |
| `fetch/fetch_day2night.sh` | SamsungLabs/day-to-night at commit `797ca95` (relighting code and night illuminants) | `data/day-to-night/` |
| `fetch/fetch_mtsd.sh` | MTSD v2 annotations, the sign list and the index of the remote image zips | `data/mtsd/` |
| `fetch/fetch_lucid.sh` | LUCID's code at commit `5213434` (the submodule in a git checkout, cloned otherwise) | `code/LUCID/` |
| `fetch/fetch_weights.sh base` | LUCID's code, then the SD-Turbo and LUCID weights | `code/LUCID/checkpoints/` |
| `fetch/fetch_weights.sh ours` | Our four ControlNet branches (runs 2, 4, Geo and 5), checksums verified | `checkpoints/` |
| `fetch/fetch_geo_trainset.sh` | The exact Geo training set (`data_v4_geo`, 1,185 + 72 pairs, 766 MB), checksum verified | `data/data_v4_geo/` |
| `fetch/fetch_osmgraphclip.sh` | OSMGraphCLIP at commit `7c28143` (location vectors for the Geo run) | `data/osmgraphclip/` |

MTSD needs a free Mapillary account. Copy the download links from the
[MTSD page](https://www.mapillary.com/dataset/trafficsign), one per line in page order, into `data/mtsd/urls.txt`
before running `fetch_mtsd.sh`. The links are signed and expire after a few weeks, so keep that file private.
Only the 121 MB annotations zip is downloaded. Later, each image is read on its own from the remote zips.

Argoverse 2 needs no account. Its files are on a public S3 bucket and are fetched during `run_synthetic.sh`.

## Synthetic pairs (runs 4, Geo and 5)

![Synthetic data pipeline](figures/pipeline_synthetic.png)

```bash
bash data_pipeline/run_synthetic.sh            # all steps
bash data_pipeline/run_synthetic.sh render     # start again from one step
```

| Step | What it does |
|---|---|
| `scan` | Goes through all 850 Argoverse 2 train and val logs. It projects the annotated signs into the front camera and keeps the ones that face the car. |
| `collect-mtsd` | Takes MTSD photos with US sign designs. Each one becomes a 512x512 daytime crop around the largest sign, about 6x the sign size. |
| `collect-av2` | Makes the same crop from Argoverse frames, together with the sign's latitude and longitude. |
| `lights` | Uses OWLv2 to find street lamps, headlights, tail lights and traffic lights. |
| `verify` | Argoverse only: drops signs that cars, poles or people hide. |
| `render` | Day-to-night relighting with the lamps lit and the sign kept readable. This is the target. A GrabCut mask covers the sign plate. A Flare7K++ flare goes on a lit light, never on the sign: at most 1% of pixels newly blown out and 20% visibly brightened. This is the input. |
| `variants` | Adds three flare versions of each training scene, each on a different light. |
| `finalize` | Writes `data/synthetic/train/{input,output,mask}`, `val/`, `locations.csv` (Argoverse rows only), `manifest.json` and `samples.jpg`. |
| `geo` | The Argoverse-only subset for the Geo run (every key in `locations.csv`, hard links): `data/synthetic_geo/train/`. |

Train/val follows each source's own split, so no physical sign is in both. Each step resumes where it stopped.

**How close a rebuild is to the report's data.** We checked this on 10 scenes run through every step. Every
step up to `verify` matches the original records exactly: the daytime crops, the scene list, the OWLv2 lights
and the visibility scores. `variants` and the flare choices also match. The one difference is the GrabCut sign
mask in `render`. OpenCV seeds GrabCut from a per-process random state. The original build ran 14 worker
processes and never reset that state, so a mask depended on how many jobs its worker had already done, and
that cannot be recovered. `render` now resets the state for every job, so a rebuild comes out the same with any
number of workers. It also matches the original wherever the mask does not depend on that state. In our check,
39 of the 42 Geo images were byte-identical to the training zip. Runs 4 and 5 used the full `data_v4` set,
which was only kept on the rented GPU, so a rebuild is the closest copy available. For the Geo run, use the
exact zip from `fetch_geo_trainset.sh`.

Code: `synthetic/mtsd.py`, `argoverse.py`, `lights.py`, `day2night.py`, `flares.py` and `build.py`.
The flare code is shared with `scripts/augment_flares.py` and `scripts/make_flare_variants.py`.

## Real-photo pairs (run 2 and the test set)

![Real-photo data pipeline](figures/pipeline_real.png)

Put the original night photos in `data/real/photos/`. Ours are 52 from Minneapolis and 9 from Phoenix. Then run:

```bash
export OPENAI_API_KEY=...
bash data_pipeline/run_real.sh
```

1. `real/lucid_frame.py`: crops each photo to LUCID's frame (short side 512, centre 512x512 crop).
2. `infer_controlnet.py` without a checkpoint: plain LUCID output for every photo.
3. `real/annotate_app.py` (by hand): a local web page shows each original photo next to its LUCID output,
   with the square LUCID processed marked. Write what each sign really says; the notes are saved to
   `data/real/lucid/restored/sign_notes.txt`.
   Then `real/restore_sign.py` (by hand): give it each photo's notes. One paid OpenAI image edit is sent for
   each photo you confirm. You accept, redo or skip each result.
4. `scripts/augment_flares.py` (by hand): adds one Flare7K++ flare per photo, coloured like the light it sits on.
   You approve each one in a local review app (see `docs/flare_augmentation.md`).
5. `real/lucid_frame.py`: puts the flared photos in the same frame. The 11 photos in `real/val_keys.txt` go to `val/`.
6. `real/prepare_targets.py`: the target is the LUCID output with only the repaired sign pasted in. It aligns
   the edit to the LUCID output (ECC), finds the sign from the difference, and pastes only the sign face.
   Edits that cannot be aligned are dropped (5 of ours). Check `data/real/targets/review.jpg`.
7. `scripts/make_flare_variants.py`: five more flare versions of each training photo. This is the run 2
   training set, 276 pairs.

Steps whose output already exists are skipped. To redo one, delete its folder.

The test bundle for the final evaluation comes from the targets, the sign masks and the location vectors:
`scripts/prepare_eval_bundle.py` (see its docstring) and `scripts/prepare_geo_embeddings.py`. The bundle the
report used is in the repository: `test_data/eval56_v2.zip`.

## Training

```bash
bash data_pipeline/fetch/fetch_weights.sh base
bash scripts/train_run.sh run2|run4|geo|run5 [dataset]      # -> runs/<run>/
```

Each run uses the settings stored in its released checkpoint: learning rate 1e-5, batch 1 with 4 accumulation
steps, bf16, gradient checkpointing, sign-loss weight 5 and seed 42. Run 5 also has the sign-edge loss and mask
hint. The default datasets are `data/real/variants` (run 2), `data/synthetic/train` (runs 4 and 5) and the
exact `data/data_v4_geo/train` (Geo, downloaded if missing). For Geo the script also fetches OSMGraphCLIP and
makes the 256-d location vectors.

## Evaluation and the report's tables

```bash
bash data_pipeline/fetch/fetch_weights.sh all
bash scripts/final_evaluation.sh                             # -> runs/final-eval/
```

This runs base LUCID and the four branches on the 56 test photos (seed 42). It then scores them and writes the
tables (`scripts/report_tables.py`) and the brightness check (`scripts/brightness_check.py`).
`scripts/location_test.py` runs the location test from the report: one fixed Miami vector for every photo, and
swapped vectors on the Argoverse validation scenes.
