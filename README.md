# Lens Flare Removal for Nighttime Street Sign Readability

A model can clean up the glare around a speed limit sign and still change a 35 to a 55. We wanted to see how much of the flare we could remove while keeping the text, numbers, and symbols on the sign intact.

We compared [LUCID](https://github.com/frakenation/LUCID) against four ControlNet variants on 56 nighttime photos from Minneapolis and Phoenix. We measured restoration quality across the full image and separately on the signs, where a few pixels can change what a driver reads.

**Chinmay Arvind and Prashant Rao** · CSCI 5561

[Demo](notebooks/demo.ipynb) · [Data preparation](data_pipeline/README.md) · [Evaluation guide](docs/evaluation.md)

## Models

![System architecture: frozen LUCID with the trainable ControlNet branch](docs/figures/system_architecture.png)

We froze LUCID and trained a [ControlNet](https://arxiv.org/abs/2302.05543) branch initialized from the encoder and middle block of its SD-Turbo U-Net. Zero-initialized 1×1 convolutions let us start with LUCID’s original predictions and learn corrections during training.

A street sign takes up a small fraction of the frame. To give errors on the sign more weight, we added a sign-region loss alongside full-image MSE and LPIPS. Run 5 also feeds the sign mask directly into the model and penalizes errors along sign edges.

| Model | Training data and guidance | Released checkpoint | Step |
|---|---|---|---:|
| Base LUCID | Pretrained restoration baseline | Base weights only | — |
| Run 2 | 276 pairs from 46 night photos, each with six flare variants | `run2.pt` | 500 |
| Run 4 | Synthetic nighttime scenes from the Mapillary Traffic Sign Dataset and Argoverse 2 | `run4.pt` | 1,000 |
| Geo | Argoverse 2 scenes with 256-dimensional [OSMGraphCLIP](https://github.com/d-michail/osmgraphclip) location embeddings | `geo.pt` | 1,000 |
| Run 5 | Run 4 data with a sign mask as a fourth input channel and an extra loss on sign edges | `run5.pt` | 3,000 |

**Does location help?** Geo uses a frozen encoder to turn GPS coordinates into a 256-dimensional vector, then learns a projection into ControlNet. Run 4 and Geo trained on different data, so comparing their scores mixes two effects. The [location test](scripts/location_test.py) holds the image and model fixed and changes only the coordinates to see how much the prediction moves.

## Run the benchmark

From the repo root, run the [evaluation script](scripts/final_evaluation.sh) on Linux with Python 3, pip, Git, curl, and an NVIDIA GPU. The script checks for at least 11,000 MiB of GPU memory. We used a 40 GB A100.

```bash
bash scripts/final_evaluation.sh
```

The script creates separate model and evaluation environments, verifies the downloaded weights, and runs all five models at 512×512 in FP32. It scores seed 42 and uses seeds 43 and 44 to measure how much the output varies across runs.

Open `runs/final-eval/report/tables.txt` for the scores and `runs/final-eval/report/report.md` for paired comparisons against LUCID.

### How to read the results

**Use the 10 held-out photos to compare all five models.** Run 2 trained on augmented versions of 46 of the 56 photos in the [evaluation bundle](test_data/eval56_v2.zip). The `unseen_by_all_models` split contains the remaining 10.

We used LUCID outputs with repaired sign regions as references. The bundle includes 47 nonempty sign masks. We estimated flare masks from brightness differences between each input and its reference.

| What we check | How we measure it |
|---|---|
| How closely the restoration matches the reference | PSNR, SSIM, LPIPS |
| Where the model makes errors | Sign-region PSNR and PSNRflare |
| Image quality without a reference | MUSIQ, NIQE, BRISQUE |
| Whether the sign still says the same thing | Character error rate and exact text match, when annotated |

**The default benchmark skips text scoring.** Sign-region PSNR measures pixel differences. It can’t tell you whether the speed limit is correct. To score the text, give the [evaluator](evaluate_restoration.py) [verified transcripts and sign boxes](docs/evaluation.md) and use OCR or supply predicted text.

## Restore images

For a side-by-side comparison on your own photos, set up Python 3.11 on Linux with CUDA 12.4. Run these commands from the repo root. The weights go into `code/LUCID/checkpoints/` for LUCID and `checkpoints/` for the four trained branches.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-controlnet.txt
bash data_pipeline/fetch/fetch_weights.sh all
```

Place photographs in `data/input/` to compare Run 2 with base LUCID.

```bash
python infer_controlnet.py --input_dir data/input --output_dir runs/preview \
  --controlnet_checkpoint checkpoints/run2.pt --mixed_precision fp16 --save_baseline
```

The script saves predictions in `runs/preview/restored/` and baseline images in `runs/preview/baseline/`. It processes each image at 512×512 by default and resizes the output to the original dimensions. Omit `--controlnet_checkpoint` and `--save_baseline` to run base LUCID alone.

- **Geo** requires `--geo_embedding_dim 256 --geo_embeddings_dir PATH`. Generate one vector per image with [prepare_geo_embeddings.py](scripts/prepare_geo_embeddings.py).
- **Run 5** requires `--mask_hint --mask_dir PATH`. Images without a matching mask receive an empty mask.

The [demo notebook](notebooks/demo.ipynb) displays the input, base LUCID, Run 2, Run 4, and reference side by side. In the first code cell, point `CHECKPOINTS` to `checkpoints/run2.pt` and `checkpoints/run4.pt`. Set `DATA_ROOT` to a folder containing `input/`, `output/`, `val/input/`, and `val/output/`. Choose `IMAGE_NAME` or set it to `None` for the first pair, then select **Run All**.

## Fine-tune

We prepared two kinds of training pairs. For real photos, we repaired the sign regions in the restoration targets. For synthetic scenes, we rendered nighttime views and placed [Flare7K++](https://github.com/ykdai/Flare7K) patterns at detected light sources. The [data guide](data_pipeline/README.md) covers downloads and preparation. The [augmentation guide](docs/flare_augmentation.md) explains how to adjust flare color and placement.

With the model environment active and base weights installed, choose a preset in [train_run.sh](scripts/train_run.sh). The Geo preset fetches the original 1,185 training and 72 validation pairs and prepares location embeddings automatically. The training runs used GPUs with 40–48 GB of memory.

```bash
bash scripts/train_run.sh geo
```

Use `run2`, `run4`, or `run5` in place of `geo` after preparing the corresponding dataset. Run 2 trains for 1,000 steps and the benchmark uses its step-500 checkpoint. Rebuilding the Run 4 and Run 5 datasets can produce small differences in sign masks.

For custom training, use [train_controlnet.py](train_controlnet.py) or a notebook below. The notebooks pair images in `input/` and `output/` by relative path without the extension. Supply optional sign masks in `mask/`. Geographic notebooks accept EXIF GPS or a `locations.csv` with columns `key,latitude,longitude`.

| Training environment | Standard ControlNet | Geographic guidance |
|---|---|---|
| Google Colab | [Standard Colab](notebooks/LUCID_ControlNet_Colab.ipynb) | [Geographic Colab](notebooks/LUCID_ControlNet_Geographic_Colab.ipynb) |
| Jupyter on a GPU machine | [Standard GPU](notebooks/LUCID_ControlNet_GPU.ipynb) | [Geographic GPU](notebooks/LUCID_ControlNet_Geographic_GPU.ipynb) |
