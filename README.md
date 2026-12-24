# Lens Flare Removal for Nighttime Street Sign Readability

This project studies how to remove lens flare from nighttime photographs while preserving the text, numbers, and symbols on street signs. A sharper image still counts as a failed restoration if it changes a speed limit.

**Chinmay Arvind and Prashant Rao** · CSCI 5561

[Demo](notebooks/demo.ipynb) · [Data preparation](data_pipeline/README.md) · [Evaluation guide](docs/evaluation.md)

## Models

![System architecture: frozen LUCID with the trainable ControlNet branch](docs/figures/system_architecture.png)

We keep [LUCID](https://github.com/frakenation/LUCID) frozen and train a [ControlNet](https://arxiv.org/abs/2302.05543) branch copied from the encoder and middle block of LUCID’s SD-Turbo denoising U-Net. Zero-initialized 1×1 convolutions feed the branch’s outputs into the frozen U-Net. Training combines full-image MSE and LPIPS with extra weight on errors inside sign regions.

| Model | Training data and guidance | Released checkpoint | Step |
|---|---|---|---:|
| Base LUCID | Pretrained restoration baseline | Base weights only | — |
| Run 2 | 276 pairs from 46 night photos, each with six flare variants | `run2.pt` | 500 |
| Run 4 | Synthetic nighttime scenes from the Mapillary Traffic Sign Dataset and Argoverse 2 | `run4.pt` | 1,000 |
| Geo | Argoverse 2 scenes with 256-dimensional [OSMGraphCLIP](https://github.com/d-michail/osmgraphclip) location embeddings | `geo.pt` | 1,000 |
| Run 5 | Run 4 data with a sign mask as a fourth input channel and an extra loss on sign edges | `run5.pt` | 3,000 |

Geo encodes the camera’s GPS coordinates with a frozen location encoder. A learned projection conditions the ControlNet branch. Geo and Run 4 use different training sets, so their scores alone cannot isolate the effect of location. The [location test](scripts/location_test.py) measures how predictions change when the same model receives different coordinates.

## Run the benchmark

Run the [evaluation script](scripts/final_evaluation.sh) from the repository root on Linux with Python 3, pip, Git, curl, and an NVIDIA GPU. The script checks for at least 11,000 MiB of GPU memory. The project used a 40 GB A100.

```bash
bash scripts/final_evaluation.sh
```

The script sets up separate Python environments, downloads and verifies the weights, and runs all five models at 512×512 in FP32. Seed 42 supplies the main scores. Seeds 43 and 44 provide additional predictions for measuring variation. Open `runs/final-eval/report/tables.txt` for the tables or `runs/final-eval/report/report.md` for paired comparisons against base LUCID.

The [evaluation bundle](test_data/eval56_v2.zip) contains 56 photographs from Minneapolis and Phoenix. **Only 10 photos were unseen by all five models.** Run 2 trained on augmented versions of the other 46. Use the `unseen_by_all_models` split to compare generalization across all five models.

The reference images combine LUCID outputs with repaired sign regions. The bundle includes 47 nonempty sign masks. Flare masks estimate glare from brightness differences between inputs and references.

The [evaluator](evaluate_restoration.py) reports PSNR, SSIM, LPIPS, sign-region PSNR, PSNRflare, MUSIQ, NIQE, and BRISQUE. To measure character error rate and exact sign-text matches, supply [verified transcripts and sign boxes](docs/evaluation.md). The bundle omits these annotations, so the default benchmark skips text scoring.

## Restore images

For standalone inference, the following example uses Python 3.11 on Linux with CUDA 12.4. Run it from the repository root. The download script places base weights in `code/LUCID/checkpoints/` and the four trained branches in `checkpoints/`.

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

The [data guide](data_pipeline/README.md) covers real-photo target preparation, synthetic nighttime rendering, and dataset downloads. The synthetic workflow places [Flare7K++](https://github.com/ykdai/Flare7K) patterns at detected light sources. The [manual augmentation guide](docs/flare_augmentation.md) covers flare color, placement, and review.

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
