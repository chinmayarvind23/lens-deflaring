# Lens Flare Removal for Nighttime Street Sign Readability

This repository contains code for nighttime street-sign restoration using LUCID, ControlNet fine-tuning, and learned geographic guidance. The objective is to remove lens flare while preserving sign text, numbers, and symbols.

**Chinmay Arvind and Prashant Rao** · CSCI 5561

## Method

![System architecture: frozen LUCID with the trainable ControlNet branch](docs/figures/system_architecture.png)

This project extends [LUCID](https://github.com/frakenation/LUCID) with a trainable ControlNet branch:

- **Frozen backbone:** LUCID's flare-disentanglement network, VAE, text encoder, and original denoising U-Net.
- **ControlNet:** A copy of the denoising U-Net's encoder and middle block, connected to the frozen model through zero-initialized 1×1 convolutions.
- **Geographic guidance:** A frozen [OSMGraphCLIP](https://github.com/d-michail/osmgraphclip) coordinate encoder produces a 256-dimensional location embedding. A learned projection conditions the trainable ControlNet branch.

Training uses paired input and target images with MSE and LPIPS losses, plus optional sign-region supervision. Standard and geographic variants use the same restoration backbone.

## Google Colab

| Variant | Notebook |
|---|---|
| ControlNet fine-tuning | [Standard notebook](notebooks/LUCID_ControlNet_Colab.ipynb) |
| ControlNet with geographic guidance | [Geographic notebook](notebooks/LUCID_ControlNet_Geographic_Colab.ipynb) |

1. Open a notebook in Colab and select a GPU runtime.
2. Set the dataset path and input/target folder names in the configuration cell.
3. For geographic training, supply input-image GPS metadata or a `locations.csv`.
4. Select **Run all** and authorize Google Drive access when prompted.

The notebooks clone the repositories, install dependencies, download pretrained weights, prepare data, and fine-tune at **512×512** by default.

Checkpoints, logs, and previews are saved in timestamped folders under `MyDrive/lucid-controlnet-runs/` or `MyDrive/lucid-geographic-runs/`. The final cell also exports `MyDrive/lucid/artifacts/artifacts.zip`; subsequent exports replace this ZIP.

## Data

Provide aligned input and target images in separate folders. Pairs match by relative path without the extension.

```text
data/
  train/
    input/scene_001.jpg
    gt/scene_001.png
    mask/scene_001.png       # optional sign mask
    locations.csv           # geographic variant
  val/
    input/scene_101.jpg
    gt/scene_101.png
    locations.csv
```

For Colab, configure the target folder name if it differs from the default `output/`. Geographic CSVs use the following format, with actual capture coordinates:

```csv
key,latitude,longitude
scene_001,44.9778,-93.2650
```

Keep images of the same physical sign or location in the same dataset split, including augmented copies. Local datasets, pretrained weights, and training artifacts are excluded from Git.

## Local setup

From the project root on Windows with Python 3.11:

```powershell
git submodule update --init --recursive
py -3.11 -m venv .venv
.venv/Scripts/python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
.venv/Scripts/python.exe -m pip install -r requirements-controlnet.txt
.venv/Scripts/python.exe scripts/download_checkpoints.py
```

On Linux, use `python3.11` and `.venv/bin/python`.

### Fine-tuning

```powershell
.venv/Scripts/python.exe train_controlnet.py --input_dir data/train/input --target_dir data/train/gt --val_dir data/val --output_dir runs/signs --resolution 512 --batch_size 1 --gradient_accumulation_steps 4 --learning_rate 5e-6 --mixed_precision fp16 --gradient_checkpointing --max_steps 1000
```

Omit `--val_dir` when validation pairs are unavailable. Add `--mask_dir data/train/mask --lambda_sign 5 --lambda_outside 1` for sign-region supervision. Geographic embedding preparation is included in the geographic notebook and available locally through [prepare_geo_embeddings.py](scripts/prepare_geo_embeddings.py).

Checkpoints store ControlNet weights and configuration; the pretrained base weights remain required. `--max_steps` counts optimizer updates. Loading a checkpoint for training starts a new optimizer.

### Inference

```powershell
.venv/Scripts/python.exe infer_controlnet.py --input_dir data/test/input --controlnet_checkpoint runs/signs/controlnet-001000.pt --output_dir runs/signs-test --mixed_precision fp16 --save_baseline
```

Outputs are written to `restored/` and, with `--save_baseline`, `baseline/`. Omit `--controlnet_checkpoint` to run base LUCID. Geographic checkpoints also require matching location embeddings. Inference processes images at the configured square resolution and resizes outputs to their original dimensions.

## Evaluation

```powershell
.venv/Scripts/python.exe evaluate_restoration.py --ground_truth data/test/gt --generated runs/signs-test/restored --output_dir runs/signs-evaluation
```

The evaluator supports PSNR, SSIM, LPIPS, masked PSNRflare, character error rate, exact sign-text matching, and optional MUSIQ, NIQE, and BRISQUE. Incorrect sign text or speed-limit values flag failure regardless of image-quality scores.

Additional inputs enable flare residual measurements, sign coverage, and repeated-prediction dispersion. These diagnostics do not provide calibrated restoration confidence. See the [evaluation guide](docs/evaluation.md) for dependencies, masks, annotations, metric conventions, and report formats.

## Synthetic flare augmentation

[augment_flares.py](scripts/augment_flares.py) applies Flare7K++ patterns with light-color matching and manual candidate review. See the [augmentation guide](docs/flare_augmentation.md) for generation and approval commands.

## Tests

```powershell
.venv/Scripts/python.exe -m pytest tests -q
```

## References

- [LUCID: Learning Unified Control for Image Deflaring and Exposure Mastery in Nighttime Photography](https://github.com/frakenation/LUCID)
- [ControlNet: Adding Conditional Control to Text-to-Image Diffusion Models](https://arxiv.org/abs/2302.05543)
- [OSMGraphCLIP: Learning Global Location Representations from OpenStreetMap Graphs](https://github.com/d-michail/osmgraphclip)
- [Flare7K / Flare7K++](https://github.com/ykdai/Flare7K)

Upstream models, code, and datasets retain their respective licenses.
