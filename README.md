# LANTERN

**Location-Aware Nighttime Text Enhancement and Restoration Network**

*Geographic guidance for faithful nighttime street-sign restoration.*

This repository contains code for LANTERN, a research framework for studying street-sign detail preservation during nighttime lens flare removal using LUCID, ControlNet fine-tuning, and learned geographic guidance.

**Chinmay Arvind and Prashant Rao** · CSCI 5561 course project

[Project proposal](docs/CSCI%205561%20Project%20Proposal.pdf) · [Research notes](docs/Ideation.pdf) · [Standard notebook](notebooks/LUCID_ControlNet_Colab.ipynb) · [Geographic notebook](notebooks/LUCID_ControlNet_Geographic_Colab.ipynb)

> **Research question:** Can geographic context help remove nighttime lens flare while preserving the correct text, numbers, and symbols on street signs?

The training and inference pipelines are implemented and have passed local execution checks. Comparative restoration quality, sign accuracy, and the benefit of geographic guidance remain to be evaluated.

## Motivation

Lens flare can obscure a speed limit, street name, or directional arrow. Restoration can make a scene look cleaner while changing the information on the sign. For this project, **a sharper sign with an incorrect letter, number, or symbol is a failed restoration**.

The [proposal](docs/CSCI%205561%20Project%20Proposal.pdf) investigates three questions:

1. **Geographic guidance:** Does a learned location embedding improve sign preservation compared with the same restoration model without that guidance?
2. **Exposure and readability:** How do exposure changes affect the readability and correctness of restored signs?
3. **Practical inference:** What are the inference-time and GPU-memory costs?

LANTERN extends pretrained LUCID with a trainable ControlNet branch and optional OSMGraphCLIP conditioning. Explicit map queries, exposure ablations, distillation, and edge deployment remain proposed extensions.

## Method

### Frozen restoration backbone

[LUCID](https://github.com/frakenation/LUCID) supplies the pretrained nighttime restoration pipeline, including flare disentanglement, SD-Turbo, and mixing-state attention. The original flare-disentanglement network, VAE, text encoder, and denoising U-Net remain frozen during fine-tuning.

The current wrapper uses positive restoration mode, timestep 199, and no classifier-free guidance. Exposure-control experiments are a separate part of the research plan.

### Trainable ControlNet branch

Following [ControlNet](https://arxiv.org/abs/2302.05543), the branch copies the **encoder/down blocks and middle block of LUCID's loaded SD-Turbo denoising U-Net**, preserving its trained adapters and two-state attention. The copied component is the denoising U-Net encoder, not the flare-separation network, VAE encoder, or decoder.

The input photograph supplies the control image. **Zero-initialized 1×1 convolutions** connect the new branch to the frozen U-Net through 12 skip residuals and one middle residual. Initially, these zero outputs preserve the frozen prediction for identical random draws. Fine-tuning updates the copied encoder and middle block, the control-image encoder, and the residual heads.

This is a full ControlNet encoder copy, with substantially greater memory requirements than a small standalone adapter.

### Learned geographic guidance

The geographic variant uses the frozen coordinate encoder from [OSMGraphCLIP](https://github.com/d-michail/osmgraphclip). Capture coordinates become a normalized **256-dimensional location embedding**. A trainable projection feeds this vector into the copied ControlNet encoder and middle block through their time-conditioning features.

Coordinates come from input-image EXIF GPS or a supplied CSV. The encoder was pretrained against OpenStreetMap graph context; this implementation encodes coordinates locally without live map queries. The embedding supplies learned context, not a verified transcript of the photographed sign.

```mermaid
flowchart LR
    P["Nighttime street-sign photograph"] --> B["Frozen LUCID restoration"]
    P --> C["Trainable ControlNet encoder and middle block"]
    G["Capture GPS coordinates"] --> E["Frozen OSMGraphCLIP coordinate encoder"]
    E --> A["Trainable geographic projection"]
    A --> C
    C -->|"Zero-initialized 1x1 residuals"| B
    B --> R["Restored photograph"]
    R --> L["Training loss"]
    T["Paired target image"] --> L
```

The non-geographic experiment omits the GPS, location encoder, and geographic projection. Targets supervise the loss; they are not inputs to either restoration branch.

## Experiments

The comparison follows the proposal and [research notes](docs/Ideation.pdf). **Implemented** means the execution path exists, not that a completed benchmark has established an improvement.

| Variant | What it tests | Status |
|---|---|---|
| Base LUCID | Pretrained restoration without adaptation | Implemented |
| Fine-tuned LUCID with ControlNet | Adaptation to paired street-sign images | Implemented; standard notebook |
| Fine-tuned + geographic embedding (LANTERN) | Learned geographic guidance | Implemented; geographic notebook |
| Base LUCID + map query | Explicit nearby-road information | Planned |
| Fine-tuned + map query | Explicit geographic guidance after adaptation | Planned |
| Fine-tuned + map query + embedding | Combined explicit and learned guidance | Planned |

Keep the data splits, resolution, restoration settings, and training budget consistent across fine-tuned variants. Split by **physical sign or location before augmentation**, keeping repeated views and synthetic variants together. Report exposure ablations and efficiency measurements separately from the geographic comparison.

## Run in Google Colab

| Experiment | Notebook |
|---|---|
| ControlNet fine-tuning without geographic guidance | [LUCID_ControlNet_Colab.ipynb](notebooks/LUCID_ControlNet_Colab.ipynb) |
| LANTERN with learned geographic guidance | [LUCID_ControlNet_Geographic_Colab.ipynb](notebooks/LUCID_ControlNet_Geographic_Colab.ipynb) |

1. Upload the notebook to Colab and select a GPU runtime. An A100 with High-RAM is preferable when available.
2. Set the data path and input/target folder names in the first cell. Defaults are `input/` and `output/` under `MyDrive/lucid/data/`; data may be a Drive folder, a ZIP on Drive, or an uploaded ZIP.
3. For the geographic notebook, provide input-image GPS metadata or a `locations.csv` alongside the paired folders.
4. Choose **Run all** and authorize the Google Drive mount when prompted.

The notebooks clone pinned project and upstream sources, install dependencies in an isolated Python 3.11 environment, download weights, prepare paired data, train at **512×512** by default, and reload the final checkpoint for comparisons. Required helpers are included; the geographic notebook also embeds its runtime source snapshot and prepares location vectors automatically.

Both notebooks have local command and helper validation. A hosted Colab training session has not been executed here. Check the selected runtime's GPU availability and memory capacity before a full run.

### Saved artifacts

Checkpoints, logs, plots, and comparison images are saved directly into timestamped Drive folders:

| Notebook | Default run directory |
|---|---|
| Standard | `/content/drive/MyDrive/lucid-controlnet-runs/signs-<timestamp>/` |
| Geographic | `/content/drive/MyDrive/lucid-geographic-runs/signs-geographic-<timestamp>/` |

Both final cells package the current run into `/content/artifacts.zip` and execute:

```python
!cp /content/artifacts.zip "/content/drive/MyDrive/lucid/artifacts/"
```

This saves **My Drive/lucid/artifacts/artifacts.zip**. Later exports replace that ZIP while preserving the timestamped run folders. The export supports ZIP64 and checks disk space and copy success.

## Data and supervision

The proposal planned approximately 50–70 paired photographs. The current local collection contains **65 real nighttime photographs**: 56 from Minneapolis and 9 from Phoenix. The existing Phoenix directory is spelled `data/Pheonix/`. These photographs already contain flare and do **not** supply paired clean ground truth. Local data, weights, and run artifacts are excluded from Git.

Fine-tuning requires separate, aligned input and target images. One supervision strategy is **manually corrected pseudo-ground truth**: restore the scene with base LUCID, then composite or inpaint an independently verified sign template into its sign region. Check the text, digits, symbols, perspective, and lighting. This is target preparation, not an automatic sign-correction feature of the trainer.

```text
data/
  train/
    input/scene_001.jpg
    gt/scene_001.png
    mask/scene_001.png       # optional sign-region mask
    control/scene_001.jpg    # optional; otherwise input is the control
    locations.csv           # geographic variant if EXIF GPS is unavailable
  val/
    input/scene_101.jpg
    gt/scene_101.png
    locations.csv           # geographic validation if needed
```

Pairs match by relative path without extension. The local loader requires matching keys and oriented dimensions and rejects missing pairs, duplicate stems, and controls that alias targets. HEIC/HEIF and EXIF orientation are supported. Training uses a shared resize and random crop across paired modalities, without flipping text or arrows. Colab offers explicit pair-normalization settings and records changes in a manifest.

For geographic conditioning, each CSV has one row per input image:

```csv
key,latitude,longitude
scene_001,44.9778,-93.2650
night/scene_002,33.4484,-112.0740
```

These coordinates are illustrative; use actual capture locations. Keys are input-relative paths without extensions. The default `LOCATION_SOURCE = "auto"` uses an existing CSV or extracts GPS from original input photos. Missing coordinates stop the geographic run rather than being guessed. Validation needs its own matching coordinates and embeddings.

### Separate synthetic-flare workflow

[scripts/augment_flares.py](scripts/augment_flares.py) adds official Flare7K++ patterns, matches their color to a selected light, and provides controls for placement, intensity, regeneration, and manual approval. This tool is separate from both fine-tuning notebooks.

```powershell
.venv/Scripts/python.exe scripts/download_flare7k.py
.venv/Scripts/python.exe scripts/augment_flares.py --generate_candidates --flare_root data/Flare7Kpp --output_dir data/flare-candidates-new --strength 1.5 --seed 42
.venv/Scripts/python.exe scripts/augment_flares.py --review_candidates data/flare-candidates-new
```

The example creates a new batch in `data/flare-candidates-new/`. Choose a fresh directory for a different batch. Resuming existing candidates requires their original settings and light overrides; the completed local batch used `data/flare-light-overrides.json`. To review that completed batch, use `--review_candidates data/flare-candidates` instead.

| Candidate folder | Contents |
|---|---|
| `data/flare-candidates/input/` | Original photo with added synthetic flare |
| `data/flare-candidates/reference/` | Original photo |
| `data/flare-candidates/flare/` | Added flare layer |
| `data/flare-candidates/previews/` | Original, augmented image, and flare layer side by side |
| `data/flare-candidates/contact-sheets/` | Grouped comparisons |

The local batch contains 65 full-resolution candidates and 11 contact sheets, all pending manual approval. Explicit approvals are saved under `data/flare-reviewed/`. The references retain existing real flare, so these pairs supervise removal of the **added** flare; they are not clean targets for removing all flare or correcting sign content. See [the flare workflow guide](docs/flare_augmentation.md).

## Local setup and use

LUCID is pinned as the `code/LUCID` submodule. From the project root on Windows:

```powershell
git submodule update --init --recursive
py -3.11 -m venv .venv
.venv/Scripts/python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
.venv/Scripts/python.exe -m pip install -r requirements-controlnet.txt
.venv/Scripts/python.exe scripts/download_checkpoints.py
```

On Linux, use `python3.11` and `.venv/bin/python`, with an appropriate PyTorch wheel. Keep dependencies pinned to the APIs used by LUCID. Downloads and revision manifests go under `code/LUCID/checkpoints/`; `--ranged_download` enables resumable ranged transfers. LPIPS downloads its VGG feature weights on first use.

### Training and inference

```powershell
.venv/Scripts/python.exe train_controlnet.py --input_dir data/train/input --target_dir data/train/gt --val_dir data/val --output_dir runs/signs --resolution 512 --batch_size 1 --gradient_accumulation_steps 4 --learning_rate 5e-6 --mixed_precision fp16 --gradient_checkpointing --max_steps 1000

.venv/Scripts/python.exe infer_controlnet.py --input_dir data/test/input --controlnet_checkpoint runs/signs/controlnet-001000.pt --output_dir runs/signs-test --mixed_precision fp16 --save_baseline
```

Omit `--val_dir` until held-out pairs are available. Optional sign-region supervision uses `--mask_dir data/train/mask --lambda_sign 5 --lambda_outside 1`.

The objective is full-image **MSE + VGG LPIPS**, with optional region-normalized sign MSE and outside-region MSE against frozen LUCID using matched random draws. No OCR training loss is implemented. Only ControlNet parameters, including the geographic projection when enabled, enter AdamW. The frozen VAE and flare network execute in FP32 for numerical stability.

`--max_steps` counts optimizer updates, with gradient accumulation continuing across epochs. Checkpoints contain branch weights and configuration metadata; loading one for training starts a new optimizer rather than resuming optimizer state. The frozen base checkpoints remain required.

Training writes `config.json`, `train.jsonl`, `controlnet-<step>.pt`, and validation panels. Inference writes `restored/` and optional `baseline/` outputs. Omit the ControlNet checkpoint for base LUCID. Match the training prompt, timestep, resolution, color-fix setting, and base checkpoints at inference. Use a fresh output directory for each experiment.

Inference processes a square image at the configured resolution and resizes the result to the original dimensions. It does not perform native-resolution or tiled restoration.

### Geographic conditioning locally

```powershell
git clone https://github.com/d-michail/osmgraphclip.git code/OSMGraphCLIP
git -C code/OSMGraphCLIP checkout 7c28143c7b9dfca8e490e5538d767823252aee89
.venv/Scripts/python.exe scripts/prepare_geo_embeddings.py --input_dir data/train/input --locations_csv data/train/locations.csv --output_dir runs/geographic/train --repo_dir code/OSMGraphCLIP
```

Add `--geo_embeddings_dir runs/geographic/train --geo_embedding_dim 256` to training. With validation, prepare its embeddings and pass `--val_geo_embeddings_dir`. Geographic inference requires embeddings for its input images and the same `--geo_embedding_dim 256`. Geographic and non-geographic checkpoints require matching model architectures.

The helper validates image keys, coordinates, vector dimensions, pinned encoder weights, and cache hashes. Geographic runs retain location and embedding provenance.

### Hardware

The copied encoder and AdamW state require substantial memory. Start with batch size 1 and gradient checkpointing; full 512×512 training is not established to fit the local 8 GB GPU. The proposal targets Colab Pro with a larger GPU for fine-tuning. For CPU training, use `--cpu --mixed_precision no`; `--cpu_threads 4` limits CPU threads. For CPU inference, use `--device cpu --mixed_precision no`.

For multiple GPUs, use Accelerate rather than `DataParallel`, which can separate a scene's paired mixing states.

## Evaluation plan

The central comparison is geographic versus non-geographic fine-tuning on held-out signs and locations.

| Measure | What it assesses |
|---|---|
| PSNR and SSIM | Agreement with an aligned clean reference |
| LPIPS | Perceptual distance to a reference |
| PSNRflare | PSNR restricted to a supplied flare-region mask |
| Exact sign-text match and character error rate | Correctness of letters and digits |
| Symbol and arrow accuracy | Preservation of the sign's meaning |
| Readable signs made incorrect | Harm introduced by restoration |
| Inference time and peak GPU memory | Practical execution cost |

Reference-based metrics require suitable references; PSNRflare also requires a flare-region mask. A sign mask is not automatically a flare mask. Metrics against corrected targets measure agreement with constructed supervision and should be reported as such. Include both successful and failed examples and inspect sign correctness directly.

This is the **planned evaluation protocol**. The wrapper currently logs MSE and LPIPS loss components and reports validation MSE with comparison images; it does not automatically produce the full metric table above.

## Validation and current limitations

The latest recorded local verification on **2026-12-06** passed **223 automated tests**, covering model behavior, paired data, geographic conditioning, notebooks, artifact export, and flare augmentation:

```powershell
.venv/Scripts/python.exe -m pytest tests -q
```

The real pretrained models also passed a small CUDA FP16 integration check. Both standard and geographic pipelines completed **512×512 CPU training, checkpoint saving, and checkpoint-reload inference**. The standard check used one supplied pair and two optimizer updates; the geographic check used synthetic images and illustrative coordinates. These checks establish execution, not restoration quality or GPU training capacity.

The supplied-pair check still produced incorrect sign details. No completed held-out comparison currently establishes that geographic guidance improves restoration. Local reports are under `runs/cpu-paired-smoke-512/` and `runs/geo-smoke-512/`; these ignored artifacts are not distributed with the repository.

The 65-image flare batch passed source/output hash, dimension, color, ICC-profile, and available-GPS checks. Manual realism approval remains separate from these technical checks.

## Repository guide

| Path | Purpose |
|---|---|
| `train_controlnet.py` | Paired ControlNet fine-tuning |
| `infer_controlnet.py` | Adapted and base-LUCID inference |
| `lucid_controlnet/` | Frozen-base integration, ControlNet, geographic conditioning, data, and losses |
| `notebooks/` | Standard and geographic Colab workflows |
| `scripts/prepare_geo_embeddings.py` | Coordinate encoding and validation |
| `scripts/augment_flares.py` | Flare synthesis and manual approval |
| `scripts/download_checkpoints.py` | Pretrained model downloads |
| `scripts/download_flare7k.py` | Official compound-pattern downloads |
| `scripts/build_colab_notebook.py` | Standard notebook generator |
| `scripts/build_geo_colab_notebook.py` | Geographic notebook generator |
| `tests/` | Automated checks |
| `docs/` | Proposal, research notes, and flare workflow guide |
| `code/LUCID/` | Pinned upstream submodule |

## References and acknowledgments

LANTERN builds on the following work and released implementations:

- **LUCID: Learning Unified Control for Image Deflaring and Exposure Mastery in Nighttime Photography** — [repository](https://github.com/frakenation/LUCID), [checkpoints](https://huggingface.co/OpticAI/LUCID).
- **OSMGraphCLIP: Learning Global Location Representations from OpenStreetMap Graphs** — [repository](https://github.com/d-michail/osmgraphclip), [MS-L40 checkpoint](https://huggingface.co/d-michail/OSMGraphCLIP-MS-L40).
- **Adding Conditional Control to Text-to-Image Diffusion Models (ControlNet)** — [paper](https://arxiv.org/abs/2302.05543).
- **Flare7K / Flare7K++** — [official repository and data](https://github.com/ykdai/Flare7K).

The research motivation and proposed experiments are documented in the [CSCI 5561 project proposal](docs/CSCI%205561%20Project%20Proposal.pdf). Upstream repositories, models, and datasets retain their respective authorship and licenses.
