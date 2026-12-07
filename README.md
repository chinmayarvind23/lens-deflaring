# LUCID ControlNet fine-tuning

Fine-tune a ControlNet branch on paired nighttime input and corrected target images while keeping the pretrained LUCID model frozen. The upstream [LUCID repository](https://github.com/frakenation/LUCID) is pinned as the `code/LUCID` submodule.

The new branch copies the **loaded LUCID denoising U-Net encoder and middle block**, including its trained weights and adapters. It keeps LUCID's two-state attention, encodes the original input as a spatial condition, and injects 12 skip residuals plus one middle residual through zero-initialized convolutions. This follows the encoder-copy architecture in [ControlNet, section 3.2](https://arxiv.org/abs/2302.05543). The VAE, text encoder, flare-disentanglement network, and original U-Net remain frozen. Image-loss gradients still pass through the frozen decoders to the new branch.

This experiment uses LUCID's positive restoration mode, timestep 199, and no classifier-free guidance. Ground truth is used only for the loss. Fresh zero convolutions preserve the base prediction for the same random draws; the copied encoder begins receiving gradients after those output convolutions start learning.

## Setup

### Google Colab Pro

Open [notebooks/LUCID_ControlNet_Colab.ipynb](notebooks/LUCID_ControlNet_Colab.ipynb) using **Colab → File → Upload notebook**. Choose a GPU runtime (prefer A100 and High-RAM when available), set the data path in the first cell, and run all cells. Data can come from a Drive folder, a ZIP on Drive, or an uploaded ZIP. Default data folders are `input/` and `output/`; optional `val/` contains held-out pairs. Change the folder fields for layouts such as `train/input` and `train/gt`.

The notebook clones this project's published revision and its LUCID submodule, creates an isolated Python 3.11 environment, installs the pinned dependencies, downloads all model weights, validates/prepares the data, trains, saves checkpoints directly to Drive, and reloads the final checkpoint to display labeled comparisons. It contains its data-preparation helper, so uploading the notebook alone is sufficient; no local Python files or unpushed helpers are needed. Original images are unchanged. Single-pair name matching and same-aspect resizing are explicit settings; the data manifest records every change. The default training resolution is 512. The displayed epoch estimate accounts for dataset size, batch size, and gradient accumulation.

The notebook is validated locally with executable helper and command tests; a hosted Colab GPU session has not been run here. [Colab hardware availability varies](https://research.google.com/colaboratory/faq.html), including for Pro. Training checkpoints contain branch weights only; continuing from one starts a new optimizer.

Both notebooks finish with an export cell that packages the current run into `/content/artifacts.zip` and runs `!cp /content/artifacts.zip "/content/drive/MyDrive/"`. The resulting file is **My Drive/artifacts.zip**; a later export replaces that fixed-name archive. The timestamped run folders remain saved independently: standard runs under `/content/drive/MyDrive/lucid-controlnet-runs/`, geographic runs under `/content/drive/MyDrive/lucid-geographic-runs/`. The export checks disk space, supports ZIP64 for large checkpoints, and checks the copy result.

To regenerate the notebook after changing its source/helper: `python scripts/build_colab_notebook.py`.

### Colab with learned geographic guidance

Open [notebooks/LUCID_ControlNet_Geographic_Colab.ipynb](notebooks/LUCID_ControlNet_Geographic_Colab.ipynb) for the **fine-tuned + geographic embedding** experiment. Select a GPU runtime, provide paired images and their capture coordinates, set the data path, then **Run all** and approve the Drive mount. This separate notebook clones pinned LUCID and [OSMGraphCLIP](https://github.com/d-michail/osmgraphclip) sources, downloads their weights, generates location vectors, trains at 512×512, saves to Drive, and reloads the geographic checkpoint for previews. It embeds the complete geographic runtime code with SHA256 hashes, so uploading this notebook alone works even before these source changes are published.

The default `LOCATION_SOURCE = "auto"` uses `locations.csv` alongside `input/` and `output/` when it exists; otherwise it extracts capture GPS from the original input photos' EXIF metadata, including HEIC. A missing coordinate stops the run rather than substituting a location. You can explicitly select CSV or EXIF mode. If you supply validation pairs, the same rule applies inside `val/`. Each supplied CSV must have exactly one row per input image:

```csv
key,latitude,longitude
scene_001,44.9778,-93.2650
night/scene_002,33.4484,-112.0740
```

These are illustrative coordinates; use the actual capture locations. The key is the input's relative path without its extension. No image-to-location guessing or missing-coordinate fallback is used. Locations are encoded locally in the Colab runtime; there are no live OSM queries.

The released [OSMGraphCLIP MS-L40 checkpoint](https://huggingface.co/d-michail/OSMGraphCLIP-MS-L40) produces a 256-dimensional learned location vector, normalized before conditioning. Its frozen coordinate encoder was pretrained against OSM graph context. A new trainable projection feeds that vector into the copied ControlNet encoder/middle block's conditioning features. Only ControlNet, including this projection, trains; the original LUCID and the location encoder stay frozen. New zero residual heads preserve the initial frozen-model prediction. This supplies learned regional context, not an exact road-sign lookup or a verified sign transcript.

The notebook stores the encoder revision, coordinates, and vector hashes under `geographic/`, with EXIF-derived CSVs under `location-csv/`. Geographic checkpoints need matching location embeddings at inference and are distinct from checkpoints produced by the original notebook. Warm starts require the same geographic architecture. To compare the two experiments, keep data splits, resolution, training budget, and losses consistent, and hold out physical signs/locations.

For local embedding preparation, clone OSMGraphCLIP and use its pinned revision:

```powershell
git clone https://github.com/d-michail/osmgraphclip.git code/OSMGraphCLIP
git -C code/OSMGraphCLIP checkout 7c28143c7b9dfca8e490e5538d767823252aee89
.venv/Scripts/python.exe scripts/prepare_geo_embeddings.py --input_dir data/train/input --locations_csv data/train/locations.csv --output_dir runs/geographic/train --repo_dir code/OSMGraphCLIP
```

Add `--geo_embeddings_dir runs/geographic/train --geo_embedding_dim 256` to the normal training command. With validation, also generate its embeddings and pass `--val_geo_embeddings_dir`. The same two geographic arguments are required for `infer_controlnet.py` with a saved geographic checkpoint. Preparation verifies coordinate ranges, exact image keys, pinned model weights, and cache hashes. It uses the existing LUCID dependencies and does not install the full OSMGraphCLIP training stack.

Regenerate the geographic notebook after runtime changes with `python scripts/build_geo_colab_notebook.py`. The original notebook remains independent. Hosted Colab execution has not been performed here.

Local verification: **223 automated tests passed**, including both notebook exports and the separate flare augmentation tool. The actual pretrained geographic pipeline also passed a **512×512 CPU execution check**: official OSMGraphCLIP embedding generation, two AdamW updates with MSE + LPIPS, validation, checkpoint saving, and reloaded inference. The geographic projection received nonzero gradients and learned beyond weight decay. This check used synthetic images and illustrative coordinates; it establishes execution, not restoration quality. Its report is `runs/geo-smoke-512/verification.json`. Training took 8m35s with a peak working set of 21.33 GB (19.86 GiB); these CPU measurements do not establish Colab GPU requirements.

### Local setup

Run from this repository's root. Windows PowerShell:

```powershell
git submodule update --init --recursive
py -3.11 -m venv .venv
.venv/Scripts/python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
.venv/Scripts/python.exe -m pip install -r requirements-controlnet.txt
.venv/Scripts/python.exe scripts/download_checkpoints.py
```

On Linux, use `python3.11` and `.venv/bin/python`. Select the PyTorch wheel appropriate to the machine; the installed Windows environment uses CUDA 12.4 wheels. The dependency versions are pinned to the APIs used by the upstream LUCID attention implementation. Install this project's requirements rather than upgrading diffusers independently.

The downloader fetches the [official LUCID and flare checkpoints](https://huggingface.co/OpticAI/LUCID) and [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo), recording exact repository revisions in `code/LUCID/checkpoints/download_manifest.json`. Rerunning it resumes or reuses downloads. Add `--ranged_download` if large transfers stall; this uses resumable chunks and verifies large files against their Hub SHA256. Downloaded weights are locally excluded from the submodule's Git status. The default layout is:

```text
code/LUCID/checkpoints/
  LUCID_main/model_40000.pkl
  Flare_Disentangle/latest.pth
  sd-turbo/{scheduler,tokenizer,text_encoder,unet,vae}/
```

Use `--base_model_name_or_path`, `--lucid_checkpoint`, and `--flare_checkpoint` to override these paths. `--local_files_only` prevents model-loader downloads. LPIPS separately downloads its VGG feature weights on first use; `--lambda_lpips 0` disables that loss and download.

## Paired data

```text
data/
  train/
    input/scene_001.jpg
    gt/scene_001.png
    mask/scene_001.png       # optional: white sign region, black elsewhere
    control/scene_001.jpg    # optional; defaults to the input photo
  val/
    input/scene_101.jpg
    gt/scene_101.png
```

Names match by relative path without extension, including nested subdirectories. Every supplied directory must have exactly the same keys and oriented image dimensions. Duplicate stems, missing pairs, and controls that directly alias target files are rejected. RGB, HEIC/HEIF, and EXIF orientation are supported. Inputs and targets are in separate directories.

Training applies the same resize and random square crop to input, target, control, and mask. It never flips text or arrows. Validation/inference resize the entire image to the requested square resolution; inference then resizes the restored image back to its original dimensions. This preserves file dimensions, but it is not native-resolution or tiled inference.

For corrected pseudo-ground truth, verify sign text, digits, and arrow direction using the original photo or independent evidence. Split by physical sign/location before augmentation. The existing unpaired photos alone cannot supply the required target directory.

## Train

Basic paired fine-tuning:

```powershell
.venv/Scripts/python.exe train_controlnet.py --input_dir data/train/input --target_dir data/train/gt --val_dir data/val --output_dir runs/signs --resolution 512 --batch_size 1 --gradient_accumulation_steps 4 --learning_rate 5e-6 --mixed_precision fp16 --gradient_checkpointing --max_steps 1000
```

Omit `--val_dir` until you have held-out pairs. If you have sign masks, add:

```text
--mask_dir data/train/mask --lambda_sign 5 --lambda_outside 1
```

The objective is full-image MSE (`--lambda_l2 1`) plus VGG LPIPS (`--lambda_lpips 1`), with optional region-normalized sign MSE and outside-region MSE against frozen LUCID. The outside target uses the **same preprocessing, VAE sample, and scheduler noise** as the adapted prediction. Masks are training supervision, not inference conditions. No OCR loss is included.

Only ControlNet parameters enter AdamW. The frozen VAE and flare network run in FP32 even under mixed precision: the released flare checkpoint's BatchNorm statistics exceed FP16's numeric range. Accumulation continues across epoch boundaries; `--max_steps` counts successful optimizer updates. `--controlnet_checkpoint runs/signs/controlnet-001000.pt` warm-starts branch weights with a **new optimizer**, rather than resuming optimizer state. Checkpoints contain only the branch weights plus configuration/metadata; the frozen base checkpoints remain required.

Outputs:

- `config.json`: arguments used for this run.
- `train.jsonl`: loss components per optimizer update.
- `controlnet-000250.pt`, etc.: branch weights, saved every `--checkpointing_steps` and at the final step.
- `validation/step-000250/`: input | frozen LUCID | adapted LUCID | target panels and MSE metrics.

Use a new `--output_dir` for each experiment. The full copied encoder is large: mixed precision reduces frozen-weight storage, but the trainable branch and AdamW states remain float32. The local 8 GB GPU is suitable for small smoke checks; **512-pixel training is not guaranteed to fit**. Gradient checkpointing and batch size 1 help, but reducing resolution does not reduce optimizer-state memory. Use a larger GPU if needed. To force CPU execution even when a GPU is available, use `--cpu --mixed_precision no`; `--cpu_threads 4` optionally limits PyTorch's CPU threads. The script prints its selected device at startup.

For multiple GPUs on Linux, launch with Accelerate, for example `accelerate launch --num_processes 2 train_controlnet.py ...`. Do not use PyTorch `DataParallel`: splitting the flattened state batch can separate a scene's paired states.

## Inference

```powershell
.venv/Scripts/python.exe infer_controlnet.py --input_dir data/test/input --controlnet_checkpoint runs/signs/controlnet-001000.pt --output_dir runs/signs-test --mixed_precision fp16 --save_baseline
```

Restored images appear under `runs/signs-test/restored/` with original dimensions and nested names. `baseline/` contains matching frozen-LUCID predictions when `--save_baseline` is used. Omit `--controlnet_checkpoint` to run base LUCID. `--conditioning_scale 0` also disables the branch. Use the training prompt, timestep, color-fix setting, resolution, and base checkpoints at inference; saved metadata records them. If a separate control modality was used for training, supply the same modality through `--control_dir` at inference.

## Verification

```powershell
.venv/Scripts/python.exe -m pytest tests -q
.venv/Scripts/python.exe scripts/smoke_controlnet.py --device cuda --mixed_precision fp16 --resolution 64 --backward
```

The tests use small models and synthetic data without downloading weights. They check initial equality with the frozen path, residual count and shapes, independent adapter copies, scene isolation, gradients through frozen decoders, unchanged base parameters, checkpoint round trips, pair alignment, loss normalization, accumulation, and inference output dimensions. The separate smoke script uses the actual downloaded pretrained models and synthetic tensors solely to verify integration; it does not establish restoration quality.

Local verification on 2026-12-06: **69 tests passed**, and the official pretrained CUDA FP16 smoke passed at 64×64 with a backward pass and one SGD update. Initial adapted/base difference was exactly zero; all frozen parameters remained hash-identical. Peak CUDA allocation was 5.94 GB. The detailed report is in `runs/smoke-fp16-fixed/report.json`; this small SGD check does not establish that full-resolution AdamW training fits in 8 GB.

The actual pair supplied in `data/smoke-test` passed CPU training and checkpoint-reload tests at both 128×128 and **512×512**. The 512 run used four CPU threads, FP32, batch size 1, gradient checkpointing, and two AdamW updates with MSE + VGG LPIPS. Total training loss was 0.346391 then 0.337909. Training, validation, saving, and reloaded CPU inference completed successfully; the saved branch has finite weights, learned encoder updates beyond weight decay, and nonzero learned output convolutions. The differing input/target filenames and dimensions were normalized in working copies under `runs/cpu-paired-smoke/pairs/`; original files were unchanged.

The 512 training process took 6 minutes 45 seconds, including loading and validation, with a reported peak process-tree working set of 21.44 GB (19.96 GiB) on this Windows machine. Reloaded inference took 1 minute 57 seconds. Evidence and commands are in `runs/cpu-paired-smoke-512/verification.json`, `training-command.json`, and `inference-command.json`. Saved-image MSE against the prepared target was 0.013478 for frozen LUCID and 0.012877 after training (4.46% lower), versus 0.006016 for the input itself. The signs remain incorrect. Two updates on one pair demonstrate execution and an early change, not successful sign restoration or held-out accuracy. This CPU result does not establish GPU memory requirements. The earlier 128 run is recorded in `runs/cpu-paired-smoke/verification.json`.

Evaluate sign quality on held-out real images using exact text match, character error rate, digit/symbol/arrow accuracy, and readable signs made incorrect. Image MSE/LPIPS against composite targets cannot establish that sign content is correct.

## Separate tool: manually reviewed flare augmentation

[scripts/augment_flares.py](scripts/augment_flares.py) adds Flare7K++ patterns to the collected Minneapolis/Pheonix photos. Use `--generate_candidates` to create a full batch under `data/flare-candidates/`, then `--review_candidates data/flare-candidates` to review those exact saved images in the local approval app. Select a light, match its color, regenerate or change intensity, then explicitly approve each result. Clipped light cores are sampled using surrounding colored glow. This is separate from both fine-tuning notebooks. See [the setup and approval instructions](docs/flare_augmentation.md). [scripts/download_flare7k.py](scripts/download_flare7k.py) downloads the official archive and extracts its 5,962 compound patterns; those assets are now present locally. The saved original-photo reference still contains its existing real flare; it is not clean ground truth.

The full collected-photo batch is now generated: **65 pending candidates** (56 Minneapolis, 9 Pheonix) at the original oriented dimensions. Open `data/flare-candidates/contact-sheets/` for comparisons and `data/flare-candidates/input/` for full-size augmented images. The earlier pass is preserved in `data/flare-candidates-initial/`; use the corrected current batch for review. No candidate has been approved on the user's behalf.
