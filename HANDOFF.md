# Project Handoff: Sign-Preserving ControlNet Fine-Tuning of LUCID

_Last updated: 2026-12-06. The implementation is now complete. Sections 1–5 below preserve the earlier handoff for project context; the completion record here supersedes their outstanding-task status._

## Completion record — 2026-12-06

- Kept the pinned LUCID submodule at `5213434ed2d6a8e13c0fa4aeac416ab752061f3f`; upstream source is unchanged.
- Installed the complete environment in `.venv`: PyTorch 2.5.1+cu124, torchvision 0.20.1+cu124, and `requirements-controlnet.txt`. `pip check` passes.
- Downloaded all required official checkpoints into `code/LUCID/checkpoints/`. Exact Hub revisions are recorded in `download_manifest.json`: LUCID `7f6e930c46a6cae252a092a7d2245af17616b6f7`, SD-Turbo `b261bac6fd2cf515557d5d0707481eafa0485ec2`. Large files were SHA256-verified. Generated weights are excluded through the submodule's local Git exclude file.
- Added `lucid_controlnet/controlnet.py`, `model.py`, `losses.py`, and `cli.py`; strengthened the existing paired dataset. The independent trainable branch copies the loaded U-Net encoder/middle, preserves mixing-state attention, and injects 12 zero-initialized skip residuals plus one middle residual. Only this branch is optimized.
- Added `train_controlnet.py` with Accelerate, accumulation across epochs, gradient checkpointing, mixed precision, L2/LPIPS, optional sign/outside losses, validation panels, and branch-only checkpoints. Warm-starting branch weights starts a new optimizer; optimizer-state resume is not implemented.
- Added `infer_controlnet.py` with optional matching baseline outputs, control-strength adjustment, nested filenames, and original output dimensions. Images are processed at a configured square resolution and resized back; this is not tiled/native-resolution inference.
- Added `scripts/download_checkpoints.py` (including resumable ranged downloads) and `scripts/smoke_controlnet.py`.
- Wrote complete setup, data-layout, training, inference, and verification instructions in `README.md`.

### Verified

- **69 automated tests pass.** They cover copied adapters, exact base equivalence, residual shapes/count, scene isolation, gradient flow through frozen decoders, frozen parameter preservation, checkpoint round trips, aligned pairing/crops, masked losses, training accumulation, and inference outputs.
- **Actual pretrained CUDA FP16 forward/backward smoke passes**, using synthetic 64×64 tensors and one SGD update. Report: `runs/smoke-fp16-fixed/report.json`.
- Initial adapted/base maximum absolute difference: **0.0**. ControlNet gradient norm: **1.234848**. A zero-convolution weight changes after the step. All **1,314,109,437 frozen parameters** remain hash-identical and have no gradients. Trainable ControlNet parameters: **364,228,240**.
- Peak CUDA allocation in that smoke test: **5.94 GB** (6.20 GB reserved). Full 512-resolution AdamW training is not validated on the local 8 GB GPU and likely needs more memory.
- A real-checkpoint issue was found and fixed: flare-network BatchNorm running statistics exceed FP16's range (variance about 7.5e11). The flare network and VAE now retain FP32 storage/execution even under mixed precision; U-Net/text can use FP16/BF16.

### What the user supplies next

Place matching original inputs and corrected targets in separate directories, such as `data/train/input/` and `data/train/gt/`, then use the README training command. Optional masks enable sign-weighted and outside-preservation losses. No actual fine-tuning on the user's photos has been run because paired targets have not been supplied. No restoration-quality or sign-accuracy result is claimed. Nothing has been committed.

---

## 1. Project context (CSCI 5561)

- **Repo:** `C:\Users\chinm\Documents\coursework\CSCI 5561\Project\code\lens-deflaring`
- **Docs (read in full previously; treat as the main project reference):**
  - `docs/CSCI 5561 Project Proposal.pdf`
  - `docs/Ideation.pdf`: the key success criterion is that **a clearer sign with a wrong letter, digit, or symbol counts as a failed restoration.** It also separates explicit map queries (OSM lookups) from learned geographic embeddings (OSMGraphCLIP).
- **Papers (`papers/`):** LUCID (now added locally; also arXiv 2606.06901), Difflare, Ning et al., *Language-Guided One-Step Diffusion for Nighttime Flare Removal* (CVPR 2026), OSMGraphCLIP, and *Adversarial Lens Flares*.
- **Data (`data/`, git-ignored):** 65 real nighttime photos (56 JPG in `data/Minneapolis`, 9 HEIC in `data/Pheonix`) plus `data/Photo GPS Log.xlsx`. All of them already contain flare. There is **no paired clean ground truth.**

### The actual project focus (clarified by the user)
LUCID already removes flare well. **The goal is not better deflaring. It is restoring road signs**, because LUCID's deflaring destroys sign details (text, digits, symbols).

### Answers the user gave
- **Can you capture new clean sign photos?** No. The available material is the 65 photos, public datasets, and DVS (official US road sign) templates.
- **Formatting preference:** always render LaTeX. The T3 Code UI did not render `$...$` / `$$...$$` / `\[...\]` correctly, so equations should be shown in a form that actually displays (code blocks, or plain Unicode math).

---

## 2. Agreed ground-truth strategy (user's approach, endorsed)

1. Run base LUCID on each flared photo, producing a deflared output `b` in which the scene looks good and the signs are damaged.
2. **Inpaint or composite the correct DVS sign template** into `b` at the sign's location, producing pseudo-ground-truth `y_pseudo`.
3. Fine-tune on pairs of (original flared input `x`, `y_pseudo`).

```
b        = f_LUCID(x)
y_pseudo = (1 − M) ⊙ b  +  M ⊙ r        # r = DVS sign rendered into the scene, M = feathered sign mask
```

**Caveats raised (guidance, not blockers):**
- The inserted sign must match the real sign's exact text, digits, and arrow direction, as well as its perspective, shape, nighttime brightness and colour, sharpness, and occlusions. A sharp, bright pasted template teaches the model to produce sticker-like signs.
- Choose the DVS template from the **original photo or independently verified identity**, not from LUCID's output, which may already contain a wrong digit.
- This is *manually corrected pseudo-ground truth*: correct sign content, but a constructed appearance.
- **Split train/test by physical sign or location** before augmentation, keeping multiple views of the same sign together.
- If a DVS template or the true text is fed to the model at inference, that is an **oracle experiment** unless template selection is automated and evaluated separately.
- **Evaluate on held-out real photos** with exact text match, character error rate (CER), digit, symbol, and arrow accuracy, the rate of readable signs made wrong, and blinded human readability. PSNR/SSIM against composites only measures agreement with the constructed target.
- Suggested loss (region-normalized):

```
L = λ_sign · L_sign(ŷ, y_pseudo)  +  λ_outside · L_outside(ŷ, b)  +  λ_text · L_text(ŷ, t)
```

  The text term uses a frozen OCR model against the verified transcript `t`.

---

## 3. THE OUTSTANDING TASK (what the user asked for, not yet completed)

> Create a script to fine-tune the LUCID model: clone and set up https://github.com/frakenation/LUCID, assume input images and ground-truth images are in **separate directories under `data/`**, and **implement a ControlNet version of LUCID** for fine-tuning.
>
> Reference: LUCID paper **Figure 3** (the user attached it). The standard, non-copied pipeline is the **SD-Turbo** path, which stays **frozen**. Create a **trainable copy of the encoder, as in the ControlNet paper** (https://arxiv.org/abs/2302.05543), and prepare the pipeline so that **only the ControlNet branch trains while the base model stays frozen.**

### Architectural interpretation (decided by the previous agent; matches the ControlNet paper)
- In ControlNet, the trainable copy is of the **denoising U-Net's encoder (down) blocks and middle block**, not the VAE image encoder. Following ControlNet §3.2 and Fig. 3: copy the down blocks and the mid block, then add their outputs through **zero-initialized 1×1 convolutions** to the U-Net skip connections and the mid-block output. In diffusers terms these are the `down_block_additional_residuals` and `mid_block_additional_residual` arguments to `UNet2DConditionModel`.
- **Initialize the copy from the loaded LUCID U-Net weights**, including LUCID's LoRA and `conv_in`. Because of the zero convolutions, the model starts out behaving exactly like base LUCID.
- **Preserve LUCID's mixing-state (two-state) attention.** LUCID's U-Net processes a flattened `B*2` batch: the processed/background image plus the original/reference image, stacked as `torch.stack([lq_neg11, lq_original_neg11], dim=1)`. Mixing-state attention pairs adjacent items, so the ControlNet copy must also use mixing-state blocks, and its residuals must be shaped `B*2`.
- **Control image:** defaults to the original input photo, with optional support for a separate `control/` directory. The ground truth is only ever used as a target, and the dataset code rejects `control_dir == target_dir`.
- **Frozen:** the VAE (including its LoRA), the text encoder, the flare-disentanglement network, and the original LUCID U-Net. **Trainable:** the ControlNet copy, the zero convolutions, and the condition hint encoder.
- Use a fixed restoration mode (positive prompt, no CFG, `neg_mode=False`) for the first experiment.

### Key LUCID internals (from `code/LUCID/src/`)
- `model_cfg.py` → `LUCIDRestorationModel`. Its `forward(lq_image, gt_image, neg_mode, positive_prompt, negative_prompt, enable_cfg, cfg_scale)` returns `enhanced_image`, `background`, `flare`, `processed_lq_image`, `target_image`, and related outputs. `_forward_diffusion(input, caption_enc, enable_cfg)` is the U-Net step to hook. It also contains `sample(...)` and `save_model` (via `save_lucid_state(..., unet_key_filter=("lora","conv_in"))`).
- `mixing_state.py`: at import it **monkeypatches `BasicTransformerBlock.forward` globally** with `new_forward`.
- `Flare_Disentangle.py` → `FlareDisentanglementNetwork`.
- `utils/checkpoint.py` → `load_flare_state` and `load_lucid_components`.
- `utils/color_fix.py` (optionally uses cv2).
- `scripts/train_lucid.sh` gives the reference hyperparameters: `stabilityai/sd-turbo`, `--timestep 199`, `--resolution 512`, `--lora_rank_vae 4`, `lr 5e-6`, `fp16`, `--ms_unet`, `lambda_lpips 1.0`, `lambda_l2 1.0`, and flare checkpoint `./checkpoints/flare_disentanglement/latest.pth`.
- `dataloader/utils/prompts.py` contains `RESTORATION_POSITIVE_PROMPTS` and `NEGATIVE_PROMPTS`.
- The pretrained LUCID weights are on Hugging Face (see the LUCID README) and still need to be downloaded into `code/LUCID/checkpoints/`.

---

## 4. Work completed so far

| Item | Status |
|---|---|
| `code/LUCID` cloned and added as a **git submodule** (staged; commit `5213434`, "Update Hugging Face owner link") | ✅ Done |
| `.venv/` created at repo root; **torch 2.5.1+cu124** installed (torchvision may not have finished installing, so verify it) | ⚠️ Partial |
| `requirements-controlnet.txt`: diffusers 0.25.1, transformers 4.38.0, huggingface-hub 0.25.1, peft 0.9.0, accelerate 0.27.2, numpy 1.26.4, Pillow, pillow-heif, einops 0.8.0, opencv-python-headless, lpips 0.1.4, PyYAML, pytest | ✅ Written, **not installed** |
| `.gitignore`: added `.venv/`, `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `checkpoints/`, `runs/` | ✅ Done (uncommitted) |
| `lucid_controlnet/__init__.py` | ✅ (empty) |
| `lucid_controlnet/upstream.py`: imports LUCID from `code/LUCID`, **undoes LUCID's global `BasicTransformerBlock.forward` patch**, and exposes `enable_mixing_state(module)` to apply mixing-state attention only to chosen U-Nets. It re-exports `LUCIDRestorationModel`, the VAE forward helpers, `FlareDisentanglementNetwork`, `load_flare_state`, and `load_lucid_components`. | ✅ Done |
| `lucid_controlnet/data.py` → `PairedSigns(input_dir, target_dir, control_dir=None, mask_dir=None, resolution=512, training=False)`: matches files strictly by relative path without extension, supports HEIC, applies EXIF orientation, and uses **one shared resize and random crop for all modalities with no flips** (flips would corrupt text and arrows). It returns `input`, `target`, `control` (defaulting to the input), optional `mask`, `key`, and `original_size`. | ✅ Done |

**Hardware note:** the local GPU has **8 GB VRAM**. That is enough for architecture and gradient smoke tests, but full fine-tuning at 512 resolution likely needs a larger GPU, or gradient checkpointing with fp16 and batch size 1.

---

## 5. Remaining TODO (to finish the user's request)

1. **Environment:** check that torchvision is installed, then run `.venv/Scripts/python.exe -m pip install -r requirements-controlnet.txt`. Download the SD-Turbo, LUCID, and flare-disentanglement checkpoints listed in the LUCID README into `code/LUCID/checkpoints/`.
2. **`lucid_controlnet/controlnet.py`**
   - `LUCIDControlNet`: deep-copy the loaded LUCID U-Net's `conv_in`, `time_embedding`, `down_blocks`, and `mid_block`, then call `enable_mixing_state` on the copy.
   - Add a hint encoder: a small conv stack that maps the control image to latent resolution (64×64 for 512 input), with a zero-initialized output layer, added after `conv_in`.
   - Add one zero-initialized 1×1 conv for each down-block residual (12 for SD-2.1/Turbo) plus one for the mid block.
   - Duplicate the control along the 2-state axis so the residuals line up with LUCID's `B*2` layout.
3. **`lucid_controlnet/model.py`:** wrap `LUCIDRestorationModel` by overriding or wrapping `_forward_diffusion` so the frozen U-Net receives `down_block_additional_residuals` and `mid_block_additional_residual`. Call `requires_grad_(False)` on every base module, and pass only ControlNet parameters to the optimizer. Save and load only the ControlNet state dict.
4. **`train_controlnet.py`** (entry point) with arguments: `--input_dir data/<inputs>`, `--target_dir data/<gt>`, optional `--control_dir` and `--mask_dir`, plus LUCID and flare checkpoint paths, resolution, learning rate, batch size, gradient accumulation, `--mixed_precision`, `--gradient_checkpointing`, `--max_steps`, `--output_dir runs/...`, and `--val_dir`. Use accelerate for training.
   - **Loss:** L2 + LPIPS between `enhanced_image` and the target, matching LUCID. When a mask is given, add a region-normalized sign loss weighted by `λ_sign` and an outside-region preservation loss weighted by `λ_outside`. Leave an OCR text loss as an optional, later addition.
   - Log validation images.
5. **`infer_controlnet.py`:** run base LUCID plus the trained ControlNet on a folder of images, and write the outputs at the original resolution.
6. **Tests and smoke checks (pytest):**
   - With the zero convs freshly initialized, ControlNet-LUCID output must **equal** base LUCID output.
   - After one backward pass, gradients must be non-zero only on ControlNet parameters, and every base parameter must be unchanged.
   - Check residual shapes and counts.
   - Check that the dataset matches pairs and rejects bad pairings.
7. **Setup README section:** submodule init, venv, installing torch for the right CUDA version, downloading checkpoints, the expected `data/` layout (for example `data/train/input/`, `data/train/gt/`, optional `data/train/mask/`, and `data/val/...`), and example commands.
8. **Not done yet:** nothing has been committed for this work. Commit only when the user asks.
