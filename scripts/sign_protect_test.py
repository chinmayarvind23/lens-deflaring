"""Stage-1 sign protection: does base LUCID keep sign text if stage 1 leaves the sign alone?

LUCID's stage 1 (`background_with_noise_injection`) builds the image P that the U-Net enhances. Inside
the flare mask it takes low-frequency colour from the input with the flare area blanked out (so signs
next to lamps turn dark) and adds extra noise; the U-Net then repaints the sign. This test changes P
only inside a feathered sign mask, with everything else (seed, P outside the sign, U-Net, decoder) fixed:

  default          LUCID as released
  sign_nonoise     inside the sign: P computed with the noise switched off (colour fix kept)
  sign_background  inside the sign: the flare network's background B (no colour fix, no noise)
  sign_input       inside the sign: the original flared input I (most legible text; flare may remain)

The decoder's skip features come from P, so they follow each variant automatically.
Masks are supplied (an oracle sign detector); images without a mask run as default only.

Writes <mode>/<key>.png, <mode>-P/<key>.png (the stage-1 image), sign_crops.jpg, full_images.jpg and
metrics.json (inside / outside the sign: structure change vs input, sharpness, MSE vs target).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from accelerate.utils import set_seed
from PIL import Image, ImageDraw, ImageFilter

from lucid_controlnet.cli import add_model_arguments, model_kwargs, to_pil
from lucid_controlnet.data import PairedSigns
from lucid_controlnet.model import LUCIDControlNetModel

MODES = ["default", "sign_nonoise", "sign_background", "sign_input"]


def load(path, size, mode="RGB"):
    return np.asarray(Image.open(path).convert(mode).resize(size, Image.Resampling.BICUBIC), dtype=np.float32) / 255


def sharpness(rgb, mask):
    gray = Image.fromarray(np.rint(rgb.mean(-1) * 255).astype(np.uint8))
    lap = np.asarray(gray.filter(ImageFilter.Kernel((3, 3), [0, 1, 0, 1, -4, 1, 0, 1, 0], 1, 128)),
                     dtype=np.float32) - 128
    return float(lap[mask].var())


def matched_mse(image, reference, mask):
    a, b = image[mask], reference[mask]
    gain = (a * b).sum(0) / ((a * a).sum(0) + 1e-8)
    return float(((np.clip(a * gain, 0, 1) - b) ** 2).mean())


class RNGState:
    """Snapshot/restore CPU and CUDA generators so extra stage-1 calls consume no randomness."""

    def __init__(self, device):
        self.cuda = device.type == "cuda"

    def get(self):
        return (torch.get_rng_state(), torch.cuda.get_rng_state() if self.cuda else None)

    def set(self, state):
        torch.set_rng_state(state[0])
        if self.cuda:
            torch.cuda.set_rng_state(state[1])


def install_sign_protection(model, rng):
    """Wrap stage 1 so P is replaced inside `model.sign_weight` according to `model.sign_mode`."""
    original = model.background_with_noise_injection
    model.sign_mode, model.sign_weight, model.last_P = "default", None, None

    def wrapped(lq_image, background_context, background, flare, *args, **kwargs):
        processed = original(lq_image, background_context, background, flare, *args, **kwargs)
        mode, weight = model.sign_mode, model.sign_weight
        if mode != "default" and weight is not None:
            after = rng.get()  # identical downstream randomness in every mode
            if mode == "sign_nonoise":
                replacement = original(lq_image, background_context, background, flare,
                                       base_noise_std=0.0, flare_noise_std=0.0)
            elif mode == "sign_background":
                replacement = background.clamp(0, 1)
            elif mode == "sign_input":
                replacement = lq_image
            else:
                raise ValueError(mode)
            rng.set(after)
            w = weight.to(device=processed.device, dtype=processed.dtype)
            processed = w * replacement.to(processed.dtype) + (1 - w) * processed
        model.last_P = processed.detach()
        return processed

    model.background_with_noise_injection = wrapped


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_arguments(parser)
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--target_dir")
    parser.add_argument("--mask_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    parser.add_argument("--mask_feather", type=int, default=7, help="Gaussian blur radius for the mask edge (px)")
    parser.add_argument("--mask_dilate", type=int, default=5, help="Grow the mask by this many pixels first")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"], default="no")
    args = parser.parse_args()
    modes = ["default", *[m for m in args.modes if m != "default"]]
    device = torch.device(args.device)
    if device.type != "cuda" and args.mixed_precision != "no":
        parser.error("Use --mixed_precision no on CPU")
    dtype = {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.mixed_precision]
    output = Path(args.output_dir)
    size = (args.resolution, args.resolution)

    dataset = PairedSigns(args.input_dir, resolution=args.resolution)
    model = LUCIDControlNetModel(**model_kwargs(args, frozen_dtype=dtype))
    model.controlnet.to(dtype=dtype)
    model.to(device).eval()
    install_sign_protection(model, RNGState(device))

    keys, masks = [], {}
    for item in dataset:
        if args.limit and len(keys) >= args.limit:
            break
        key = item["key"]
        mask_path = Path(args.mask_dir) / f"{key}.png"
        mask = None
        if mask_path.is_file():
            m = Image.open(mask_path).convert("L").resize(size, Image.Resampling.BILINEAR)
            if args.mask_dilate:
                m = m.filter(ImageFilter.MaxFilter(2 * args.mask_dilate + 1))
            if args.mask_feather:
                m = m.filter(ImageFilter.GaussianBlur(args.mask_feather))
            m = np.asarray(m, dtype=np.float32) / 255
            if m.max() > 0.5:
                mask = m
        masks[key] = mask
        image = item["input"].unsqueeze(0).to(device)
        for mode in modes if mask is not None else ["default"]:
            model.sign_mode = mode
            model.sign_weight = torch.from_numpy(mask)[None, None] if mask is not None else None
            set_seed(args.seed)
            autocast = (torch.autocast(device_type="cuda", dtype=dtype) if dtype != torch.float32
                        else torch.autocast("cpu", enabled=False))
            with torch.no_grad(), autocast:
                result = model(image, prompt=args.prompt, conditioning_scale=0.0)
            for folder, tensor in ((mode, result["enhanced_image"][0]), (f"{mode}-P", model.last_P[0])):
                destination = output / folder / f"{key}.png"
                destination.parent.mkdir(parents=True, exist_ok=True)
                to_pil(tensor).save(destination)
        model.sign_mode, model.sign_weight = "default", None
        keys.append(key)
        print(key, "mask" if mask is not None else "no mask (default only)", flush=True)

    names = ["sign_change_vs_input", "sign_sharpness", "sign_mse_target", "outside_mse_target",
             "outside_change_vs_default"]
    stats = {mode: {name: [] for name in names} for mode in modes}
    crops, frames = [], []
    for key in keys:
        if masks[key] is None:
            continue
        sign = masks[key] > 0.5
        source = load(Path(args.input_dir) / f"{key}.png", size)
        target_path = Path(args.target_dir) / f"{key}.png" if args.target_dir else None
        target = load(target_path, size) if target_path and target_path.is_file() else None
        images = {mode: load(output / mode / f"{key}.png", size) for mode in modes}
        for mode, image in images.items():
            s = stats[mode]
            s["sign_change_vs_input"].append(matched_mse(image, source, sign))
            s["sign_sharpness"].append(sharpness(image, sign))
            s["outside_change_vs_default"].append(float(np.abs(image - images["default"]).mean(-1)[~sign].mean() * 255))
            if target is not None:
                error = ((image - target) ** 2).mean(-1)
                s["sign_mse_target"].append(float(error[sign].mean()))
                s["outside_mse_target"].append(float(error[~sign].mean()))
        ys, xs = np.nonzero(sign)
        box = (max(xs.min() - 12, 0), max(ys.min() - 12, 0), min(xs.max() + 12, size[0] - 1), min(ys.max() + 12, size[1] - 1))
        row = [source, *[images[m] for m in modes]] + ([target] if target is not None else [])
        as_pil = [Image.fromarray(np.rint(p * 255).astype(np.uint8)) for p in row]
        crops.append((key, [p.crop(box) for p in as_pil]))
        frames.append((key, as_pil))

    summary = {mode: {name: (round(float(np.mean(v)), 6) if v else None) for name, v in s.items()}
               for mode, s in stats.items()}
    summary["images_with_masks"] = len(crops)
    summary["notes"] = ("sign_change_vs_input: brightness-matched MSE vs input in the sign (lower keeps the sign); "
                        "outside_change_vs_default: mean |mode - default| outside the sign, 0-255; should be ~0.")
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))

    columns = ["input", *modes] + (["target"] if args.target_dir else [])
    for name, items, cell in (("sign_crops.jpg", crops, 192), ("full_images.jpg", frames[::3], 256)):
        if not items:
            continue
        sheet = Image.new("RGB", (cell * len(columns), 20 + cell * len(items)), "white")
        draw = ImageDraw.Draw(sheet)
        for index, column in enumerate(columns):
            draw.text((index * cell + 4, 4), column, fill="black")
        for row_index, (key, panels) in enumerate(items):
            for column, panel in enumerate(panels):
                panel = panel.copy()
                panel.thumbnail((cell, cell))
                sheet.paste(panel, (column * cell, 20 + row_index * cell))
            draw.text((4, 22 + row_index * cell), key, fill="yellow")
        sheet.save(output / name, quality=90)
        print("Sheet:", output / name)


if __name__ == "__main__":
    main()
