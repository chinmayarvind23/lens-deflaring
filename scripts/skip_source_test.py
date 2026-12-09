"""Does sign text survive if LUCID's decoder takes its skip features from the input instead?

LUCID's VAE decoder adds skip features from the VAE encoder. By default they come from the stage-1
processed image (dark, noise-injected), which loses sign text. This test runs frozen base LUCID with
the same seed in three modes, changing only where those skip features come from:
  default      processed image (LUCID as released)
  input        the original flared input, everywhere
  input_sign   the input inside the sign mask, the processed image elsewhere (uses the supplied masks,
               i.e. an oracle sign detector; images without a mask fall back to default)

Writes <mode>/<key>.png, sign_crops.jpg, full_images.jpg (whole frames, to see if flare returns) and
metrics.json (inside / outside the sign: structure change vs input, sharpness, MSE vs target).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from accelerate.utils import set_seed
from PIL import Image, ImageDraw, ImageFilter
from torch.nn import functional as F

from lucid_controlnet.cli import add_model_arguments, model_kwargs, to_pil
from lucid_controlnet.data import PairedSigns
from lucid_controlnet.model import LUCIDControlNetModel

MODES = ["default", "input", "input_sign"]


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


class SkipSource:
    """Forward hook on the VAE encoder: rewrite state 0's skips (processed) from state 1 (input)."""

    def __init__(self):
        self.mode, self.mask = "default", None

    def __call__(self, module, inputs, output):
        if self.mode == "default" or inputs[0].shape[0] % 2:
            return
        blocks = []
        for block in module.current_down_blocks:
            block = block.clone()
            processed, original = block[0::2], block[1::2]
            if self.mode == "input":
                processed = original
            else:  # input_sign
                weight = F.interpolate(self.mask, size=block.shape[-2:], mode="bilinear", align_corners=False)
                weight = weight.to(block.dtype)
                processed = weight * original + (1 - weight) * processed
            block[0::2] = processed
            blocks.append(block)
        module.current_down_blocks = blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_arguments(parser)
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--target_dir")
    parser.add_argument("--mask_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--mask_feather", type=int, default=7, help="Blur radius (pixels) for the sign mask edge")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"], default="no")
    args = parser.parse_args()
    device = torch.device(args.device)
    dtype = {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.mixed_precision]
    output = Path(args.output_dir)
    size = (args.resolution, args.resolution)

    dataset = PairedSigns(args.input_dir, resolution=args.resolution)
    model = LUCIDControlNetModel(**model_kwargs(args, frozen_dtype=dtype))
    model.controlnet.to(dtype=dtype)
    model.to(device).eval()
    hook = SkipSource()
    model.vae.encoder.register_forward_hook(hook)

    keys, masks = [], {}
    for item in dataset:
        key = item["key"]
        mask_path = Path(args.mask_dir) / f"{key}.png"
        mask = None
        if mask_path.is_file():
            m = Image.open(mask_path).convert("L").resize(size, Image.Resampling.BILINEAR)
            m = m.filter(ImageFilter.GaussianBlur(args.mask_feather)) if args.mask_feather else m
            m = np.asarray(m, dtype=np.float32) / 255
            if m.max() > 0.5:
                mask = m
        masks[key] = mask
        image = item["input"].unsqueeze(0).to(device)
        for mode in MODES:
            hook.mode = mode if (mode != "input_sign" or mask is not None) else "default"
            hook.mask = torch.from_numpy(mask)[None, None].to(device) if mask is not None else None
            set_seed(args.seed)
            autocast = (torch.autocast(device_type="cuda", dtype=dtype) if dtype != torch.float32
                        else torch.autocast("cpu", enabled=False))
            with torch.no_grad(), autocast:
                result = model(image, prompt=args.prompt, conditioning_scale=0.0)
            destination = output / mode / f"{key}.png"
            destination.parent.mkdir(parents=True, exist_ok=True)
            to_pil(result["enhanced_image"][0]).save(destination)
        hook.mode = "default"
        keys.append(key)
        print(key, "mask" if mask is not None else "no mask", flush=True)

    names = ["sign_change_vs_input", "sign_sharpness", "sign_mse_target", "outside_mse_target",
             "outside_change_vs_default"]
    stats = {mode: {name: [] for name in names} for mode in MODES}
    crops, frames = [], []
    for key in keys:
        if masks[key] is None:
            continue
        sign = masks[key] > 0.5
        source = load(Path(args.input_dir) / f"{key}.png", size)
        target_path = Path(args.target_dir) / f"{key}.png" if args.target_dir else None
        target = load(target_path, size) if target_path and target_path.is_file() else None
        images = {mode: load(output / mode / f"{key}.png", size) for mode in MODES}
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
        row = [source, *[images[m] for m in MODES]] + ([target] if target is not None else [])
        as_pil = [Image.fromarray(np.rint(p * 255).astype(np.uint8)) for p in row]
        crops.append((key, [p.crop(box) for p in as_pil]))
        frames.append((key, as_pil))

    summary = {mode: {name: (round(float(np.mean(v)), 6) if v else None) for name, v in s.items()}
               for mode, s in stats.items()}
    summary["images_with_masks"] = len(crops)
    summary["notes"] = ("sign_change_vs_input: brightness-matched MSE vs input in the sign (lower keeps the sign); "
                        "outside_change_vs_default: mean |mode - default| outside the sign, 0-255 (flare/scene change).")
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))

    columns = ["input", *MODES] + (["target"] if args.target_dir else [])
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
