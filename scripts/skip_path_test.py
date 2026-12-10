"""How much sign detail travels on LUCID's VAE encoder->decoder skip path?

Runs frozen base LUCID (no ControlNet) on a folder of images several times, changing only the
decoder's skip weight `gamma` (LUCID default 0.2; 0 turns the skip path off). Same seed for every
run of an image, so the only difference is the skip path.

Writes, under --output_dir:
  gamma-<g>/<key>.png      restored images per gamma
  sign_crops.jpg           sign crops side by side (input | each gamma | target), when masks exist
  metrics.json             per-gamma means: change vs default inside/outside the sign, sign sharpness,
                           and MSE vs target (whole image and sign) when targets exist

Example:
  python scripts/skip_path_test.py --input_dir data/train/input --target_dir data/train/output \
      --mask_dir ../data_v2/train/mask --output_dir runs/skip-path-test --gammas 0.2 0 0.4 \
      --mixed_precision fp16 --local_files_only
"""
import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from accelerate.utils import set_seed
from PIL import Image, ImageDraw, ImageFilter

from lucid_controlnet.cli import add_model_arguments, model_kwargs, to_pil
from lucid_controlnet.data import PairedSigns
from lucid_controlnet.model import LUCIDControlNetModel


def load(path, size, mode="RGB"):
    image = Image.open(path).convert(mode).resize(size, Image.Resampling.BICUBIC)
    return np.asarray(image, dtype=np.float32) / 255


def sharpness(rgb, mask):
    """Variance of the Laplacian inside the mask (higher = more fine detail)."""
    gray = Image.fromarray(np.rint(rgb.mean(-1) * 255).astype(np.uint8))
    lap = np.asarray(gray.filter(ImageFilter.Kernel((3, 3), [0, 1, 0, 1, -4, 1, 0, 1, 0], 1, 128)),
                     dtype=np.float32) - 128
    return float(lap[mask].var()) if mask.any() else float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_arguments(parser)
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--target_dir", help="Optional targets with the same file names")
    parser.add_argument("--mask_dir", help="Optional sign masks (white sign) with the same file names")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--gammas", type=float, nargs="+", default=[0.2, 0.0, 0.4])
    parser.add_argument("--limit", type=int, default=0, help="Use only the first N images (0 = all)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"], default="no")
    args = parser.parse_args()
    if 0.2 not in args.gammas:
        args.gammas = [0.2, *args.gammas]  # the default is the reference for every comparison
    device = torch.device(args.device)
    if device.type != "cuda" and args.mixed_precision != "no":
        parser.error("Use --mixed_precision no on CPU")
    dtype = {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.mixed_precision]
    output = Path(args.output_dir)

    dataset = PairedSigns(args.input_dir, resolution=args.resolution)
    model = LUCIDControlNetModel(**model_kwargs(args, frozen_dtype=dtype))
    model.controlnet.to(dtype=dtype)
    model.to(device).eval()
    decoder = model.vae.decoder

    keys, done = [], 0
    for item in dataset:
        if args.limit and done >= args.limit:
            break
        for gamma in args.gammas:
            decoder.gamma = gamma
            set_seed(args.seed)  # identical scheduler noise for every gamma
            autocast = torch.autocast(device_type="cuda", dtype=dtype) if dtype != torch.float32 else nullcontext()
            with torch.no_grad(), autocast:
                result = model(item["input"].unsqueeze(0).to(device), prompt=args.prompt, conditioning_scale=0.0)
            destination = output / f"gamma-{gamma:g}" / f"{item['key']}.png"
            destination.parent.mkdir(parents=True, exist_ok=True)
            to_pil(result["enhanced_image"][0]).save(destination)
        decoder.gamma = 0.2
        keys.append(item["key"])
        done += 1
        print(f"{item['key']}: {len(args.gammas)} runs", flush=True)

    size = (args.resolution, args.resolution)
    per_gamma = {g: {"change_vs_default_sign": [], "change_vs_default_outside": [], "sign_sharpness": [],
                     "mse_target": [], "mse_target_sign": []} for g in args.gammas}
    crops = []
    for key in keys:
        mask_path = Path(args.mask_dir) / f"{key}.png" if args.mask_dir else None
        mask = load(mask_path, size, "L") > 0.5 if mask_path and mask_path.is_file() else None
        target_path = Path(args.target_dir) / f"{key}.png" if args.target_dir else None
        target = load(target_path, size) if target_path and target_path.is_file() else None
        reference = load(output / "gamma-0.2" / f"{key}.png", size)
        row = []
        for gamma in args.gammas:
            image = load(output / f"gamma-{gamma:g}" / f"{key}.png", size)
            stats = per_gamma[gamma]
            difference = np.abs(image - reference).mean(-1) * 255
            if mask is not None and mask.any():
                stats["change_vs_default_sign"].append(float(difference[mask].mean()))
                stats["change_vs_default_outside"].append(float(difference[~mask].mean()))
                stats["sign_sharpness"].append(sharpness(image, mask))
            if target is not None:
                error = ((image - target) ** 2).mean(-1)
                stats["mse_target"].append(float(error.mean()))
                if mask is not None and mask.any():
                    stats["mse_target_sign"].append(float(error[mask].mean()))
            row.append(image)
        if mask is not None and mask.any():
            ys, xs = np.nonzero(mask)
            pad = 12
            box = (max(xs.min() - pad, 0), max(ys.min() - pad, 0),
                   min(xs.max() + pad, size[0] - 1), min(ys.max() + pad, size[1] - 1))
            panels = [load(Path(args.input_dir) / f"{key}.png", size), *row] + ([target] if target is not None else [])
            crops.append((key, [Image.fromarray(np.rint(p * 255).astype(np.uint8)).crop(box) for p in panels]))

    summary = {f"gamma={g:g}": {name: (round(float(np.nanmean(values)), 6) if values else None)
                                for name, values in stats.items()}
               for g, stats in per_gamma.items()}
    summary["images"] = len(keys)
    summary["notes"] = ("change_vs_default_* = mean |output - gamma 0.2 output| in 0-255; sign_sharpness = "
                        "Laplacian variance inside the sign mask; mse_target* use --target_dir.")
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))

    if crops:
        cell = 192
        columns = ["input", *[f"gamma {g:g}" for g in args.gammas]] + (["target"] if args.target_dir else [])
        sheet = Image.new("RGB", (cell * len(columns), 20 + cell * len(crops)), "white")
        draw = ImageDraw.Draw(sheet)
        for index, name in enumerate(columns):
            draw.text((index * cell + 4, 4), name, fill="black")
        for row_index, (key, panels) in enumerate(crops):
            for column, panel in enumerate(panels):
                panel = panel.copy()
                panel.thumbnail((cell, cell))
                sheet.paste(panel, (column * cell, 20 + row_index * cell))
            draw.text((4, 22 + row_index * cell), key, fill="yellow")
        sheet.save(output / "sign_crops.jpg", quality=90)
        print("Sheet:", output / "sign_crops.jpg")


if __name__ == "__main__":
    main()
