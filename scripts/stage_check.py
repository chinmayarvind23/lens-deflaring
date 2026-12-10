"""Where does base LUCID damage sign text? Save each stage's image for the same photo.

For every input (frozen base LUCID, no ControlNet, fixed seed) this saves:
  background/   stage 1: the flare network's flare-free background estimate
  flare/        stage 1: the flare layer it removed
  processed/    stage 1 output actually fed to diffusion (background + colour fix + noise injection)
  vae_input/    the input sent through LUCID's VAE only (encode -> decode with its own skips), no U-Net
  vae_processed/ the processed image through the VAE only: what LUCID would output if the U-Net did nothing
  lucid/        the full LUCID output

and, when masks exist, stage_crops.jpg (sign crops: input | flare | background | processed | vae_input |
vae_processed | lucid | target) and metrics.json (per stage, inside the sign mask: brightness-matched
MSE vs the input, i.e. how much the sign's structure changed; MSE vs target; sharpness).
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

STAGES = ["flare", "background", "processed", "vae_input", "vae_processed", "lucid"]


def load(path, size, mode="RGB"):
    return np.asarray(Image.open(path).convert(mode).resize(size, Image.Resampling.BICUBIC), dtype=np.float32) / 255


def sharpness(rgb, mask):
    gray = Image.fromarray(np.rint(rgb.mean(-1) * 255).astype(np.uint8))
    lap = np.asarray(gray.filter(ImageFilter.Kernel((3, 3), [0, 1, 0, 1, -4, 1, 0, 1, 0], 1, 128)),
                     dtype=np.float32) - 128
    return float(lap[mask].var())


def matched_mse(image, reference, mask):
    """MSE after a per-channel gain fit inside the mask: structure change, not brightness change."""
    a, b = image[mask], reference[mask]
    gain = (a * b).sum(0) / ((a * a).sum(0) + 1e-8)
    return float(((np.clip(a * gain, 0, 1) - b) ** 2).mean())


@torch.no_grad()
def vae_round_trip(model, image):
    """Encode and decode with LUCID's VAE and its encoder->decoder skips; no diffusion step."""
    with torch.autocast(device_type=image.device.type, enabled=False):
        x = image.float() * 2 - 1
        z = model.vae.encode(x).latent_dist.mode()
        model.vae.decoder.incoming_skip_acts = tuple(model.vae.encoder.current_down_blocks)
        out = model.vae.decode(z).sample
    return (out.clamp(-1, 1) * 0.5 + 0.5)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_arguments(parser)
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--target_dir")
    parser.add_argument("--mask_dir")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"], default="no")
    args = parser.parse_args()
    device = torch.device(args.device)
    dtype = {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.mixed_precision]
    output = Path(args.output_dir)

    dataset = PairedSigns(args.input_dir, resolution=args.resolution)
    model = LUCIDControlNetModel(**model_kwargs(args, frozen_dtype=dtype))
    model.controlnet.to(dtype=dtype)
    model.to(device).eval()

    keys = []
    for item in dataset:
        image = item["input"].unsqueeze(0).to(device)
        set_seed(args.seed)
        autocast = torch.autocast(device_type="cuda", dtype=dtype) if dtype != torch.float32 else torch.autocast("cpu", enabled=False)
        with torch.no_grad(), autocast:
            result = model(image, prompt=args.prompt, conditioning_scale=0.0)
        panels = {"flare": result["flare"][0], "background": result["background"][0],
                  "processed": result["processed_lq_image"][0], "lucid": result["enhanced_image"][0],
                  "vae_input": vae_round_trip(model, image),
                  "vae_processed": vae_round_trip(model, result["processed_lq_image"])}
        for name, tensor in panels.items():
            destination = output / name / f"{item['key']}.png"
            destination.parent.mkdir(parents=True, exist_ok=True)
            to_pil(tensor).save(destination)
        keys.append(item["key"])
        print(item["key"], flush=True)

    size = (args.resolution, args.resolution)
    stats = {stage: {"sign_change_vs_input": [], "sign_mse_target": [], "sign_sharpness": []}
             for stage in ["input", *STAGES]}
    crops = []
    for key in keys:
        mask_path = Path(args.mask_dir) / f"{key}.png" if args.mask_dir else None
        if not (mask_path and mask_path.is_file()):
            continue
        mask = load(mask_path, size, "L") > 0.5
        if not mask.any():
            continue
        source = load(Path(args.input_dir) / f"{key}.png", size)
        target_path = Path(args.target_dir) / f"{key}.png" if args.target_dir else None
        target = load(target_path, size) if target_path and target_path.is_file() else None
        images = {"input": source, **{stage: load(output / stage / f"{key}.png", size) for stage in STAGES}}
        for stage, image in images.items():
            stats[stage]["sign_change_vs_input"].append(matched_mse(image, source, mask))
            stats[stage]["sign_sharpness"].append(sharpness(image, mask))
            if target is not None:
                stats[stage]["sign_mse_target"].append(float(((image - target) ** 2).mean(-1)[mask].mean()))
        ys, xs = np.nonzero(mask)
        box = (max(xs.min() - 12, 0), max(ys.min() - 12, 0), min(xs.max() + 12, size[0] - 1), min(ys.max() + 12, size[1] - 1))
        row = [images["input"], *[images[s] for s in STAGES]] + ([target] if target is not None else [])
        crops.append((key, [Image.fromarray(np.rint(p * 255).astype(np.uint8)).crop(box) for p in row]))

    summary = {stage: {name: (round(float(np.mean(values)), 6) if values else None) for name, values in values_by.items()}
               for stage, values_by in stats.items()}
    summary["images_with_masks"] = len(crops)
    summary["notes"] = ("sign_change_vs_input = brightness-matched MSE vs the flared input inside the sign mask "
                        "(structure change); sign_mse_target = MSE vs target inside the mask; sign_sharpness = "
                        "Laplacian variance inside the mask.")
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))

    if crops:
        cell = 160
        columns = ["input", *STAGES] + (["target"] if args.target_dir else [])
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
        sheet.save(output / "stage_crops.jpg", quality=90)
        print("Sheet:", output / "stage_crops.jpg")


if __name__ == "__main__":
    main()
