"""Restore a folder with frozen LUCID and an optional trained ControlNet branch."""
import argparse
import math
from contextlib import nullcontext
from pathlib import Path

import torch
from accelerate.utils import set_seed
from PIL import Image

from lucid_controlnet.cli import add_model_arguments, model_kwargs, to_pil
from lucid_controlnet.data import PairedSigns
from lucid_controlnet.geography import geographic_kwargs, validate_geo_arguments
from lucid_controlnet.model import LUCIDControlNetModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--control_dir")
    parser.add_argument("--mask_dir", help="Sign masks for a --mask_hint checkpoint; photos without one get "
                                           "an empty mask")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--controlnet_checkpoint", help="Omit to run frozen base LUCID")
    parser.add_argument("--conditioning_scale", type=float, default=1.0)
    parser.add_argument("--save_baseline", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"], default="no")
    args = parser.parse_args()
    validate_geo_arguments(args, parser)
    if args.geo_embedding_dim and not args.controlnet_checkpoint:
        parser.error("Geographic inference requires --controlnet_checkpoint")
    if args.mask_hint and not args.mask_dir:
        parser.error("--mask_hint requires --mask_dir")
    if args.mask_dir and not args.mask_hint:
        parser.error("--mask_dir is only used with --mask_hint")
    if not math.isfinite(args.conditioning_scale) or args.conditioning_scale < 0:
        parser.error("--conditioning_scale must be nonnegative")
    output_dir = Path(args.output_dir).resolve()
    for source in (args.input_dir, args.control_dir, args.mask_dir, args.geo_embeddings_dir):
        if source and (output_dir == Path(source).resolve() or Path(source).resolve() in output_dir.parents
                       or output_dir in Path(source).resolve().parents):
            parser.error("--output_dir must not overlap input/control directories")
    device = torch.device(args.device)
    if device.type != "cuda" and args.mixed_precision != "no":
        parser.error("Use --mixed_precision no on CPU")
    dtype = {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.mixed_precision]
    dataset = PairedSigns(args.input_dir, control_dir=args.control_dir, mask_dir=args.mask_dir,
                          resolution=args.resolution, geo_embeddings_dir=args.geo_embeddings_dir,
                          geo_embedding_dim=args.geo_embedding_dim, missing_masks_are_empty=True)
    model = LUCIDControlNetModel(**model_kwargs(args, frozen_dtype=dtype))
    if args.controlnet_checkpoint:
        model.load_controlnet(args.controlnet_checkpoint)
    # Inference needs no fp32 optimizer/master copy of the trainable branch.
    model.controlnet.to(dtype=dtype)
    model.to(device).eval()
    set_seed(args.seed)
    for item in dataset:
        autocast = torch.autocast(device_type="cuda", dtype=dtype) if dtype != torch.float32 else nullcontext()
        with torch.no_grad(), autocast:
            result = model(item["input"].unsqueeze(0).to(device),
                           control_image=item["control"].unsqueeze(0).to(device), prompt=args.prompt,
                           conditioning_scale=args.conditioning_scale if args.controlnet_checkpoint else 0.0,
                           return_baseline=args.save_baseline,
                           hint_mask=item["mask"].unsqueeze(0).to(device) if args.mask_hint else None,
                           **geographic_kwargs(item, device, batched=False))
        size = tuple(item["original_size"].tolist())
        for name, folder in [("enhanced_image", "restored"), ("baseline_image", "baseline")]:
            if name not in result:
                continue
            destination = output_dir / folder / f"{item['key']}.png"
            destination.parent.mkdir(parents=True, exist_ok=True)
            to_pil(result[name][0]).resize(size, Image.Resampling.LANCZOS).save(destination)
        print(f"Restored {item['key']} at {size[0]}x{size[1]}", flush=True)


if __name__ == "__main__":
    main()
