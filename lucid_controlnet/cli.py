"""Shared command-line defaults and image export helpers."""
from pathlib import Path

import numpy as np
from PIL import Image


CHECKPOINT_ROOT = Path(__file__).resolve().parents[1] / "code" / "LUCID" / "checkpoints"


def add_model_arguments(parser):
    parser.add_argument("--base_model_name_or_path", default=str(CHECKPOINT_ROOT / "sd-turbo"))
    parser.add_argument("--lucid_checkpoint", default=str(CHECKPOINT_ROOT / "LUCID_main/model_40000.pkl"))
    parser.add_argument("--flare_checkpoint", default=str(CHECKPOINT_ROOT / "Flare_Disentangle/latest.pth"))
    parser.add_argument("--timestep", type=int, default=199)
    parser.add_argument("--prompt", default="enhance this low-light image")
    parser.add_argument("--disable_colorfix", action="store_true")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)


def model_kwargs(args, frozen_dtype=None):
    return dict(base_model_name_or_path=args.base_model_name_or_path,
                lucid_checkpoint=args.lucid_checkpoint, flare_checkpoint=args.flare_checkpoint,
                timestep=args.timestep, enable_colorfix=not args.disable_colorfix,
                local_files_only=args.local_files_only, frozen_dtype=frozen_dtype,
                gradient_checkpointing=getattr(args, "gradient_checkpointing", False))


def to_pil(value):
    array = value.detach().float().clamp(0, 1).cpu().permute(1, 2, 0).numpy()
    return Image.fromarray(np.rint(array * 255).astype(np.uint8))
