"""Build a training set with several synthetic-flare versions of each photo.

Each variant takes the raw photo into LUCID's frame (short side to 512, centre crop, as LUCID's own
preprocessing does) and adds one random Flare7K++ compound pattern at a bright light, using the same
synthesis as scripts/augment_flares.py. The target and sign mask for every variant are copied from an
existing paired dataset (for example data_v2/train), whose targets are in the same LUCID frame.
Validation pairs are copied unchanged, so results stay comparable with earlier runs.

Example (on the training machine):
  python scripts/download_flare7k.py --output_dir .lucid-work/Flare7Kpp --archive .lucid-work/Flare7Kpp.zip
  python scripts/make_flare_variants.py --raw_dir raw --base data_v2/train \
      --flare_root .lucid-work/Flare7Kpp --variants 5 --out data/train
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from augment_flares import collect_flares, image_paths, make_candidate, read_photo, sample_light_color, to_array  # noqa: E402

SIZE = 512


def lucid_frame(image):
    """Short side to 512, then the centre 512x512 square, as LUCID's preprocess_pil_image does."""
    scale = SIZE / min(image.size)
    resized = image.resize((max(SIZE, round(image.width * scale)), max(SIZE, round(image.height * scale))),
                           Image.Resampling.BICUBIC)
    left, top = (resized.width - SIZE) // 2, (resized.height - SIZE) // 2
    return resized.crop((left, top, left + SIZE, top + SIZE))


def bright_spots(image, count=3, spacing=40):
    """Up to `count` distinct bright locations (lights), brightest first."""
    values = to_array(image.filter(ImageFilter.GaussianBlur(2)))
    brightness = values @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    spots = []
    for index in np.argsort(brightness, axis=None)[::-1]:
        y, x = np.unravel_index(index, brightness.shape)
        if all((x - sx) ** 2 + (y - sy) ** 2 >= spacing ** 2 for sx, sy in spots):
            spots.append((int(x), int(y)))
            if len(spots) == count:
                break
    return spots


def glare_fraction(source, image, level=242):
    """Share of pixels the flare newly blows out to near white (a large value means a burst flare)."""
    before = np.asarray(source.convert("RGB")).max(axis=2)
    after = np.asarray(image.convert("RGB")).max(axis=2)
    return float(np.mean((after >= level) & (before < level)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--raw_dir", type=Path, required=True, help="Folder with the original photos (searched recursively)")
    parser.add_argument("--base", type=Path, required=True, help="Paired dataset with input/, output/, mask/ and optional val/")
    parser.add_argument("--flare_root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", type=int, default=5, help="New flare versions per training photo")
    parser.add_argument("--keep_base_input", action=argparse.BooleanOptionalAction, default=True,
                        help="Also keep the base dataset's own input as one more variant")
    parser.add_argument("--strength_min", type=float, default=1.0)
    parser.add_argument("--strength_max", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_glare", type=float, default=0.01,
                        help="Redraw a flare that newly blows out more than this share of pixels (burst flares)")
    parser.add_argument("--max_tries", type=int, default=30)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f"{args.out} already exists; choose a new folder")
    if args.variants < 1 or not 0 < args.strength_min <= args.strength_max:
        parser.error("--variants must be positive and 0 < strength_min <= strength_max")

    raw = {path.stem: path for path in image_paths(args.raw_dir)}
    flares = collect_flares(args.flare_root)
    rng = np.random.default_rng(args.seed)
    keys = sorted(path.stem for path in (args.base / "input").glob("*.png"))
    missing = [key for key in keys if key not in raw]
    if missing:
        parser.error(f"No raw photo for: {missing}")
    has_masks = (args.base / "mask").is_dir()
    folders = ["input", "output"] + (["mask"] if has_masks else [])
    for name in folders:
        (args.out / name).mkdir(parents=True)

    manifest = {"flare_root": str(args.flare_root.resolve()), "flare_patterns": len(flares), "seed": args.seed,
                "variants_per_photo": args.variants, "keep_base_input": args.keep_base_input,
                "max_glare": args.max_glare, "pairs": []}
    for key in keys:
        photo, _, _ = read_photo(raw[key])
        source = lucid_frame(photo)
        spots = bright_spots(source)
        names = []
        if args.keep_base_input:
            name = f"{key}__f0.png"
            shutil.copy2(args.base / "input" / f"{key}.png", args.out / "input" / name)
            names.append(name)
            manifest["pairs"].append({"name": name, "key": key, "source": "base input"})
        for variant in range(1, args.variants + 1):
            for attempt in range(1, args.max_tries + 1):
                light = spots[int(rng.integers(len(spots)))]
                color, _ = sample_light_color(source, light)
                flare = flares[int(rng.integers(len(flares)))]
                strength = float(rng.uniform(args.strength_min, args.strength_max))
                seed = int(rng.integers(2**31))
                candidate = make_candidate(source, flare, light, color, strength, seed)
                glare = glare_fraction(source, candidate["image"])
                if glare <= args.max_glare:
                    break
            else:
                raise RuntimeError(f"{key}: no flare under --max_glare {args.max_glare} in {args.max_tries} tries")
            candidate["metadata"].update(glare_fraction=glare, attempts=attempt)
            name = f"{key}__f{variant}.png"
            candidate["image"].save(args.out / "input" / name)
            names.append(name)
            manifest["pairs"].append({"name": name, "key": key, "source": str(raw[key]), **candidate["metadata"]})
        for name in names:
            for folder in folders[1:]:
                shutil.copy2(args.base / folder / f"{key}.png", args.out / folder / name)
        print(f"{key}: {len(names)} inputs", flush=True)

    if (args.base / "val").is_dir():
        shutil.copytree(args.base / "val", args.out / "val")
    (args.out / "flare_variants_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"Wrote {len(manifest['pairs'])} training pairs from {len(keys)} photos to {args.out}")


if __name__ == "__main__":
    main()
