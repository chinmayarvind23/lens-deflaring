"""Build the fixed evaluation bundle for the 61 real photos (one zip for the final evaluation).

Everything every model is scored against is decided here, once, independent of any model:

  eval61/input/<key>.png        flared photos (512x512)
  eval61/target/<key>.png       reference targets (LUCID + ChatGPT sign repair; see SESSION_LOG)
  eval61/sign_mask/<key>.png    binary sign masks; all black where a photo has no marked sign
  eval61/flare_mask/<key>.png   binary flare masks derived from input vs target (heuristic, below)
  eval61/geo/<key>.npy          OSMGraphCLIP location vectors (geographic model only)
  eval61/splits.json            photo groups for reporting (e.g. photos run 2 trained on)
  eval61/annotations.json       optional verified sign text + boxes, copied when supplied
  eval61/manifest.json          file hashes and how the masks were made

Flare mask heuristic: luminance(input) - luminance(target), Gaussian blur radius 4, threshold 0.12, then a
morphological close (9 px) and open (5 px). It marks where the flared photo is clearly brighter than its
target, i.e. glow around light sources. It is the same for every model, which is what the evaluator needs
for a fair PSNRflare / PSNRbackground; it is not a ground-truth flare segmentation.

Example:
  python3 scripts/prepare_eval_bundle.py --test61 /path/test61 --geo ../infer-geo-61/geo-train ../infer-geo-61/geo-val \
      --run2_train_inputs ../data_v2/train/input --out ../eval61.zip
"""
import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

FLARE = {"blur_radius": 4, "threshold": 0.12, "close_px": 9, "open_px": 5}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def luminance(array):
    return array @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def flare_mask(input_path, target_path):
    image = np.asarray(Image.open(input_path).convert("RGB"), np.float32) / 255
    target = np.asarray(Image.open(target_path).convert("RGB"), np.float32) / 255
    difference = np.clip(luminance(image) - luminance(target), 0, 1)
    smooth = Image.fromarray(np.uint8(np.rint(difference * 255))).filter(ImageFilter.GaussianBlur(FLARE["blur_radius"]))
    mask = Image.fromarray(np.uint8((np.asarray(smooth, np.float32) / 255 > FLARE["threshold"]) * 255))
    close, opening = FLARE["close_px"], FLARE["open_px"]
    mask = mask.filter(ImageFilter.MaxFilter(close)).filter(ImageFilter.MinFilter(close))
    mask = mask.filter(ImageFilter.MinFilter(opening)).filter(ImageFilter.MaxFilter(opening))
    return Image.fromarray(np.uint8((np.asarray(mask) > 127) * 255), mode="L")


def binary_mask(path, size):
    mask = Image.open(path).convert("L")
    if mask.size != size:
        raise ValueError(f"Mask size {mask.size} differs from image size {size}: {path}")
    return Image.fromarray(np.uint8((np.asarray(mask) > 127) * 255), mode="L")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test61", type=Path, required=True, help="Folder with input/, target/ and mask/")
    parser.add_argument("--geo", type=Path, nargs="+", required=True, help="Folders of <key>.npy location vectors")
    parser.add_argument("--run2_train_inputs", type=Path, required=True,
                        help="Input folder run 2 was trained from (data_v2/train/input)")
    parser.add_argument("--annotations", type=Path, help="Optional verified sign annotations JSON")
    parser.add_argument("--out", type=Path, required=True, help="Output zip path")
    args = parser.parse_args()

    keys = sorted(path.stem for path in (args.test61 / "input").glob("*.png"))
    if not keys:
        raise SystemExit("No input PNGs found")
    targets = {path.stem for path in (args.test61 / "target").glob("*.png")}
    if targets != set(keys):
        raise SystemExit(f"Inputs and targets differ: {sorted(set(keys) ^ targets)[:8]}")
    geo = {}
    for folder in args.geo:
        for path in folder.glob("*.npy"):
            if path.stem in geo:
                raise SystemExit(f"Duplicate location vector for {path.stem}")
            geo[path.stem] = path
    if set(geo) != set(keys):
        raise SystemExit(f"Location vectors do not match photos: {sorted(set(keys) ^ set(geo))[:8]}")

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary) / "eval61"
        for name in ("input", "target", "sign_mask", "flare_mask", "geo"):
            (root / name).mkdir(parents=True)
        no_sign_mask, flare_fraction = [], {}
        for key in keys:
            source, target = args.test61 / "input" / f"{key}.png", args.test61 / "target" / f"{key}.png"
            size = Image.open(source).size
            if Image.open(target).size != size:
                raise SystemExit(f"Input and target sizes differ for {key}")
            shutil.copy2(source, root / "input" / f"{key}.png")
            shutil.copy2(target, root / "target" / f"{key}.png")
            mask_path = args.test61 / "mask" / f"{key}.png"
            if mask_path.exists():
                mask = binary_mask(mask_path, size)
                mask.save(root / "sign_mask" / f"{key}.png")
                if not np.asarray(mask).any():
                    no_sign_mask.append(key)  # mask file exists but marks no sign
            else:
                no_sign_mask.append(key)
                Image.new("L", size, 0).save(root / "sign_mask" / f"{key}.png")
            flare = flare_mask(source, target)
            flare.save(root / "flare_mask" / f"{key}.png")
            flare_fraction[key] = float((np.asarray(flare) > 0).mean())
            shutil.copy2(geo[key], root / "geo" / f"{key}.npy")

        run2_seen = sorted(set(keys) & {path.stem for path in args.run2_train_inputs.glob("*.png")})
        splits = {
            "all": keys,
            "unseen_by_all_models": sorted(set(keys) - set(run2_seen)),
            "run2_training_photos": run2_seen,
            "with_sign_mask": sorted(set(keys) - set(no_sign_mask)),
            "notes": "Run 2 was trained on augmented versions of run2_training_photos. Base LUCID, run 4, the "
                     "geographic run and run 5 were trained on none of these photos.",
        }
        (root / "splits.json").write_text(json.dumps(splits, indent=1) + "\n")
        if args.annotations:
            shutil.copy2(args.annotations, root / "annotations.json")
        manifest = {
            "photos": len(keys), "photos_without_sign_mask": no_sign_mask,
            "flare_mask_method": "luminance(input) - luminance(target), Gaussian blur, threshold, close, open",
            "flare_mask_parameters": FLARE,
            "flare_mask_fraction": {"mean": float(np.mean(list(flare_fraction.values()))),
                                    "empty_masks": sorted(k for k, v in flare_fraction.items() if v == 0),
                                    "per_image": flare_fraction},
            "files": {str(path.relative_to(root)): sha256(path) for path in sorted(root.rglob("*")) if path.is_file()},
        }
        (root / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.out, "w", zipfile.ZIP_STORED) as archive:
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(root.parent))
    print(f"{len(keys)} photos; no sign mask: {no_sign_mask}; run 2 saw {len(run2_seen)}; "
          f"unseen by all: {len(splits['unseen_by_all_models'])}; empty flare masks: "
          f"{manifest['flare_mask_fraction']['empty_masks']}")
    print(f"Wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB), sha256 {sha256(args.out)}")


if __name__ == "__main__":
    main()
