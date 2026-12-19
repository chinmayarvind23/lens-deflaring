import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate_evaluation import SEED, bootstrap_ci, describe, fmt, markdown_table, sign_test, write_csv  # noqa: E402

METRICS = [("g_psnr", "glare"), ("global_psnr", "global")]


def flare7k_extract_mask(segmentation):
    """Flare7K's extract_mask: HxWx3 uint8 RGB colour mask -> float masks in [0, 1]."""
    rgb = segmentation.astype(np.float64)
    return {"glare": rgb[..., 1] / 255.0,
            "streak": (rgb[..., 0] - rgb[..., 1]) / 255.0,
            "global": (255.0 - rgb[..., 2]) / 255.0}


def flare7k_masked_psnr(image_a, image_b, mask):
    """Flare7K's compare_score region term for uint8 HxWx3 images and an HxW float mask.

    Returns None for an empty mask (Flare7K skips such photos) and inf for a perfect match.
    """
    mask = np.asarray(mask, dtype=np.float64)
    area = mask.sum() / mask.size
    if area <= 0:
        return None
    weighted = mask[..., None]
    a = image_a.astype(np.float64) * weighted
    b = image_b.astype(np.float64) * weighted
    mse = np.mean((a - b) ** 2) / (255.0 ** 2 * area)
    return math.inf if mse == 0 else 10.0 * math.log10(1.0 / mse)


def luminance(image):
    rgb = image.astype(np.float64) / 255.0
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def light_source_mask(input_image, threshold=0.97, dilate=9):
    bright = Image.fromarray(((luminance(input_image) >= threshold) * 255).astype(np.uint8))
    opened = bright.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    return np.asarray(opened.filter(ImageFilter.MaxFilter(dilate))) > 127


def colour_mask(light, glare):
    """Encode masks in Flare7K's colour format (light source wins where both are set)."""
    out = np.zeros(light.shape + (3,), dtype=np.uint8)
    out[glare] = (255, 255, 0)
    out[light] = (0, 0, 255)
    return out


def load(path):
    return np.asarray(Image.open(path).convert("RGB"))


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", type=Path, required=True, help="Extracted eval61/ folder")
    parser.add_argument("--outputs", type=Path, required=True, help="Folder with <model>/<seed>/restored/*.png")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", default=["seed42"])
    parser.add_argument("--reference", default="base")
    parser.add_argument("--splits", type=Path, help="splits.json to group by (default: the bundle's)")
    parser.add_argument("--light_threshold", type=float, default=0.97)
    parser.add_argument("--light_dilate", type=int, default=9)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    (args.out / "masks").mkdir(parents=True, exist_ok=True)
    splits = json.loads((args.splits or args.bundle / "splits.json").read_text())
    groups = {name: keys for name, keys in splits.items() if isinstance(keys, list)}
    keys = sorted(p.stem for p in (args.bundle / "input").glob("*.png"))

    rows, mask_rows = [], []
    for key in keys:
        source = load(args.bundle / "input" / f"{key}.png")
        target = load(args.bundle / "target" / f"{key}.png")
        flare = np.asarray(Image.open(args.bundle / "flare_mask" / f"{key}.png").convert("L")) > 127
        light = light_source_mask(source, args.light_threshold, args.light_dilate)
        segmentation = colour_mask(light, flare & ~light)
        Image.fromarray(segmentation).save(args.out / "masks" / f"{key}.png")
        masks = flare7k_extract_mask(segmentation)
        mask_rows.append({"key": key, "light_fraction": float(light.mean()),
                          "glare_fraction": float(masks["glare"].mean())})
        candidates = [("input", "-", source)] + [
            (model, seed, args.outputs / model / seed / "restored" / f"{key}.png")
            for model in args.models for seed in args.seeds]
        for model, seed, image in candidates:
            if isinstance(image, Path):
                if not image.exists():
                    continue
                image = load(image)
            if image.shape != target.shape:
                raise ValueError(f"{model}/{seed}/{key}: shape {image.shape} != target {target.shape}")
            rows.append({"model": model, "seed": seed, "key": key,
                         **{name: flare7k_masked_psnr(image, target, masks[region]) for name, region in METRICS}})
    write_csv(args.out / "per_image.csv", rows)
    write_csv(args.out / "mask_fractions.csv", mask_rows)

    rng = np.random.default_rng(SEED)
    models = ["input", *args.models]
    main_seed = args.seeds[0]

    def scores(model, metric, seed=None):
        seed = "-" if model == "input" else (seed or main_seed)
        return {r["key"]: r[metric] for r in rows if r["model"] == model and r["seed"] == seed}

    def seed_mean(model, metric):
        if model == "input" or len(args.seeds) == 1:
            return scores(model, metric)
        per_seed = [scores(model, metric, seed) for seed in args.seeds]
        out = {}
        for key in per_seed[0]:
            values = [s.get(key) for s in per_seed]
            out[key] = None if any(v is None for v in values) else float(np.mean(values))
        return out

    report = ["# Flare7K-style flare PSNR on the 61 real photos", "",
              "G-PSNR = PSNR inside the glare region (flare region minus light sources); Global-PSNR = PSNR over "
              "the whole image minus light sources. Formula and averaging follow the official Flare7K evaluate.py; "
              "masks are automatic (see masks/), not hand-labelled, and S-PSNR (streaks) is not computed. "
              f"Main seed: {main_seed}" + (f"; 'seed-mean' columns average PSNR over {', '.join(args.seeds)}."
                                          if len(args.seeds) > 1 else "."), "",
              f"Light-source mask: input luminance >= {args.light_threshold}, open 3 px, dilate {args.light_dilate} px. "
              f"Mean light fraction {np.mean([m['light_fraction'] for m in mask_rows]):.4f}, mean glare fraction "
              f"{np.mean([m['glare_fraction'] for m in mask_rows]):.4f}; photos with empty glare: "
              f"{', '.join(m['key'] for m in mask_rows if m['glare_fraction'] == 0) or 'none'}.", ""]
    summary, paired = [], []
    for group, group_keys in groups.items():
        group_keys = [k for k in group_keys if k in keys]
        if not group_keys:
            continue
        report += [f"## Group `{group}` ({len(group_keys)} photos)", ""]
        table = []
        for model in models:
            row = [model]
            for metric, _ in METRICS:
                for label, values in (("main", scores(model, metric)), ("seed-mean", seed_mean(model, metric))):
                    if label == "seed-mean" and len(args.seeds) == 1:
                        continue
                    stats = describe([values.get(k) for k in group_keys if values.get(k) is not None], rng)
                    if stats:
                        summary.append({"group": group, "model": model, "metric": metric, "seeds": label, **stats})
                    row.append(stats["mean"] if stats else None)
                    if label == "main":
                        row.append(f"[{fmt(stats['ci_low'], 2)}, {fmt(stats['ci_high'], 2)}] n={stats['n']}"
                                   if stats else None)
            table.append(row)
        header = ["model"]
        for metric, _ in METRICS:
            header += [f"{metric} ↑", "95% CI, n"] + (["seed-mean"] if len(args.seeds) > 1 else [])
        report += [markdown_table(header, table), ""]

        reference = {m: scores(args.reference, m) for m, _ in METRICS}
        lines = []
        for model in models:
            if model == args.reference:
                continue
            for metric, _ in METRICS:
                values = scores(model, metric)
                pairs = [(values.get(k), reference[metric].get(k)) for k in group_keys]
                pairs = [(a, b) for a, b in pairs if a is not None and b is not None
                         and math.isfinite(a) and math.isfinite(b)]
                if len(pairs) < 2:
                    continue
                differences = np.array([a - b for a, b in pairs])
                wins, losses = int((differences > 0).sum()), int((differences < 0).sum())
                low, high = bootstrap_ci(differences, rng)
                entry = {"group": group, "model": model, "reference": args.reference, "metric": metric,
                         "n": len(pairs), "mean_difference": float(differences.mean()), "ci_low": low,
                         "ci_high": high, "wins": wins, "ties": len(pairs) - wins - losses, "losses": losses,
                         "sign_test_p": sign_test(wins, losses)}
                paired.append(entry)
                lines.append([model, metric, entry["n"], entry["mean_difference"], low, high, wins,
                              entry["ties"], losses, entry["sign_test_p"]])
        report += [f"Paired against `{args.reference}` ({main_seed}; difference = model − {args.reference}, dB):", "",
                   markdown_table(["model", "metric", "n", "mean diff", "CI low", "CI high", "wins", "ties",
                                   "losses", "sign-test p"], lines), ""]
    write_csv(args.out / "summary.csv", summary)
    write_csv(args.out / f"paired_vs_{args.reference}.csv", paired)
    (args.out / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Wrote {args.out / 'report.md'}")


if __name__ == "__main__":
    main()
