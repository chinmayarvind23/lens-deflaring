"""Combine per-model evaluate_restoration.py reports into report-ready tables and figures.

Reads <eval_dir>/<model>/{scores.csv,per_image.json,summary.json} for each model and writes to --out:

  report.md                      all tables below, with metric directions and notes
  summary_<group>.csv            per model: n, mean, std, median, 95% bootstrap CI for each key metric
  paired_vs_<ref>_<group>.csv    per model vs the reference model on the same photos: mean difference, 95% CI,
                                 wins / ties / losses (in the metric's better direction), two-sided sign-test p
  text_<group>.csv               pooled CER, exact-match accuracy, digit changes (only with sign annotations)
  per_image_wide.csv             one row per photo, columns <model>.<metric> for the key metrics
  all_scores_long.csv            every numeric per-image field of every model: model,key,field,value
  sign_crops.jpg, full_images.jpg  figure sheets (input, each model, target) from the main seed's outputs

Groups come from the bundle's splits.json (e.g. all photos, photos unseen by every model).
Numbers are descriptive: 61 photos is a small sample, and every comparison is against constructed targets.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

KEY_METRICS = [
    ("psnr", "higher"), ("ssim", "higher"), ("lpips_vgg", "lower"),
    ("psnr_sign", "higher"), ("psnr_flare", "higher"), ("psnr_background", "higher"),
    ("musiq", "higher"), ("niqe", "lower"), ("brisque", "lower"),
    ("cer", "lower"), ("exact_sign_text_accuracy", "higher"),
    ("prediction_dispersion.mean_channel_std", "lower"),
    ("prediction_dispersion.sign_mean_channel_std", "lower"),
    ("residual_diagnostics.sign_predicted_flare_mean", None),
    ("residual_diagnostics.flare_region_predicted_flare_mean", None),
    ("residual_diagnostics.brightened_pixel_fraction_above_threshold", None),
]
BOOTSTRAP, SEED = 5000, 0


def number(value):
    if value in (None, "", "None"):
        return None
    if isinstance(value, str):
        if value in ("Infinity", "inf"):
            return math.inf
        if value in ("-Infinity", "-inf"):
            return -math.inf
        if value in ("True", "False"):
            return None
        try:
            value = float(value)
        except ValueError:
            return None
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def load_model(folder):
    with (folder / "scores.csv").open(newline="", encoding="utf-8") as stream:
        rows = {row["key"]: {field: number(value) for field, value in row.items() if field != "key"}
                for row in csv.DictReader(stream)}
    per_image = json.loads((folder / "per_image.json").read_text(encoding="utf-8"))["images"]
    signs = {image["key"]: image["signs"] for image in per_image}
    return rows, signs


def bootstrap_ci(values, rng):
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2 or not np.isfinite(values).all():
        return None, None
    means = values[rng.integers(0, len(values), size=(BOOTSTRAP, len(values)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def sign_test(wins, losses):
    n = wins + losses
    if n == 0:
        return None
    k = min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def describe(values, rng):
    finite = [v for v in values if v is not None and math.isfinite(v)]
    infinite = sum(1 for v in values if v is not None and not math.isfinite(v))
    if not finite and not infinite:
        return None
    if infinite:  # e.g. PSNR of a perfect image; keep it visible instead of averaging it away
        return {"n": len(finite) + infinite, "mean": math.inf, "std": None, "median": None,
                "ci_low": None, "ci_high": None, "infinite_values": infinite}
    low, high = bootstrap_ci(finite, rng)
    return {"n": len(finite), "mean": float(np.mean(finite)),
            "std": float(np.std(finite, ddof=1)) if len(finite) > 1 else None,
            "median": float(np.median(finite)), "ci_low": low, "ci_high": high, "infinite_values": 0}


def fmt(value, digits=4):
    if value is None:
        return "–"
    if isinstance(value, float) and not math.isfinite(value):
        return "∞"
    if isinstance(value, float):
        return f"{value:.{digits}f}" if abs(value) < 1000 else f"{value:.1f}"
    return str(value)


def write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(name for row in rows for name in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(fmt(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def text_scores(signs_by_key, keys):
    evaluated = [s for key in keys for s in signs_by_key.get(key, []) if s.get("scores") is not None]
    if not evaluated:
        return None
    characters = sum(s["scores"]["reference_chars"] for s in evaluated)
    edits = sum(s["scores"]["edits"] for s in evaluated)
    return {"evaluated_signs": len(evaluated), "reference_characters": characters, "character_edits": edits,
            "pooled_cer": edits / characters if characters else None,
            "exact_match_accuracy": sum(bool(s["scores"]["exact_match"]) for s in evaluated) / len(evaluated),
            "digit_changes": sum(bool(s.get("digit_change")) for s in evaluated),
            "speed_limit_failures": sum(s.get("speed_limit_failure") is True for s in evaluated)}


def crop_box(mask, pad=10):
    ys, xs = np.where(mask)
    return (max(int(xs.min()) - pad, 0), max(int(ys.min()) - pad, 0),
            min(int(xs.max()) + pad + 1, mask.shape[1]), min(int(ys.max()) + pad + 1, mask.shape[0]))


def sheets(bundle, outputs, models, seed_dir, out, only=None):
    keys = sorted(p.stem for p in (bundle / "input").glob("*.png") if only is None or p.stem in only)
    columns = ["input", *models, "target"]

    def path(column, key):
        if column in ("input", "target"):
            return bundle / column / f"{key}.png"
        return outputs / column / seed_dir / "restored" / f"{key}.png"

    def sheet(rows, cell, name):
        label = 18
        image = Image.new("RGB", (cell * len(columns), label + cell * len(rows)), "white")
        draw = ImageDraw.Draw(image)
        for c, column in enumerate(columns):
            draw.text((c * cell + 4, 3), column, fill="black")
        for r, (key, box) in enumerate(rows):
            for c, column in enumerate(columns):
                file = path(column, key)
                if not file.exists():
                    continue
                tile = Image.open(file).convert("RGB")
                tile = tile.crop(box) if box else tile
                tile.thumbnail((cell - 4, cell - 4))
                image.paste(tile, (c * cell + 2, label + r * cell + 2))
            draw.text((4, label + r * cell + 2), key, fill="yellow")
        image.save(out / name, quality=90)

    with_signs = []
    for key in keys:
        mask = np.asarray(Image.open(bundle / "sign_mask" / f"{key}.png").convert("L")) > 127
        if mask.any():
            with_signs.append((key, crop_box(mask)))
    sheet(with_signs, 200, "sign_crops.jpg")
    sheet([(key, None) for key in keys], 170, "full_images.jpg")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval_dir", type=Path, required=True, help="Folder with one evaluator report per model")
    parser.add_argument("--models", nargs="+", required=True, help="Model folder names, in table order")
    parser.add_argument("--reference", default="base", help="Model the paired comparisons are made against")
    parser.add_argument("--bundle", type=Path, required=True, help="Extracted eval61/ folder")
    parser.add_argument("--outputs", type=Path, help="Folder with <model>/<seed_dir>/restored images, for sheets")
    parser.add_argument("--seed_dir", default="seed42")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--groups", nargs="+", help="Only report these splits.json groups (default: all)")
    parser.add_argument("--sheet_group", help="Limit the figure sheets to this group's photos")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    splits = json.loads((args.bundle / "splits.json").read_text())
    groups = {name: keys for name, keys in splits.items() if isinstance(keys, list)
              and (not args.groups or name in args.groups)}
    data = {model: load_model(args.eval_dir / model) for model in args.models}
    rng = np.random.default_rng(SEED)

    long_rows = [{"model": model, "key": key, "field": field, "value": value}
                 for model, (rows, _) in data.items() for key, row in rows.items()
                 for field, value in row.items() if value is not None]
    write_csv(args.out / "all_scores_long.csv", long_rows)
    all_keys = sorted({key for rows, _ in data.values() for key in rows})
    write_csv(args.out / "per_image_wide.csv", [
        {"key": key, **{f"{model}.{metric}": data[model][0].get(key, {}).get(metric)
                        for model in args.models for metric, _ in KEY_METRICS}} for key in all_keys])

    report = ["# Final evaluation on the 61 real photos", "",
              "All numbers compare each model's output (main seed) with the constructed targets. "
              "Higher/lower marks the better direction. 95% CIs are percentile bootstraps over photos "
              f"({BOOTSTRAP} resamples). Paired comparisons use the same photos for both models; the sign test "
              "counts per-photo wins and losses. With this few photos, treat p-values as descriptive.", ""]
    notes = splits.get("notes")
    if notes:
        report += [f"Photo groups: {notes}", ""]
    for group, keys in groups.items():
        keys = [key for key in keys if key in all_keys]
        if not keys:
            continue
        report += [f"## Group `{group}` ({len(keys)} photos)", ""]
        summary_rows = []
        for model in args.models:
            rows = data[model][0]
            for metric, direction in KEY_METRICS:
                stats = describe([rows[k].get(metric) for k in keys if k in rows], rng)
                if stats:
                    summary_rows.append({"group": group, "model": model, "metric": metric,
                                         "better": direction or "diagnostic", **stats})
        write_csv(args.out / f"summary_{group}.csv", summary_rows)
        present = [m for m, _ in KEY_METRICS if any(r["metric"] == m for r in summary_rows)]
        header = ["model", *[f"{m.split('.')[-1]} ({ {'higher': '↑', 'lower': '↓'}.get(d, 'diag') })"
                             for m, d in KEY_METRICS if m in present]]
        table = []
        for model in args.models:
            lookup = {r["metric"]: r for r in summary_rows if r["model"] == model}
            table.append([model, *[lookup[m]["mean"] if m in lookup else None for m in present]])
        report += ["Means:", "", markdown_table(header, table), ""]
        ci_rows = [[r["model"], r["metric"], r["n"], r["mean"], r["std"], r["median"], r["ci_low"], r["ci_high"]]
                   for r in summary_rows]
        report += ["<details><summary>n, std, median and 95% CI per metric</summary>", "",
                   markdown_table(["model", "metric", "n", "mean", "std", "median", "CI low", "CI high"], ci_rows),
                   "", "</details>", ""]

        if args.reference in data:
            paired = []
            reference = data[args.reference][0]
            for model in args.models:
                if model == args.reference:
                    continue
                rows = data[model][0]
                for metric, direction in KEY_METRICS:
                    if direction is None:
                        continue
                    pairs = [(rows[k].get(metric), reference[k].get(metric)) for k in keys if k in rows and k in reference]
                    pairs = [(a, b) for a, b in pairs if a is not None and b is not None
                             and math.isfinite(a) and math.isfinite(b)]
                    if len(pairs) < 2:
                        continue
                    differences = np.array([a - b for a, b in pairs])
                    better = differences > 0 if direction == "higher" else differences < 0
                    worse = differences < 0 if direction == "higher" else differences > 0
                    wins, losses = int(better.sum()), int(worse.sum())
                    low, high = bootstrap_ci(differences, rng)
                    paired.append({"group": group, "model": model, "reference": args.reference, "metric": metric,
                                   "better": direction, "n": len(pairs), "mean_difference": float(differences.mean()),
                                   "ci_low": low, "ci_high": high, "wins": wins,
                                   "ties": len(pairs) - wins - losses, "losses": losses,
                                   "sign_test_p": sign_test(wins, losses)})
            write_csv(args.out / f"paired_vs_{args.reference}_{group}.csv", paired)
            report += [f"Paired against `{args.reference}` (difference = model − {args.reference}):", "",
                       markdown_table(["model", "metric", "n", "mean diff", "CI low", "CI high", "wins", "ties",
                                       "losses", "sign-test p"],
                                      [[p["model"], p["metric"], p["n"], p["mean_difference"], p["ci_low"],
                                        p["ci_high"], p["wins"], p["ties"], p["losses"], p["sign_test_p"]]
                                       for p in paired]), ""]

        text_rows = []
        for model in args.models:
            scores = text_scores(data[model][1], keys)
            if scores:
                text_rows.append({"group": group, "model": model, **scores})
        if text_rows:
            write_csv(args.out / f"text_{group}.csv", text_rows)
            report += ["Sign text (OCR of each output against verified reference text):", "",
                       markdown_table(["model", "signs", "pooled CER ↓", "exact match ↑", "digit changes",
                                       "speed-limit failures"],
                                      [[r["model"], r["evaluated_signs"], r["pooled_cer"],
                                        r["exact_match_accuracy"], r["digit_changes"], r["speed_limit_failures"]]
                                       for r in text_rows]), ""]
    (args.out / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    if args.outputs:
        only = set(splits[args.sheet_group]) if args.sheet_group else None
        sheets(args.bundle, args.outputs, [m for m in args.models if (args.outputs / m).is_dir()],
               args.seed_dir, args.out, only)
    print(f"Wrote {args.out / 'report.md'} and tables for groups: {', '.join(groups)}")


if __name__ == "__main__":
    main()
