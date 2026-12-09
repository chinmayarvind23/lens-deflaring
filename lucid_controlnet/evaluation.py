"""Strict paired-image evaluation, provenance, sign annotations, and reports.

Metric conventions are documented in docs/evaluation.md. Residual diagnostics and
ensemble dispersion are not calibrated probabilities of successful restoration.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import io
import json
import math
from pathlib import Path
import platform

import numpy as np
from PIL import Image, ImageCms, ImageOps

from .evaluation_metrics import psnr, ssim, text_scores, residual_diagnostics, flare_coverage


SCHEMA_VERSION = 1
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}
DIRECTIONS = {
    "psnr": "higher", "ssim": "higher", "lpips_vgg": "lower",
    "psnr_flare": "higher", "psnr_background": "higher", "psnr_sign": "higher",
    "musiq": "higher", "niqe": "lower", "brisque": "lower",
}


def image_index(directory):
    """Match the training loader's stem keys without importing its Torch dataset."""
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"Image directory does not exist: {directory}")
    result = {}
    for path in sorted(directory.rglob("*")):
        if any(part.startswith(".") or part == "__MACOSX" for part in path.relative_to(directory).parts):
            continue
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            key = path.relative_to(directory).with_suffix("").as_posix()
            if key in result:
                raise ValueError(f"Ambiguous image key {key}: {result[key]} and {path}")
            result[key] = path
    if not result:
        raise ValueError(f"No supported images in {directory}")
    return result


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_safe(value):
    """Use explicit strings for infinite PSNR; never emit invalid JSON NaN."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            raise ValueError("An evaluation calculation returned NaN")
        return "Infinity" if value > 0 else "-Infinity"
    return value


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(json_safe(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _register_heif(path):
    if Path(path).suffix.lower() in {".heic", ".heif"}:
        import pillow_heif
        pillow_heif.register_heif_opener()


def load_rgb(path, color_space="srgb"):
    """Decode 8-bit images at native oriented size, with explicit ICC handling."""
    path = Path(path)
    if color_space not in {"srgb", "stored"}:
        raise ValueError("color_space must be srgb or stored")
    _register_heif(path)
    with Image.open(path) as raw:
        if raw.mode in {"I", "F"} or raw.mode.startswith("I;16"):
            raise ValueError(f"Only 8-bit image decoding is supported; convert explicitly first: {path}")
        image = ImageOps.exif_transpose(raw)
        if "A" in image.getbands() or "transparency" in image.info:
            alpha = np.asarray(image.convert("RGBA"))[:, :, 3]
            if np.any(alpha != 255):
                raise ValueError(f"Transparent pixels need an explicitly composited background: {path}")
        profile = image.info.get("icc_profile")
        image = image.convert("RGB")
        if profile and color_space == "srgb":
            try:
                image = ImageCms.profileToProfile(
                    image, ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                    ImageCms.createProfile("sRGB"), outputMode="RGB")
            except (ImageCms.PyCMSError, OSError, ValueError) as error:
                raise ValueError(f"Cannot interpret ICC profile in {path}: {error}") from error
        array = np.asarray(image, dtype=np.float32) / 255.0
    return array, {
        "path": str(path.resolve()), "sha256": sha256(path),
        "width": int(array.shape[1]), "height": int(array.shape[0]),
        "icc_profile_sha256": hashlib.sha256(profile).hexdigest() if profile else None,
        "color_space": color_space, "decoded_bits_per_channel": 8,
        "untagged_assumption": "sRGB" if color_space == "srgb" and not profile else None,
    }


def load_mask(path, shape, threshold=None):
    """A mask defines fixed evaluation support; no prediction-derived masks."""
    with Image.open(path) as raw:
        image = ImageOps.exif_transpose(raw)
        if image.mode not in {"1", "L", "RGB", "RGBA", "P"}:
            raise ValueError(f"Mask must be a binary 8-bit image: {path}")
        rgb = np.asarray(image.convert("RGB"))
        if not np.array_equal(rgb[:, :, 0], rgb[:, :, 1]) or not np.array_equal(rgb[:, :, 0], rgb[:, :, 2]):
            raise ValueError(f"Mask must be grayscale, not a colored segmentation: {path}")
        if "A" in image.getbands() or "transparency" in image.info:
            if np.any(np.asarray(image.convert("RGBA"))[:, :, 3] != 255):
                raise ValueError(f"Transparent masks are ambiguous: {path}")
        gray = rgb[:, :, 0]
    if gray.shape != tuple(shape):
        raise ValueError(f"Mask dimensions do not match oriented images: {path}: {gray.shape} != {shape}")
    if threshold is None:
        values = set(np.unique(gray).tolist())
        if not (values <= {0, 255} or values <= {0, 1}):
            raise ValueError(f"Mask is not binary: {path}. Supply --mask_threshold explicitly for a soft mask.")
        mask = gray > 0
    else:
        if not math.isfinite(threshold) or not 0 <= threshold < 1:
            raise ValueError("mask_threshold must be finite in [0,1)")
        mask = gray.astype(np.float64) / 255.0 > threshold
    return mask, {"path": str(Path(path).resolve()), "sha256": sha256(path),
                  "selected_pixels": int(mask.sum()), "threshold": threshold}


def pair_paths(ground_truth, generated, optional=None, ensembles=()):
    """Match pairs and reject duplicate ensemble files, including the main output.

    Distinct files may legitimately have identical pixels. Resolved-path and
    samefile checks instead catch repeated arguments, symlinks, and hard links
    that would count one saved prediction multiple times.
    """
    ground_truth, generated = Path(ground_truth), Path(generated)
    optional = optional or {}
    if generated.is_file() and ground_truth.is_file():
        if generated.suffix.lower() not in EXTENSIONS or ground_truth.suffix.lower() not in EXTENSIONS:
            raise ValueError("Ground truth and generated files must be supported image files")
        key = generated.stem
        mapping = {"generated": {key: generated}, "ground_truth": {key: ground_truth}}
        for name, path in optional.items():
            if path is not None:
                path = Path(path)
                if not path.is_file():
                    raise ValueError(f"File-pair mode requires a file for {name}: {path}")
                mapping[name] = {key: path}
        ensemble_maps = []
        for path in ensembles:
            path = Path(path)
            if not path.is_file():
                raise ValueError("File-pair mode requires ensemble image files")
            ensemble_maps.append({key: path})
    elif generated.is_dir() and ground_truth.is_dir():
        mapping = {"generated": image_index(generated), "ground_truth": image_index(ground_truth)}
        for name, path in optional.items():
            if path is not None:
                mapping[name] = image_index(path)
        ensemble_maps = [image_index(path) for path in ensembles]
    else:
        raise ValueError("Ground truth and generated must both be image files or both be image directories")
    keys = set(mapping["generated"])
    for name, index in list(mapping.items()) + [(f"ensemble_{i}", m) for i, m in enumerate(ensemble_maps)]:
        if set(index) != keys:
            raise ValueError(f"Unmatched {name} keys: missing={sorted(keys-set(index))[:8]}, extra={sorted(set(index)-keys)[:8]}")
    for key in keys:
        if any(part in {"", ".", ".."} for part in key.split("/")) or "\\" in key or ":" in key:
            raise ValueError(f"Unsafe image key: {key}")
    if ensemble_maps:
        for key in sorted(keys):
            seen = []
            for path in [mapping["generated"][key], *(member[key] for member in ensemble_maps)]:
                resolved = Path(path).resolve(strict=True)
                for previous in seen:
                    if resolved == previous or resolved.samefile(previous):
                        raise ValueError(
                            f"Ensemble predictions must be distinct files for {key}; "
                            f"{path} aliases {previous}. The main prediction is already included.")
                seen.append(resolved)
    return sorted(keys), mapping, ensemble_maps


def _read_json(path):
    def reject_duplicates(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=reject_duplicates)


def load_annotations(path, keys):
    if path is None:
        return {}
    value = _read_json(path)
    if not isinstance(value, dict) or value.get("schema_version") != 1 or not isinstance(value.get("images"), dict):
        raise ValueError("Annotations require {schema_version: 1, images: {image_key: [sign records]}}")
    images = value["images"]
    if set(images) - set(keys):
        raise ValueError(f"Annotations contain unknown image keys: {sorted(set(images)-set(keys))}")
    for key, signs in images.items():
        if not isinstance(signs, list):
            raise ValueError(f"Expected a list of sign records: {key}")
        ids = set()
        for sign in signs:
            if not isinstance(sign, dict) or set(sign) - {"id", "bbox", "text", "kind"}:
                raise ValueError(f"Invalid sign annotation fields: {key}")
            sid, box, text = sign.get("id"), sign.get("bbox"), sign.get("text")
            if not isinstance(sid, str) or not sid or sid in ids:
                raise ValueError(f"Sign IDs must be unique nonempty strings: {key}")
            ids.add(sid)
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Provide a nonempty human-verified reference transcript: {key}/{sid}")
            if (not isinstance(box, list) or len(box) != 4
                    or any(type(n) is not int for n in box)
                    or not (0 <= box[0] < box[2] and 0 <= box[1] < box[3])):
                raise ValueError(f"bbox must be integer [left, top, right, bottom] with exclusive right/bottom: {key}/{sid}")
            if "kind" in sign and not isinstance(sign["kind"], str):
                raise ValueError(f"kind must be a string: {key}/{sid}")
    return images


def load_transcripts(path, annotations):
    if path is None:
        return None
    value = _read_json(path)
    if not isinstance(value, dict) or value.get("schema_version") != 1 or not isinstance(value.get("images"), dict):
        raise ValueError("Predicted transcripts require {schema_version: 1, images: {key: {sign_id: text}}}")
    predictions = value["images"]
    if set(predictions) != set(annotations):
        raise ValueError("Predicted transcripts must match all annotated image keys exactly")
    for key, signs in annotations.items():
        if not isinstance(predictions[key], dict) or set(predictions[key]) != {s["id"] for s in signs}:
            raise ValueError(f"Predicted transcript IDs must match all annotated signs: {key}")
        if not all(isinstance(text, str) for text in predictions[key].values()):
            raise ValueError(f"Predicted transcripts must be strings (empty string means nothing recognized): {key}")
    return predictions


def _masked_psnr(gt, pred, mask, name, metrics, unavailable):
    if mask is None:
        metrics[name] = None
        unavailable[name] = "Required fixed evaluation mask was not supplied"
    elif not mask.any():
        metrics[name] = None
        unavailable[name] = "Evaluation mask has empty support"
    else:
        metrics[name] = psnr(gt, pred, mask=mask)


def evaluate_signs(key, pred, gt, annotations, predictions, args, flare_mask=None, sign_mask=None):
    result = []
    for sign in annotations:
        left, top, right, bottom = sign["bbox"]
        if right > pred.shape[1] or bottom > pred.shape[0]:
            raise ValueError(f"Sign box is outside the oriented image: {key}/{sign['id']}")
        row = {"id": sign["id"], "kind": sign.get("kind"), "bbox": sign["bbox"],
               "reference_text": sign["text"], "prediction_text": None,
               "text_source": None, "scores": None, "text_failure": None,
               "digit_change": None, "speed_limit_failure": None,
               "psnr_bbox": psnr(gt[top:bottom, left:right], pred[top:bottom, left:right])}
        if predictions is not None:
            recognized = predictions[key][sign["id"]]
            source = "provided_transcript_of_prediction"
        elif args.ocr == "tesseract":
            from .evaluation_backends import ocr_text
            recognized = ocr_text(pred[top:bottom, left:right], language=args.ocr_language, config=args.ocr_config)
            source = "tesseract_prediction_crop"
        else:
            recognized, source = None, None
        if recognized is not None:
            scores = text_scores(sign["text"], recognized, normalization=args.text_normalization)
            row.update(prediction_text=recognized, text_source=source, scores=scores,
                       text_failure=not scores["exact_match"], digit_change=not scores["digit_sequence_match"],
                       speed_limit_failure=(not scores["exact_match"]) if sign.get("kind") == "speed_limit" else None)
        else:
            row["unavailable_reason"] = "Supply predicted transcripts or enable Tesseract OCR"
        if flare_mask is not None:
            region = np.zeros(pred.shape[:2], dtype=bool)
            region[top:bottom, left:right] = True
            if sign_mask is not None:
                region &= sign_mask
            row["flare_coverage"] = flare_coverage(flare_mask, region) if region.any() else None
            if not region.any():
                row["coverage_unavailable_reason"] = "The sign mask has empty support inside this bounding box"
            row["coverage_region"] = "sign_mask_intersection_bbox" if sign_mask is not None else "bounding_box"
        result.append(row)
    return result


def ensemble_dispersion(pred, paths, color_space, sign_mask=None):
    """Sample standard deviation across main prediction and additional outputs."""
    if not paths:
        raise ValueError("Ensemble dispersion requires at least one additional prediction")
    mean = pred.astype(np.float64)
    m2 = np.zeros_like(mean)
    metadata = []
    for count, path in enumerate(paths, 2):
        member, info = load_rgb(path, color_space)
        if member.shape != pred.shape:
            raise ValueError(f"Ensemble image dimensions differ: {path}")
        delta = member.astype(np.float64) - mean
        mean += delta / count
        m2 += delta * (member - mean)
        metadata.append(info)
    std = np.sqrt(np.maximum(m2 / len(paths), 0))
    result = {"members_including_main": len(paths) + 1, "variance_ddof": 1,
              "mean_channel_std": float(std.mean()), "p95_channel_std": float(np.percentile(std, 95)),
              "max_channel_std": float(std.max()),
              "sign_mean_channel_std": float(std[sign_mask].mean()) if sign_mask is not None and sign_mask.any() else None,
              "interpretation": "Prediction dispersion; not a calibrated probability of restoration correctness",
              "additional_members": metadata}
    return result, std.astype(np.float32)


def _numeric_summary(rows, field):
    names = sorted({name for row in rows for name, value in (row.get(field) or {}).items()
                    if isinstance(value, (int, float, np.number)) and not isinstance(value, (bool, np.bool_))})
    result = {}
    for name in names:
        values = [row[field][name] for row in rows if row.get(field) is not None and row[field].get(name) is not None]
        result[name] = {"mean": float(np.mean(values)), "evaluated_images": len(values)}
    return result


def summarize(rows):
    metrics = {}
    for name in sorted({name for row in rows for name in row["metrics"]}):
        values = [row["metrics"][name] for row in rows if row["metrics"][name] is not None]
        metrics[name] = {"mean": float(np.mean(values)) if values else None,
                         "evaluated_images": len(values), "missing_images": len(rows) - len(values),
                         "direction": DIRECTIONS.get(name)}
    signs = [sign for row in rows for sign in row["signs"]]
    evaluated = [sign for sign in signs if sign["scores"] is not None]
    characters = sum(sign["scores"]["reference_chars"] for sign in evaluated)
    edits = sum(sign["scores"]["edits"] for sign in evaluated)
    return {
        "image_count": len(rows), "metrics": metrics,
        "residual_diagnostics": _numeric_summary(rows, "residual_diagnostics"),
        "sign_flare_coverage": _numeric_summary(rows, "sign_flare_coverage"),
        "prediction_dispersion": _numeric_summary(rows, "prediction_dispersion"),
        "aggregation": "Arithmetic mean of per-image scores; infinite PSNR remains infinite. CER is pooled by reference character count.",
        "sign_text": {
            "images_with_sign_annotations": sum(bool(row["signs"]) for row in rows),
            "images_with_complete_text_evaluation": sum(row["sign_text_pass"] is not None for row in rows),
            "images_without_complete_text_evaluation": sum(row["sign_text_pass"] is None for row in rows),
            "annotated_signs": len(signs), "evaluated_signs": len(evaluated), "missing_signs": len(signs)-len(evaluated),
            "character_edits": edits, "reference_characters": characters,
            "corpus_cer": edits / characters if characters else None,
            "exact_match_accuracy": sum(s["scores"]["exact_match"] for s in evaluated) / len(evaluated) if evaluated else None,
            "digit_changes": sum(s["digit_change"] for s in evaluated),
            "speed_limit_failures": sum(s["speed_limit_failure"] is True for s in evaluated),
            "images_with_text_failure": sum(any(s["text_failure"] is True for s in row["signs"]) for row in rows),
        },
        "success_probability": None,
        "uncertainty_note": "No calibrated success probability is inferred from residuals, IQA, or ensemble agreement.",
    }


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--ground_truth", "--gt", type=Path, required=True, help="Clean/reference image file or directory")
    parser.add_argument("--generated", "--prediction", type=Path, required=True, help="Restored image file or directory")
    parser.add_argument("--input", dest="input_images", type=Path, help="Original flared input, required for residual analysis")
    parser.add_argument("--flare_mask", type=Path, help="Fixed binary flare-region mask file or directory")
    parser.add_argument("--sign_mask", type=Path, help="Fixed binary sign-region mask file or directory")
    parser.add_argument("--mask_threshold", type=float, help="Optional explicit threshold for soft 8-bit masks (0..1)")
    parser.add_argument("--annotations", type=Path, help="JSON with per-sign boxes and human-verified reference transcripts")
    parser.add_argument("--predicted_transcripts", type=Path, help="JSON with independent transcripts of generated signs")
    parser.add_argument("--ocr", choices=["none", "tesseract"], default="none")
    parser.add_argument("--ocr_language", default="eng")
    parser.add_argument("--ocr_config", default="--psm 6")
    parser.add_argument("--text_normalization", choices=["strict", "normalized"], default="strict")
    parser.add_argument("--nr_metrics", nargs="*", choices=["musiq", "niqe", "brisque"], default=[])
    parser.add_argument("--no_lpips", action="store_true", help="Explicitly omit LPIPS for a check without learned model downloads")
    parser.add_argument("--device", default="cpu", help="Torch device for LPIPS/NR-IQA")
    parser.add_argument("--cpu_threads", type=int, default=4)
    parser.add_argument("--color_space", choices=["srgb", "stored"], default="srgb")
    parser.add_argument("--ensemble", type=Path, nargs="*", default=[], help="Additional generated files/directories from repeated model runs")
    parser.add_argument("--save_flare_layers", action="store_true", help="Save clipped flare PNG and signed residual NPY")
    parser.add_argument("--save_uncertainty_maps", action="store_true", help="Save absolute ensemble RGB standard-deviation NPY maps")
    parser.add_argument("--output_dir", type=Path, default=Path("runs") / ("evaluation-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")))
    return parser


def run_evaluation(args, model_factory=None):
    if args.cpu_threads < 1:
        raise ValueError("cpu_threads must be positive")
    if args.ocr != "none" and args.predicted_transcripts:
        raise ValueError("Choose either provided predicted transcripts or OCR, not both")
    if (args.ocr != "none" or args.predicted_transcripts) and not args.annotations:
        raise ValueError("Text evaluation requires --annotations with verified text and sign boxes")
    if args.save_flare_layers and args.input_images is None:
        raise ValueError("--save_flare_layers requires --input")
    if args.save_uncertainty_maps and not args.ensemble:
        raise ValueError("--save_uncertainty_maps requires --ensemble")
    if len(set(args.nr_metrics)) != len(args.nr_metrics):
        raise ValueError("Do not request duplicate NR-IQA metrics")
    if args.mask_threshold is not None and (not math.isfinite(args.mask_threshold) or not 0 <= args.mask_threshold < 1):
        raise ValueError("mask_threshold must be finite in [0,1)")
    roots = [args.ground_truth, args.generated, args.input_images, args.flare_mask, args.sign_mask, *args.ensemble]
    output = args.output_dir.resolve()
    for root in roots:
        if root is not None and root.is_dir() and (output == root.resolve() or root.resolve() in output.parents):
            raise ValueError("The report directory must be outside image/mask input directories")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Use a new or empty output directory: {output}")
    keys, mapping, ensembles = pair_paths(args.ground_truth, args.generated,
        {"input": args.input_images, "flare_mask": args.flare_mask, "sign_mask": args.sign_mask}, args.ensemble)
    annotations = load_annotations(args.annotations, keys)
    predictions = load_transcripts(args.predicted_transcripts, annotations)
    models = None
    if not args.no_lpips or args.nr_metrics:
        import torch
        torch.set_num_threads(args.cpu_threads)
        if model_factory is None:
            from .evaluation_backends import ImageQualityModels
            model_factory = ImageQualityModels
        models = model_factory(device=args.device, lpips=not args.no_lpips, nr_metrics=tuple(args.nr_metrics))
    protocol = {
        "schema_version": SCHEMA_VERSION, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "arguments": vars(args), "python": platform.python_version(), "numpy": np.__version__,
        "pillow": metadata.version("Pillow"),
        "implementation_sha256": {name: sha256(Path(__file__).parent / name)
                                  for name in ("evaluation.py", "evaluation_metrics.py", "evaluation_backends.py")},
        "pixel_range": [0, 1], "decoded_bits_per_channel": 8,
        "color_space": args.color_space, "spatial_resize": "none",
        "orientation": "EXIF orientation applied before matching dimensions and sign boxes",
        "psnr": "RGB float64 MSE; peak1; no border crop",
        "masked_psnr": "MSE over supplied mask support and3channels only; empty support unavailable",
        "ssim": "RGB channel mean; Gaussian11x11 sigma1.5; K1=.01 K2=.03; population covariance; valid5px border",
        "lpips": "VGG calibrated official v0.1 weights; RGB[-1,1]; no external resize",
        "paper_fidelity": "Explicit reproducible conventions; public papers do not specify a complete PSNRflare evaluation protocol, so published table values are not promised",
        "residual": "D=input-prediction in selected encoded RGB; Fhat=max(0,D); brightening measured before clamping; diagnostics are not physical proof or calibrated uncertainty",
        "nr_iqa": "General image-quality predictions, not sign correctness, flare area, or uncertainty",
        "nonfinite_json": "Infinity strings mean zero-error/infinite PSNR; unavailable metrics are null with reasons",
        "metric_directions": DIRECTIONS,
        "models": models.provenance() if models is not None else {},
        "annotation_source": {"path": str(args.annotations.resolve()), "sha256": sha256(args.annotations)} if args.annotations else None,
        "prediction_transcripts": {"path": str(args.predicted_transcripts.resolve()), "sha256": sha256(args.predicted_transcripts)} if args.predicted_transcripts else None,
    }
    if args.ocr == "tesseract":
        from .evaluation_backends import ocr_provenance
        protocol["ocr"] = ocr_provenance(language=args.ocr_language, config=args.ocr_config)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "protocol.json", protocol)
    rows = []
    try:
        for index, key in enumerate(keys, 1):
            pred, pred_info = load_rgb(mapping["generated"][key], args.color_space)
            gt, gt_info = load_rgb(mapping["ground_truth"][key], args.color_space)
            if gt.shape != pred.shape:
                raise ValueError(f"Unaligned oriented dimensions for {key}: generated={pred.shape}, GT={gt.shape}; no automatic resizing")
            row = {"key": key, "files": {"generated": pred_info, "ground_truth": gt_info},
                   "metrics": {"psnr": psnr(gt, pred), "ssim": ssim(gt, pred)}, "unavailable": {},
                   "residual_diagnostics": None, "prediction_dispersion": None, "sign_flare_coverage": None}
            masks = {}
            for name in ("flare_mask", "sign_mask"):
                if name in mapping:
                    masks[name], row["files"][name] = load_mask(mapping[name][key], pred.shape[:2], args.mask_threshold)
                else:
                    masks[name] = None
            for name, mask in (("psnr_flare", masks["flare_mask"]), ("psnr_sign", masks["sign_mask"])):
                _masked_psnr(gt, pred, mask, name, row["metrics"], row["unavailable"])
            background = None if masks["flare_mask"] is None else ~masks["flare_mask"]
            _masked_psnr(gt, pred, background, "psnr_background", row["metrics"], row["unavailable"])
            if models is not None:
                row["metrics"].update(models.score(pred, ground_truth=gt))
            if args.no_lpips:
                row["metrics"]["lpips_vgg"] = None
                row["unavailable"]["lpips_vgg"] = "Explicitly disabled with --no_lpips"
            if "input" in mapping:
                original, info = load_rgb(mapping["input"][key], args.color_space)
                if original.shape != pred.shape:
                    raise ValueError(f"Original input dimensions do not match: {key}")
                row["files"]["input"] = info
                row["residual_diagnostics"] = residual_diagnostics(original, pred, gt=gt,
                    sign_mask=masks["sign_mask"], flare_mask=masks["flare_mask"])
                if args.save_flare_layers:
                    layer_file = output / "predicted_flare" / f"{key}.png"
                    signed_file = output / "signed_residual" / f"{key}.npy"
                    layer_file.parent.mkdir(parents=True, exist_ok=True)
                    signed_file.parent.mkdir(parents=True, exist_ok=True)
                    signed = original - pred
                    Image.fromarray(np.rint(np.clip(signed, 0, 1) * 255).astype(np.uint8)).save(layer_file)
                    np.save(signed_file, signed.astype(np.float32), allow_pickle=False)
                    row["derived_files"] = {"predicted_flare": str(layer_file.relative_to(output)), "signed_residual": str(signed_file.relative_to(output))}
            else:
                row["unavailable"]["residual_diagnostics"] = "Original flared input was not supplied (--input)"
            if masks["flare_mask"] is not None and masks["sign_mask"] is not None and masks["sign_mask"].any():
                row["sign_flare_coverage"] = flare_coverage(masks["flare_mask"], masks["sign_mask"])
            elif masks["sign_mask"] is not None and not masks["sign_mask"].any():
                row["unavailable"]["sign_flare_coverage"] = "Sign mask has empty support"
            else:
                row["unavailable"]["sign_flare_coverage"] = "Both fixed flare and sign masks are required"
            row["signs"] = evaluate_signs(key, pred, gt, annotations.get(key, []), predictions, args,
                                          masks["flare_mask"], masks["sign_mask"])
            row["sign_text_pass"] = all(s["scores"]["exact_match"] for s in row["signs"]) if row["signs"] and all(s["scores"] is not None for s in row["signs"]) else None
            row["sign_text_failure_flag"] = True if any(s["text_failure"] is True for s in row["signs"]) else (False if row["sign_text_pass"] is True else None)
            if row["sign_text_pass"] is None:
                row["unavailable"]["sign_text"] = "No annotated signs were supplied" if not row["signs"] else "Some sign predictions were not evaluated"
            row["semantic_note"] = "A text/digit mismatch flags failed sign restoration regardless of IQA; OCR flags require inspection. Unannotated symbols and signs are not assessed."
            if ensembles:
                row["prediction_dispersion"], std = ensemble_dispersion(pred, [e[key] for e in ensembles], args.color_space, masks["sign_mask"])
                if args.save_uncertainty_maps:
                    path = output / "prediction_std" / f"{key}.npy"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(path, std, allow_pickle=False)
                    row.setdefault("derived_files", {})["prediction_std"] = str(path.relative_to(output))
            else:
                row["unavailable"]["prediction_dispersion"] = "Repeated predictions were not supplied (--ensemble)"
            rows.append(row)
            print(f"[{index}/{len(keys)}] Evaluated {key}", flush=True)
        summary = summarize(rows)
        if models is not None:
            protocol["models"] = models.provenance()
        write_json(output / "protocol.json", protocol)
        write_json(output / "per_image.json", {"schema_version": SCHEMA_VERSION, "images": rows})
        write_json(output / "summary.json", summary)
        flat_rows = []
        for row in rows:
            flat = {"key": row["key"], **row["metrics"], "sign_text_pass": row["sign_text_pass"], "sign_text_failure_flag": row["sign_text_failure_flag"]}
            evaluated_signs = [sign for sign in row["signs"] if sign["scores"] is not None]
            chars = sum(sign["scores"]["reference_chars"] for sign in evaluated_signs)
            flat["cer"] = sum(sign["scores"]["edits"] for sign in evaluated_signs) / chars if chars else None
            flat["exact_sign_text_accuracy"] = sum(sign["scores"]["exact_match"] for sign in evaluated_signs) / len(evaluated_signs) if evaluated_signs else None
            flat["evaluated_signs"] = len(evaluated_signs)
            flat["digit_changes"] = sum(sign["digit_change"] for sign in evaluated_signs) if evaluated_signs else None
            speed_signs = [sign for sign in evaluated_signs if sign["kind"] == "speed_limit"]
            flat["speed_limit_failures"] = sum(sign["speed_limit_failure"] for sign in speed_signs) if speed_signs else None
            for field in ("residual_diagnostics", "sign_flare_coverage", "prediction_dispersion"):
                for name, value in (row[field] or {}).items():
                    if isinstance(value, (int, float, np.number, bool)) or value is None:
                        flat[f"{field}.{name}"] = value
            flat_rows.append(flat)
        columns = ["key", *sorted({name for row in flat_rows for name in row} - {"key"})]
        with (output / "scores.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for row in flat_rows:
                writer.writerow(json_safe(row))
        write_json(output / "completion.json", {"status": "complete", "image_count": len(rows)})
        return summary
    except BaseException as error:
        write_json(output / "failure.json", {"status": "failed", "completed_images": len(rows), "error": str(error)})
        raise


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = run_evaluation(args)
    except (ValueError, FileNotFoundError, ImportError, RuntimeError, OSError) as error:
        parser.exit(2, f"Evaluation failed: {error}\n")
    print(json.dumps(json_safe(result), indent=2, allow_nan=False))
    print(f"Reports saved to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
