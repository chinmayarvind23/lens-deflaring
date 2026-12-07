"""Review color-matched Flare7K++ additions to the collected nighttime photos.

Run from the repository root with the existing .venv. Batch mode writes explicitly
unreviewed candidates; only the Approve button writes approved training samples.
Original photos are never modified. No LUCID checkpoints or GPU are required.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import io
from functools import lru_cache
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}
SYNTHESIS_VERSION = "3-linear-asset-floor-and-soft-borders"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_paths(folder):
    folder = Path(folder).resolve()
    if not folder.is_dir():
        raise ValueError(f"Image directory does not exist: {folder}")
    return sorted(path for path in folder.rglob("*")
                  if path.is_file() and path.suffix.lower() in EXTENSIONS
                  and not any(part.startswith(".") for part in path.relative_to(folder).parts))


def collect_sources(folders):
    sources, keys, originals = [], set(), set()
    for folder in map(lambda value: Path(value).resolve(), folders):
        for path in image_paths(folder):
            key = (Path(folder.name) / path.relative_to(folder).with_suffix("")).as_posix()
            if key.casefold() in keys or path.resolve() in originals:
                raise ValueError(f"Duplicate source key or file: {key}")
            keys.add(key.casefold())
            originals.add(path.resolve())
            sources.append({"key": key, "path": path})
    if not sources:
        raise ValueError("No source images found")
    return sources


def collect_flares(flare_root, flare_dirs=()):
    """Only compound patterns, never test photos or light-source labels."""
    if flare_dirs:
        directories = list(map(Path, flare_dirs))
    else:
        root = Path(flare_root)
        candidates = [root / "Flare7K/Scattering_Flare/Compound_Flare",
                      root / "Flare-R/Compound_Flare",
                      root / "Scattering_Flare/Compound_Flare"]
        if root.name == "Compound_Flare":
            candidates.append(root)
        directories = [path for path in candidates if path.is_dir()]
    files = sorted({path.resolve() for directory in directories for path in image_paths(directory)})
    if not files:
        raise ValueError(
            f"No Flare7K++ compound patterns found under {flare_root}. Download/extract the dataset "
            "from https://github.com/ykdai/Flare7K#data-download, then use --flare_root for the folder "
            "containing Flare7K/ and Flare-R/, or --flare_dir for a specific pattern folder. "
            "Light_Source annotations and test photos are not flare patterns.")
    return files


def _gps(exif):
    try:
        values = exif.get_ifd(34853)
        def reference(value):
            return value.decode("ascii").upper() if isinstance(value, bytes) else str(value).upper()
        lat = sum(float(v) / divisor for v, divisor in zip(values[2], (1, 60, 3600)))
        lon = sum(float(v) / divisor for v, divisor in zip(values[4], (1, 60, 3600)))
        if reference(values[1]) not in ("N", "S") or reference(values[3]) not in ("E", "W"):
            return None
        lat *= -1 if reference(values[1]) == "S" else 1
        lon *= -1 if reference(values[3]) == "W" else 1
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            return None
        return {"latitude": lat, "longitude": lon}
    except (KeyError, TypeError, ValueError, ZeroDivisionError, AttributeError):
        return None


def read_photo(path):
    if Path(path).suffix.lower() in {".heic", ".heif"}:
        import pillow_heif
        pillow_heif.register_heif_opener()
    with Image.open(path) as opened:
        gps = _gps(opened.getexif())
        image = ImageOps.exif_transpose(opened).convert("RGB")
        # EXIF orientation is removed by transpose; retain GPS/capture metadata.
        exif_bytes = image.getexif().tobytes()
        image.load()
    return image, {"gps": gps, "source_sha256": sha256(path)}, exif_bytes


def to_array(image):
    return np.asarray(image, dtype=np.float32) / 255.0


def to_image(array):
    return Image.fromarray(np.rint(np.clip(array, 0, 1) * 255).astype(np.uint8))


def estimate_light(image):
    """Propose a bright location; the reviewer can click a different light."""
    small = image.copy()
    small.thumbnail((512, 512))
    from PIL import ImageFilter
    values = to_array(small.filter(ImageFilter.GaussianBlur(2)))
    brightness = values @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    y, x = np.unravel_index(np.argmax(brightness), brightness.shape)
    return (round(x * (image.width - 1) / max(1, small.width - 1)),
            round(y * (image.height - 1) / max(1, small.height - 1)))


def sample_light_color(image, location):
    """Sample nearby glow outside clipped cores, expanding only when necessary.

    Brightness ranking is calculated *after* rejecting clipped pixels. Ranking
    first can make the threshold 1.0 and reject every informative halo pixel.
    Circular neighborhoods and early stopping limit unrelated nearby colors.
    """
    x, y = location
    if not (0 <= x < image.width and 0 <= y < image.height):
        raise ValueError("Light position must be inside the image")
    best = None
    fallback = None
    for radius in dict.fromkeys(max(3, round(min(image.size) * scale))
                               for scale in (0.012, 0.025, 0.05, 0.08)):
        left, top = max(0, x-radius), max(0, y-radius)
        patch = to_array(image.crop((left, top, min(image.width, x+radius+1),
                                     min(image.height, y+radius+1))))
        yy, xx = np.indices(patch.shape[:2])
        pixels = patch[(xx + left - x)**2 + (yy + top - y)**2 <= radius**2]
        brightness = pixels.max(axis=1)
        if fallback is None:
            fallback = pixels[brightness >= max(0.02, float(np.quantile(brightness, 0.65)))].mean(axis=0)
        # Ignore dark scene pixels; use the luminous halo, not arbitrary colored
        # background when the central source is overexposed.
        luminous = brightness >= 0.08
        usable = luminous & (brightness < 0.99)
        available = pixels[usable]
        if len(available) < max(3, math.ceil(len(pixels) * 0.05)):
            continue
        threshold = float(np.quantile(available.max(axis=1), 0.65))
        selected = available[available.max(axis=1) >= threshold]
        if len(selected) < max(3, math.ceil(len(pixels) * 0.01)):
            continue
        color = selected.mean(axis=0)
        # A tiny colored fringe around a mostly clipped core is not enough to
        # stop expanding. This matters for strongly overexposed traffic lights.
        enough_unclipped_glow = len(available) >= 0.5 * np.count_nonzero(luminous)
        best = (color / color.max(), not enough_unclipped_glow)
        if enough_unclipped_glow:
            return best
    if best is not None:
        return best
    if fallback is None or not np.isfinite(fallback).all() or fallback.max() < 0.01:
        fallback = np.ones(3, dtype=np.float32)
    return fallback / fallback.max(), True


def preprocess_flare_asset(pattern, gamma, feather_fraction=0.2, dark_quantile=0.01):
    """Remove the asset's dark floor and soften its borders before black padding.

    Both subtraction and the raised-cosine feather operate in gamma-linear RGB.
    Converting back to display RGB preserves the existing affine/blur pipeline.
    The central 60% of each axis has weight one; the outside edge is exactly zero
    with zero slope, so rotating a cropped glow cannot expose a hard rectangle.
    """
    if not math.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be finite and positive")
    if not 0 < feather_fraction <= 0.5 or not 0 <= dark_quantile < 0.5:
        raise ValueError("Invalid flare preprocessing feather fraction or dark quantile")
    linear = to_array(pattern) ** gamma
    floor = np.quantile(linear, dark_quantile, axis=(0, 1)).astype(np.float32)
    linear = np.maximum(linear - floor[None, None, :], 0)
    windows = []
    for size in pattern.size:
        coordinate = np.arange(size, dtype=np.float32)
        distance = np.minimum(coordinate, size - 1 - coordinate)
        phase = np.clip(distance / max(1, feather_fraction * (size - 1)), 0, 1)
        windows.append((0.5 - 0.5 * np.cos(np.pi * phase)).astype(np.float32))
    window = windows[1][:, None] * windows[0][None, :]
    linear *= window[:, :, None]
    prepared = to_image(linear ** (1 / gamma))
    return prepared, {"working_space": "gamma-linear RGB", "dark_floor_quantile": dark_quantile,
                      "dark_floor_linear_rgb": floor.tolist(), "border_feather": "separable raised cosine",
                      "border_feather_fraction": feather_fraction, "outer_border_weight": 0.0,
                      "source_size": list(pattern.size), "encoded_before_affine": "RGB uint8"}


def transform_pattern(pattern, output_size, light, rng):
    """Map the asset's bright core to the selected light with random geometry."""
    from PIL import ImageFilter
    values = to_array(pattern)
    brightness = values.max(axis=2)
    threshold = max(0.05, float(brightness.max()) * 0.85)
    weights = np.where(brightness >= threshold, brightness, 0)
    yy, xx = np.indices(brightness.shape)
    total = float(weights.sum())
    anchor = np.array([(xx * weights).sum() / total, (yy * weights).sum() / total]) if total else np.array(pattern.size) / 2
    angle = float(rng.uniform(0, 360))
    relative_scale = float(rng.uniform(0.8, 1.5))
    scale = max(output_size) / max(pattern.size) * relative_scale
    flip = [int(rng.choice([-1, 1])), int(rng.choice([-1, 1]))]
    radians = math.radians(angle)
    matrix = np.array([[math.cos(radians), -math.sin(radians)],
                       [math.sin(radians), math.cos(radians)]]) @ np.diag(np.array(flip) * scale)
    inverse = np.linalg.inv(matrix)
    offset = anchor - inverse @ np.asarray(light)
    coefficients = (*inverse[0], offset[0], *inverse[1], offset[1])
    moved = pattern.transform(output_size, Image.Transform.AFFINE, coefficients,
                              resample=Image.Resampling.BICUBIC, fillcolor=(0, 0, 0))
    blur_radius = float(rng.uniform(0.1, 3.0)) * max(output_size) / 512
    moved = moved.filter(ImageFilter.GaussianBlur(blur_radius))
    return moved, {"rotation_degrees": angle, "relative_scale": relative_scale,
                   "flip_xy": flip, "source_core_xy": anchor.tolist(),
                   "affine_output_to_source": list(coefficients), "blur_radius_px": blur_radius}


def composite(source, flare, color, strength, gamma):
    """Gamma-linearize a preprocessed flare, tint, add, clip, and encode.

    Scene-matched tint uses the asset's spatial intensity with the selected
    light's chromaticity. It deliberately replaces the asset's original hues.
    """
    color = np.asarray(color, dtype=np.float32)
    if color.shape != (3,) or not np.isfinite(color).all() or np.min(color) < 0 or color.max() <= 0:
        raise ValueError("Light color must be three finite nonnegative values, at least one positive")
    if not math.isfinite(strength) or strength < 0 or not math.isfinite(gamma) or gamma <= 0:
        raise ValueError("Strength must be nonnegative and gamma positive")
    if source.size != flare.size:
        raise ValueError("Source and transformed flare dimensions must match")
    base = to_array(source) ** gamma
    pattern = to_array(flare) ** gamma
    intensity = pattern.max(axis=2, keepdims=True)
    tint = (color / color.max()) ** gamma
    addition = intensity * tint[None, None, :] * strength
    composed_linear = np.clip(base + addition, 0, 1)
    output = to_image(composed_linear ** (1 / gamma))
    layer = to_image(np.clip(addition, 0, 1) ** (1 / gamma))
    saturation = float(np.mean(np.any(base + addition >= 1, axis=2)))
    return output, layer, saturation


def make_candidate(source, flare_path, light, color, strength, seed):
    rng = np.random.default_rng(seed)
    with Image.open(flare_path) as image:
        pattern = ImageOps.exif_transpose(image).convert("RGB")
    gamma = float(rng.uniform(1.8, 2.2))
    pattern, preprocessing = preprocess_flare_asset(pattern, gamma)
    transformed, geometry = transform_pattern(pattern, source.size, light, rng)
    result, layer, saturation = composite(source, transformed, color, strength, gamma)
    metadata = {"synthesis_version": SYNTHESIS_VERSION,
                "seed": int(seed), "flare_path": str(Path(flare_path).resolve()),
                "flare_sha256": sha256(flare_path), "light_xy": list(light),
                "light_rgb": np.asarray(color).tolist(), "strength": strength,
                "gamma": gamma, "asset_preprocessing": preprocessing,
                "geometry": geometry, "clipped_pixel_fraction": saturation,
                "color_method": "spatial intensity tinted to selected light RGB in gamma-linear space"}
    return {"image": result, "flare": layer, "metadata": metadata}


def save_approved(output_dir, source_record, source_image, source_info, exif_bytes,
                  candidate, *, approved=False):
    """Commit one reviewed sample. No rejected candidate reaches this function."""
    if approved is not True:
        raise ValueError("Explicit manual approval is required before saving a sample")
    return _save_sample(output_dir, source_record, source_image, source_info, exif_bytes,
                        candidate, approved=True)


def _sample_paths(root, key):
    root = Path(root).resolve()
    relative = Path(key)
    if (not key or relative.is_absolute() or ".." in relative.parts or ":" in key
            or "\\" in key or any(part in ("", ".") for part in key.split("/"))):
        raise ValueError("Unsafe sample key")
    paths = {name: root / name / f"{key}.png" for name in ("input", "reference", "flare")}
    paths["preview"] = root / "previews" / f"{key}.jpg"
    paths["metadata"] = root / "metadata" / f"{key}.json"
    if any(root not in path.resolve().parents for path in paths.values()):
        raise ValueError("Output paths must remain inside the dataset directory")
    return paths


def preview_panel(source, candidate, key):
    from PIL import ImageDraw
    width, height = 400, 440
    panel = Image.new("RGB", (3 * width, height), "#eeeeee")
    draw = ImageDraw.Draw(panel)
    for column, (image, title) in enumerate(((source, "Original reference"),
            (candidate["image"], "Added flare - NOT APPROVED"), (candidate["flare"], "Added flare layer"))):
        draw.text((column * width + 8, 7), title, fill="black")
        tile = preview_thumbnail(image, (width, height - 48), source.info.get("icc_profile"))
        panel.paste(tile, (column * width + (width - tile.width) // 2, 28))
    draw.text((8, height - 18), key, fill="black")
    return panel


@lru_cache(maxsize=32)
def _preview_profile(icc_profile):
    from PIL import ImageCms
    return ImageCms.ImageCmsProfile(io.BytesIO(icc_profile)) if icc_profile else ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))


def preview_thumbnail(image, size, source_icc=None):
    """Convert only a small preview to sRGB; leave full-resolution pixels alone."""
    from PIL import ImageCms
    tile = image.copy()
    tile.thumbnail(size, Image.Resampling.LANCZOS)
    if source_icc:
        try:
            tile = ImageCms.profileToProfile(tile, _preview_profile(source_icc),
                                             _preview_profile(None), outputMode="RGB")
        except (ImageCms.PyCMSError, OSError, ValueError) as error:
            raise ValueError(f"Cannot convert source ICC profile for color-correct preview: {error}") from error
    return tile


def _convert_rgb_color(rgb, from_icc=None, to_icc=None):
    """Convert a picker swatch in 0..255 RGB; an absent profile means sRGB."""
    from PIL import ImageCms
    values = np.asarray(rgb, dtype=np.float32)
    if not from_icc and not to_icc:
        return values
    swatch = Image.new("RGB", (1, 1), tuple(np.rint(np.clip(values, 0, 255)).astype(int)))
    try:
        converted = ImageCms.profileToProfile(swatch, _preview_profile(from_icc),
                                             _preview_profile(to_icc), outputMode="RGB")
    except (ImageCms.PyCMSError, OSError, ValueError) as error:
        raise ValueError(f"Cannot convert ICC profile for the light color picker: {error}") from error
    return np.asarray(converted.getpixel((0, 0)), dtype=np.float32)


def _save_sample(output_dir, source_record, source_image, source_info, exif_bytes,
                 candidate, *, approved):
    root = Path(output_dir).resolve()
    key = source_record["key"]
    paths = _sample_paths(root, key)
    if approved:
        del paths["preview"]
    if any(path.exists() for path in paths.values()):
        raise FileExistsError(f"Sample already exists (will not overwrite): {key}")
    if sha256(source_record["path"]) != source_info["source_sha256"]:
        raise ValueError("Source changed during review; reload it before approving")
    root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).isoformat()
    metadata = {"schema_version": 2, "approved": bool(approved),
                "review_status": "approved" if approved else "pending",
                "created_at_utc": timestamp, "key": key,
                "source_path": str(source_record["path"]), **source_info,
                "dimensions": list(source_image.size), "synthesis": candidate["metadata"],
                "reference_is_clean_ground_truth": False,
                "reference_note": "Original collected photo; existing real flare remains.",
                "outputs": {name: str(path.relative_to(root)) for name, path in paths.items()}}
    icc_profile = source_image.info.get("icc_profile")
    metadata["source_icc_sha256"] = hashlib.sha256(icc_profile).hexdigest() if icc_profile else None
    if approved:
        metadata["approved_at_utc"] = timestamp
    written = []
    try:
        with tempfile.TemporaryDirectory(prefix=".approval-", dir=root) as temporary:
            temporary = Path(temporary)
            for name, image in (("input", candidate["image"]), ("reference", source_image),
                                ("flare", candidate["flare"])):
                image.save(temporary / f"{name}.png", exif=exif_bytes,
                           icc_profile=icc_profile, compress_level=3)
            if not approved:
                preview_panel(source_image, candidate, key).save(temporary / "preview.jpg", quality=90)
            metadata["output_sha256"] = {name: sha256(temporary / f"{name}.png")
                                          for name in ("input", "reference", "flare")}
            if not approved:
                metadata["output_sha256"]["preview"] = sha256(temporary / "preview.jpg")
            (temporary / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            for name, path in paths.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists():
                    raise FileExistsError(f"Output appeared during approval: {path}")
                # Create exclusively so another run cannot be overwritten.
                suffix = ".json" if name == "metadata" else ".jpg" if name == "preview" else ".png"
                with (temporary / f"{name}{suffix}").open("rb") as src:
                    with path.open("xb") as dest:
                        written.append(path)
                        import shutil
                        shutil.copyfileobj(src, dest)
    except BaseException:
        for path in written:
            path.unlink(missing_ok=True)
        raise
    return metadata


def load_saved_candidate(folder, source_record):
    """Load exactly the saved proposal; never silently generate a replacement."""
    paths = _sample_paths(folder, source_record["key"])
    metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    if metadata.get("key") != source_record["key"] or metadata.get("approved") is not False:
        raise ValueError("Expected a pending, unapproved candidate with the matching image key")
    if metadata.get("review_status") != "pending":
        raise ValueError("Candidate is not marked pending review")
    if (Path(metadata["source_path"]).resolve() != Path(source_record["path"]).resolve()
            or sha256(source_record["path"]) != metadata["source_sha256"]):
        raise ValueError("Source changed since candidate generation")
    for name in ("input", "reference", "flare", "preview"):
        if sha256(paths[name]) != metadata["output_sha256"][name]:
            raise ValueError(f"Saved candidate hash mismatch: {source_record['key']} {name}")
    synthesis = metadata["synthesis"]
    if sha256(synthesis["flare_path"]) != synthesis["flare_sha256"]:
        raise ValueError("Flare asset changed since candidate generation")
    images = {}
    for name in ("input", "reference", "flare"):
        with Image.open(paths[name]) as photo:
            images[name] = photo.convert("RGB")
            images[name].load()
            if name == "reference":
                exif_bytes = photo.getexif().tobytes()
    if any(list(photo.size) != metadata["dimensions"] for photo in images.values()):
        raise ValueError("Saved candidate dimensions do not match metadata")
    info = {"source_sha256": metadata["source_sha256"], "gps": metadata.get("gps")}
    candidate = {"image": images["input"], "flare": images["flare"], "metadata": dict(synthesis)}
    candidate["metadata"]["reviewed_candidate_metadata"] = str(paths["metadata"])
    return images["reference"], info, exif_bytes, candidate


def candidate_sources(folder):
    folder = Path(folder).resolve()
    records = []
    for path in sorted((folder / "metadata").rglob("*.json")):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        expected = _sample_paths(folder, metadata["key"])["metadata"]
        if path.resolve() != expected or metadata.get("approved") is not False:
            raise ValueError(f"Invalid pending candidate metadata: {path}")
        records.append({"key": metadata["key"], "path": Path(metadata["source_path"])})
    if not records:
        raise ValueError(f"No pending candidates found in {folder}")
    return records


def _write_json_atomic(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def generate_candidates(sources, flares, output, seed=42, strength=1.0, limit=None,
                        light_overrides=None, workers=1):
    """Generate proposals without approval, resuming only the same recorded run."""
    output = Path(output).resolve()
    if not math.isfinite(strength) or strength <= 0 or (limit is not None and limit < 1):
        raise ValueError("strength and optional limit must be positive")
    if workers not in (1, 2):
        raise ValueError("workers must be 1 or 2 to bound full-resolution memory use")
    flares = sorted(map(lambda path: Path(path).resolve(), flares))
    if not flares:
        raise ValueError("At least one flare asset is required")
    overrides = light_overrides or {}
    if not isinstance(overrides, dict) or set(overrides) - {row["key"] for row in sources}:
        raise ValueError("Light overrides must map known source keys to light settings")
    for key, settings in overrides.items():
        if not isinstance(settings, dict) or set(settings) - {"normalized_xy", "rgb"}:
            raise ValueError(f"Invalid light override for {key}; use normalized_xy and optional rgb")
        position = np.asarray(settings.get("normalized_xy"), dtype=float)
        if position.shape != (2,) or not np.isfinite(position).all() or ((position < 0) | (position > 1)).any():
            raise ValueError(f"normalized_xy must be two finite values in [0,1]: {key}")
        if "rgb" in settings:
            rgb = np.asarray(settings["rgb"], dtype=float)
            if (rgb.shape != (3,) or not np.isfinite(rgb).all() or ((rgb < 0) | (rgb > 255)).any()
                    or rgb.max() <= 0):
                raise ValueError(f"rgb must contain three values in [0,255], at least one positive: {key}")
    config = {"schema_version": 1, "synthesis_version": SYNTHESIS_VERSION,
              "seed": int(seed), "strength": float(strength),
              "light_overrides": overrides,
              "sources": [{"key": row["key"], "path": str(Path(row["path"]).resolve()),
                           "sha256": sha256(row["path"])} for row in sources],
              "assets": [{"path": str(path), "size": path.stat().st_size,
                          "mtime_ns": path.stat().st_mtime_ns} for path in flares]}
    config_file = output / "batch_config.json"
    if config_file.exists():
        if json.loads(config_file.read_text(encoding="utf-8")) != config:
            raise ValueError("Existing candidates use different sources, assets, or settings; choose a new output directory")
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError("Candidate output is nonempty without a matching batch configuration")
    else:
        output.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(config_file, config)
    selected = sources if limit is None else sources[:limit]
    def generate_one(index_record):
        index, record = index_record
        paths = _sample_paths(output, record["key"])
        if paths["metadata"].exists():
            load_saved_candidate(output, record)
            print(f"[{index+1}/{len(selected)}] Verified existing candidate: {record['key']}", flush=True)
            return
        if any(path.exists() for path in paths.values()):
            raise FileExistsError(f"Incomplete candidate already exists: {record['key']}; choose a new output directory")
        source, info, exif = read_photo(record["path"])
        settings = overrides.get(record["key"])
        light = tuple(round(position * (size - 1)) for position, size in zip(settings["normalized_xy"], source.size)) \
            if settings else estimate_light(source)
        color, clipped = sample_light_color(source, light)
        if settings and "rgb" in settings:
            color = np.asarray(settings["rgb"], dtype=np.float32)
            color /= color.max()
            clipped = False
        # Stable per-image randomness lets --limit previews expand into a full run.
        digest = hashlib.sha256(f"{seed}:{record['key']}".encode("utf-8")).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        flare = flares[int(rng.integers(len(flares)))]
        candidate = make_candidate(source, flare, light, color, strength, int(rng.integers(0, 2**32)))
        candidate["metadata"]["light_color_uncertain"] = bool(clipped)
        candidate["metadata"]["light_selection"] = "manual_override" if settings else "automatic_brightest_region"
        candidate["metadata"]["light_color_selection"] = "manual_rgb" if settings and "rgb" in settings else "sampled_neighborhood"
        _save_sample(output, record, source, info, exif, candidate, approved=False)
        print(f"[{index+1}/{len(selected)}] Saved pending candidate: {record['key']}", flush=True)
        del source, candidate
    if workers == 1:
        for entry in enumerate(selected):
            generate_one(entry)
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(generate_one, entry) for entry in enumerate(selected)]
            try:
                for future in futures:
                    future.result()
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
    complete = candidate_sources(output)
    # Contact sheets use small previews and never keep full-size photos in memory.
    from PIL import ImageDraw
    sheets = output / "contact-sheets"
    sheets.mkdir(exist_ok=True)
    for page in range(0, len(complete), 6):
        sheet = Image.new("RGB", (1200, 30 + 440 * min(6, len(complete) - page)), "white")
        ImageDraw.Draw(sheet).text((8, 8), "PENDING MANUAL REVIEW: original | added flare | flare layer", fill="black")
        for row, record in enumerate(complete[page:page + 6]):
            with Image.open(_sample_paths(output, record["key"])["preview"]) as preview:
                sheet.paste(preview, (0, 30 + row * 440))
        sheet.save(sheets / f"page-{page // 6 + 1:03d}.jpg", quality=90)
    summary = {"status": "pending_manual_review", "approved": 0, "generated": len(complete),
               "total_source_images": len(sources), "seed": int(seed), "strength": float(strength),
               "output": str(output), "originals_unchanged": all(sha256(row["path"]) == row["sha256"]
                  for row in config["sources"]), "keys": [row["key"] for row in complete]}
    if not summary["originals_unchanged"]:
        raise ValueError("An original source file changed during batch generation")
    _write_json_atomic(output / "summary.json", summary)
    return summary


class ReviewApp:
    def __init__(self, window, sources, flares, output, seed=42, strength=1.0, max_strength=12.0,
                 candidate_root=None):
        import tkinter as tk
        from tkinter import ttk
        self.window, self.sources, self.flares = window, sources, flares
        self.output, self.rng = Path(output), np.random.default_rng(seed)
        self.initial_strength, self.max_strength = strength, max_strength
        self.candidate_root = Path(candidate_root).resolve() if candidate_root else None
        self.index, self.approved_count, self.candidate = -1, 0, None
        window.title("Flare7K++ — manual realism and light-color review")
        self.status = tk.StringVar()
        ttk.Label(window, textvariable=self.status, wraplength=1250).pack(fill="x", padx=12, pady=8)
        panels = ttk.Frame(window)
        panels.pack(fill="both", expand=True)
        self.canvases = []
        for title in ("Original — click the actual light source", "Candidate — only Approve saves it"):
            frame = ttk.Frame(panels)
            frame.pack(side="left", expand=True, fill="both")
            ttk.Label(frame, text=title).pack()
            canvas = tk.Canvas(frame, width=580, height=560, background="#171717", highlightthickness=0)
            canvas.pack()
            self.canvases.append(canvas)
        self.canvases[0].bind("<Button-1>", self.select_light)
        controls = ttk.Frame(window)
        controls.pack(pady=10)
        for label, action in (("Approve [A]", self.approve), ("Reject / new flare [R]", self.regenerate),
                              ("Stronger [+]", lambda: self.adjust_strength(1.5)),
                              ("Weaker [-]", lambda: self.adjust_strength(1/1.5)),
                              ("Choose light color [C]", self.choose_color),
                              ("Skip image [S]", self.next_image), ("Quit [Q]", window.destroy)):
            ttk.Button(controls, text=label, command=action).pack(side="left", padx=3)
        ttk.Label(window, text="Click a light to set placement and sample color. Stronger increases severity; "
                  "it does not fix hue. Use Choose light color if the source is clipped white.").pack(padx=12, pady=5)
        for key, action in (("a", self.approve), ("r", self.regenerate), ("s", self.next_image),
                            ("c", self.choose_color), ("q", window.destroy),
                            ("plus", lambda: self.adjust_strength(1.5)),
                            ("equal", lambda: self.adjust_strength(1.5)),
                            ("minus", lambda: self.adjust_strength(1/1.5))):
            window.bind(f"<Key-{key}>", lambda event, fn=action: fn())
        self.next_image()

    def next_image(self):
        from tkinter import messagebox
        self.index += 1
        while self.index < len(self.sources):
            record = self.sources[self.index]
            existing = self.output / "metadata" / f"{record['key']}.json"
            if existing.is_file():
                if json.loads(existing.read_text(encoding="utf-8")).get("approved") is True:
                    self.index += 1
                    continue
                raise ValueError("Approval destination contains unapproved samples; use a separate approved output directory")
            try:
                if self.candidate_root:
                    self.source, self.info, self.exif, self.candidate = load_saved_candidate(self.candidate_root, record)
                    metadata = self.candidate["metadata"]
                    self.light = tuple(metadata["light_xy"])
                    self.color = np.asarray(metadata["light_rgb"], dtype=np.float32)
                    self.strength = metadata["strength"]
                    self.flare_path = Path(metadata["flare_path"])
                    self.candidate_seed = metadata["seed"]
                    self.clipped = metadata.get("light_color_uncertain", False)
                    self.display_candidate()
                    return
                self.source, self.info, self.exif = read_photo(record["path"])
                self.light = estimate_light(self.source)
                self.color, self.clipped = sample_light_color(self.source, self.light)
                self.strength = self.initial_strength
                self.regenerate()
                return
            except Exception as error:
                messagebox.showerror("Could not open source", f"{record['path']}\n{error}")
                self.index += 1
        messagebox.showinfo("Review finished", f"Approved {self.approved_count} new samples.\nSaved in {self.output}")
        self.window.destroy()

    def regenerate(self):
        self.flare_path = self.flares[int(self.rng.integers(len(self.flares)))]
        self.candidate_seed = int(self.rng.integers(0, 2**32))
        self.render()

    def render(self):
        from tkinter import messagebox
        try:
            self.candidate = make_candidate(self.source, self.flare_path, self.light, self.color,
                                            self.strength, self.candidate_seed)
        except Exception as error:
            self.candidate = None
            messagebox.showerror("Cannot generate candidate", str(error))
            return
        if self.candidate_root:
            self.candidate["metadata"]["reviewed_candidate_metadata"] = str(
                _sample_paths(self.candidate_root, self.sources[self.index]["key"])["metadata"])
        self.display_candidate()

    def display_candidate(self):
        from PIL import ImageTk
        self.photos, self.panel_geometry = [], []
        for canvas, image in zip(self.canvases, (self.source, self.candidate["image"])):
            preview = preview_thumbnail(image, (580, 560), self.source.info.get("icc_profile"))
            offset = ((580-preview.width)//2, (560-preview.height)//2)
            photo = ImageTk.PhotoImage(preview)
            self.photos.append(photo)
            self.panel_geometry.append((offset, preview.size))
            canvas.delete("all")
            canvas.create_image(*offset, image=photo, anchor="nw")
        offset, size = self.panel_geometry[0]
        x = offset[0] + self.light[0] * size[0] / self.source.width
        y = offset[1] + self.light[1] * size[1] / self.source.height
        self.canvases[0].create_oval(x-7, y-7, x+7, y+7, outline="#00ff99", width=2)
        rgb = tuple(np.rint(self.color * 255).astype(int))
        self.status.set(f"{self.index+1}/{len(self.sources)}: {self.sources[self.index]['key']} | "
                        f"strength {self.strength:.2f} | light RGB {rgb} | "
                        f"clipped candidate pixels {self.candidate['metadata']['clipped_pixel_fraction']:.1%} | "
                        f"flare {self.flare_path.name}" +
                        (" | light color uncertain: clipped/dark source; inspect or choose color" if self.clipped else ""))

    def select_light(self, event):
        offset, size = self.panel_geometry[0]
        x, y = event.x-offset[0], event.y-offset[1]
        if not (0 <= x < size[0] and 0 <= y < size[1]):
            return
        self.light = (min(self.source.width-1, int(x*self.source.width/size[0])),
                      min(self.source.height-1, int(y*self.source.height/size[1])))
        self.color, self.clipped = sample_light_color(self.source, self.light)
        self.render()

    def choose_color(self):
        from tkinter import colorchooser
        source_icc = self.source.info.get("icc_profile")
        initial_rgb = _convert_rgb_color(self.color * 255, from_icc=source_icc)
        initial = "#" + "".join(f"{int(round(channel)):02x}" for channel in initial_rgb)
        color, _ = colorchooser.askcolor(initial, title="Color of the scene's actual light")
        if color and max(color) > 0:
            source_rgb = _convert_rgb_color(color, to_icc=source_icc)
            if max(source_rgb) <= 0:
                return
            self.color = source_rgb / max(source_rgb)
            self.clipped = False
            self.render()

    def adjust_strength(self, factor):
        self.strength = float(np.clip(self.strength * factor, 0.05, self.max_strength))
        self.render()

    def approve(self):
        from tkinter import messagebox
        if self.candidate is None:
            return
        try:
            save_approved(self.output, self.sources[self.index], self.source, self.info, self.exif,
                          self.candidate, approved=True)
        except Exception as error:
            messagebox.showerror("Could not save approval", str(error))
            return
        self.approved_count += 1
        self.next_image()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dirs", nargs="+", type=Path,
                        default=[ROOT / "data/Minneapolis", ROOT / "data/Pheonix"])
    parser.add_argument("--flare_root", type=Path, default=ROOT / "data/Flare7Kpp")
    parser.add_argument("--flare_dir", action="append", default=[], type=Path,
                        help="Explicit compound-pattern folder; may be repeated")
    parser.add_argument("--output_dir", type=Path, default=ROOT / "data/flare-reviewed")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--generate_candidates", action="store_true", help="Write an unapproved batch without opening the GUI")
    mode.add_argument("--review_candidates", type=Path, help="Review exact saved pending candidates in this folder")
    parser.add_argument("--limit", type=int, help="Generate only the first N candidates; rerun without it to finish the same batch")
    parser.add_argument("--workers", type=int, choices=[1, 2], default=1,
                        help="Concurrent full-resolution candidates (default 1; 2 needs more RAM)")
    parser.add_argument("--light_overrides", type=Path,
                        help="JSON mapping image keys to normalized_xy:[0..1,0..1] and optional rgb:[0..255]*3")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--max_strength", type=float, default=12.0)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--inspect", action="store_true", help="Validate paths and print counts without opening the GUI")
    args = parser.parse_args()
    if args.limit is not None and (args.limit < 1 or not args.generate_candidates):
        parser.error("--limit must be positive and used with --generate_candidates")
    if args.light_overrides and not args.generate_candidates:
        parser.error("--light_overrides is used with --generate_candidates; GUI light selections are interactive")
    if args.generate_candidates and args.output_dir == ROOT / "data/flare-reviewed":
        args.output_dir = ROOT / "data/flare-candidates"
    if (not math.isfinite(args.strength) or not math.isfinite(args.max_strength)
            or not 0 < args.strength <= args.max_strength):
        parser.error("Require 0 < strength <= max_strength, both finite")
    try:
        sources = candidate_sources(args.review_candidates) if args.review_candidates else collect_sources(args.input_dirs)
        flares = collect_flares(args.flare_root, args.flare_dir)
        output = args.output_dir.resolve()
        for source in [*args.input_dirs, args.flare_root, *args.flare_dir,
                       *([args.review_candidates] if args.review_candidates else [])]:
            folder = source.resolve()
            if output == folder or output in folder.parents or folder in output.parents:
                raise ValueError("Output directory must not overlap original photos or flare asset directories")
    except ValueError as error:
        parser.error(str(error))
    if args.shuffle:
        np.random.default_rng(args.seed).shuffle(sources)
    print(json.dumps({"source_images": len(sources), "flare_patterns": len(flares),
                      "output": str(output), "manual_approval_required": True}, indent=2))
    if args.inspect:
        return
    if args.generate_candidates:
        overrides = json.loads(args.light_overrides.read_text(encoding="utf-8")) if args.light_overrides else None
        print(json.dumps(generate_candidates(sources, flares, output, args.seed, args.strength, args.limit,
                                             overrides, args.workers), indent=2))
        return
    import tkinter as tk
    window = tk.Tk()
    ReviewApp(window, sources, flares, output, args.seed, args.strength, args.max_strength, args.review_candidates)
    window.mainloop()


if __name__ == "__main__":
    main()
