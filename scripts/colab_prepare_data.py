"""Validate paired image folders and stage portable PNG copies for Colab.

This file is standalone: it needs only Pillow (plus pillow-heif for HEIC input).
It never changes source images. The output directory must not already exist.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

from PIL import Image, ImageOps


EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}
_HEIF_REGISTERED = False


def _visible(name):
    return not name.startswith(".") and name != "__MACOSX"


def _subdirectory(parent, name, label):
    relative = Path(name)
    if relative.is_absolute() or not name or ".." in relative.parts:
        raise ValueError(f"{label} must be a relative subdirectory without '..': {name}")
    directory = (parent / relative).resolve()
    if parent.resolve() not in directory.parents:
        raise ValueError(f"{label} must stay inside {parent}: {directory}")
    return directory


def _index(directory):
    if not directory.is_dir():
        raise ValueError(f"Image directory does not exist: {directory}")
    result, folded = {}, {}
    for current, directories, files in os.walk(directory, followlinks=False):
        directories[:] = sorted(name for name in directories if _visible(name))
        for name in sorted(files):
            path = Path(current) / name
            if not _visible(name) or path.suffix.lower() not in EXTENSIONS:
                continue
            key = path.relative_to(directory).with_suffix("").as_posix()
            if key.casefold() in folded:
                raise ValueError(f"Ambiguous image key {key}: {folded[key.casefold()]} and {path}")
            folded[key.casefold()] = path
            result[key] = path
    if not result:
        raise ValueError(f"No supported images in {directory}")
    return dict(sorted(result.items()))


def _read_image(path, mask=False):
    global _HEIF_REGISTERED
    if path.suffix.lower() in {".heic", ".heif"} and not _HEIF_REGISTERED:
        try:
            import pillow_heif
        except ImportError as error:
            raise ValueError("Install pillow-heif to read HEIC/HEIF images") from error
        pillow_heif.register_heif_opener()
        _HEIF_REGISTERED = True
    try:
        with Image.open(path) as original:
            metadata = {
                "original_size": list(original.size),
                "mode": original.mode,
                "exif_orientation": original.getexif().get(274, 1),
            }
            image = ImageOps.exif_transpose(original).convert("L" if mask else "RGB")
            image.load()
            metadata["oriented_size"] = list(image.size)
            return image, metadata
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read image {path}: {error}") from error


def _same_aspect(source_size, target_size):
    """Allow at most one target pixel of rounding when scaling either dimension."""
    sw, sh = source_size
    tw, th = target_size
    return abs(sh * tw / sw - th) <= 1.0 and abs(sw * th / sh - tw) <= 1.0


def _identity(path):
    status = path.stat()
    return (status.st_dev, status.st_ino) if status.st_ino else str(path.resolve())


def _optional_directory(parent, name, label):
    if not name:
        return None
    candidate = _subdirectory(parent, name, label)
    if not candidate.exists():
        return None
    if not candidate.is_dir():
        raise ValueError(f"{label} is not a directory: {candidate}")
    return candidate


def _validation_directory(parent, candidates, label):
    found = []
    for name in dict.fromkeys(candidates):
        candidate = _subdirectory(parent, name, label)
        if candidate.exists():
            found.append(candidate)
    if len(found) > 1:
        raise ValueError(f"Ambiguous {label} directories: {', '.join(map(str, found))}")
    if not found:
        raise ValueError(f"Missing {label}; expected one of {candidates} in {parent}")
    if not found[0].is_dir():
        raise ValueError(f"{label} is not a directory: {found[0]}")
    return found[0]


def _plan_split(split, input_dir, target_dir, control_subdir, mask_subdir,
                allow_single_pair_rename, resize_matching_aspect):
    directories = {"input": input_dir, "target": target_dir}
    for name, subdir in (("control", control_subdir), ("mask", mask_subdir)):
        optional = _optional_directory(input_dir.parent, subdir, f"{split} {name}")
        if optional is not None:
            directories[name] = optional
    indexes = {name: _index(path) for name, path in directories.items()}
    inputs = indexes["input"]
    renames = {}
    for name, index in indexes.items():
        if index.keys() == inputs.keys():
            continue
        if allow_single_pair_rename and len(inputs) == len(index) == 1:
            input_key, original_key = next(iter(inputs)), next(iter(index))
            indexes[name] = {input_key: index[original_key]}
            renames[name] = original_key
        else:
            missing = sorted(inputs.keys() - index.keys())[:8]
            extra = sorted(index.keys() - inputs.keys())[:8]
            raise ValueError(f"Unmatched {split} {name} images. Missing: {missing}; extra: {extra}. "
                             "Single-pair renaming requires --allow_single_pair_rename.")
    pairs = []
    for key in inputs:
        pair = {"key": key, "sources": {}, "outputs": {}, "adjustments": []}
        reference_size = None
        for name, index in indexes.items():
            path = index[key]
            image, info = _read_image(path, mask=name == "mask")
            info.update(path=str(path.resolve()), relative_path=path.relative_to(directories[name]).as_posix())
            pair["sources"][name] = info
            if name == "input":
                reference_size = image.size
                pair["size"] = list(reference_size)
            if name in renames:
                pair["adjustments"].append({"modality": name, "operation": "rename",
                                            "from": renames[name], "to": key})
            if image.size != reference_size:
                if not resize_matching_aspect:
                    raise ValueError(f"Unaligned dimensions for {split}/{key}: input {reference_size}, "
                                     f"{name} {image.size}. Same-aspect resizing requires --resize_matching_aspect.")
                if not _same_aspect(image.size, reference_size):
                    raise ValueError(f"Aspect ratio mismatch for {split}/{key}: input {reference_size}, "
                                     f"{name} {image.size}; refusing to stretch or crop a paired image.")
                pair["adjustments"].append({"modality": name, "operation": "resize",
                                            "from": list(image.size), "to": list(reference_size),
                                            "resampling": "nearest" if name == "mask" else "lanczos"})
            folder = "gt" if name == "target" else name
            pair["outputs"][name] = f"{split}/{folder}/{key}.png"
        pairs.append(pair)
    return pairs


def prepare_data(source, destination, input_subdir="input", target_subdir="output",
                 val_subdir="val", control_subdir="control", mask_subdir="mask",
                 allow_single_pair_rename=False, resize_matching_aspect=False):
    """Validate every image, then atomically create a portable paired dataset.

    Optional control/mask directories are relative to the input folder's parent.
    Validation accepts input/ plus output/ or gt/ (or the configured names).
    """
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if not source.is_dir():
        raise ValueError(f"Source directory does not exist: {source}")
    if destination.exists():
        raise FileExistsError(f"Destination already exists; choose a new staging directory: {destination}")
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("Source and destination directories must not overlap")
    train_input = _subdirectory(source, input_subdir, "input_subdir")
    train_target = _subdirectory(source, target_subdir, "target_subdir")
    splits = {"train": _plan_split("train", train_input, train_target, control_subdir, mask_subdir,
                                    allow_single_pair_rename, resize_matching_aspect)}
    val_root = _optional_directory(source, val_subdir, "val_subdir")
    if val_root is not None:
        val_input = _validation_directory(val_root, [Path(input_subdir).name, "input"], "validation input")
        val_target = _validation_directory(val_root, [Path(target_subdir).name, "output", "gt"],
                                           "validation target")
        splits["val"] = _plan_split("val", val_input, val_target, control_subdir, mask_subdir,
                                     allow_single_pair_rename, resize_matching_aspect)
    targets = {_identity(Path(pair["sources"]["target"]["path"]))
               for pairs in splits.values() for pair in pairs}
    for split, pairs in splits.items():
        for pair in pairs:
            for name in ("input", "control"):
                info = pair["sources"].get(name)
                if info and _identity(Path(info["path"])) in targets:
                    raise ValueError(f"The {split} {name} for {pair['key']} references a ground-truth file")
    manifest = {
        "schema_version": 1, "source": str(source), "destination": str(destination),
        "options": {"allow_single_pair_rename": bool(allow_single_pair_rename),
                    "resize_matching_aspect": bool(resize_matching_aspect)},
        "counts": {"train": len(splits["train"]), "val": len(splits.get("val", []))},
        "splits": splits,
        "notes": "Sources are unchanged. EXIF orientation is applied; staged images are RGB PNGs and masks are grayscale PNGs. Resizing does not establish geometric registration.",
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=destination.parent)).resolve()
    try:
        for pairs in splits.values():
            for pair in pairs:
                for name, info in pair["sources"].items():
                    image, current = _read_image(Path(info["path"]), mask=name == "mask")
                    if current != {key: info[key] for key in current}:
                        raise ValueError(f"Source image changed while preparing data: {info['path']}")
                    if image.size != tuple(pair["size"]):
                        image = image.resize(pair["size"], Image.Resampling.NEAREST if name == "mask"
                                             else Image.Resampling.LANCZOS)
                    output = temporary / pair["outputs"][name]
                    output.parent.mkdir(parents=True, exist_ok=True)
                    image.save(output)
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        # Destination is required to be new; never merge into an old prepared dataset.
        if destination.exists():
            raise FileExistsError(f"Destination appeared during preparation: {destination}")
        temporary.rename(destination)
    except BaseException:
        # Only remove the newly-created temporary directory owned by this call.
        if (temporary.exists() and temporary.parent == destination.parent
                and temporary.name.startswith(f".{destination.name}.tmp-")):
            shutil.rmtree(temporary)
        raise
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--input_subdir", default="input")
    parser.add_argument("--target_subdir", default="output")
    parser.add_argument("--val_subdir", default="val")
    parser.add_argument("--control_subdir", default="control")
    parser.add_argument("--mask_subdir", default="mask")
    parser.add_argument("--allow_single_pair_rename", action="store_true")
    parser.add_argument("--resize_matching_aspect", action="store_true")
    manifest = prepare_data(**vars(parser.parse_args()))
    print(json.dumps({"destination": manifest["destination"], "counts": manifest["counts"],
                      "manifest": str(Path(manifest["destination"]) / "manifest.json")}, indent=2))


if __name__ == "__main__":
    main()
