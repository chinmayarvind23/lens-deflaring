"""Strict matching by relative path without extension, with aligned transforms."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}


def image_index(directory):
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


def read_image(path, mask=False):
    if Path(path).suffix.lower() in {".heic", ".heif"}:
        import pillow_heif
        pillow_heif.register_heif_opener()
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("L" if mask else "RGB")


def tensor(image):
    array = np.array(image, dtype=np.float32, copy=True) / 255.0
    if array.ndim == 2:
        array = array[:, :, None]
    return torch.from_numpy(array).permute(2, 0, 1)


class PairedSigns(Dataset):
    """Paired RGB images in [0, 1], optionally with a single-channel sign mask.

    Pair keys are relative paths without the final extension. Masks use white for
    the sign and black for its surroundings; grayscale values are soft weights.
    Training uses one shared crop, with no flips that could reverse sign content.
    With ``missing_masks_are_empty``, images without a mask file get an all-zero
    mask ("no sign") instead of an error; meant for inference on new photos.
    """

    def __init__(self, input_dir, target_dir=None, control_dir=None, mask_dir=None,
                 resolution=512, training=False, geo_embeddings_dir=None, geo_embedding_dim=0,
                 missing_masks_are_empty=False):
        if resolution < 64 or resolution % 64:
            raise ValueError("resolution must be a positive multiple of 64")
        if target_dir and Path(input_dir).resolve() == Path(target_dir).resolve():
            raise ValueError("Input and target must be different directories")
        if target_dir and control_dir and Path(target_dir).resolve() == Path(control_dir).resolve():
            raise ValueError("Control directory cannot be the ground-truth directory")
        self.inputs = image_index(input_dir)
        self.keys = list(self.inputs)
        if bool(geo_embeddings_dir) != bool(geo_embedding_dim):
            raise ValueError("Provide geo_embeddings_dir and positive geo_embedding_dim together")
        self.geography = None
        if geo_embeddings_dir:
            from .geography import GeoEmbeddings
            self.geography = GeoEmbeddings(geo_embeddings_dir, self.keys, geo_embedding_dim)
        self.targets = image_index(target_dir) if target_dir else None
        self.controls = image_index(control_dir) if control_dir else None
        self.masks = image_index(mask_dir) if mask_dir else None
        self.resolution, self.training = resolution, training
        self.missing_masks_are_empty = bool(missing_masks_are_empty)
        for name, index in [("target", self.targets), ("control", self.controls), ("mask", self.masks)]:
            if name == "mask" and index is not None and self.missing_masks_are_empty:
                extra = sorted(index.keys() - self.inputs.keys())[:8]
                if extra:
                    raise ValueError(f"Mask images without a matching input: {extra}")
                continue
            if index is not None and index.keys() != self.inputs.keys():
                missing = sorted(self.inputs.keys() - index.keys())[:8]
                extra = sorted(index.keys() - self.inputs.keys())[:8]
                raise ValueError(f"Unmatched {name} images. Missing: {missing}; extra: {extra}")
        if self.targets:
            target_paths = {path.resolve() for path in self.targets.values()}
            for name, index in [("input", self.inputs), ("control", self.controls)]:
                if index is not None and any(path.resolve() in target_paths for path in index.values()):
                    raise ValueError(f"The {name} images cannot reference ground-truth files")

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        key = self.keys[index]
        images = {"input": read_image(self.inputs[key])}
        for name, mapping in [("target", self.targets), ("control", self.controls), ("mask", self.masks)]:
            if mapping is not None and (name != "mask" or key in mapping):
                images[name] = read_image(mapping[key], mask=name == "mask")
            elif mapping is not None:
                images[name] = Image.new("L", images["input"].size, 0)
        size = images["input"].size
        if any(image.size != size for image in images.values()):
            raise ValueError(f"Unaligned dimensions for {key}; all paired files must have the same oriented size")
        if self.training:
            # One resize/crop shared by every modality. No flips: text/arrows have direction.
            width, height = size
            scale = self.resolution / min(width, height)
            resized = (max(self.resolution, round(width * scale)), max(self.resolution, round(height * scale)))
            left = torch.randint(resized[0] - self.resolution + 1, ()).item()
            top = torch.randint(resized[1] - self.resolution + 1, ()).item()
            box = (left, top, left + self.resolution, top + self.resolution)
        else:
            resized = (self.resolution, self.resolution)
            box = None
        for name, image in images.items():
            image = image.resize(resized, Image.Resampling.NEAREST if name == "mask" else Image.Resampling.LANCZOS)
            images[name] = tensor(image.crop(box) if box else image)
        images.setdefault("control", images["input"].clone())
        images["key"] = key
        images["original_size"] = torch.tensor(size)
        if self.geography is not None:
            images["geo_embedding"] = self.geography[key]
        return images
