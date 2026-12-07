"""Strict, offline loading of one learned location vector per input image."""
from pathlib import Path
import hashlib
import json

import numpy as np
import torch


class GeoEmbeddings:
    def __init__(self, directory, keys, dimension):
        if not isinstance(dimension, int) or dimension < 1:
            raise ValueError("geo_embedding_dim must be a positive integer")
        directory = Path(directory)
        if not directory.is_dir():
            raise ValueError(f"Geographic embedding directory does not exist: {directory}")
        paths = {path.relative_to(directory).with_suffix("").as_posix(): path
                 for path in directory.rglob("*.npy") if path.is_file()
                 and not any(part.startswith(".") or part == "__MACOSX" for part in path.relative_to(directory).parts)}
        expected = set(keys)
        if set(paths) != expected:
            raise ValueError(f"Unmatched geographic embeddings. Missing: {sorted(expected - paths.keys())[:8]}; "
                             f"extra: {sorted(paths.keys() - expected)[:8]}")
        self.vectors = {}
        self.manifest = None
        manifest_path = directory / "manifest.json"
        if manifest_path.is_file():
            self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if self.manifest.get("embedding_dim") != dimension:
                raise ValueError("Geographic manifest embedding dimension does not match the model")
            records = self.manifest.get("records", [])
            recorded = {record["key"]: record for record in records}
            if recorded.keys() != expected or len(records) != len(expected):
                raise ValueError("Geographic manifest keys do not match input images")
            for key, path in paths.items():
                if hashlib.sha256(path.read_bytes()).hexdigest() != recorded[key].get("sha256"):
                    raise ValueError(f"Geographic embedding failed manifest SHA256 verification: {key}")
        # Validate before allocating a large restoration model. Vectors are tiny.
        for key in keys:
            try:
                value = np.load(paths[key], allow_pickle=False)
            except (OSError, ValueError) as error:
                raise ValueError(f"Cannot read geographic embedding for {key}: {error}") from error
            if value.shape != (dimension,) or not np.issubdtype(value.dtype, np.floating):
                raise ValueError(f"Geographic embedding for {key} must be a floating vector of shape ({dimension},)")
            if not np.isfinite(value).all() or not np.any(np.abs(value) > 1e-12):
                raise ValueError(f"Geographic embedding for {key} must be finite and nonzero")
            value = value.astype(np.float32)
            if not np.isfinite(value).all():
                raise ValueError(f"Geographic embedding for {key} overflows float32")
            self.vectors[key] = torch.from_numpy(value)

    def __getitem__(self, key):
        return self.vectors[key].clone()


def validate_geo_arguments(args, parser):
    if args.geo_embedding_dim < 0:
        parser.error("--geo_embedding_dim must be nonnegative")
    if bool(args.geo_embeddings_dir) != bool(args.geo_embedding_dim):
        parser.error("Use --geo_embeddings_dir and a positive --geo_embedding_dim together")
    if getattr(args, "val_geo_embeddings_dir", None) and not (args.geo_embedding_dim and args.val_dir):
        parser.error("--val_geo_embeddings_dir requires geographic training and --val_dir")
    if args.geo_embedding_dim and getattr(args, "val_dir", None) and not args.val_geo_embeddings_dir:
        parser.error("Geographic validation requires --val_geo_embeddings_dir")


def geographic_kwargs(item, device=None, batched=True):
    """Keep the existing non-geographic model call unchanged."""
    if "geo_embedding" not in item:
        return {}
    vector = item["geo_embedding"]
    if not batched:
        vector = vector.unsqueeze(0)
    if device is not None:
        vector = vector.to(device)
    return {"geo_embedding": vector}
