"""Cache genuine, frozen OSMGraphCLIP location embeddings for paired images.

CSV columns: key,latitude,longitude. Keys are relative input paths without their
image extension (an image extension is also accepted). Coordinates are WGS84
degrees. No ground-truth images or live map queries enter the location encoder.
"""
import argparse
import csv
import hashlib
import json
import math
import io
from pathlib import Path, PurePosixPath
import subprocess
import sys

import numpy as np


OSM_REPO = "https://github.com/d-michail/osmgraphclip"
OSM_REVISION = "7c28143c7b9dfca8e490e5538d767823252aee89"
MODEL_NAME = "osmgraphclip-ms-l40"
HF_REPO = "d-michail/OSMGraphCLIP-MS-L40"
MODEL_REVISION = "ea4958efbe0823b7a587dac1cf42075e1b70f016"
CHECKPOINT_SHA256 = "95c2f3b6518841b832b8f0053ef3ee3a67c1c2cb38d400029195e0464d01ce08"
EMBEDDING_DIM = 256
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_keys(directory):
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"Input image directory does not exist: {directory}")
    result = set()
    for path in directory.rglob("*"):
        relative = path.relative_to(directory)
        if any(part.startswith(".") or part == "__MACOSX" for part in relative.parts):
            continue
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            key = relative.with_suffix("").as_posix()
            if key in result:
                raise ValueError(f"Ambiguous input image key: {key}")
            result.add(key)
    if not result:
        raise ValueError(f"No supported input images found: {directory}")
    return sorted(result)


def canonical_key(value, strip_extension=True):
    value = value.strip().replace("\\", "/")
    path = PurePosixPath(value)
    if not value or path.is_absolute() or any(part in ("", ".", "..") for part in value.split("/")) or ":" in value:
        raise ValueError(f"Invalid relative image key in locations CSV: {value!r}")
    if strip_extension and path.suffix.lower() in EXTENSIONS:
        path = path.with_suffix("")
    return path.as_posix()


def read_locations(locations_csv, keys):
    rows = {}
    expected = set(keys)
    with Path(locations_csv).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"key", "latitude", "longitude"}.issubset(reader.fieldnames):
            raise ValueError("locations.csv must contain columns key,latitude,longitude")
        for line, row in enumerate(reader, 2):
            try:
                key = canonical_key(row["key"], strip_extension=False)
                if key not in expected:
                    key = canonical_key(key)
                latitude, longitude = float(row["latitude"]), float(row["longitude"])
            except (ValueError, TypeError, AttributeError) as error:
                raise ValueError(f"Invalid locations CSV row {line}: {error}") from error
            if key in rows:
                raise ValueError(f"Duplicate location key: {key}")
            if not (math.isfinite(latitude) and math.isfinite(longitude)
                    and -90 <= latitude <= 90 and -180 <= longitude <= 180):
                raise ValueError(f"Invalid WGS84 latitude/longitude for {key}: {latitude}, {longitude}")
            rows[key] = {"key": key, "latitude": latitude, "longitude": longitude}
    if rows.keys() != expected:
        raise ValueError(f"Unmatched locations. Missing: {sorted(expected - rows.keys())[:8]}; "
                         f"extra: {sorted(rows.keys() - expected)[:8]}")
    return [rows[key] for key in keys]


def extract_locations_from_manifest(manifest_path, split, output_csv):
    """Read capture GPS from original inputs before PNG staging strips EXIF."""
    from PIL import Image

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    pairs = manifest.get("splits", {}).get(split)
    if not pairs:
        raise ValueError(f"No {split} input pairs in the data manifest")
    records, missing = [], []
    registered_heif = False
    for pair in pairs:
        source = Path(pair["sources"]["input"]["path"])
        if source.suffix.lower() in {".heic", ".heif"} and not registered_heif:
            import pillow_heif
            pillow_heif.register_heif_opener()
            registered_heif = True
        try:
            with Image.open(source) as photo:
                gps = photo.getexif().get_ifd(34853)
                def reference(value):
                    return value.decode("ascii").upper() if isinstance(value, bytes) else str(value).upper()
                lat_ref, lon_ref = reference(gps[1]), reference(gps[3])
                if lat_ref not in ("N", "S") or lon_ref not in ("E", "W") or len(gps[2]) != 3 or len(gps[4]) != 3:
                    raise ValueError("Missing GPS reference or coordinates")
                lat = sum(float(value) / divisor for value, divisor in zip(gps[2], (1, 60, 3600)))
                lon = sum(float(value) / divisor for value, divisor in zip(gps[4], (1, 60, 3600)))
                lat *= -1 if lat_ref == "S" else 1
                lon *= -1 if lon_ref == "W" else 1
                if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
                    raise ValueError("Invalid GPS ranges")
                records.append((canonical_key(pair["key"], strip_extension=False), lat, lon))
        except (KeyError, ValueError, TypeError, AttributeError, ZeroDivisionError, OSError):
            missing.append(pair["key"])
    if missing:
        raise ValueError(f"Missing/invalid capture GPS for {len(missing)} {split} images: {missing[:12]}. "
                         "Supply locations.csv with actual coordinates for every input image.")
    if len({row[0] for row in records}) != len(records):
        raise ValueError("Duplicate input keys in data manifest")
    content = io.StringIO(newline="")
    writer = csv.writer(content, lineterminator="\n")
    writer.writerow(["key", "latitude", "longitude"])
    writer.writerows(records)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if output_csv.exists():
        if output_csv.read_text(encoding="utf-8") != content.getvalue():
            raise FileExistsError(f"Coordinate output already exists with different contents: {output_csv}")
    else:
        with output_csv.open("x", encoding="utf-8", newline="") as stream:
            stream.write(content.getvalue())
    return len(records)


def encoder_identity():
    return {"name": MODEL_NAME, "repository": OSM_REPO, "code_revision": OSM_REVISION,
            "hf_repository": HF_REPO, "weights_revision": MODEL_REVISION,
            "checkpoint_sha256": CHECKPOINT_SHA256, "coordinate_order": "longitude,latitude",
            "coordinate_crs": "WGS84 degrees", "normalization": "L2", "embedding_dim": EMBEDDING_DIM}


def load_encoder(repo_dir, checkpoint_path=None):
    """Use official architecture with pinned weights and strict parameter loading."""
    import torch
    from huggingface_hub import hf_hub_download

    repo_dir = Path(repo_dir).resolve()
    revision = subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()
    if revision != OSM_REVISION:
        raise ValueError(f"OSMGraphCLIP checkout must be {OSM_REVISION}; got {revision}")
    if checkpoint_path is None:
        checkpoint_path = hf_hub_download(repo_id=HF_REPO, filename=MODEL_NAME + ".ckpt",
                                          revision=MODEL_REVISION)
    if sha256(checkpoint_path) != CHECKPOINT_SHA256:
        raise ValueError("OSMGraphCLIP checkpoint SHA256 does not match the pinned pretrained weights")
    sys.path.insert(0, str(repo_dir))
    from osmgraphclip.location_encoder import LocationEncoder, get_neural_network, get_positional_encoding
    from osmgraphclip.load_lightweight import _extract_nnet_state_dict

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    hp = state["hyper_parameters"]
    if hp["embed_dim"] != EMBEDDING_DIM:
        raise ValueError("Unexpected pretrained OSMGraphCLIP embedding dimension")
    position = get_positional_encoding(hp["le_type"], hp["legendre_polys"], hp["harmonics_calculation"],
                                      hp["min_radius"], hp["max_radius"], hp["frequency_num"])
    network = get_neural_network(hp["pe_type"], position.embedding_dim, hp["embed_dim"],
                                hp["capacity"], hp["num_hidden_layers"])
    encoder = LocationEncoder(position, network).double()
    encoder.load_state_dict(_extract_nnet_state_dict(state["state_dict"]), strict=True)
    return encoder.eval().requires_grad_(False)


def _validated_vectors(value, count):
    value = np.asarray(value)
    if value.shape != (count, EMBEDDING_DIM) or not np.isfinite(value).all():
        raise ValueError(f"Encoder must produce finite [{count}, {EMBEDDING_DIM}] vectors")
    norms = np.linalg.norm(value.astype(np.float64), axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 1e-12).any():
        raise ValueError("OSMGraphCLIP produced invalid or zero embeddings")
    return (value / norms).astype(np.float32)


def _cache_fingerprint(records):
    encoded = json.dumps({"encoder": encoder_identity(), "records": records}, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _read_cache(output_dir, records, fingerprint):
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Embedding folder has no completed manifest: {output_dir}. Choose a new output directory.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("fingerprint") != fingerprint or manifest.get("encoder") != encoder_identity():
        raise ValueError("Cached geographic embeddings do not match these coordinates/model; choose a new output directory")
    expected = {record["key"] for record in records}
    paths = {path.relative_to(output_dir).with_suffix("").as_posix(): path for path in output_dir.rglob("*.npy")}
    cached = {record["key"]: record for record in manifest["records"]}
    if paths.keys() != expected or cached.keys() != expected or len(manifest["records"]) != len(expected):
        raise ValueError("Cached geographic embedding keys do not match the requested input images")
    for record in records:
        key = record["key"]
        if any(cached[key].get(field) != record[field] for field in ("latitude", "longitude")):
            raise ValueError(f"Cached coordinates mismatch for {key}")
        if sha256(paths[key]) != cached[key]["sha256"]:
            raise ValueError(f"Cached geographic vector failed SHA256 verification: {key}")
        _validated_vectors(np.load(paths[key], allow_pickle=False)[None], 1)
    return manifest


def prepare_embeddings(input_dir, locations_csv, output_dir, repo_dir=None, checkpoint_path=None,
                       batch_size=128, encoder=None):
    """Cache embeddings; injectable encoder is for deterministic offline unit tests."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    records = read_locations(locations_csv, image_keys(input_dir))
    fingerprint = _cache_fingerprint(records)
    output_dir = Path(output_dir).resolve()
    source = Path(input_dir).resolve()
    if output_dir == source or output_dir in source.parents or source in output_dir.parents:
        raise ValueError("Embedding output must not overlap input images")
    if output_dir == Path(locations_csv).resolve():
        raise ValueError("Embedding output cannot be the locations CSV file")
    if output_dir.exists():
        return _read_cache(output_dir, records, fingerprint)
    if encoder is None:
        if repo_dir is None:
            raise ValueError("repo_dir is required to load the pretrained location encoder")
        encoder = load_encoder(repo_dir, checkpoint_path)
    import torch

    output_dir.mkdir(parents=True)
    saved = []
    for start in range(0, len(records), batch_size):
        chunk = records[start:start + batch_size]
        # Official API is longitude first, latitude second, float64.
        coordinates = torch.tensor([[row["longitude"], row["latitude"]] for row in chunk], dtype=torch.float64)
        with torch.inference_mode():
            values = encoder(coordinates).detach().cpu().numpy()
        vectors = _validated_vectors(values, len(chunk))
        for row, vector in zip(chunk, vectors):
            path = output_dir / (row["key"] + ".npy")
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + ".tmp")
            with temporary.open("wb") as stream:
                np.save(stream, vector, allow_pickle=False)
            temporary.replace(path)
            saved.append({**row, "file": path.relative_to(output_dir).as_posix(), "sha256": sha256(path)})
    manifest = {"schema_version": 1, "embedding_dim": EMBEDDING_DIM, "fingerprint": fingerprint,
                "encoder": encoder_identity(), "locations_csv": str(Path(locations_csv).resolve()),
                "locations_csv_sha256": sha256(locations_csv), "records": saved}
    temporary = output_dir / "manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output_dir / "manifest.json")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir")
    parser.add_argument("--locations_csv")
    parser.add_argument("--extract_locations_from_manifest", help="Extract original input EXIF GPS from the paired-data manifest")
    parser.add_argument("--split", choices=["train", "val"], default="train")
    parser.add_argument("--output_csv", help="Destination for EXIF-derived capture coordinates")
    parser.add_argument("--output_dir")
    parser.add_argument("--repo_dir")
    parser.add_argument("--model_name", choices=[MODEL_NAME], default=MODEL_NAME)
    parser.add_argument("--model_revision", choices=[MODEL_REVISION], default=MODEL_REVISION)
    parser.add_argument("--checkpoint_path", help="Optional local copy of the pinned checkpoint; SHA256 is verified")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--validate_only", action="store_true", help="Check every image/location match without loading models")
    args = parser.parse_args()
    if args.extract_locations_from_manifest:
        if not args.output_csv:
            parser.error("--output_csv is required for EXIF extraction")
        count = extract_locations_from_manifest(args.extract_locations_from_manifest, args.split, args.output_csv)
        print(json.dumps({"status": "capture_gps_extracted", "images": count, "locations_csv": args.output_csv}))
        return
    if not args.input_dir or not args.locations_csv:
        parser.error("--input_dir and --locations_csv are required for embedding preparation")
    if args.batch_size < 1:
        parser.error("--batch_size must be positive")
    if args.validate_only:
        records = read_locations(args.locations_csv, image_keys(args.input_dir))
        print(json.dumps({"status": "locations_validated", "images": len(records), "embedding_dim": EMBEDDING_DIM}))
        return
    if not args.output_dir:
        parser.error("--output_dir is required unless --validate_only")
    manifest = prepare_embeddings(args.input_dir, args.locations_csv, args.output_dir, args.repo_dir,
                                  args.checkpoint_path, args.batch_size)
    print(json.dumps({"status": "embeddings_ready", "images": len(manifest["records"]),
                      "embedding_dim": manifest["embedding_dim"], "manifest": str(Path(args.output_dir) / "manifest.json")}))


if __name__ == "__main__":
    main()
