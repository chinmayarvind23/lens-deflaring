"""Build the standalone geographic-guidance Colab notebook from the base notebook.

The generated notebook includes the full geographic runtime source, so users do
not depend on a future commit or on uploading Python files alongside the notebook.
Run this builder after editing any runtime source to refresh the embedded snapshot.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "notebooks/LUCID_ControlNet_Colab.ipynb"
DESTINATION = ROOT / "notebooks/LUCID_ControlNet_Geographic_Colab.ipynb"


def cell(identifier, source, kind="code"):
    result = {"cell_type": kind, "id": identifier, "metadata": {},
              "source": dedent(source).strip() + "\n"}
    if kind == "code":
        result.update(outputs=[], execution_count=None)
        if "# @title" in source:
            result["metadata"] = {"cellView": "form"}
    return result


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected exactly one notebook insertion point: {old[:100]!r}")
    return source.replace(old, new, 1)


def runtime_snapshot():
    paths = [ROOT / name for name in (
        "train_controlnet.py", "infer_controlnet.py", "requirements-controlnet.txt",
        "scripts/download_checkpoints.py", "scripts/colab_prepare_data.py",
        "scripts/prepare_geo_embeddings.py")]
    paths += sorted((ROOT / "lucid_controlnet").glob("*.py"))
    result = {}
    for path in sorted(paths):
        # Text read normalizes Windows line endings; hashes describe embedded bytes.
        source = path.read_text(encoding="utf-8")
        relative = path.relative_to(ROOT).as_posix()
        result[relative] = {"source": source,
                            "sha256": hashlib.sha256(source.encode("utf-8")).hexdigest()}
    return result


INTRO = r'''
# Fine-tune LUCID ControlNet with learned geographic guidance

**Bring paired images; use their embedded GPS or provide a location CSV, then run all cells.**
This notebook clones the project, LUCID, and the official
[OSMGraphCLIP repository](https://github.com/d-michail/osmgraphclip), downloads their public
weights, creates learned location embeddings, trains, saves to Drive, and reloads the result.
The notebook includes its geographic training code; no extra code files or unpublished commit
are needed.

The frozen OSMGraphCLIP **location encoder** turns each longitude/latitude pair into a
256-dimensional learned vector. It learned geographic context during OSMGraphCLIP pretraining;
this is not an OSM road-sign lookup. The vector enters a trainable projection inside the
**copied ControlNet encoder**. Only ControlNet and that projection train. The original LUCID
pipeline, SD-Turbo components, and OSMGraphCLIP location encoder remain frozen.

1. Select **Runtime → Change runtime type → GPU**, preferably **A100 and High-RAM**.
2. Put the images in Drive, or upload one dataset ZIP. If the originals contain GPS metadata,
   no location CSV is needed. Otherwise, include `locations.csv` as described below.
3. Set the data path below and select **Runtime → Run all**. Approve the Drive mount when asked.

```text
my-data/
  input/scene_001.jpg
  output/scene_001.png       # your corrected target
  locations.csv             # optional when every original input contains GPS metadata
  mask/scene_001.png         # optional: white sign, black surroundings
  control/scene_001.png      # optional: otherwise the input is used
  val/                      # optional held-out locations / physical signs
    input/scene_101.jpg
    output/scene_101.png
    locations.csv           # optional when every validation input contains GPS metadata
```

By default, `LOCATION_SOURCE = "auto"` uses a split's existing CSV if present, otherwise it
extracts GPS from that split's **original input photographs** (including supported HEIC files).
GPS is read from the originals recorded in the preparation manifest, because the staged PNG
copies no longer contain that metadata. The original photographs are unchanged.
Choose `csv` to require CSVs, or `exif` to always read the original photos' GPS metadata.
Missing GPS is an error; locations are never guessed or copied from the target images.

When supplying a CSV, use **one row per input image**, with keys relative to the input directory and
**without the file extension**. Latitude and longitude are decimal degrees:

```csv
key,latitude,longitude
scene_001,44.9778,-93.2650
```

Use the actual capture coordinates; the example row above is illustrative. For nested images,
`input/night/scene_001.jpg` has key `night/scene_001`. Targets never supply the location vector.
Missing, duplicate, extra, invalid, or mismatched location rows stop the run with an error.
At inference, this geographic model also needs each new photo's coordinates.

Default resolution is **512×512**. This notebook reports training MSE/LPIPS and validation MSE;
those metrics do not establish correct sign text. Split held-out data by physical sign/location
so nearby views do not leak into validation. Colab Pro does not guarantee a particular GPU:
see the [Colab FAQ](https://research.google.com/colaboratory/faq.html).
'''


SNAPSHOT_INSTALL = r'''
import hashlib

def install_runtime_snapshot(project_dir, snapshot):
    """Verify the entire embedded snapshot before writing any runtime source."""
    project_dir = Path(project_dir).resolve()
    prepared = []
    for relative, record in snapshot.items():
        path = Path(relative)
        destination = (project_dir / path).resolve()
        if path.is_absolute() or ".." in path.parts or not destination.is_relative_to(project_dir):
            raise ValueError(f"Invalid embedded source path: {relative}")
        content = record["source"].encode("utf-8")
        if hashlib.sha256(content).hexdigest() != record["sha256"]:
            raise ValueError(f"Embedded source checksum mismatch: {relative}")
        prepared.append((destination, content))
    for destination, content in prepared:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    return {name: record["sha256"] for name, record in snapshot.items()}

runtime_hashes = install_runtime_snapshot(PROJECT_DIR, RUNTIME_SNAPSHOT)
(RUN_DIR / "runtime_sources.json").write_text(json.dumps(runtime_hashes, indent=2) + "\n")
print(f"Installed and verified {len(runtime_hashes)} embedded runtime files.")
'''


GEO_CLONE = r'''
# @title Clone the pinned OSMGraphCLIP location encoder
if not (OSMGRAPHCLIP_DIR / ".git").is_dir():
    if OSMGRAPHCLIP_DIR.exists():
        raise FileExistsError(f"{OSMGRAPHCLIP_DIR} exists but is not an OSMGraphCLIP checkout")
    run_command(["git", "clone", "--filter=blob:none", OSMGRAPHCLIP_REPO, OSMGRAPHCLIP_DIR])
else:
    origin = subprocess.check_output(
        ["git", "-C", str(OSMGRAPHCLIP_DIR), "remote", "get-url", "origin"], text=True).strip()
    if origin.removesuffix(".git") != OSMGRAPHCLIP_REPO.removesuffix(".git"):
        raise RuntimeError("The existing OSMGraphCLIP directory belongs to a different repository")
run_command(["git", "-C", OSMGRAPHCLIP_DIR, "fetch", "origin", OSMGRAPHCLIP_REVISION])
run_command(["git", "-C", OSMGRAPHCLIP_DIR, "checkout", "--detach", OSMGRAPHCLIP_REVISION])
actual_osm = subprocess.check_output(
    ["git", "-C", str(OSMGRAPHCLIP_DIR), "rev-parse", "HEAD"], text=True).strip()
if actual_osm != OSMGRAPHCLIP_REVISION:
    raise RuntimeError("OSMGraphCLIP source revision mismatch")
revisions = json.loads((RUN_DIR / "source_revisions.json").read_text())
revisions.update(OSMGraphCLIP=actual_osm, OSMGraphCLIP_weights=OSMGRAPHCLIP_WEIGHTS_REVISION)
(RUN_DIR / "source_revisions.json").write_text(json.dumps(revisions, indent=2) + "\n")
print("OSMGraphCLIP's lightweight location encoder uses the existing isolated environment.")
print("No OpenStreetMap query service, graph downloads, or PyTorch Geometric installation is needed.")
'''


GEO_PREPARE = r'''
# @title Create and verify frozen OSMGraphCLIP embeddings
GEO_ROOT = RUN_DIR / "geographic"

def resolve_locations(split, supplied_csv):
    """Use an explicit CSV or extract GPS from original inputs in the pair manifest."""
    if split not in ("train", "val"):
        raise ValueError(f"Unknown data split: {split}")
    supplied_csv = Path(supplied_csv)
    if LOCATION_SOURCE == "csv" or (LOCATION_SOURCE == "auto" and supplied_csv.exists()):
        if not supplied_csv.is_file():
            raise FileNotFoundError(f"Missing location CSV: {supplied_csv}")
        print(f"{split}: using location CSV {supplied_csv}")
        return supplied_csv
    generated_csv = RUN_DIR / "location-csv" / f"{split}-locations.csv"
    command = [MODEL_PYTHON, PROJECT_DIR / "scripts/prepare_geo_embeddings.py",
               "--extract_locations_from_manifest", LOCAL_DATA / "manifest.json",
               "--split", split, "--output_csv", generated_csv]
    run_command(command, cwd=PROJECT_DIR, log_path=RUN_DIR / f"geographic-{split}-gps-extraction.log")
    if not generated_csv.is_file():
        raise RuntimeError(f"GPS extraction returned without its expected CSV: {generated_csv}")
    print(f"{split}: using GPS extracted from original input photographs")
    return generated_csv

GEO_SPLITS = [split for split in ("train", "val") if (LOCAL_DATA / split).is_dir()]
TRAIN_LOCATIONS = resolve_locations("train", TRAIN_LOCATIONS)
if "val" in GEO_SPLITS:
    VAL_LOCATIONS = resolve_locations("val", VAL_LOCATIONS)

def geographic_command(split, *, validate_only=False):
    location_csv = TRAIN_LOCATIONS if split == "train" else VAL_LOCATIONS
    command = [MODEL_PYTHON, PROJECT_DIR / "scripts/prepare_geo_embeddings.py",
               "--input_dir", LOCAL_DATA / split / "input",
               "--locations_csv", location_csv,
               "--output_dir", GEO_ROOT / split,
               "--repo_dir", OSMGRAPHCLIP_DIR,
               "--model_name", OSMGRAPHCLIP_MODEL,
               "--model_revision", OSMGRAPHCLIP_WEIGHTS_REVISION]
    if validate_only:
        command.append("--validate_only")
    return command

# Validate every coordinate and pair mapping before downloading/constructing the encoder.
for split in GEO_SPLITS:
    run_command(geographic_command(split, validate_only=True), cwd=PROJECT_DIR,
                log_path=RUN_DIR / f"geographic-{split}-validation.log")
for split in GEO_SPLITS:
    # This separate CPU process exits before LUCID training loads onto the GPU.
    run_command(geographic_command(split), cwd=PROJECT_DIR,
                log_path=RUN_DIR / f"geographic-{split}-encoding.log")
    manifest = json.loads((GEO_ROOT / split / "manifest.json").read_text())
    if manifest["embedding_dim"] != GEO_EMBEDDING_DIM:
        raise RuntimeError(f"Unexpected OSMGraphCLIP dimension for {split}: {manifest['embedding_dim']}")
print("Geographic embeddings and provenance are saved to:", GEO_ROOT)
print("The frozen location encoder will not occupy GPU memory during LUCID training.")
'''


def build():
    notebook = deepcopy(json.loads(BASE.read_text(encoding="utf-8")))
    cells = {item["id"]: item for item in notebook["cells"]}
    for item in cells.values():
        if isinstance(item["source"], list):
            item["source"] = "".join(item["source"])
    cells["intro"] = cell("intro", INTRO, "markdown")
    settings = cells["settings"]["source"]
    settings = replace_once(settings, 'RUN_NAME = "signs"', 'RUN_NAME = "signs-geographic"')
    settings = replace_once(settings, 'lucid-controlnet-runs', 'lucid-geographic-runs')
    settings = replace_once(settings, 'PROJECT_DIR = Path("/content/lens-deflaring")',
                            'PROJECT_DIR = Path("/content/lens-deflaring-geographic")')
    settings = replace_once(settings, '# This published revision includes every Python source file needed by the notebook.',
                            '# Clone the published base revision, then install this notebook\'s verified geographic source snapshot.')
    settings = replace_once(settings, 'PREVIEW_IMAGES = 4 # @param {type:"integer"}',
                            'PREVIEW_IMAGES = 4 # @param {type:"integer"}\n'
                            'LOCATION_SOURCE = "auto" # @param ["auto", "csv", "exif"]\n'
                            'LOCATIONS_FILENAME = "locations.csv" # @param {type:"string"}\n'
                            '# Use a geographic checkpoint from this notebook for warm starts.\n')
    settings += dedent(r'''

OSMGRAPHCLIP_REPO = "https://github.com/d-michail/osmgraphclip.git"
OSMGRAPHCLIP_REVISION = "7c28143c7b9dfca8e490e5538d767823252aee89"
OSMGRAPHCLIP_WEIGHTS_REVISION = "ea4958efbe0823b7a587dac1cf42075e1b70f016"
OSMGRAPHCLIP_MODEL = "osmgraphclip-ms-l40"
OSMGRAPHCLIP_DIR = Path("/content/osmgraphclip")
GEO_EMBEDDING_DIM = 256
if LOCATION_SOURCE not in ("auto", "csv", "exif"):
    raise ValueError("LOCATION_SOURCE must be auto, csv, or exif")
location_relative = Path(LOCATIONS_FILENAME)
if (not LOCATIONS_FILENAME or location_relative.is_absolute() or ".." in location_relative.parts
        or "\\" in LOCATIONS_FILENAME or ":" in LOCATIONS_FILENAME):
    raise ValueError("LOCATIONS_FILENAME must be a relative CSV path inside each dataset split")
''')
    cells["settings"]["source"] = settings
    cells["mount"]["source"] += dedent(r'''

TRAIN_LOCATIONS = SOURCE_DATA_ROOT / LOCATIONS_FILENAME
VAL_LOCATIONS = SOURCE_DATA_ROOT / VAL_SUBDIR / LOCATIONS_FILENAME
required_locations = [TRAIN_LOCATIONS]
if (SOURCE_DATA_ROOT / VAL_SUBDIR).is_dir():
    required_locations.append(VAL_LOCATIONS)
if LOCATION_SOURCE == "csv":
    for path in required_locations:
        if not path.is_file():
            raise FileNotFoundError(f"Missing location CSV: {path}. Supply key,latitude,longitude for every input.")
''')
    snapshot = runtime_snapshot()
    cells["runtime-snapshot"] = cell("runtime-snapshot",
        "# @title Install the notebook's geographic fine-tuning code\nRUNTIME_SNAPSHOT = "
        + repr(snapshot) + "\n" + dedent(SNAPSHOT_INSTALL))
    cells["geo-clone"] = cell("geo-clone", GEO_CLONE)
    cells["geographic"] = cell("geographic", GEO_PREPARE)
    cells["training-info"]["source"] += dedent('''

Each input has a cached 256-dimensional OSMGraphCLIP vector. Its trainable projection and the
copied ControlNet encoder learn together; the pretrained location encoder and the original
LUCID model stay frozen. Geographic weights are saved with the ControlNet checkpoint.
Geographic checkpoints require matching geographic embeddings at inference. The model receives
no ground-truth sign text, sign template, or target-derived condition.
''')
    training = cells["train"]["source"]
    training = replace_once(training, '"--seed", str(SEED), "--local_files_only"]',
                            '"--seed", str(SEED), "--local_files_only",\n'
                            '               "--geo_embedding_dim", str(GEO_EMBEDDING_DIM),\n'
                            '               "--geo_embeddings_dir", str(GEO_ROOT / "train")]')
    training = replace_once(training, 'command += ["--val_dir", str(LOCAL_DATA / "val")]',
                            'command += ["--val_dir", str(LOCAL_DATA / "val"),\n'
                            '                    "--val_geo_embeddings_dir", str(GEO_ROOT / "val")]')
    cells["train"]["source"] = training
    preview = cells["preview-inference"]["source"]
    preview = replace_once(preview, 'PREVIEW_OUTPUT = RUN_DIR / "preview"',
                            '# Carry the same location vectors into the saved-checkpoint preview.\n'
                            'for key in PREVIEW_KEYS:\n'
                            '    source = GEO_ROOT / PREVIEW_SPLIT / key.with_suffix(".npy")\n'
                            '    destination = PREVIEW_DATA / "geo" / key.with_suffix(".npy")\n'
                            '    destination.parent.mkdir(parents=True, exist_ok=True)\n'
                            '    shutil.copy2(source, destination)\n'
                            'PREVIEW_OUTPUT = RUN_DIR / "preview"')
    preview = replace_once(preview, '"--seed", str(SEED), "--local_files_only"]',
                            '"--seed", str(SEED), "--local_files_only",\n'
                            '             "--geo_embedding_dim", str(GEO_EMBEDDING_DIM),\n'
                            '             "--geo_embeddings_dir", PREVIEW_DATA / "geo"]')
    cells["preview-inference"]["source"] = preview
    cells["preview-display"]["source"] = cells["preview-display"]["source"].replace(
        '"Trained ControlNet"', '"ControlNet + geography"')
    cells["finish"]["source"] += dedent('''

Geographic artifacts saved to Drive:

- `geographic/train/` and optional `geographic/val/`: per-photo `.npy` embeddings and encoder/coordinate provenance.
- `location-csv/`: coordinates extracted from original input photographs when CSVs were not used.
- `runtime_sources.json`: SHA256 hashes of the source code embedded in this notebook.
- `source_revisions.json`: pinned project, LUCID, and OSMGraphCLIP revisions.

For new photos, run the geographic preparation helper with their GPS CSV, then provide
`--geo_embeddings_dir` and `--geo_embedding_dim 256` to `infer_controlnet.py` together with
the saved geographic ControlNet checkpoint. Do not substitute plain latitude/longitude,
random vectors, or image embeddings for OSMGraphCLIP vectors.

The pretrained coordinate encoder is released by
[OSMGraphCLIP](https://github.com/d-michail/osmgraphclip), with public
[MS-L40 weights](https://huggingface.co/d-michail/OSMGraphCLIP-MS-L40).
No hosted Colab execution is implied by this notebook's local validation.
''')
    order = [item["id"] for item in notebook["cells"]]
    order.insert(order.index("environment"), "runtime-snapshot")
    order.insert(order.index("prepare"), "geo-clone")
    order.insert(order.index("weights"), "geographic")
    notebook["cells"] = [cells[name] for name in order]
    notebook["metadata"]["colab"]["name"] = DESTINATION.name
    notebook["metadata"]["geographic_guidance"] = {
        "encoder": "OSMGraphCLIP-MS-L40", "embedding_dim": 256,
        "osmgraphclip_revision": "7c28143c7b9dfca8e490e5538d767823252aee89",
        "weights_revision": "ea4958efbe0823b7a587dac1cf42075e1b70f016",
    }
    DESTINATION.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(DESTINATION)
    return notebook


if __name__ == "__main__":
    build()
