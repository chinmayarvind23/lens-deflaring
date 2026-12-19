"""Build the rented-GPU notebook with learned geographic guidance (OSMGraphCLIP).

Starts from the plain GPU notebook (scripts/build_gpu_notebook.py) and adds the OSMGraphCLIP
location-embedding cells from the geographic Colab notebook (scripts/build_geo_colab_notebook.py).
Unlike the Colab variant it needs no embedded source snapshot: it runs from inside a checkout
of this repository, whose own code already supports --geo_embeddings_dir.
Every input image needs coordinates, from data/train/locations.csv (and val/locations.csv)
or from GPS metadata in the original photographs.
"""
import importlib.util
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "notebooks/LUCID_ControlNet_Geographic_GPU.ipynb"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gpu = _load("build_gpu_notebook")
geo = _load("build_geo_colab_notebook")
cell, replace_once = gpu.cell, gpu.replace_once

INTRO = """
# Fine-tune LUCID ControlNet with learned geographic guidance on a rented GPU

Same workflow as `LUCID_ControlNet_GPU.ipynb`, plus a **location signal**: each photo's
latitude/longitude is turned into a 256-dimensional vector by the frozen
[OSMGraphCLIP](https://github.com/d-michail/osmgraphclip) location encoder. A small trainable
projection feeds that vector into the copied ControlNet encoder and middle block through their
time-conditioning input. Only ControlNet and the projection train; LUCID and the location
encoder stay frozen. No live map service is queried.

1. On the rented machine: `git clone https://github.com/chinmayarvind23/lens-deflaring.git`,
   then open this notebook in Jupyter from the repository's `notebooks/` folder.
2. Set **DATA_ZIP_URL** in the first cell to the Google Drive share link of the dataset ZIP
   (sharing: **Anyone with the link**), or copy the data into the repository's `data/` folder.
3. Run all cells.

```text
data/
  train/
    input/scene_001.png
    output/scene_001.png
    mask/scene_001.png        # optional sign mask
    locations.csv             # key,latitude,longitude for EVERY input
    val/
      input/scene_101.png
      output/scene_101.png
      locations.csv
```

`locations.csv` has one row per input image; the key is the input's relative path without its
extension. With `LOCATION_SOURCE = "auto"` a split without a CSV falls back to GPS metadata in
its original photographs. A missing location stops the run: locations are never guessed, so
**every image needs coordinates**.

At inference, a geographic checkpoint needs each new photo's embedding: run
`scripts/prepare_geo_embeddings.py` on its coordinates, then pass `--geo_embeddings_dir` and
`--geo_embedding_dim 256` to `infer_controlnet.py`.

Requirements are those of the plain GPU notebook (PyTorch 2.5.1 + CUDA 12.4, about 24 GB of GPU
memory, about 50 GB of disk). The location encoder (110 MB) runs once on the CPU before training.
"""

LOCATIONS = r'''

TRAIN_LOCATIONS = SOURCE_DATA_ROOT / LOCATIONS_FILENAME
VAL_LOCATIONS = SOURCE_DATA_ROOT / VAL_SUBDIR / LOCATIONS_FILENAME
required_locations = [TRAIN_LOCATIONS]
if (SOURCE_DATA_ROOT / VAL_SUBDIR).is_dir():
    required_locations.append(VAL_LOCATIONS)
for path in required_locations:
    if path.is_file():
        print("Location CSV:", path)
    elif LOCATION_SOURCE == "csv":
        raise FileNotFoundError(f"Missing location CSV: {path}. Supply key,latitude,longitude for every input.")
    else:
        print(f"No {path.name} in {path.parent}; GPS will be read from the original photographs.")
'''


def build():
    notebook = gpu.build()
    cells = {item["id"]: item for item in notebook["cells"]}

    cells["intro"] = cell("intro", INTRO, "markdown")
    settings = cells["settings"]["source"]
    settings = replace_once(settings, 'RUN_NAME = "signs"', 'RUN_NAME = "signs-geographic"')
    # The Geo run's training set (data/synthetic_geo from data_pipeline/run_synthetic.sh), as used for the report.
    settings = replace_once(settings, 'DATA_ZIP_URL = "" # @param {type:"string"}',
                            'DATA_ZIP_URL = "https://drive.google.com/file/d/1k28pzudqlBpBTGGQ3jGvVb4D4-G6RdpN/view?usp=sharing"')
    settings = replace_once(settings, 'PREVIEW_IMAGES = 4 # @param {type:"integer"}',
                            'PREVIEW_IMAGES = 4 # @param {type:"integer"}\n'
                            'LOCATION_SOURCE = "auto" # @param ["auto", "csv", "exif"]\n'
                            'LOCATIONS_FILENAME = "locations.csv" # @param {type:"string"}\n'
                            '# Use a geographic checkpoint from this notebook for warm starts.')
    settings += dedent(r'''

OSMGRAPHCLIP_REPO = "https://github.com/d-michail/osmgraphclip.git"
OSMGRAPHCLIP_REVISION = "7c28143c7b9dfca8e490e5538d767823252aee89"
OSMGRAPHCLIP_WEIGHTS_REVISION = "ea4958efbe0823b7a587dac1cf42075e1b70f016"
OSMGRAPHCLIP_MODEL = "osmgraphclip-ms-l40"
OSMGRAPHCLIP_DIR = WORK_DIR / "osmgraphclip"
GEO_EMBEDDING_DIM = 256
if LOCATION_SOURCE not in ("auto", "csv", "exif"):
    raise ValueError("LOCATION_SOURCE must be auto, csv, or exif")
location_relative = Path(LOCATIONS_FILENAME)
if (not LOCATIONS_FILENAME or location_relative.is_absolute() or ".." in location_relative.parts
        or "\\" in LOCATIONS_FILENAME or ":" in LOCATIONS_FILENAME):
    raise ValueError("LOCATIONS_FILENAME must be a relative CSV path inside each dataset split")
''')
    cells["settings"]["source"] = settings
    cells["data"]["source"] += dedent(LOCATIONS)

    geo_clone = cell("geo-clone", geo.GEO_CLONE)
    geo_clone["source"] = replace_once(geo_clone["source"],
                                       "# @title Clone the pinned OSMGraphCLIP location encoder",
                                       "# @title 5b. Clone the pinned OSMGraphCLIP location encoder")
    geographic = cell("geographic", geo.GEO_PREPARE)
    geographic["source"] = replace_once(geographic["source"],
                                        "# @title Create and verify frozen OSMGraphCLIP embeddings",
                                        "# @title 6b. Create and verify frozen OSMGraphCLIP embeddings")
    cells["geo-clone"], cells["geographic"] = geo_clone, geographic

    cells["training-info"]["source"] += dedent('''

Each input has a cached 256-dimensional OSMGraphCLIP vector. Its trainable projection and the
copied ControlNet encoder learn together and are saved in the checkpoint, which therefore needs
matching embeddings at inference.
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

Geographic additions in the run folder:

- `geographic/train/` and `geographic/val/`: per-photo `.npy` embeddings with encoder and coordinate provenance.
- `geographic_provenance.json`: the encoder manifests used for training and validation.
- `location-csv/`: coordinates extracted from original photographs when no CSV was supplied.
''')

    order = [item["id"] for item in notebook["cells"]]
    order.insert(order.index("prepare"), "geo-clone")
    order.insert(order.index("weights"), "geographic")
    notebook["cells"] = [cells[name] for name in order]
    notebook["metadata"]["geographic_guidance"] = {
        "encoder": "OSMGraphCLIP-MS-L40", "embedding_dim": 256,
        "osmgraphclip_revision": "7c28143c7b9dfca8e490e5538d767823252aee89",
        "weights_revision": "ea4958efbe0823b7a587dac1cf42075e1b70f016",
    }
    return notebook


if __name__ == "__main__":
    DESTINATION.write_text(gpu.render(build()), encoding="utf-8")
    print(DESTINATION)
