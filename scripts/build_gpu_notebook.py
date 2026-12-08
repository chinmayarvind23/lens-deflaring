"""Build the rented-GPU / plain-Jupyter notebook from the Colab notebook.

Training, validation and preview cells are reused unchanged. Only the Colab-specific parts are
replaced: Drive mounting, /content paths, cloning a pinned revision, and the Drive export.
The notebook runs from inside a checkout of this repository and reads pairs from its data/
folder, downloading and unpacking data.zip from a Google Drive share link when data/ is empty.
"""
from copy import deepcopy
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "notebooks/LUCID_ControlNet_Colab.ipynb"
DESTINATION = ROOT / "notebooks/LUCID_ControlNet_GPU.ipynb"


def cell(identifier, source, kind="code"):
    result = {"cell_type": kind, "id": identifier, "metadata": {},
              "source": dedent(source).strip() + "\n"}
    if kind == "code":
        result.update(outputs=[], execution_count=None)
    return result


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected exactly one notebook insertion point: {old[:100]!r}")
    return source.replace(old, new, 1)


INTRO = """
# Fine-tune LUCID ControlNet on a rented GPU

**Run this notebook from inside a clone of this repository** (for example from its `notebooks/`
folder in Jupyter). It uses the repository's own code, fetches the pinned
[LUCID](https://github.com/frakenation/LUCID) submodule, installs a separate Python 3.11
environment, checks your pairs, trains, and writes checkpoints and comparisons to `runs/`.
Only the copied ControlNet encoder is trained; the original LUCID model stays frozen.

1. On the rented machine: `git clone https://github.com/chinmayarvind23/lens-deflaring.git`,
   then open this notebook in Jupyter.
2. Data: `data/` is not stored in Git. Either copy your data folder into the repository's `data/`,
   or set **DATA_ZIP_URL** in the first cell to the Google Drive share link of `data.zip`
   (sharing set to **Anyone with the link**). Cell 2 downloads and unpacks it into `data/`.
3. Run all cells.

Expected layout after cell 2 (the folder names are configurable below):

```text
data/
  train/
    input/scene_001.png
    output/scene_001.png     # corrected ground truth supplied by you
    val/                     # optional, genuinely held-out pairs
      input/scene_101.png
      output/scene_101.png
```

`data.zip` should contain `train/` at its top level (or `input/` and `output/` directly).
Pairs match by relative filename without extension.

Requirements: an NVIDIA GPU supported by PyTorch 2.5.1 with CUDA 12.4 (for example A100, H100,
L40S, A6000, RTX 3090/4090; RTX 50-series and B200 are **not** supported by this build), about
24 GB or more of GPU memory, `git`, internet access, and roughly 50 GB of free disk for the
environment, model weights, checkpoints (~1.46 GB each) and the final archive.
"""

DATA = r'''
# @title 2. Find the paired images (download data.zip from Google Drive if needed)
RUN_DIR.mkdir(parents=True, exist_ok=False)
HELPER_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR.mkdir(parents=True, exist_ok=True)

def find_data_root(folder):
    """A folder holding input/ and output/ itself is the root, even though its val/ also has them."""
    if (folder / INPUT_SUBDIR).is_dir() and (folder / TARGET_SUBDIR).is_dir():
        return folder
    return choose_data_root(folder, INPUT_SUBDIR, TARGET_SUBDIR)


if DATA_DIR.is_dir() and any(p for p in DATA_DIR.iterdir() if not p.name.startswith(".")):
    print("Using the existing data folder:", DATA_DIR)
else:
    if not DATA_ZIP_URL:
        raise ValueError(f"No data in {DATA_DIR}. Set DATA_ZIP_URL to the Google Drive share link of "
                         "data.zip, or copy your data folder into the repository's data/ folder.")
    run_command([sys.executable, "-m", "pip", "install", "--quiet", "gdown==5.2.0"])
    archive = WORK_DIR / (RUN_ID + "-data.zip")
    run_command([sys.executable, "-m", "gdown", "--fuzzy", DATA_ZIP_URL, "-O", archive])
    if not archive.is_file() or not zipfile.is_zipfile(archive):
        raise RuntimeError("The download is not a ZIP file. Check that DATA_ZIP_URL is the share link of "
                           "data.zip and that its sharing is set to 'Anyone with the link'.")
    extracted = WORK_DIR / (RUN_ID + "-extracted")
    safe_extract_zip(archive, extracted)
    root = find_data_root(extracted)
    destination = DATA_DIR / ("train" if root == extracted else root.name)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing data: {destination}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    shutil.move(str(root), str(destination))
    if extracted.exists():  # already moved when the ZIP had input/ and output/ at its top
        shutil.rmtree(extracted)
    archive.unlink()
    print("Unpacked data.zip into", destination)

SOURCE_DATA_ROOT = find_data_root(DATA_DIR)
for split, folder in [("train", SOURCE_DATA_ROOT), ("val", SOURCE_DATA_ROOT / VAL_SUBDIR)]:
    for name in (INPUT_SUBDIR, TARGET_SUBDIR):
        if (folder / name).is_dir():
            count = sum(1 for p in (folder / name).rglob("*") if p.is_file() and not p.name.startswith("."))
            print(f"{split}/{name}: {count} files")
print("Source data:", SOURCE_DATA_ROOT)
print("Checkpoints will be saved to:", RUN_DIR)
'''

REPOSITORY = r'''
# @title 3. Check this repository and fetch the LUCID submodule
run_command(["git", "-C", PROJECT_DIR, "submodule", "update", "--init", "--recursive"])
actual_lucid = subprocess.check_output(
    ["git", "-C", str(PROJECT_DIR / "code/LUCID"), "rev-parse", "HEAD"], text=True).strip()
if actual_lucid != LUCID_REVISION:
    raise RuntimeError("The LUCID submodule revision differs from this notebook's tested revision")
required = ["train_controlnet.py", "infer_controlnet.py", "requirements-controlnet.txt",
            "scripts/download_checkpoints.py", "lucid_controlnet/model.py",
            "lucid_controlnet/controlnet.py", "lucid_controlnet/data.py", "lucid_controlnet/losses.py",
            "code/LUCID/src/model_cfg.py", "code/LUCID/src/mixing_state.py"]
for relative in required:
    if not (PROJECT_DIR / relative).is_file():
        raise FileNotFoundError(f"Required repository file is missing: {relative}")
project_revision = subprocess.check_output(["git", "-C", str(PROJECT_DIR), "rev-parse", "HEAD"], text=True).strip()
uncommitted = bool(subprocess.check_output(
    ["git", "-C", str(PROJECT_DIR), "status", "--porcelain", "--untracked-files=no"], text=True).strip())
(RUN_DIR / "source_revisions.json").write_text(json.dumps(
    {"project": project_revision, "project_uncommitted_changes": uncommitted, "LUCID": actual_lucid},
    indent=2) + "\n")
print("Project revision:", project_revision, "(with uncommitted changes)" if uncommitted else "")
print("LUCID and all fine-tuning source files are ready.")
'''

TRAINING_INFO = """
## Train

The next cell runs the real `train_controlnet.py` with AdamW, MSE + VGG LPIPS,
gradient checkpointing, and your chosen precision. If a mask folder exists, it also enables
the sign and outside-region losses specified above. Checkpoints (~1.46 GB each), logs, and
validation comparisons are written to the run folder under `runs/` throughout the run.

`MAX_STEPS` counts optimizer updates. Accumulation combines several batches per update;
the previous cell displays the corresponding approximate number of dataset passes (epochs).
Use a new run for each experiment. A warm start loads only branch weights into a new optimizer.
If memory runs out, the cell reports failure; it will not silently lower your image resolution.

Long runs: if your Jupyter connection may drop, keep the server running inside `tmux` or `screen`
on the rented machine. The training log is also written to `train-console.log` in the run folder.
"""

FINISH = """
## Your results

- `controlnet-XXXXXX.pt`: learned branch weights; inference still needs the original LUCID/SD-Turbo weights.
- `config.json`, `training_command.txt`, `environment.txt`, and revision manifests: the exact setup.
- `train.jsonl` and `training_loss.png`: training losses.
- `validation/`: comparisons and MSE when validation data was provided.
- `preview/` and `comparisons/`: saved-checkpoint inference and labeled image comparisons.
- `data_manifest.json`: source pairs, staging changes, and dimensions.

Everything above is in the run folder under `runs/`. The final cell packages it into
`artifacts/<run>.zip` in this repository. **Copy that archive off the machine before you stop
or delete the rental**, for example with `scp` or your provider's file browser.
The isolated environment, model weights and staged data live in `.lucid-work/` and
`code/LUCID/checkpoints/` and are reused if you run the notebook again on the same machine.

**Continue from weights:** set `WARM_START_CHECKPOINT` to a saved `.pt` file and start a new run.
The optimizer and step counter start fresh. The notebook does not claim exact training resume.

**Out of memory:** keep batch size 1 and gradient checkpointing, or rent a GPU with more memory.
Lowering `RESOLUTION` is an explicit option, but can erase small sign text.

**Download stalled:** enable `RANGED_DOWNLOAD` and rerun the download cell.
"""


def kernel_import(package, statement):
    """Import into the notebook kernel, installing the package there first if it is missing."""
    return (f"try:\n    {statement}\n"
            f"except ModuleNotFoundError:\n"
            f'    run_command([sys.executable, "-m", "pip", "install", "--quiet", "{package}"])\n'
            f"    import importlib\n    importlib.invalidate_caches()\n    {statement}\n")


def build():
    notebook = deepcopy(json.loads(BASE.read_text(encoding="utf-8")))
    cells = {item["id"]: item for item in notebook["cells"]}
    for item in cells.values():
        if isinstance(item["source"], list):
            item["source"] = "".join(item["source"])

    settings = cells["settings"]["source"]
    settings = replace_once(settings,
        'DATA_SOURCE = "drive_folder" # @param ["drive_folder", "drive_zip", "upload_zip"]\n'
        'DATA_PATH = "/content/drive/MyDrive/lucid/data" # @param {type:"string"}\n',
        '# Google Drive share link of data.zip ("Anyone with the link"); used only when data/ is empty.\n'
        'DATA_ZIP_URL = "" # @param {type:"string"}\n')
    settings = replace_once(settings,
        'OUTPUT_ROOT = "/content/drive/MyDrive/lucid-controlnet-runs" # @param {type:"string"}',
        'OUTPUT_ROOT = "runs" # @param {type:"string"}\n'
        '# A relative OUTPUT_ROOT is inside this repository; runs/ is ignored by Git.')
    settings = replace_once(settings,
        '# This published revision includes every Python source file needed by the notebook.\n'
        'PROJECT_REPO = "https://github.com/chinmayarvind23/lens-deflaring.git"\n'
        'PROJECT_REVISION = "cdb1a70f3380f7d6ea2af33b6765cc417ab8b1cb"\n',
        '# This notebook uses the repository it is opened from; LUCID is pinned by its submodule.\n')
    settings = replace_once(settings,
        'PROJECT_DIR = Path("/content/lens-deflaring")\n'
        'ENV_DIR = Path("/content/lucid-python311")\n'
        'MODEL_PYTHON = ENV_DIR / "bin/python"\n'
        'HELPER_DIR = Path("/content/lucid-notebook-helpers")\n',
        'PROJECT_DIR = next((folder for folder in [Path.cwd(), *Path.cwd().parents]\n'
        '                    if (folder / "train_controlnet.py").is_file() and (folder / "lucid_controlnet").is_dir()), None)\n'
        'if PROJECT_DIR is None:\n'
        '    raise FileNotFoundError("Open this notebook from inside the lens-deflaring repository, "\n'
        '                            "for example from its notebooks/ folder.")\n'
        'DATA_DIR = PROJECT_DIR / "data"\n'
        'WORK_DIR = PROJECT_DIR / ".lucid-work"\n'
        'ENV_DIR = WORK_DIR / "python311"\n'
        'MODEL_PYTHON = ENV_DIR / "bin/python"\n'
        'HELPER_DIR = WORK_DIR / "notebook-helpers"\n')
    settings = replace_once(settings,
        'OUTPUT_ROOT = str(Path(OUTPUT_ROOT).expanduser().resolve())\n'
        'if not Path(OUTPUT_ROOT).is_relative_to(Path("/content/drive/MyDrive").resolve()):\n'
        '    raise ValueError("Keep OUTPUT_ROOT under /content/drive/MyDrive so checkpoints survive runtime deletion")\n',
        'OUTPUT_ROOT = Path(OUTPUT_ROOT).expanduser()\n'
        'OUTPUT_ROOT = str((OUTPUT_ROOT if OUTPUT_ROOT.is_absolute() else PROJECT_DIR / OUTPUT_ROOT).resolve())\n')
    # Defaults for sign-focused training on flare-augmented pairs (see scripts/make_flare_variants.py):
    # with several flare versions per photo a higher learning rate is affordable, and the outside loss
    # (pull towards frozen LUCID on the flared input) would work against removing the added flare.
    settings = replace_once(settings, 'LEARNING_RATE = 0.000005 # @param {type:"number"}',
                            'LEARNING_RATE = 0.00001 # @param {type:"number"}')
    settings = replace_once(settings, 'OUTSIDE_LOSS_WEIGHT = 1.0 # @param {type:"number"}',
                            'OUTSIDE_LOSS_WEIGHT = 0.0 # @param {type:"number"}')
    settings = replace_once(settings, 'LOCAL_DATA = Path("/content/lucid-colab-data") / RUN_ID',
                            'LOCAL_DATA = WORK_DIR / "staged-data" / RUN_ID')
    settings = replace_once(settings, 'print("Persistent results:", RUN_DIR)',
                            'print("Project:", PROJECT_DIR)\nprint("Results:", RUN_DIR)')
    cells["settings"]["source"] = settings

    hardware = cells["hardware"]["source"]
    hardware = replace_once(hardware, "shutil.disk_usage('/content')", "shutil.disk_usage(sys.argv[2])")
    hardware = replace_once(hardware, 'run_python("hardware.py", HARDWARE_CODE, [RUN_DIR / "hardware.json"])',
                            'run_python("hardware.py", HARDWARE_CODE, [RUN_DIR / "hardware.json", WORK_DIR])')
    hardware = replace_once(hardware, '"No usable GPU. Choose Runtime > Change runtime type > GPU, then rerun."',
                            '"No usable GPU is visible to PyTorch. Check nvidia-smi on this machine."')
    hardware = replace_once(hardware, '"Select an A100, L4, or T4 runtime and retry."',
                            '"PyTorch 2.5.1 + CUDA 12.4 supports GPUs up to Hopper (A100, H100, L40S, RTX 30/40); "\n'
                            '                       "RTX 50-series and B200 need a newer build."')
    hardware = replace_once(hardware,
        'print("Consider selecting High-RAM: loading the full pretrained model can exceed standard runtime RAM.")',
        'print("Less than 20 GiB of RAM: loading the full pretrained model may run out of memory.")')
    hardware = replace_once(hardware, 'print("if training runs out of GPU memory, select a larger GPU or explicitly lower RESOLUTION.")',
                            'print("if training runs out of GPU memory, rent a larger GPU or explicitly lower RESOLUTION.")')
    cells["hardware"]["source"] = hardware

    environment = cells["environment"]["source"]
    environment = replace_once(environment, "# Colab's Python can be newer than the versions supported by LUCID's pinned libraries.",
                               "# The machine's Python can differ from the versions supported by LUCID's pinned libraries.")
    cells["environment"]["source"] = environment

    # Unlike Colab, a rented machine's notebook kernel may lack matplotlib and Pillow.
    cells["losses"]["source"] = replace_once(cells["losses"]["source"], "import matplotlib.pyplot as plt\n",
                                             kernel_import("matplotlib", "import matplotlib.pyplot as plt"))
    cells["preview-display"]["source"] = replace_once(cells["preview-display"]["source"],
                                                      "from PIL import Image, ImageDraw\n",
                                                      kernel_import("pillow", "from PIL import Image, ImageDraw"))

    preview = cells["preview-inference"]["source"]
    preview = replace_once(preview, 'PREVIEW_DATA = Path("/content") / (RUN_ID + "-preview")',
                           'PREVIEW_DATA = WORK_DIR / (RUN_ID + "-preview")')
    cells["preview-inference"]["source"] = preview

    export = cells["export-artifacts"]["source"]
    packer = export[export.index("def pack_artifacts"):export.index("ARTIFACTS_ZIP = ")]
    cells["export-artifacts"]["source"] = (
        "# @title 12. Archive this run's artifacts\n" + packer + dedent('''
        ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
        ARTIFACTS_ZIP = pack_artifacts(RUN_DIR, ARTIFACTS_DIR / (RUN_ID + ".zip"))
        print(f"Saved {ARTIFACTS_ZIP} ({ARTIFACTS_ZIP.stat().st_size / 1e9:.2f} GB)")
        print("Copy it off this machine before stopping the rental, for example:")
        print(f"  scp <user>@<host>:{ARTIFACTS_ZIP} .")
        print("The run folder is also kept:", RUN_DIR)
        '''))

    replacements = {
        "intro": cell("intro", INTRO, "markdown"),
        "mount": cell("data", DATA),
        "clone": cell("repository", REPOSITORY),
        "training-info": cell("training-info", TRAINING_INFO, "markdown"),
        "finish": cell("finish", FINISH, "markdown"),
    }
    ordered = []
    for item in notebook["cells"]:
        item = replacements.get(item["id"], cells[item["id"]])
        item["metadata"] = {}
        ordered.append(item)
    notebook["cells"] = ordered
    notebook["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}}
    return notebook


def render(notebook):
    return json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    DESTINATION.write_text(render(build()), encoding="utf-8")
    print(DESTINATION)
