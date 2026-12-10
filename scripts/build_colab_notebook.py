"""Build the self-contained Colab notebook (no build step is needed by its user)."""
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
cells = []


def markdown(identifier, source):
    cells.append({"cell_type": "markdown", "id": identifier, "metadata": {},
                  "source": dedent(source).strip() + "\n"})


def code(identifier, source):
    cells.append({"cell_type": "code", "id": identifier,
                  "metadata": {"cellView": "form"} if "# @title" in source else {},
                  "source": dedent(source).strip() + "\n", "outputs": [], "execution_count": None})


markdown("intro", """
# Fine-tune LUCID ControlNet in Colab

**Bring your paired images; this notebook fetches all code and pretrained weights.**
It clones [this project](https://github.com/chinmayarvind23/lens-deflaring) and the
[LUCID repository](https://github.com/frakenation/LUCID), installs a separate Python 3.11
environment, checks your pairs, trains, saves checkpoints to Drive, and runs a comparison.
Only the copied ControlNet encoder is trained; the original LUCID model stays frozen.

1. Choose **Runtime → Change runtime type → GPU**. Prefer **A100 and High-RAM** when available.
2. Put your data folder or ZIP in Google Drive, or select **upload_zip** below.
3. Set **DATA_PATH** and the folder names in the first cell, then choose **Runtime → Run all**.
   Approve the Drive mount when Colab asks. No code-file uploads or Hugging Face token are needed
   for the public checkpoints used here.

Expected data (you may change the subfolder names below):

```text
my-data/
  input/scene_001.jpg
  output/scene_001.png       # corrected ground truth supplied by you
  control/scene_001.png     # optional; otherwise the input is the control
  mask/scene_001.png        # optional; white sign, black elsewhere
  val/                     # optional, genuinely held-out pairs
    input/scene_101.jpg
    output/scene_101.png
```

For multiple pairs, match relative filenames without extensions. Never pair files by sorting
unrelated names. The optional single-pair and size-normalization settings are visible below;
all changes are made to local working copies and recorded in `data_manifest.json`.
Resizing does **not** align different viewpoints or fix inaccurate ground truth.

The default resolution is **512**, not the 128-pixel CPU smoke-test setting. A successful run
does not guarantee readable/correct signs. This notebook reports training MSE/LPIPS and
validation MSE; PSNR, SSIM, and PSNRflare are not implemented by the current training script.

Colab hardware and session duration depend on availability; a Pro subscription does not
guarantee a particular GPU. See the [Colab FAQ](https://research.google.com/colaboratory/faq.html).
The separate Python environment avoids changing Colab's notebook kernel packages as
[runtime versions](https://research.google.com/colaboratory/runtime-version-faq.html) change.
""")

code("settings", r'''
# @title 1. Data and training settings
from pathlib import Path
from datetime import datetime, timezone
import json, math, os, shlex, shutil, signal, stat, subprocess, sys, zipfile

DATA_SOURCE = "drive_folder" # @param ["drive_folder", "drive_zip", "upload_zip"]
DATA_PATH = "/content/drive/MyDrive/lucid/data" # @param {type:"string"}
INPUT_SUBDIR = "input" # @param {type:"string"}
TARGET_SUBDIR = "output" # @param {type:"string"}
VAL_SUBDIR = "val" # @param {type:"string"}
OUTPUT_ROOT = "/content/drive/MyDrive/lucid-controlnet-runs" # @param {type:"string"}
RUN_NAME = "signs" # @param {type:"string"}

MAX_STEPS = 1000 # @param {type:"integer"}
RESOLUTION = 512 # @param {type:"integer"}
BATCH_SIZE = 1 # @param {type:"integer"}
GRADIENT_ACCUMULATION = 4 # @param {type:"integer"}
LEARNING_RATE = 0.000005 # @param {type:"number"}
CHECKPOINT_EVERY = 250 # @param {type:"integer"}
VALIDATE_EVERY = 50 # @param {type:"integer"}
PRECISION = "auto" # @param ["auto", "fp16", "bf16"]
PROMPT = "enhance this low-light image" # @param {type:"string"}
SEED = 42 # @param {type:"integer"}

# A unique input and unique target may have different names, as in the local smoke test.
ALLOW_SINGLE_PAIR_RENAME = True # @param {type:"boolean"}
# Only matching aspect ratios may be resized; different viewpoints still need alignment.
RESIZE_MATCHING_ASPECT = True # @param {type:"boolean"}
SIGN_LOSS_WEIGHT = 5.0 # @param {type:"number"}
OUTSIDE_LOSS_WEIGHT = 1.0 # @param {type:"number"}
# L1 on image gradients inside the sign (letter/symbol strokes). 0 turns it off.
SIGN_EDGE_LOSS_WEIGHT = 0.0 # @param {type:"number"}
# Feed the sign mask to the ControlNet as a 4th hint channel. Inference then needs masks too.
MASK_HINT = False # @param {type:"boolean"}
# These region losses and the mask hint are enabled only when the mask/ directory exists.
WARM_START_CHECKPOINT = "" # @param {type:"string"}
# Warm start loads branch weights into a NEW optimizer; it is not an exact resume.
RANGED_DOWNLOAD = False # @param {type:"boolean"}
PREVIEW_IMAGES = 4 # @param {type:"integer"}

# This published revision includes every Python source file needed by the notebook.
PROJECT_REPO = "https://github.com/chinmayarvind23/lens-deflaring.git"
PROJECT_REVISION = "cdb1a70f3380f7d6ea2af33b6765cc417ab8b1cb"
LUCID_REVISION = "5213434ed2d6a8e13c0fa4aeac416ab752061f3f"
LUCID_WEIGHTS_REVISION = "7f6e930c46a6cae252a092a7d2245af17616b6f7"
SD_TURBO_REVISION = "b261bac6fd2cf515557d5d0707481eafa0485ec2"
PROJECT_DIR = Path("/content/lens-deflaring")
ENV_DIR = Path("/content/lucid-python311")
MODEL_PYTHON = ENV_DIR / "bin/python"
HELPER_DIR = Path("/content/lucid-notebook-helpers")

if not RUN_NAME or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in RUN_NAME):
    raise ValueError("RUN_NAME must contain only letters, digits, '-' or '_'.")
for name, value in {"MAX_STEPS": MAX_STEPS, "BATCH_SIZE": BATCH_SIZE,
                    "GRADIENT_ACCUMULATION": GRADIENT_ACCUMULATION,
                    "CHECKPOINT_EVERY": CHECKPOINT_EVERY, "VALIDATE_EVERY": VALIDATE_EVERY,
                    "PREVIEW_IMAGES": PREVIEW_IMAGES}.items():
    if not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
if RESOLUTION < 64 or RESOLUTION % 64:
    raise ValueError("RESOLUTION must be a positive multiple of 64")
if not math.isfinite(LEARNING_RATE) or LEARNING_RATE <= 0:
    raise ValueError("LEARNING_RATE must be finite and positive")
if not isinstance(MASK_HINT, bool):
    raise ValueError("MASK_HINT must be True or False")
if any(not math.isfinite(v) or v < 0 for v in (SIGN_LOSS_WEIGHT, OUTSIDE_LOSS_WEIGHT, SIGN_EDGE_LOSS_WEIGHT)):
    raise ValueError("Region loss weights must be finite and nonnegative")
OUTPUT_ROOT = str(Path(OUTPUT_ROOT).expanduser().resolve())
if not Path(OUTPUT_ROOT).is_relative_to(Path("/content/drive/MyDrive").resolve()):
    raise ValueError("Keep OUTPUT_ROOT under /content/drive/MyDrive so checkpoints survive runtime deletion")
RUN_ID = RUN_NAME + "-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
RUN_DIR = Path(OUTPUT_ROOT) / RUN_ID
LOCAL_DATA = Path("/content/lucid-colab-data") / RUN_ID
print("Run:", RUN_ID)
print("Persistent results:", RUN_DIR)
print("This run will perform", MAX_STEPS, "optimizer updates.")
''')

code("utilities", r'''
# @title Notebook helpers (run automatically)
def run_command(arguments, *, cwd=None, log_path=None, extra_env=None):
    """Stream child output and fail the cell if the actual command fails."""
    command = [str(arg) for arg in arguments]
    environment = os.environ.copy()
    environment.pop("PYTHONHOME", None)
    environment.update({"PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
                        "PYTHONNOUSERSITE": "1", "PYTHONPATH": str(PROJECT_DIR),
                        "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"})
    if extra_env:
        environment.update(extra_env)
    print("$", shlex.join(command), flush=True)
    log = None
    if log_path is not None:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        log = open(log_path, "w", encoding="utf-8")
    process = None
    try:
        process = subprocess.Popen(command, cwd=cwd, env=environment,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace", bufsize=1)
        for line in process.stdout:
            print(line, end="", flush=True)
            if log:
                log.write(line)
                log.flush()
        result = process.wait()
        if result != 0:
            raise RuntimeError(f"Command exited with code {result}. Read the output above"
                               + (f" or {log_path}." if log_path else "."))
    except KeyboardInterrupt:
        if process is not None and process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        raise
    except BaseException:
        # A Drive write failure must not leave GPU training running unattended.
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        raise
    finally:
        if log:
            log.close()


def run_python(name, source, arguments=(), *, log_path=None):
    HELPER_DIR.mkdir(parents=True, exist_ok=True)
    script = HELPER_DIR / name
    script.write_text(source, encoding="utf-8")
    run_command([MODEL_PYTHON, script, *arguments], cwd=PROJECT_DIR, log_path=log_path,
                extra_env={"PYTHONPATH": str(PROJECT_DIR)})


def safe_extract_zip(archive, destination):
    """Extract local data without accepting paths outside the staging folder."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"Extraction destination already exists: {destination}")
    with zipfile.ZipFile(archive) as zipped:
        seen = set()
        for member in zipped.infolist():
            normalized = member.filename.replace("\\", "/")
            path = Path(normalized)
            if normalized.startswith("/") or path.is_absolute() or ".." in path.parts or any(":" in part for part in path.parts):
                raise ValueError(f"Unsafe ZIP member: {member.filename}")
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"ZIP symlinks are not supported: {member.filename}")
            canonical = str(path).casefold().rstrip("/")
            if canonical in seen:
                raise ValueError(f"Duplicate ZIP member: {member.filename}")
            seen.add(canonical)
        needed = sum(member.file_size for member in zipped.infolist())
        if needed > shutil.disk_usage(destination.parent).free:
            raise RuntimeError("Not enough local disk to extract this ZIP")
        destination.mkdir(parents=True)
        zipped.extractall(destination)


def choose_data_root(folder, input_subdir, target_subdir):
    """Accept a ZIP with or without one enclosing dataset folder."""
    folder = Path(folder)
    candidates = [folder] + [p for p in folder.iterdir()
                              if p.is_dir() and p.name != "__MACOSX" and not p.name.startswith(".")]
    matches = [p for p in candidates if (p / input_subdir).is_dir() and (p / target_subdir).is_dir()]
    if len(matches) != 1:
        raise ValueError("Expected one dataset root containing " + input_subdir + " and " + target_subdir
                         + ". Check DATA_PATH / INPUT_SUBDIR / TARGET_SUBDIR and the folder layout.")
    return matches[0]
''')

code("mount", r'''
# @title 2. Mount Drive and locate your data
from google.colab import drive, files
drive.mount("/content/drive")
RUN_DIR.mkdir(parents=True, exist_ok=False)
HELPER_DIR.mkdir(parents=True, exist_ok=True)

if DATA_SOURCE == "upload_zip":
    print("Upload ONE ZIP containing your paired image directories.")
    uploads = files.upload()
    if len(uploads) != 1:
        raise ValueError("Upload exactly one dataset ZIP")
    upload_name, content = next(iter(uploads.items()))
    archive = Path("/content") / (RUN_ID + "-data.zip")
    archive.write_bytes(content)
    del content, uploads
    extracted = Path("/content") / (RUN_ID + "-extracted")
    safe_extract_zip(archive, extracted)
    SOURCE_DATA_ROOT = choose_data_root(extracted, INPUT_SUBDIR, TARGET_SUBDIR)
elif DATA_SOURCE == "drive_zip":
    archive = Path(DATA_PATH)
    if not archive.is_file():
        raise FileNotFoundError(f"Dataset ZIP not found: {archive}")
    local_archive = Path("/content") / (RUN_ID + "-data.zip")
    shutil.copy2(archive, local_archive)
    extracted = Path("/content") / (RUN_ID + "-extracted")
    safe_extract_zip(local_archive, extracted)
    SOURCE_DATA_ROOT = choose_data_root(extracted, INPUT_SUBDIR, TARGET_SUBDIR)
else:
    if not Path(DATA_PATH).is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {DATA_PATH}")
    SOURCE_DATA_ROOT = choose_data_root(Path(DATA_PATH), INPUT_SUBDIR, TARGET_SUBDIR)
print("Source data:", SOURCE_DATA_ROOT)
print("Checkpoints will be saved directly to:", RUN_DIR)
''')

code("clone", r'''
# @title 3. Clone the project and LUCID
if not (PROJECT_DIR / ".git").is_dir():
    if PROJECT_DIR.exists():
        raise FileExistsError(f"{PROJECT_DIR} exists but is not the expected Git checkout")
    run_command(["git", "clone", "--filter=blob:none", PROJECT_REPO, PROJECT_DIR])
else:
    origin = subprocess.check_output(["git", "-C", str(PROJECT_DIR), "remote", "get-url", "origin"], text=True).strip()
    if origin.removesuffix(".git") != PROJECT_REPO.removesuffix(".git"):
        raise RuntimeError("The existing folder belongs to a different repository")
run_command(["git", "-C", PROJECT_DIR, "fetch", "origin", PROJECT_REVISION])
run_command(["git", "-C", PROJECT_DIR, "checkout", "--detach", PROJECT_REVISION])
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
(RUN_DIR / "source_revisions.json").write_text(json.dumps(
    {"project": PROJECT_REVISION, "LUCID": actual_lucid}, indent=2) + "\n")
print("Both repositories and all fine-tuning source files are ready.")
''')

code("environment", r'''
# @title 4. Install the isolated training environment (no kernel restart needed)
# Colab's Python can be newer than the versions supported by LUCID's pinned libraries.
run_command([sys.executable, "-m", "pip", "install", "--quiet", "uv"])
UV = [sys.executable, "-m", "uv"]
run_command([*UV, "python", "install", "3.11"])
if not MODEL_PYTHON.is_file():
    run_command([*UV, "venv", "--python", "3.11", ENV_DIR])
run_command([*UV, "pip", "install", "--python", MODEL_PYTHON,
             "torch==2.5.1", "torchvision==0.20.1", "--index-url", "https://download.pytorch.org/whl/cu124"])
run_command([*UV, "pip", "install", "--python", MODEL_PYTHON,
             "-r", PROJECT_DIR / "requirements-controlnet.txt"])
run_command([*UV, "pip", "check", "--python", MODEL_PYTHON])
freeze = subprocess.check_output([*UV, "pip", "freeze", "--python", str(MODEL_PYTHON)], text=True)
(RUN_DIR / "environment.txt").write_text(freeze)
print("Model commands will use", MODEL_PYTHON, "; the notebook kernel is unchanged.")
''')

code("hardware", r'''
# @title 5. Check GPU compatibility and choose precision
HARDWARE_CODE = r"""
import json, shutil, sys
from pathlib import Path
import psutil, torch, torchvision, diffusers, transformers
if sys.version_info[:2] != (3, 11):
    raise RuntimeError("The isolated environment must use Python 3.11")
if not torch.cuda.is_available():
    raise RuntimeError("No usable GPU. Choose Runtime > Change runtime type > GPU, then rerun.")
try:
    x = torch.randn(2, 3, 16, 16, device="cuda", requires_grad=True)
    conv = torch.nn.Conv2d(3, 4, 3).cuda()
    conv(x).square().mean().backward()
    torch.cuda.synchronize()
except Exception as error:
    raise RuntimeError("The assigned GPU/driver does not support the pinned PyTorch build. "
                       "Select an A100, L4, or T4 runtime and retry.") from error
hardware = {"gpu": torch.cuda.get_device_name(0),
            "vram_gib": torch.cuda.get_device_properties(0).total_memory / 2**30,
            "ram_gib": psutil.virtual_memory().total / 2**30,
            "free_disk_gib": shutil.disk_usage('/content').free / 2**30,
            "bf16": torch.cuda.is_bf16_supported(), "torch": torch.__version__,
            "python": sys.version, "diffusers": diffusers.__version__}
Path(sys.argv[1]).write_text(json.dumps(hardware, indent=2) + "\n")
print(json.dumps(hardware, indent=2))
"""
run_python("hardware.py", HARDWARE_CODE, [RUN_DIR / "hardware.json"])
HARDWARE = json.loads((RUN_DIR / "hardware.json").read_text())
MIXED_PRECISION = ("bf16" if HARDWARE["bf16"] else "fp16") if PRECISION == "auto" else PRECISION
if MIXED_PRECISION == "bf16" and not HARDWARE["bf16"]:
    raise ValueError("This GPU does not support BF16. Set PRECISION to auto or fp16.")
if HARDWARE["free_disk_gib"] < 15:
    raise RuntimeError("At least 15 GiB of local free space is needed for checkpoints and staging data")
if HARDWARE["ram_gib"] < 20:
    print("Consider selecting High-RAM: loading the full pretrained model can exceed standard runtime RAM.")
if HARDWARE["vram_gib"] < 20:
    print("This GPU has limited training memory. Batch size 1 and checkpointing are enabled;")
    print("if training runs out of GPU memory, select a larger GPU or explicitly lower RESOLUTION.")
print("Training precision:", MIXED_PRECISION, "(VAE and flare network remain FP32)")
''')

# The preparation helper is embedded, so opening this notebook requires no unpublished code.
helper = (ROOT / "scripts/colab_prepare_data.py").read_text(encoding="utf-8")
code("prepare", '# @title 6. Validate every pair and prepare local working copies\n'
     + 'PREPARE_DATA_CODE = ' + repr(helper) + '\n'
     + dedent(r'''
prepare_arguments = ["--source", str(SOURCE_DATA_ROOT), "--destination", str(LOCAL_DATA),
                     "--input_subdir", INPUT_SUBDIR, "--target_subdir", TARGET_SUBDIR,
                     "--val_subdir", VAL_SUBDIR]
if ALLOW_SINGLE_PAIR_RENAME:
    prepare_arguments.append("--allow_single_pair_rename")
if RESIZE_MATCHING_ASPECT:
    prepare_arguments.append("--resize_matching_aspect")
run_python("prepare_data.py", PREPARE_DATA_CODE, prepare_arguments,
           log_path=RUN_DIR / "data-preparation.log")
shutil.copy2(LOCAL_DATA / "manifest.json", RUN_DIR / "data_manifest.json")
# Preflight the exact dataset class used by train_controlnet.py on ALL prepared images.
PREFLIGHT_CODE = r"""
import json, sys
from pathlib import Path
from lucid_controlnet.data import PairedSigns
root, resolution, output = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
counts = {}
for split in ('train', 'val'):
    folder = root / split
    if not folder.is_dir():
        continue
    dataset = PairedSigns(folder/'input', folder/'gt',
                         folder/'control' if (folder/'control').is_dir() else None,
                         folder/'mask' if (folder/'mask').is_dir() else None,
                         resolution=resolution)
    for index in range(len(dataset)):
        dataset[index]
    counts[split] = len(dataset)
output.write_text(json.dumps(counts, indent=2) + '\n')
print('Validated image pairs:', counts)
"""
run_python("preflight.py", PREFLIGHT_CODE, [LOCAL_DATA, RESOLUTION, RUN_DIR / "pair_counts.json"])
PAIR_COUNTS = json.loads((RUN_DIR / "pair_counts.json").read_text())
N_PAIRS = PAIR_COUNTS["train"]
MICROBATCHES_PER_EPOCH = math.ceil(N_PAIRS / BATCH_SIZE)
APPROX_EPOCHS = MAX_STEPS * GRADIENT_ACCUMULATION / MICROBATCHES_PER_EPOCH
print(f"{N_PAIRS} training pairs; {MAX_STEPS} updates ≈ {APPROX_EPOCHS:.2f} passes through this dataset.")
print("No flips are used. Target images are supervision only, never ControlNet inputs.")
'''))

code("weights", r'''
# @title 7. Download SD-Turbo, LUCID, flare, and LPIPS weights
CHECKPOINT_ROOT = PROJECT_DIR / "code/LUCID/checkpoints"
download = [MODEL_PYTHON, PROJECT_DIR / "scripts/download_checkpoints.py",
            "--output_dir", CHECKPOINT_ROOT, "--sd_revision", SD_TURBO_REVISION,
            "--lucid_revision", LUCID_WEIGHTS_REVISION]
if RANGED_DOWNLOAD:
    download.append("--ranged_download")
run_command(download, cwd=PROJECT_DIR, log_path=RUN_DIR / "download.log")
shutil.copy2(CHECKPOINT_ROOT / "download_manifest.json", RUN_DIR / "download_manifest.json")
run_python("cache_lpips.py", "import lpips\nlpips.LPIPS(net='vgg').eval()\nprint('LPIPS weights ready')\n",
           log_path=RUN_DIR / "lpips-setup.log")
print("All model weights are ready. Downloads are reused when this cell is rerun.")
''')

markdown("training-info", """
## Train

The next cell runs the real `train_controlnet.py` with AdamW, MSE + VGG LPIPS,
gradient checkpointing, and your chosen precision. If a mask folder exists, it also enables
the sign and outside-region losses specified above. Checkpoints (~1.46 GB each), logs, and
validation comparisons are written directly to **Google Drive** throughout the run.

`MAX_STEPS` counts optimizer updates. Accumulation combines several batches per update;
the previous cell displays the corresponding approximate number of dataset passes (epochs).
Use a new run for each experiment. A warm start loads only branch weights into a new optimizer.
If memory runs out, the cell reports failure; it will not silently lower your image resolution.
""")

code("train", r'''
# @title 8. Fine-tune ControlNet
def build_training_command():
    train_root = LOCAL_DATA / "train"
    command = [str(MODEL_PYTHON), "-u", str(PROJECT_DIR / "train_controlnet.py"),
               "--input_dir", str(train_root / "input"), "--target_dir", str(train_root / "gt"),
               "--output_dir", str(RUN_DIR), "--resolution", str(RESOLUTION),
               "--batch_size", str(BATCH_SIZE), "--gradient_accumulation_steps", str(GRADIENT_ACCUMULATION),
               "--learning_rate", str(LEARNING_RATE), "--mixed_precision", MIXED_PRECISION,
               "--gradient_checkpointing", "--max_steps", str(MAX_STEPS),
               "--checkpointing_steps", str(CHECKPOINT_EVERY), "--validation_steps", str(VALIDATE_EVERY),
               "--max_validation_images", str(PREVIEW_IMAGES), "--num_workers", "0",
               "--lambda_l2", "1", "--lambda_lpips", "1", "--prompt", PROMPT,
               "--seed", str(SEED), "--local_files_only"]
    if (train_root / "control").is_dir():
        command += ["--control_dir", str(train_root / "control")]
    if (train_root / "mask").is_dir():
        command += ["--mask_dir", str(train_root / "mask"), "--lambda_sign", str(SIGN_LOSS_WEIGHT),
                    "--lambda_outside", str(OUTSIDE_LOSS_WEIGHT)]
        # Added only when used, so older pinned revisions without these options still run.
        if SIGN_EDGE_LOSS_WEIGHT:
            command += ["--lambda_sign_edge", str(SIGN_EDGE_LOSS_WEIGHT)]
        if MASK_HINT:
            if (LOCAL_DATA / "val").is_dir() and not (LOCAL_DATA / "val" / "mask").is_dir():
                raise FileNotFoundError("MASK_HINT needs val/mask as well as train mask/")
            command += ["--mask_hint"]
    elif MASK_HINT or SIGN_EDGE_LOSS_WEIGHT:
        raise FileNotFoundError("MASK_HINT and SIGN_EDGE_LOSS_WEIGHT need a mask/ folder in the training data")
    if (LOCAL_DATA / "val").is_dir():
        command += ["--val_dir", str(LOCAL_DATA / "val")]
    if WARM_START_CHECKPOINT:
        warm = Path(WARM_START_CHECKPOINT)
        if not warm.is_file():
            raise FileNotFoundError(f"Warm-start checkpoint not found: {warm}")
        command += ["--controlnet_checkpoint", str(warm)]
    return command

if (RUN_DIR / "train.jsonl").exists() or list(RUN_DIR.glob("controlnet-*.pt")):
    raise FileExistsError("This run already contains training results. Rerun the settings/setup with a new run; "
                          "use WARM_START_CHECKPOINT if you want to continue from branch weights.")
TRAIN_COMMAND = build_training_command()
(RUN_DIR / "training_command.json").write_text(json.dumps(TRAIN_COMMAND, indent=2) + "\n")
(RUN_DIR / "training_command.txt").write_text(shlex.join(TRAIN_COMMAND) + "\n")
run_command(TRAIN_COMMAND, cwd=PROJECT_DIR, log_path=RUN_DIR / "train-console.log",
            extra_env={"ACCELERATE_USE_CPU": "false"})
LATEST_CHECKPOINT = RUN_DIR / f"controlnet-{MAX_STEPS:06d}.pt"
if not LATEST_CHECKPOINT.is_file():
    raise RuntimeError("Training returned without the expected final checkpoint")
print("Training finished. Saved:", LATEST_CHECKPOINT)
''')

code("losses", r'''
# @title 9. Read the loss history and checkpoints
import matplotlib.pyplot as plt
from IPython.display import display, HTML, Image as DisplayImage
history = [json.loads(line) for line in (RUN_DIR / "train.jsonl").read_text().splitlines() if line.strip()]
if not history:
    raise RuntimeError("Training log is empty")
fig, ax = plt.subplots(figsize=(9, 4))
for key in ("loss", "l2", "lpips", "sign", "outside"):
    if any(row.get(key, 0) != 0 for row in history):
        ax.plot([row["step"] for row in history], [row.get(key, 0) for row in history], label=key)
ax.set(xlabel="Optimizer update", ylabel="Loss (lower is better)", title="Training loss on your supplied pairs")
ax.legend()
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(RUN_DIR / "training_loss.png", dpi=150)
plt.show()
print("First logged loss:", history[0]["loss"], "Last logged loss:", history[-1]["loss"])
print("A lower training loss does not establish correct sign text or accuracy on new photos.")
for path in sorted(RUN_DIR.glob("controlnet-*.pt")):
    print(f"{path.name}: {path.stat().st_size / 1e9:.2f} GB")
''')

code("preview-inference", r'''
# @title 10. Reload the saved model and generate example outputs
# Use held-out pairs if supplied; otherwise this is explicitly a training-pair preview.
PREVIEW_SPLIT = "val" if (LOCAL_DATA / "val").is_dir() else "train"
preview_source = LOCAL_DATA / PREVIEW_SPLIT
PREVIEW_DATA = Path("/content") / (RUN_ID + "-preview")
if PREVIEW_DATA.exists():
    raise FileExistsError("Preview working folder already exists; use the displayed results or start a new run")
PREVIEW_KEYS = [p.relative_to(preview_source / "input") for p in sorted((preview_source / "input").rglob("*.png"))][:PREVIEW_IMAGES]
for key in PREVIEW_KEYS:
    for modality in ("input", "gt", "control", "mask"):
        source = preview_source / modality / key
        if source.is_file():
            destination = PREVIEW_DATA / modality / key
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
PREVIEW_OUTPUT = RUN_DIR / "preview"
inference = [MODEL_PYTHON, "-u", PROJECT_DIR / "infer_controlnet.py", "--device", "cuda",
             "--mixed_precision", MIXED_PRECISION, "--input_dir", PREVIEW_DATA / "input",
             "--controlnet_checkpoint", LATEST_CHECKPOINT, "--output_dir", PREVIEW_OUTPUT,
             "--resolution", str(RESOLUTION), "--save_baseline", "--prompt", PROMPT,
             "--seed", str(SEED), "--local_files_only"]
if (PREVIEW_DATA / "control").is_dir():
    inference += ["--control_dir", PREVIEW_DATA / "control"]
if MASK_HINT:
    (PREVIEW_DATA / "mask").mkdir(parents=True, exist_ok=True)  # photos without a mask get an empty one
    inference += ["--mask_hint", "--mask_dir", PREVIEW_DATA / "mask"]
run_command(inference, cwd=PROJECT_DIR, log_path=RUN_DIR / "inference-console.log")
print("Preview dataset:", PREVIEW_SPLIT)
if PREVIEW_SPLIT == "train":
    print("No held-out validation pairs were supplied. These previews are not evidence of generalization.")
''')

code("preview-display", r'''
# @title 11. View input / base model / trained model / supplied target
from PIL import Image, ImageDraw
labels = ["Input", "Frozen LUCID", "Trained ControlNet", "Supplied target"]
for key in PREVIEW_KEYS:
    paths = [PREVIEW_DATA / "input" / key, PREVIEW_OUTPUT / "baseline" / key,
             PREVIEW_OUTPUT / "restored" / key, PREVIEW_DATA / "gt" / key]
    width, height = 320, 350
    panel = Image.new("RGB", (width * 4, height), "white")
    draw = ImageDraw.Draw(panel)
    for column, (path, label) in enumerate(zip(paths, labels)):
        draw.text((column * width + 8, 8), label, fill="black")
        with Image.open(path) as source:
            tile = source.convert("RGB")
            tile.thumbnail((width, height - 30), Image.Resampling.LANCZOS)
            panel.paste(tile, (column * width + (width - tile.width) // 2, 30))
    destination = RUN_DIR / "comparisons" / key
    destination.parent.mkdir(parents=True, exist_ok=True)
    panel.save(destination)
    print(key.as_posix())
    display(DisplayImage(filename=str(destination)))
print("The rightmost image is your supplied target, not a generated result.")
print("All checkpoints, logs, plots, and comparisons are saved in:", RUN_DIR)
''')

markdown("finish", """
## Your results

- `controlnet-XXXXXX.pt`: learned branch weights; inference still needs the original LUCID/SD-Turbo weights.
- `config.json`, `training_command.txt`, `environment.txt`, and revision manifests: the exact setup.
- `train.jsonl` and `training_loss.png`: training losses.
- `validation/`: comparisons and MSE when validation data was provided.
- `preview/` and `comparisons/`: saved-checkpoint inference and labeled image comparisons.
- `data_manifest.json`: source pairs, staging changes, and dimensions.

Everything above is saved to your Drive run folder. The downloaded base models and local data
copies are temporary and can be downloaded/prepared again in a new Colab session.
The final cell also packages this run's checkpoints, logs, plots, and metadata into
`/content/artifacts.zip` and copies it to **`/content/drive/MyDrive/lucid/artifacts/artifacts.zip`**.
That fixed archive filename is replaced each time either notebook exports a run; the separate
timestamped Drive run folders remain available.

**Continue from weights:** set `WARM_START_CHECKPOINT` to a saved `.pt` file and start a new run.
The optimizer and step counter start fresh. The notebook does not claim exact training resume.

**Out of memory:** first keep batch size 1 and gradient checkpointing; select a larger GPU and
High-RAM if available. Lowering `RESOLUTION` is an explicit option, but can erase small sign text.
Automatic retries never change your resolution or silently omit LPIPS.

**Download stalled:** enable `RANGED_DOWNLOAD` and rerun the download cell. The repositories,
weights and training environment are pinned independently of Colab's installed libraries.

Dependency setup follows [uv's Python installation](https://docs.astral.sh/uv/guides/install-python/)
and [environment](https://docs.astral.sh/uv/pip/environments/) guidance, with the
[official PyTorch 2.5.1 CUDA 12.4 wheel configuration](https://pytorch.org/get-started/previous-versions/).
""")

code("export-artifacts", r'''
# @title 12. Archive this run's artifacts and copy them to Google Drive
def pack_artifacts(run_dir, archive_path):
    """Stream all current-run files into a ZIP64 archive without loading weights into RAM."""
    run_dir, archive_path = Path(run_dir).resolve(), Path(archive_path).resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run artifacts directory does not exist: {run_dir}")
    if archive_path == run_dir or run_dir in archive_path.parents:
        raise ValueError("Create the archive outside the run directory to avoid archiving itself")
    files = sorted(path for path in run_dir.rglob("*") if path.is_file())
    if not files:
        raise ValueError(f"No run artifacts found in {run_dir}")
    if any(run_dir not in path.resolve().parents or path.is_symlink() for path in files):
        raise ValueError("Run artifacts must be ordinary files inside the run directory")
    sizes = {path: path.stat().st_size for path in files}
    needed = sum(sizes.values()) + max(16 * 1024**2, len(files) * 512)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(archive_path.parent).free < needed:
        raise RuntimeError(f"Not enough local disk to package this run: need about {needed / 1e9:.2f} GB. "
                           f"The original artifacts are already saved in {run_dir}.")
    temporary = archive_path.with_name(archive_path.name + ".partial")
    try:
        # STORE avoids recompressing large model weights; ZIP64 supports archives above 4 GB.
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
            for index, path in enumerate(files, 1):
                archive.write(path, arcname=(Path(run_dir.name) / path.relative_to(run_dir)).as_posix())
                if path.stat().st_size != sizes[path]:
                    raise RuntimeError(f"Artifact changed while packaging: {path}")
                if index == 1 or index % 25 == 0 or index == len(files):
                    print(f"Archived {index}/{len(files)} files", flush=True)
        temporary.replace(archive_path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return archive_path


ARTIFACTS_ZIP = pack_artifacts(RUN_DIR, Path("/content/artifacts.zip"))
DRIVE_ARTIFACTS_ZIP = Path("/content/drive/MyDrive/lucid/artifacts/artifacts.zip")
if not DRIVE_ARTIFACTS_ZIP.parents[1].is_dir():  # /content/drive/MyDrive
    raise FileNotFoundError("Google Drive is not mounted; rerun the Drive setup cell")
DRIVE_ARTIFACTS_ZIP.parent.mkdir(parents=True, exist_ok=True)
print("Copying to", DRIVE_ARTIFACTS_ZIP, "(replaces any previous artifacts.zip)")
# Both IPython and Colab set _exit_code for ! commands; never report a failed copy as saved.
get_ipython().user_ns["_exit_code"] = None
!cp /content/artifacts.zip "/content/drive/MyDrive/lucid/artifacts/"
if get_ipython().user_ns.get("_exit_code") != 0:
    raise RuntimeError("Copy to Google Drive failed. Your per-run artifacts remain in " + str(RUN_DIR))
if (not DRIVE_ARTIFACTS_ZIP.is_file()
        or DRIVE_ARTIFACTS_ZIP.stat().st_size != ARTIFACTS_ZIP.stat().st_size):
    raise RuntimeError("The Drive archive is missing or incomplete; rerun this export cell")
print(f"Saved {DRIVE_ARTIFACTS_ZIP} ({DRIVE_ARTIFACTS_ZIP.stat().st_size / 1e9:.2f} GB)")
print("The timestamped run folder is also preserved:", RUN_DIR)
''')

notebook = {"cells": cells, "metadata": {
    "accelerator": "GPU", "colab": {"name": "LUCID_ControlNet_Colab.ipynb", "provenance": []},
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"}},
    "nbformat": 4, "nbformat_minor": 5}
destination = ROOT / "notebooks/LUCID_ControlNet_Colab.ipynb"
destination.parent.mkdir(parents=True, exist_ok=True)
destination.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(destination)
