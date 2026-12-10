"""Validate the actual generated notebook without requiring a Colab account."""
import ast
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import signal
import stat
import subprocess
import sys
from types import SimpleNamespace
import zipfile

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/LUCID_ControlNet_Colab.ipynb"


def cells():
    return {cell["id"]: cell for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]}


def source(identifier):
    value = cells()[identifier]["source"]
    return "".join(value) if isinstance(value, list) else value


def python_source(identifier):
    # The one requested Colab shell line is transformed exactly as IPython does.
    return source(identifier).replace('!cp /content/artifacts.zip "/content/drive/MyDrive/lucid/artifacts/"',
        'get_ipython().system(\'cp /content/artifacts.zip "/content/drive/MyDrive/lucid/artifacts/"\')')


def literal(identifier, variable):
    for statement in ast.parse(source(identifier)).body:
        if isinstance(statement, ast.Assign) and any(isinstance(t, ast.Name) and t.id == variable
                                                     for t in statement.targets):
            return ast.literal_eval(statement.value)
    raise AssertionError(f"{variable} not found in {identifier}")


def utilities():
    namespace = {"Path": Path, "PROJECT_DIR": ROOT, "os": os, "shlex": shlex, "shutil": shutil,
                 "signal": signal, "stat": stat, "subprocess": subprocess, "zipfile": zipfile}
    exec(compile(source("utilities"), "notebook-utilities", "exec"), namespace)
    return namespace


def test_every_notebook_code_cell_and_embedded_script_compiles():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4 and notebook["nbformat_minor"] == 5
    assert notebook["metadata"]["accelerator"] == "GPU"
    assert len({cell["id"] for cell in notebook["cells"]}) == len(notebook["cells"])
    for identifier, cell in cells().items():
        if cell["cell_type"] == "code":
            compile(python_source(identifier), identifier, "exec")
            assert cell["outputs"] == [] and cell["execution_count"] is None
    for identifier, variable in (("hardware", "HARDWARE_CODE"), ("prepare", "PREPARE_DATA_CODE"),
                                 ("prepare", "PREFLIGHT_CODE")):
        compile(literal(identifier, variable), variable, "exec")


def test_notebook_embeds_current_standalone_preparation_helper():
    assert literal("prepare", "PREPARE_DATA_CODE") == (ROOT / "scripts/colab_prepare_data.py").read_text(encoding="utf-8")


def artifact_packer():
    body = ast.parse(python_source("export-artifacts")).body
    function = next(node for node in body if isinstance(node, ast.FunctionDef) and node.name == "pack_artifacts")
    namespace = {"Path": Path, "shutil": shutil, "zipfile": zipfile}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "artifact-packer", "exec"), namespace)
    return namespace["pack_artifacts"]


def test_both_notebooks_end_with_requested_drive_export_cell():
    for path in (NOTEBOOK, ROOT / "notebooks/LUCID_ControlNet_Geographic_Colab.ipynb"):
        last = json.loads(path.read_text(encoding="utf-8"))["cells"][-1]
        assert last["id"] == "export-artifacts" and last["cell_type"] == "code"
        code = "".join(last["source"]) if isinstance(last["source"], list) else last["source"]
        assert code == source("export-artifacts")
        assert '\n!cp /content/artifacts.zip "/content/drive/MyDrive/lucid/artifacts/"\n' in code


def test_export_archives_all_run_artifacts_with_zip64_without_changing_sources(tmp_path, monkeypatch):
    run = tmp_path / "signs-geographic-example"
    files = {"controlnet-000100.pt": b"weights" * 40, "train.jsonl": b'{"step":100}\n',
             "geographic/train/scene.npy": b"vector bytes", "comparisons/scene.png": b"preview bytes"}
    for relative, data in files.items():
        destination = run / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    # Exercise ZIP64 on a tiny fixture instead of allocating a multi-GB checkpoint.
    monkeypatch.setattr(zipfile, "ZIP64_LIMIT", 64)
    archive_path = tmp_path / "artifacts.zip"
    assert artifact_packer()(run, archive_path) == archive_path
    with zipfile.ZipFile(archive_path) as archive:
        assert set(archive.namelist()) == {run.name + "/" + name for name in files}
        assert archive.getinfo(run.name + "/controlnet-000100.pt").extract_version >= 45
        for name, data in files.items():
            assert archive.read(run.name + "/" + name) == data
            assert (run / name).read_bytes() == data


def test_export_refuses_empty_or_recursive_archives(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(ValueError, match="No run artifacts"):
        artifact_packer()(run, tmp_path / "artifacts.zip")
    (run / "checkpoint.pt").write_bytes(b"weights")
    with pytest.raises(ValueError, match="outside the run directory"):
        artifact_packer()(run, run / "artifacts.zip")


def test_export_detects_insufficient_local_space_and_preserves_existing_archive(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    (run / "checkpoint.pt").write_bytes(b"weights")
    existing = tmp_path / "artifacts.zip"
    existing.write_bytes(b"previous export")
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    with pytest.raises(RuntimeError, match="Not enough local disk"):
        artifact_packer()(run, existing)
    assert existing.read_bytes() == b"previous export"
    assert not existing.with_name("artifacts.zip.partial").exists()


@pytest.mark.parametrize("returncode", [0, 1])
def test_final_export_cell_copies_to_drive_and_rejects_failed_cp(tmp_path, returncode):
    run, drive = tmp_path / "run", tmp_path / "drive"
    run.mkdir()
    drive.mkdir()
    (run / "checkpoint.pt").write_bytes(b"weights")
    local_zip, drive_zip = tmp_path / "artifacts.zip", drive / "artifacts.zip"
    # A stale same-sized file must not make a failed cp appear successful.
    drive_zip.write_bytes(b"old export")
    namespace = {"Path": Path, "shutil": shutil, "zipfile": zipfile, "RUN_DIR": run}
    calls = []
    class Shell:
        user_ns = namespace
        def system(self, command):
            calls.append(command)
            if returncode == 0:
                shutil.copy2(local_zip, drive_zip)
            self.user_ns["_exit_code"] = returncode
    namespace["get_ipython"] = lambda: Shell()
    code = python_source("export-artifacts").replace('Path("/content/artifacts.zip")',
        f"Path({str(local_zip)!r})").replace('Path("/content/drive/MyDrive/lucid/artifacts/artifacts.zip")',
        f"Path({str(drive_zip)!r})")
    if returncode:
        with pytest.raises(RuntimeError, match="Copy to Google Drive failed"):
            exec(compile(code, "export-cell", "exec"), namespace)
        assert drive_zip.read_bytes() == b"old export"
    else:
        exec(compile(code, "export-cell", "exec"), namespace)
        assert drive_zip.read_bytes() == local_zip.read_bytes()
    assert calls == ['cp /content/artifacts.zip "/content/drive/MyDrive/lucid/artifacts/"']


def test_remote_revision_contains_every_required_model_file():
    # This revision was verified against origin when building the notebook.
    revision = literal("settings", "PROJECT_REVISION")
    required = literal("clone", "required")
    tracked = set(subprocess.check_output(["git", "ls-tree", "-r", "--name-only", revision],
                                         cwd=ROOT, text=True).splitlines())
    assert all(path in tracked for path in required if not path.startswith("code/LUCID/"))
    submodule = subprocess.check_output(["git", "ls-tree", revision, "code/LUCID"], cwd=ROOT, text=True)
    assert literal("settings", "LUCID_REVISION") in submodule


def test_runner_surfaces_failures_and_keeps_output(tmp_path):
    run = utilities()["run_command"]
    log = tmp_path / "failure.log"
    with pytest.raises(RuntimeError, match="code 7"):
        run([sys.executable, "-c", "print('intentional failure'); raise SystemExit(7)"], log_path=log)
    assert "intentional failure" in log.read_text()


def test_runner_stops_training_if_drive_log_write_fails(tmp_path):
    class BrokenLog:
        def write(self, line):
            raise OSError("Drive unavailable")
        def close(self):
            pass

    class Process:
        stdout = iter(["a training update\n"])
        stopped = False
        reaped = False
        def poll(self):
            return None
        def terminate(self):
            self.stopped = True
        def wait(self, timeout=None):
            self.reaped = True
            return -1

    process = Process()
    namespace = utilities()
    namespace["open"] = lambda *args, **kwargs: BrokenLog()
    namespace["subprocess"] = SimpleNamespace(Popen=lambda *args, **kwargs: process,
                                                PIPE=-1, STDOUT=-2, TimeoutExpired=subprocess.TimeoutExpired)
    with pytest.raises(OSError, match="Drive unavailable"):
        namespace["run_command"](["training"], log_path=tmp_path / "log.txt")
    assert process.stopped and process.reaped


@pytest.mark.parametrize("name", ["../escape.png", "/absolute.png", "C:/escape.png", "..\\escape.png"])
def test_zip_rejects_path_escape_before_extracting(tmp_path, name):
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr(name, b"invalid image")
    destination = tmp_path / "out"
    with pytest.raises(ValueError, match="Unsafe"):
        utilities()["safe_extract_zip"](archive, destination)
    assert not destination.exists()


def test_zip_rejects_symlinks(tmp_path):
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        member = zipfile.ZipInfo("input/link")
        member.create_system = 3
        member.external_attr = (stat.S_IFLNK | 0o777) << 16
        zipped.writestr(member, "/tmp/somewhere")
    with pytest.raises(ValueError, match="symlinks"):
        utilities()["safe_extract_zip"](archive, tmp_path / "out")


def test_zip_with_enclosing_folder_finds_dataset_root(tmp_path):
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("dataset/input/a.jpg", b"placeholder")
        zipped.writestr("dataset/output/a.png", b"placeholder")
        zipped.writestr("__MACOSX/._dataset", b"ignored")
    helpers = utilities()
    helpers["safe_extract_zip"](archive, tmp_path / "out")
    assert helpers["choose_data_root"](tmp_path / "out", "input", "output") == tmp_path / "out/dataset"


def test_ambiguous_dataset_roots_fail(tmp_path):
    for parent in (tmp_path, tmp_path / "nested"):
        (parent / "input").mkdir(parents=True)
        (parent / "output").mkdir()
    with pytest.raises(ValueError, match="Expected one"):
        utilities()["choose_data_root"](tmp_path, "input", "output")


def test_embedded_preparation_runs_standalone_on_a_user_style_pair(tmp_path):
    raw = tmp_path / "raw"
    for folder in ("input", "output"):
        (raw / folder).mkdir(parents=True)
    Image.new("RGB", (64, 64), (10, 20, 30)).save(raw / "input/original.png")
    Image.new("RGB", (128, 128), (40, 50, 60)).save(raw / "output/corrected sign.png")
    script = tmp_path / "standalone_prepare.py"
    script.write_text(literal("prepare", "PREPARE_DATA_CODE"), encoding="utf-8")
    subprocess.run([sys.executable, str(script), "--source", str(raw), "--destination", str(tmp_path / "prepared"),
                    "--allow_single_pair_rename", "--resize_matching_aspect"], cwd=tmp_path, check=True,
                   capture_output=True, text=True)
    manifest = json.loads((tmp_path / "prepared/manifest.json").read_text())
    assert manifest["counts"] == {"train": 1, "val": 0}
    assert (tmp_path / "prepared/train/input/original.png").is_file()
    with Image.open(tmp_path / "prepared/train/gt/original.png") as image:
        assert image.size == (64, 64)


def training_builder(tmp_path, with_optional, **overrides):
    local = tmp_path / "data"
    (local / "train/input").mkdir(parents=True)
    (local / "train/gt").mkdir()
    if with_optional:
        for relative in ("train/control", "train/mask", "val"):
            (local / relative).mkdir()
    namespace = dict(Path=Path, MODEL_PYTHON=Path(sys.executable), PROJECT_DIR=ROOT, LOCAL_DATA=local,
                     RUN_DIR=tmp_path / "run with spaces", RESOLUTION=512, BATCH_SIZE=1,
                     GRADIENT_ACCUMULATION=4, LEARNING_RATE=5e-6, MIXED_PRECISION="fp16",
                     MAX_STEPS=10, CHECKPOINT_EVERY=5, VALIDATE_EVERY=5, PREVIEW_IMAGES=2,
                     PROMPT="enhance this low-light image", SEED=42, SIGN_LOSS_WEIGHT=5.,
                     OUTSIDE_LOSS_WEIGHT=1., SIGN_EDGE_LOSS_WEIGHT=0., MASK_HINT=False,
                     WARM_START_CHECKPOINT="")
    namespace.update(overrides)
    definition = next(node for node in ast.parse(source("train")).body if isinstance(node, ast.FunctionDef))
    exec(compile(ast.Module(body=[definition], type_ignores=[]), "build-command", "exec"), namespace)
    return namespace["build_training_command"]


@pytest.mark.parametrize("with_optional", [False, True])
def test_training_command_is_accepted_by_actual_cli(monkeypatch, tmp_path, with_optional):
    import train_controlnet
    command = training_builder(tmp_path, with_optional)()
    monkeypatch.setattr(sys, "argv", command[2:])
    args = train_controlnet.parse_args()
    assert args.resolution == 512 and args.max_steps == 10
    assert args.gradient_checkpointing and args.local_files_only
    assert args.mixed_precision == "fp16" and not args.cpu
    assert args.lambda_lpips == 1. and args.lambda_l2 == 1.
    assert (args.mask_dir is not None) == with_optional
    assert (args.control_dir is not None) == with_optional
    assert (args.val_dir is not None) == with_optional
    assert args.lambda_sign == (5. if with_optional else 0.)


def test_model_commands_use_isolated_interpreter_and_no_kernel_package_replacement():
    environment = source("environment")
    assert '"python", "install", "3.11"' in environment
    assert '"--python", MODEL_PYTHON' in environment
    assert "torch==2.5.1" in environment and "torchvision==0.20.1" in environment
    assert '"--recurse-submodules"' in source("clone") or '"submodule", "update", "--init", "--recursive"' in source("clone")
    assert "os.kill" not in environment and "restart" not in environment.lower().splitlines()[-1]


def test_sign_edge_loss_and_mask_hint_reach_the_actual_cli(monkeypatch, tmp_path):
    import train_controlnet
    builder = training_builder(tmp_path, True, SIGN_EDGE_LOSS_WEIGHT=2., MASK_HINT=True)
    with pytest.raises(FileNotFoundError, match="val/mask"):
        builder()
    (tmp_path / "data/val/mask").mkdir()
    command = builder()
    monkeypatch.setattr(sys, "argv", command[2:])
    args = train_controlnet.parse_args()
    assert args.lambda_sign_edge == 2. and args.mask_hint


def test_sign_options_without_masks_fail_clearly(tmp_path):
    with pytest.raises(FileNotFoundError, match="need a mask/ folder"):
        training_builder(tmp_path, False, MASK_HINT=True)()
