"""Exercise the standalone geographic notebook's source, setup, and command flow."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/LUCID_ControlNet_Geographic_Colab.ipynb"


def notebook():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def source(identifier):
    value = next(item for item in notebook()["cells"] if item["id"] == identifier)["source"]
    return "".join(value) if isinstance(value, list) else value


def python_source(identifier):
    return source(identifier).replace('!cp /content/artifacts.zip "/content/drive/MyDrive/lucid/artifacts/"',
        'get_ipython().system(\'cp /content/artifacts.zip "/content/drive/MyDrive/lucid/artifacts/"\')')


def literal(identifier, name):
    for node in ast.parse(source(identifier)).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"No literal {name} in {identifier}")


def function(identifier, name, namespace):
    node = next(node for node in ast.parse(source(identifier)).body
                if isinstance(node, ast.FunctionDef) and node.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), identifier, "exec"), namespace)
    return namespace[name]


def test_every_code_cell_and_embedded_runtime_python_compiles():
    content = notebook()
    assert content["nbformat"] == 4 and content["nbformat_minor"] == 5
    assert content["metadata"]["accelerator"] == "GPU"
    assert len({item["id"] for item in content["cells"]}) == len(content["cells"])
    for item in content["cells"]:
        if item["cell_type"] == "code":
            compile(python_source(item["id"]), item["id"], "exec")
            assert item["outputs"] == [] and item["execution_count"] is None
    snapshot = literal("runtime-snapshot", "RUNTIME_SNAPSHOT")
    for name, record in snapshot.items():
        if name.endswith(".py"):
            compile(record["source"], name, "exec")


def test_snapshot_contains_current_runtime_and_no_future_commit_dependency():
    snapshot = literal("runtime-snapshot", "RUNTIME_SNAPSHOT")
    expected = {path.relative_to(ROOT).as_posix() for path in (ROOT / "lucid_controlnet").glob("*.py")}
    expected.update({"train_controlnet.py", "infer_controlnet.py", "requirements-controlnet.txt",
                     "scripts/download_checkpoints.py", "scripts/prepare_geo_embeddings.py",
                     "scripts/colab_prepare_data.py"})
    assert set(snapshot) == expected
    for name, record in snapshot.items():
        assert record["source"] == (ROOT / name).read_text(encoding="utf-8"), name
        assert record["sha256"] == hashlib.sha256(record["source"].encode("utf-8")).hexdigest()
    revision = literal("settings", "PROJECT_REVISION")
    tracked = set(subprocess.check_output(["git", "ls-tree", "-r", "--name-only", revision],
                                         cwd=ROOT, text=True).splitlines())
    assert all(name in tracked for name in literal("clone", "required") if not name.startswith("code/LUCID/"))
    assert literal("settings", "LUCID_REVISION") in subprocess.check_output(
        ["git", "ls-tree", revision, "code/LUCID"], cwd=ROOT, text=True)


def installer():
    return function("runtime-snapshot", "install_runtime_snapshot", {"Path": Path, "hashlib": hashlib})


def test_source_snapshot_installs_verified_files_into_fresh_checkout(tmp_path):
    snapshot = literal("runtime-snapshot", "RUNTIME_SNAPSHOT")
    hashes = installer()(tmp_path / "project", snapshot)
    assert set(hashes) == set(snapshot)
    for name, digest in hashes.items():
        assert hashlib.sha256((tmp_path / "project" / name).read_bytes()).hexdigest() == digest


def test_corrupt_snapshot_is_rejected_before_any_source_is_written(tmp_path):
    good = "print('valid')\n"
    snapshot = {
        "good.py": {"source": good, "sha256": hashlib.sha256(good.encode()).hexdigest()},
        "bad.py": {"source": "print('corrupt')", "sha256": "0" * 64},
    }
    with pytest.raises(ValueError, match="checksum"):
        installer()(tmp_path, snapshot)
    assert not (tmp_path / "good.py").exists()


@pytest.mark.parametrize("name", ["../escape.py", "nested/../../escape.py"])
def test_source_snapshot_rejects_path_escape(tmp_path, name):
    with pytest.raises(ValueError, match="Invalid embedded source path"):
        installer()(tmp_path / "project", {name: {"source": "", "sha256": hashlib.sha256(b"").hexdigest()}})


def test_notebook_uses_actual_location_encoder_and_validates_before_base_weights():
    assert literal("settings", "GEO_EMBEDDING_DIM") == 256
    assert literal("settings", "OSMGRAPHCLIP_REPO") == "https://github.com/d-michail/osmgraphclip.git"
    assert literal("settings", "OSMGRAPHCLIP_REVISION") == "7c28143c7b9dfca8e490e5538d767823252aee89"
    assert literal("settings", "OSMGRAPHCLIP_WEIGHTS_REVISION") == "ea4958efbe0823b7a587dac1cf42075e1b70f016"
    order = [item["id"] for item in notebook()["cells"]]
    assert order.index("runtime-snapshot") < order.index("environment")
    assert order.index("prepare") < order.index("geographic") < order.index("weights") < order.index("train")
    assert "--validate_only" in source("geographic")
    assert '"--python", MODEL_PYTHON' in source("environment")
    assert "geographic" in literal("settings", "RUN_NAME")
    assert "key,latitude,longitude" in source("intro")
    assert literal("settings", "LOCATION_SOURCE") == "auto"
    assert 'if LOCATION_SOURCE == "csv":' in source("mount")


def location_resolver(tmp_path, mode, runner):
    namespace = dict(Path=Path, LOCATION_SOURCE=mode, RUN_DIR=tmp_path / "run",
                     MODEL_PYTHON=Path(sys.executable), PROJECT_DIR=ROOT,
                     LOCAL_DATA=tmp_path / "prepared", run_command=runner)
    return function("geographic", "resolve_locations", namespace)


@pytest.mark.parametrize("mode", ["auto", "csv"])
def test_location_csv_is_used_without_exif_extraction_when_selected(tmp_path, mode):
    csv = tmp_path / "source/locations.csv"
    csv.parent.mkdir()
    csv.write_text("key,latitude,longitude\nscene,44.9,-93.2\n", encoding="utf-8")
    calls = []
    resolve = location_resolver(tmp_path, mode, lambda *args, **kwargs: calls.append(args))
    assert resolve("train", csv) == csv
    assert calls == []


@pytest.mark.parametrize("mode,csv_present", [("auto", False), ("exif", False), ("exif", True)])
def test_auto_fallback_and_exif_mode_extract_from_original_pair_manifest(tmp_path, mode, csv_present):
    supplied = tmp_path / "source/locations.csv"
    if csv_present:
        supplied.parent.mkdir()
        supplied.write_text("unused CSV", encoding="utf-8")
    calls = []
    def runner(command, **kwargs):
        calls.append(command)
        destination = command[command.index("--output_csv") + 1]
        destination.parent.mkdir(parents=True)
        destination.write_text("key,latitude,longitude\nscene,44.9,-93.2\n", encoding="utf-8")
    resolve = location_resolver(tmp_path, mode, runner)
    result = resolve("val", supplied)
    assert result == tmp_path / "run/location-csv/val-locations.csv"
    command = calls[0]
    assert command[command.index("--extract_locations_from_manifest") + 1] == tmp_path / "prepared/manifest.json"
    assert command[command.index("--split") + 1] == "val"
    assert "--input_dir" not in command  # Staged PNGs have lost their GPS; use original manifest paths.
    assert "--locations_csv" not in command


def test_missing_csv_in_forced_csv_mode_does_not_fall_back_to_guessed_locations(tmp_path):
    calls = []
    resolve = location_resolver(tmp_path, "csv", lambda *args, **kwargs: calls.append(args))
    with pytest.raises(FileNotFoundError, match="Missing location CSV"):
        resolve("train", tmp_path / "absent.csv")
    assert calls == []


def test_missing_original_gps_propagates_extraction_failure(tmp_path):
    def runner(command, **kwargs):
        raise RuntimeError("Original input has no GPS metadata")
    resolve = location_resolver(tmp_path, "auto", runner)
    with pytest.raises(RuntimeError, match="no GPS metadata"):
        resolve("train", tmp_path / "absent.csv")
    assert not (tmp_path / "run/location-csv/train-locations.csv").exists()


def test_embedding_command_uses_separate_split_locations_and_pinned_weights(tmp_path):
    namespace = dict(MODEL_PYTHON=Path(sys.executable), PROJECT_DIR=ROOT, LOCAL_DATA=tmp_path / "images",
                     TRAIN_LOCATIONS=tmp_path / "locations.csv", VAL_LOCATIONS=tmp_path / "val/locations.csv",
                     GEO_ROOT=tmp_path / "geographic", OSMGRAPHCLIP_DIR=tmp_path / "osmgraphclip",
                     OSMGRAPHCLIP_MODEL="osmgraphclip-ms-l40", OSMGRAPHCLIP_WEIGHTS_REVISION="pinned-sha")
    command = function("geographic", "geographic_command", namespace)
    for split in ("train", "val"):
        result = command(split, validate_only=True)
        assert result[0] == Path(sys.executable)
        assert result[result.index("--input_dir") + 1] == tmp_path / "images" / split / "input"
        assert result[result.index("--output_dir") + 1] == tmp_path / "geographic" / split
        assert result[result.index("--locations_csv") + 1] == namespace[f"{split.upper()}_LOCATIONS"]
        assert result[result.index("--model_revision") + 1] == "pinned-sha"
        assert "--validate_only" in result
        assert "--validate_only" not in command(split)


def training_builder(tmp_path, optional):
    local = tmp_path / "data"
    (local / "train/input").mkdir(parents=True)
    (local / "train/gt").mkdir()
    if optional:
        for relative in ("train/control", "train/mask", "val"):
            (local / relative).mkdir()
    namespace = dict(Path=Path, MODEL_PYTHON=Path(sys.executable), PROJECT_DIR=ROOT, LOCAL_DATA=local,
                     RUN_DIR=tmp_path / "run", GEO_ROOT=tmp_path / "run/geographic", GEO_EMBEDDING_DIM=256,
                     RESOLUTION=512, BATCH_SIZE=1, GRADIENT_ACCUMULATION=4, LEARNING_RATE=5e-6,
                     MIXED_PRECISION="fp16", MAX_STEPS=10, CHECKPOINT_EVERY=5, VALIDATE_EVERY=5,
                     PREVIEW_IMAGES=2, PROMPT="enhance this low-light image", SEED=42,
                     SIGN_LOSS_WEIGHT=5., OUTSIDE_LOSS_WEIGHT=1., SIGN_EDGE_LOSS_WEIGHT=0., MASK_HINT=False,
                     WARM_START_CHECKPOINT="")
    return function("train", "build_training_command", namespace)


@pytest.mark.parametrize("optional", [False, True])
def test_generated_training_command_is_accepted_by_real_geographic_cli(monkeypatch, tmp_path, optional):
    import train_controlnet
    command = training_builder(tmp_path, optional)()
    monkeypatch.setattr(sys, "argv", command[2:])
    args = train_controlnet.parse_args()
    assert args.resolution == 512 and args.max_steps == 10
    assert args.geo_embedding_dim == 256
    assert Path(args.geo_embeddings_dir) == tmp_path / "run/geographic/train"
    assert (args.val_geo_embeddings_dir is not None) == optional
    if optional:
        assert Path(args.val_geo_embeddings_dir) == tmp_path / "run/geographic/val"
    assert args.gradient_checkpointing and args.lambda_lpips == 1.


def test_saved_checkpoint_preview_keeps_each_images_exact_embedding(tmp_path):
    local = tmp_path / "data"
    geographic = tmp_path / "geographic"
    keys = [Path("first.png"), Path("nested/second.png")]
    for index, key in enumerate(keys):
        for modality in ("input", "gt"):
            destination = local / "train" / modality / key
            destination.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (64, 64)).save(destination)
        destination = geographic / "train" / key.with_suffix(".npy")
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.save(destination, np.arange(256, dtype=np.float32) + index)
    captured = []
    namespace = dict(Path=Path, LOCAL_DATA=local, GEO_ROOT=geographic, RUN_ID="test",
                     PREVIEW_IMAGES=2, shutil=shutil, MODEL_PYTHON=Path(sys.executable),
                     PROJECT_DIR=ROOT, RUN_DIR=tmp_path / "run", MIXED_PRECISION="fp16",
                     LATEST_CHECKPOINT=tmp_path / "trained.pt", RESOLUTION=512, SEED=42,
                     PROMPT="enhance this low-light image", GEO_EMBEDDING_DIM=256, MASK_HINT=False,
                     run_command=lambda command, **kwargs: captured.append(command))
    # Colab's staging root is replaced only for this filesystem-level test.
    code = source("preview-inference").replace('Path("/content")', f"Path({str(tmp_path)!r})")
    exec(compile(code, "preview-inference", "exec"), namespace)
    command = captured[0]
    preview_geo = command[command.index("--geo_embeddings_dir") + 1]
    assert command[command.index("--geo_embedding_dim") + 1] == "256"
    assert command[command.index("--controlnet_checkpoint") + 1] == tmp_path / "trained.pt"
    for key in keys:
        assert (preview_geo / key.with_suffix(".npy")).read_bytes() == (
            geographic / "train" / key.with_suffix(".npy")).read_bytes()
    assert namespace["PREVIEW_SPLIT"] == "train"
