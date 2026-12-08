"""Checks for the rented-GPU notebook, without a GPU or network access."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/LUCID_ControlNet_GPU.ipynb"


def builder():
    spec = importlib.util.spec_from_file_location("build_gpu_notebook", ROOT / "scripts/build_gpu_notebook.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cells():
    return {c["id"]: "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]}


def test_notebook_is_up_to_date_with_builder():
    module = builder()
    assert NOTEBOOK.read_text(encoding="utf-8") == module.render(module.build())


def test_no_colab_or_drive_dependencies_remain():
    for identifier, source in cells().items():
        for marker in ("google.colab", "/content", "MyDrive", "drive.mount"):
            assert marker not in source, (identifier, marker)


def test_every_code_cell_is_valid_python():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for item in notebook["cells"]:
        if item["cell_type"] == "code":
            source = "".join(item["source"]) if isinstance(item["source"], list) else item["source"]
            assert not any(line.lstrip().startswith("!") for line in source.splitlines()), item["id"]
            ast.parse(source)


def test_settings_find_the_repository_from_the_notebooks_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT / "notebooks")
    namespace = {}
    exec(compile(cells()["settings"], "settings", "exec"), namespace)
    assert namespace["PROJECT_DIR"] == ROOT
    assert namespace["DATA_DIR"] == ROOT / "data"
    assert Path(namespace["OUTPUT_ROOT"]) == ROOT / "runs"
    assert namespace["LOCAL_DATA"].is_relative_to(ROOT / ".lucid-work")


def make_zip(path, top):
    with zipfile.ZipFile(path, "w") as archive:
        for split in ("", "val/"):
            for name in ("input", "output"):
                archive.writestr(f"{top}{split}{name}/a.png", b"png")


def data_namespace(tmp_path, url):
    namespace = {"Path": Path, "os": os, "shlex": shlex, "shutil": shutil, "signal": signal, "stat": stat,
                 "subprocess": subprocess, "sys": sys, "zipfile": zipfile, "json": json,
                 "PROJECT_DIR": tmp_path, "HELPER_DIR": tmp_path / ".lucid-work/helpers",
                 "MODEL_PYTHON": Path(sys.executable)}
    exec(compile(cells()["utilities"], "utilities", "exec"), namespace)
    namespace.update(RUN_ID="run-1", RUN_DIR=tmp_path / "runs/run-1", WORK_DIR=tmp_path / ".lucid-work",
                     DATA_DIR=tmp_path / "data", DATA_ZIP_URL=url, INPUT_SUBDIR="input",
                     TARGET_SUBDIR="output", VAL_SUBDIR="val")
    return namespace


@pytest.mark.parametrize("top", ["train/", ""])
def test_data_cell_downloads_and_unpacks_into_data_train(tmp_path, top):
    namespace = data_namespace(tmp_path, "https://drive.google.com/file/d/abc/view?usp=sharing")
    calls = []

    def fake_run(arguments, **_):
        arguments = [str(a) for a in arguments]
        calls.append(arguments)
        if "gdown" in arguments and "-O" in arguments:
            make_zip(arguments[arguments.index("-O") + 1], top)
    namespace["run_command"] = fake_run
    exec(compile(cells()["data"], "data", "exec"), namespace)
    assert namespace["SOURCE_DATA_ROOT"] == tmp_path / "data/train"
    assert (tmp_path / "data/train/input/a.png").is_file()
    assert (tmp_path / "data/train/val/output/a.png").is_file()
    assert not list((tmp_path / ".lucid-work").glob("run-1-*"))
    assert any("--fuzzy" in call for call in calls)


def test_data_cell_uses_existing_data_without_downloading(tmp_path):
    for name in ("input", "output"):
        (tmp_path / "data/train" / name).mkdir(parents=True)
        (tmp_path / "data/train" / name / "a.png").write_bytes(b"png")
    namespace = data_namespace(tmp_path, "")
    namespace["run_command"] = lambda *a, **k: pytest.fail("must not download")
    exec(compile(cells()["data"], "data", "exec"), namespace)
    assert namespace["SOURCE_DATA_ROOT"] == tmp_path / "data/train"


def test_data_cell_explains_missing_link(tmp_path):
    namespace = data_namespace(tmp_path, "")
    with pytest.raises(ValueError, match="DATA_ZIP_URL"):
        exec(compile(cells()["data"], "data", "exec"), namespace)


def test_data_cell_rejects_a_non_zip_download(tmp_path):
    namespace = data_namespace(tmp_path, "https://drive.google.com/file/d/abc/view")

    def fake_run(arguments, **_):
        arguments = [str(a) for a in arguments]
        if "-O" in arguments:
            Path(arguments[arguments.index("-O") + 1]).write_text("<html>sign in</html>")
    namespace["run_command"] = fake_run
    with pytest.raises(RuntimeError, match="Anyone with the link"):
        exec(compile(cells()["data"], "data", "exec"), namespace)



class Anything(type(sys)):
    """A stand-in module whose every attribute exists."""
    def __getattr__(self, name):
        return self


@pytest.mark.parametrize("identifier, package, statement", [
    ("losses", "matplotlib", "import matplotlib.pyplot as plt"),
    ("preview-display", "pillow", "from PIL import Image, ImageDraw")])
def test_plot_cells_install_missing_kernel_packages(identifier, package, statement):
    block = builder().kernel_import(package, statement)
    assert block in cells()[identifier]
    calls, attempts = [], []
    real_import = __import__

    def fake_import(name, *args, **kwargs):
        if name.split(".")[0] in ("matplotlib", "PIL"):
            attempts.append(name)
            if len(attempts) == 1:
                raise ModuleNotFoundError(name)
            return Anything("fake")
        return real_import(name, *args, **kwargs)

    import builtins
    namespace = {"sys": sys, "run_command": lambda args, **_: calls.append([str(a) for a in args]),
                 "__builtins__": {**vars(builtins), "__import__": fake_import}}
    exec(compile(block, identifier, "exec"), namespace)
    assert calls == [[sys.executable, "-m", "pip", "install", "--quiet", package]]
    assert len(attempts) == 2
