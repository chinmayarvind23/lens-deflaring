"""Checks for the rented-GPU geographic notebook, without a GPU or network access."""
import ast
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/LUCID_ControlNet_Geographic_GPU.ipynb"


def builder():
    spec = importlib.util.spec_from_file_location("build_geo_gpu_notebook",
                                                  ROOT / "scripts/build_geo_gpu_notebook.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cells():
    return {c["id"]: "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]}


def test_notebook_is_up_to_date_with_builder():
    # The committed notebook keeps the outputs of the Geo training run, so compare the cells' code only.
    module = builder()
    built = {c["id"]: "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
             for c in json.loads(module.gpu.render(module.build()))["cells"]}
    assert cells() == built


def test_code_cells_are_valid_python_without_colab():
    for identifier, source in cells().items():
        for marker in ("google.colab", "/content", "MyDrive", "drive.mount"):
            assert marker not in source, (identifier, marker)
    for item in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        if item["cell_type"] == "code":
            ast.parse("".join(item["source"]) if isinstance(item["source"], list) else item["source"])


def test_embeddings_are_made_before_training_and_used_everywhere():
    order = list(cells())
    assert order.index("hardware") < order.index("geo-clone") < order.index("prepare")
    assert order.index("prepare") < order.index("geographic") < order.index("train")
    source = cells()
    assert '"--geo_embeddings_dir", str(GEO_ROOT / "train")' in source["train"]
    assert '"--val_geo_embeddings_dir", str(GEO_ROOT / "val")' in source["train"]
    assert '"--geo_embeddings_dir", PREVIEW_DATA / "geo"' in source["preview-inference"]
    assert "TRAIN_LOCATIONS = SOURCE_DATA_ROOT / LOCATIONS_FILENAME" in source["data"]
    assert 'OSMGRAPHCLIP_DIR = WORK_DIR / "osmgraphclip"' in source["settings"]


def test_settings_run_from_the_notebooks_folder(monkeypatch):
    monkeypatch.chdir(ROOT / "notebooks")
    namespace = {}
    exec(compile(cells()["settings"], "settings", "exec"), namespace)
    assert namespace["PROJECT_DIR"] == ROOT
    assert namespace["RUN_NAME"] == "signs-geographic"
    assert namespace["GEO_EMBEDDING_DIM"] == 256
    assert namespace["OSMGRAPHCLIP_DIR"].is_relative_to(ROOT / ".lucid-work")
