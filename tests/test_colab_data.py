"""Exercise standalone Colab data preparation without model downloads."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
from PIL import Image

from scripts.colab_prepare_data import prepare_data


def make_image(path, size=(64, 64), color=(110, 120, 130), mode="RGB", orientation=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new(mode, size, color)
    kwargs = {}
    if orientation is not None:
        exif = Image.Exif()
        exif[274] = orientation
        kwargs["exif"] = exif
    image.save(path, **kwargs)
    return path


def make_pair(root, key="scene", input_size=(64, 64), target_size=None):
    make_image(root / "input" / f"{key}.png", size=input_size)
    make_image(root / "output" / f"{key}.png", size=target_size or input_size)


def fingerprints(root):
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


def test_stages_nested_png_pairs_and_preserves_originals(tmp_path):
    source, destination = tmp_path / "source", tmp_path / "prepared"
    make_image(source / "input/scene/a.jpg", size=(80, 64))
    make_image(source / "output/scene/a.png", size=(80, 64))
    make_pair(source, key="b")
    before = fingerprints(source)
    manifest = prepare_data(source, destination)
    assert manifest["counts"] == {"train": 2, "val": 0}
    assert (destination / "train/input/scene/a.png").is_file()
    assert (destination / "train/gt/scene/a.png").is_file()
    assert [pair["key"] for pair in manifest["splits"]["train"]] == ["b", "scene/a"]
    assert json.loads((destination / "manifest.json").read_text()) == manifest
    assert fingerprints(source) == before


def test_single_pair_name_and_size_normalization_are_opt_in(tmp_path):
    source, destination = tmp_path / "source", tmp_path / "prepared"
    make_image(source / "input/original.png")
    make_image(source / "output/corrected sign.png", size=(128, 128))
    with pytest.raises(ValueError, match="Unmatched"):
        prepare_data(source, destination, resize_matching_aspect=True)
    with pytest.raises(ValueError, match="Unaligned dimensions"):
        prepare_data(source, destination, allow_single_pair_rename=True)
    manifest = prepare_data(source, destination, allow_single_pair_rename=True, resize_matching_aspect=True)
    pair = manifest["splits"]["train"][0]
    assert {entry["operation"] for entry in pair["adjustments"]} == {"rename", "resize"}
    assert pair["sources"]["target"]["original_size"] == [128, 128]
    with Image.open(destination / "train/gt/original.png") as image:
        assert image.size == (64, 64)


def test_multi_pair_mismatch_is_never_guessed(tmp_path):
    source = tmp_path / "source"
    make_image(source / "input/a.png")
    make_image(source / "input/b.png")
    make_image(source / "output/c.png")
    make_image(source / "output/d.png")
    with pytest.raises(ValueError, match="Unmatched"):
        prepare_data(source, tmp_path / "prepared", allow_single_pair_rename=True)


@pytest.mark.parametrize("target_size", [(128, 96), (64, 128)])
def test_resize_rejects_different_aspect_ratio(tmp_path, target_size):
    source = tmp_path / "source"
    make_pair(source, input_size=(64, 64), target_size=target_size)
    with pytest.raises(ValueError, match="Aspect ratio mismatch"):
        prepare_data(source, tmp_path / "prepared", resize_matching_aspect=True)


def test_resize_allows_one_pixel_scale_rounding(tmp_path):
    source = tmp_path / "source"
    make_pair(source, input_size=(128, 64), target_size=(256, 129))
    prepare_data(source, tmp_path / "prepared", resize_matching_aspect=True)
    with Image.open(tmp_path / "prepared/train/gt/scene.png") as image:
        assert image.size == (128, 64)


def test_control_and_mask_are_staged_and_mask_uses_nearest_resize(tmp_path):
    source, destination = tmp_path / "source", tmp_path / "prepared"
    make_pair(source)
    make_image(source / "control/scene.png", size=(128, 128))
    mask_path = source / "mask/scene.png"
    make_image(mask_path, size=(128, 128), color=0, mode="L")
    with Image.open(mask_path) as image:
        mask = image.copy()
    mask.paste(255, (64, 0, 128, 128))
    mask.save(mask_path)
    manifest = prepare_data(source, destination, resize_matching_aspect=True)
    pair = manifest["splits"]["train"][0]
    assert set(pair["outputs"]) == {"input", "target", "control", "mask"}
    assert next(item for item in pair["adjustments"] if item["modality"] == "mask")["resampling"] == "nearest"
    with Image.open(destination / "train/mask/scene.png") as image:
        assert image.mode == "L" and image.size == (64, 64)
        assert {entry[1] for entry in image.getcolors()} == {0, 255}


@pytest.mark.parametrize("target_name", ["output", "gt"])
def test_validation_accepts_output_or_gt(tmp_path, target_name):
    source, destination = tmp_path / "source", tmp_path / "prepared"
    make_pair(source)
    make_image(source / "val/input/heldout.png")
    make_image(source / "val" / target_name / "heldout.png")
    manifest = prepare_data(source, destination)
    assert manifest["counts"] == {"train": 1, "val": 1}
    assert (destination / "val/gt/heldout.png").is_file()


def test_validation_rejects_ambiguous_target_directories(tmp_path):
    source = tmp_path / "source"
    make_pair(source)
    for folder in ("input", "gt", "output"):
        make_image(source / "val" / folder / "scene.png")
    with pytest.raises(ValueError, match="Ambiguous validation target"):
        prepare_data(source, tmp_path / "prepared")


def test_custom_paths_and_optional_modalities_are_relative_to_input_parent(tmp_path):
    source, destination = tmp_path / "source", tmp_path / "prepared"
    for folder in ("photos", "corrected", "hints", "regions"):
        make_image(source / "train" / folder / "scene.png")
    manifest = prepare_data(source, destination, input_subdir="train/photos", target_subdir="train/corrected",
                            control_subdir="hints", mask_subdir="regions")
    assert set(manifest["splits"]["train"][0]["sources"]) == {"input", "target", "control", "mask"}


def test_exif_orientation_is_applied_before_dimension_comparison(tmp_path):
    source, destination = tmp_path / "source", tmp_path / "prepared"
    make_image(source / "input/scene.jpg", size=(64, 32), orientation=6)
    make_image(source / "output/scene.png", size=(32, 64))
    manifest = prepare_data(source, destination)
    info = manifest["splits"]["train"][0]["sources"]["input"]
    assert info["original_size"] == [64, 32] and info["oriented_size"] == [32, 64]
    assert info["exif_orientation"] == 6
    with Image.open(destination / "train/input/scene.png") as image:
        assert image.size == (32, 64)


def test_hidden_files_and_macos_resource_forks_are_ignored(tmp_path):
    source, destination = tmp_path / "source", tmp_path / "prepared"
    make_pair(source)
    for folder in ("input", "output"):
        for hidden in (".hidden.png", "__MACOSX/._scene.png", ".hidden-folder/broken.jpg"):
            path = source / folder / hidden
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("not an image")
    manifest = prepare_data(source, destination)
    assert manifest["counts"]["train"] == 1


@pytest.mark.parametrize("duplicate", ["scene.jpg", "SCENE.jpg"])
def test_duplicate_keys_are_rejected_including_case_collisions(tmp_path, duplicate):
    source = tmp_path / "source"
    make_pair(source)
    make_image(source / "input" / duplicate)
    with pytest.raises(ValueError, match="Ambiguous image key"):
        prepare_data(source, tmp_path / "prepared")


def test_empty_dataset_is_rejected(tmp_path):
    source = tmp_path / "source"
    (source / "input").mkdir(parents=True)
    (source / "output").mkdir()
    with pytest.raises(ValueError, match="No supported images"):
        prepare_data(source, tmp_path / "prepared")


def test_all_images_are_validated_before_writing(tmp_path):
    source, destination = tmp_path / "source", tmp_path / "prepared"
    make_pair(source, key="a")
    make_image(source / "input/z.png")
    (source / "output/z.png").write_text("corrupt image")
    with pytest.raises(ValueError, match="Cannot read image"):
        prepare_data(source, destination)
    assert not destination.exists()
    assert not list(tmp_path.glob(".prepared.tmp-*"))


def test_target_cannot_also_be_input(tmp_path):
    source = tmp_path / "source"
    make_pair(source)
    with pytest.raises(ValueError, match="ground-truth"):
        prepare_data(source, tmp_path / "prepared", target_subdir="input")


def test_target_hardlink_cannot_be_control(tmp_path):
    source = tmp_path / "source"
    make_pair(source)
    (source / "control").mkdir()
    try:
        os.link(source / "output/scene.png", source / "control/scene.png")
    except OSError as error:
        pytest.skip(f"Hard links unavailable: {error}")
    with pytest.raises(ValueError, match="ground-truth"):
        prepare_data(source, tmp_path / "prepared")


def test_existing_destination_and_source_overlap_are_rejected(tmp_path):
    source, destination = tmp_path / "source", tmp_path / "prepared"
    make_pair(source)
    destination.mkdir()
    marker = destination / "keep.txt"
    marker.write_text("keep")
    with pytest.raises(FileExistsError):
        prepare_data(source, destination)
    assert marker.read_text() == "keep"
    with pytest.raises(ValueError, match="overlap"):
        prepare_data(source, source / "prepared")


@pytest.mark.parametrize("subdir", ["../outside", "/absolute"])
def test_subdirectories_cannot_escape_source(tmp_path, subdir):
    source = tmp_path / "source"
    make_pair(source)
    with pytest.raises(ValueError, match="relative subdirectory|stay inside"):
        prepare_data(source, tmp_path / "prepared", input_subdir=subdir)


def test_write_failure_removes_only_temporary_output(tmp_path, monkeypatch):
    source, destination = tmp_path / "source", tmp_path / "prepared"
    make_pair(source)
    before = fingerprints(source)
    original_save = Image.Image.save
    def fail_target(self, path, *args, **kwargs):
        if "/gt/" in Path(path).as_posix():
            raise OSError("Simulated write failure")
        return original_save(self, path, *args, **kwargs)
    monkeypatch.setattr(Image.Image, "save", fail_target)
    with pytest.raises(OSError, match="Simulated"):
        prepare_data(source, destination)
    assert not destination.exists()
    assert not list(tmp_path.glob(".prepared.tmp-*"))
    assert fingerprints(source) == before


def test_script_runs_standalone_from_another_working_directory(tmp_path):
    source, destination = tmp_path / "source with spaces", tmp_path / "prepared with spaces"
    make_pair(source)
    script = Path(__file__).resolve().parents[1] / "scripts/colab_prepare_data.py"
    result = subprocess.run([sys.executable, str(script), "--source", str(source),
                             "--destination", str(destination)], cwd=tmp_path,
                            text=True, capture_output=True, check=True)
    summary = json.loads(result.stdout)
    assert summary["counts"] == {"train": 1, "val": 0}
    assert Path(summary["manifest"]).is_file()
