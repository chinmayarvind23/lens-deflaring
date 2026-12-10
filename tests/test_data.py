from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from lucid_controlnet.data import PairedSigns, image_index, read_image


def write_image(path, array=None, size=(64, 64), color=(30, 90, 150)):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(array) if array is not None else Image.new("RGB", size, color)
    image.save(path)
    return path


def test_pairs_use_relative_stems_and_default_to_input_control(tmp_path):
    write_image(tmp_path / "input" / "north" / "sign.png")
    write_image(tmp_path / "gt" / "north" / "sign.bmp")
    write_image(tmp_path / "input" / "south" / "sign.png")
    write_image(tmp_path / "gt" / "south" / "sign.bmp")
    dataset = PairedSigns(tmp_path / "input", tmp_path / "gt", resolution=64)
    assert dataset.keys == ["north/sign", "south/sign"]
    item = dataset[0]
    assert item["input"].shape == (3, 64, 64)
    assert item["original_size"].tolist() == [64, 64]
    assert torch.equal(item["control"], item["input"])
    assert item["control"].data_ptr() != item["input"].data_ptr()
    assert item["input"].dtype == torch.float32
    assert 0 <= item["input"].min() <= item["input"].max() <= 1


def test_missing_or_extra_pair_is_rejected(tmp_path):
    write_image(tmp_path / "input" / "a.png")
    write_image(tmp_path / "gt" / "b.png")
    with pytest.raises(ValueError, match="Unmatched target.*Missing.*a.*extra.*b"):
        PairedSigns(tmp_path / "input", tmp_path / "gt", resolution=64)


@pytest.mark.parametrize("modality", ["control", "mask"])
def test_optional_modalities_must_match_all_keys(tmp_path, modality):
    write_image(tmp_path / "input" / "a.png")
    write_image(tmp_path / modality / "b.png")
    with pytest.raises(ValueError, match=f"Unmatched {modality}"):
        PairedSigns(tmp_path / "input", resolution=64,
                    **{f"{modality}_dir": tmp_path / modality})


def test_duplicate_stems_are_rejected(tmp_path):
    write_image(tmp_path / "a.png")
    write_image(tmp_path / "a.bmp")
    with pytest.raises(ValueError, match="Ambiguous image key a"):
        image_index(tmp_path)


def test_dimensions_must_align(tmp_path):
    write_image(tmp_path / "input" / "a.png")
    write_image(tmp_path / "gt" / "a.png", size=(128, 64))
    dataset = PairedSigns(tmp_path / "input", tmp_path / "gt", resolution=64)
    with pytest.raises(ValueError, match="Unaligned dimensions for a"):
        dataset[0]


def test_ground_truth_cannot_be_condition(tmp_path):
    write_image(tmp_path / "input" / "a.png")
    write_image(tmp_path / "gt" / "a.png")
    with pytest.raises(ValueError, match="Control directory cannot"):
        PairedSigns(tmp_path / "input", tmp_path / "gt",
                    control_dir=tmp_path / "gt" / ".." / "gt", resolution=64)
    with pytest.raises(ValueError, match="Input and target"):
        PairedSigns(tmp_path / "input", tmp_path / "input", resolution=64)


def test_shared_training_crop_preserves_text_direction_and_mask_alignment(tmp_path):
    # The crop has original resolution, making alignment exact despite different
    # RGB/mask interpolation choices. A left-to-right ramp must never be flipped.
    ramp = np.tile(np.arange(128, dtype=np.uint8)[None, :], (64, 1))
    rgb = np.repeat(ramp[:, :, None], 3, axis=2)
    for folder in ("input", "gt", "control"):
        write_image(tmp_path / folder / "a.png", array=rgb)
    write_image(tmp_path / "mask" / "a.png", array=ramp)
    dataset = PairedSigns(tmp_path / "input", tmp_path / "gt", tmp_path / "control",
                          tmp_path / "mask", resolution=64, training=True)
    starts = set()
    for seed in range(10):
        torch.manual_seed(seed)
        item = dataset[0]
        assert torch.equal(item["input"], item["target"])
        assert torch.equal(item["input"], item["control"])
        assert torch.equal(item["input"][:1], item["mask"])
        assert torch.all(item["input"][:, :, 1:] > item["input"][:, :, :-1])
        starts.add(item["input"][0, 0, 0].item())
    assert len(starts) > 1


def test_exif_orientation_is_applied_before_dimension_check(tmp_path):
    path = tmp_path / "oriented.jpg"
    image = Image.new("RGB", (96, 64))
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 degrees clockwise.
    image.save(path, exif=exif)
    assert read_image(path).size == (64, 96)


@pytest.mark.parametrize("resolution", [0, 32, 65, -64])
def test_invalid_resolution_fails_before_loading(tmp_path, resolution):
    with pytest.raises(ValueError, match="resolution"):
        PairedSigns(tmp_path, resolution=resolution)


def test_empty_directory_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="No supported images"):
        image_index(tmp_path)


def test_missing_masks_can_be_empty_for_inference(tmp_path):
    write_image(tmp_path / "input" / "a.png")
    write_image(tmp_path / "input" / "b.png")
    write_image(tmp_path / "mask" / "a.png", color=(255, 255, 255))
    with pytest.raises(ValueError, match="Unmatched mask"):
        PairedSigns(tmp_path / "input", mask_dir=tmp_path / "mask", resolution=64)
    dataset = PairedSigns(tmp_path / "input", mask_dir=tmp_path / "mask", resolution=64,
                          missing_masks_are_empty=True)
    assert dataset[0]["mask"].shape == (1, 64, 64) and dataset[0]["mask"].min() == 1
    assert dataset[1]["mask"].shape == (1, 64, 64) and dataset[1]["mask"].max() == 0
    write_image(tmp_path / "mask" / "stray.png")
    with pytest.raises(ValueError, match="without a matching input"):
        PairedSigns(tmp_path / "input", mask_dir=tmp_path / "mask", resolution=64,
                    missing_masks_are_empty=True)
