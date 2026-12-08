"""Checks for scripts/make_flare_variants.py with tiny synthetic photos and flare patterns."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def module():
    spec = importlib.util.spec_from_file_location("make_flare_variants", ROOT / "scripts/make_flare_variants.py")
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def write(path, size, value=40, light=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.full((size[1], size[0], 3), value, np.uint8)
    if light:
        x, y = light
        array[y - 6:y + 6, x - 6:x + 6] = (255, 220, 160)
    Image.fromarray(array).save(path)


@pytest.fixture
def dataset(tmp_path):
    raw, base, flares = tmp_path / "raw", tmp_path / "base", tmp_path / "flare/Flare-R/Compound_Flare"
    write(raw / "Minneapolis/a.jpg", (900, 600), light=(450, 100))  # landscape: centre-cropped
    write(raw / "Pheonix/b.jpg", (600, 800), light=(300, 400))      # portrait
    write(raw / "Minneapolis/v.jpg", (600, 600))                     # validation photo
    (base / "mask").mkdir(parents=True)
    for key in ("a", "b"):
        write(base / "input" / f"{key}.png", (512, 512), 90)
        write(base / "output" / f"{key}.png", (512, 512), 120)
        Image.fromarray(np.full((512, 512), 255, np.uint8)).save(base / "mask" / f"{key}.png")
    for name in ("input", "output", "mask"):
        write(base / "val" / name / "v.png", (512, 512), 70)
    for i in range(3):
        pattern = np.zeros((200, 200, 3), np.uint8)
        pattern[80:120, 80:120] = 255
        pattern[:, 98:102] = 120
        flares.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pattern).save(flares / f"flare_{i}.png")
    return tmp_path


def test_builds_variants_with_matching_targets_and_masks(dataset):
    out = dataset / "out"
    module().main(["--raw_dir", str(dataset / "raw"), "--base", str(dataset / "base"),
                   "--flare_root", str(dataset / "flare"), "--variants", "3", "--max_glare", "1", "--out", str(out)])
    names = sorted(p.name for p in (out / "input").glob("*.png"))
    assert names == [f"{k}__f{i}.png" for k in ("a", "b") for i in range(4)]
    for folder in ("output", "mask"):
        assert sorted(p.name for p in (out / folder).glob("*.png")) == names
    for name in names:
        assert Image.open(out / "input" / name).size == (512, 512)
        assert np.asarray(Image.open(out / "output" / name)).mean() == pytest.approx(120)
    # New variants carry added flare (brighter than the plain photo); f0 is the base input.
    assert np.asarray(Image.open(out / "input/a__f0.png")).mean() == pytest.approx(90)
    assert all(np.asarray(Image.open(out / f"input/a__f{i}.png")).mean() > 40 for i in (1, 2, 3))
    assert (out / "val/input/v.png").is_file() and (out / "val/mask/v.png").is_file()
    manifest = json.loads((out / "flare_variants_manifest.json").read_text())
    assert len(manifest["pairs"]) == 8 and manifest["flare_patterns"] == 3


def test_lucid_frame_matches_short_side_resize_and_centre_crop():
    frame = module().lucid_frame
    image = Image.new("RGB", (1000, 500))
    image.paste((255, 0, 0), (0, 0, 250, 500))      # left quarter red: cropped away
    image.paste((0, 255, 0), (250, 0, 750, 500))    # centre half green: kept
    result = np.asarray(frame(image))
    assert result.shape == (512, 512, 3)
    assert result[256, 5, 1] > 200 and result[256, 5, 0] < 50


def test_refuses_existing_output_and_missing_raw(dataset):
    (dataset / "out").mkdir()
    with pytest.raises(SystemExit):
        module().main(["--raw_dir", str(dataset / "raw"), "--base", str(dataset / "base"),
                       "--flare_root", str(dataset / "flare"), "--out", str(dataset / "out")])
    (dataset / "raw/Pheonix/b.jpg").unlink()
    with pytest.raises(SystemExit):
        module().main(["--raw_dir", str(dataset / "raw"), "--base", str(dataset / "base"),
                       "--flare_root", str(dataset / "flare"), "--out", str(dataset / "out2")])


def test_glare_fraction_counts_only_newly_blown_out_pixels():
    from PIL import Image
    source = Image.new("RGB", (10, 10), (20, 20, 20))
    source.paste((255, 255, 255), (0, 0, 10, 2))  # a lamp that is already white
    flared = source.copy()
    flared.paste((250, 250, 250), (0, 0, 10, 5))  # flare whitens 3 new rows
    assert module().glare_fraction(source, flared) == 0.3
