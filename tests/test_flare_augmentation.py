"""Check real compositing and approval persistence without a GUI or dataset download."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts.augment_flares import (
    collect_flares, collect_sources, composite, make_candidate, read_photo,
    sample_light_color, save_approved, sha256, to_array, transform_pattern,
    candidate_sources, generate_candidates, load_saved_candidate, ReviewApp, preview_thumbnail,
    preprocess_flare_asset, _convert_rgb_color,
)


def write_image(path, color=(20, 30, 40), size=(64, 64)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


def pattern(path):
    values = np.zeros((64, 64, 3), dtype=np.uint8)
    values[29:35, 29:35] = [220, 140, 80]
    values[31:33, 5:59] = [100, 60, 40]
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(values).save(path)
    return path


def test_collect_only_compound_patterns_and_keep_city_keys(tmp_path):
    write_image(tmp_path / "Minneapolis/a.jpg")
    write_image(tmp_path / "Pheonix/a.png")
    sources = collect_sources([tmp_path / "Minneapolis", tmp_path / "Pheonix"])
    assert [entry["key"] for entry in sources] == ["Minneapolis/a", "Pheonix/a"]
    first = write_image(tmp_path / "Flare7Kpp/Flare7K/Scattering_Flare/Compound_Flare/a.png")
    second = write_image(tmp_path / "Flare7Kpp/Flare-R/Compound_Flare/b.png")
    write_image(tmp_path / "Flare7Kpp/Flare-R/Light_Source/b.png")
    write_image(tmp_path / "Flare7Kpp/test_data/real/input/b.png")
    assert set(collect_flares(tmp_path / "Flare7Kpp")) == {first.resolve(), second.resolve()}


def test_duplicate_image_keys_are_not_silently_overwritten(tmp_path):
    write_image(tmp_path / "city/a.jpg")
    write_image(tmp_path / "city/a.png")
    with pytest.raises(ValueError, match="Duplicate source"):
        collect_sources([tmp_path / "city"])


def test_missing_assets_fail_with_actionable_message(tmp_path):
    with pytest.raises(ValueError, match="Download/extract"):
        collect_flares(tmp_path)


def test_synthesis_is_deterministic_matches_color_and_does_not_change_source(tmp_path):
    source_path = write_image(tmp_path / "source.png", size=(128, 96))
    flare_path = pattern(tmp_path / "flare.png")
    original = source_path.read_bytes()
    source, _, _ = read_photo(source_path)
    color = np.array([1.0, 0.4, 0.2])
    first = make_candidate(source, flare_path, (40, 45), color, 0.4, 123)
    second = make_candidate(source, flare_path, (40, 45), color, 0.4, 123)
    assert first["image"].tobytes() == second["image"].tobytes()
    assert first["metadata"] == second["metadata"]
    assert first["image"].size == source.size
    assert source_path.read_bytes() == original
    assert np.any(to_array(first["image"]) > to_array(source))
    brightest = np.asarray(first["flare"]).reshape(-1, 3)
    bright = brightest[brightest[:, 0].argmax()].astype(float)
    assert np.allclose(bright / bright.max(), color, atol=0.015)


def test_zero_strength_preserves_pixels_and_higher_strength_only_brightens(tmp_path):
    source = Image.new("RGB", (64, 64), (50, 60, 70))
    with Image.open(pattern(tmp_path / "pattern.png")) as flare:
        untouched, _, _ = composite(source, flare, [1, 0.5, 0.3], 0, 2.0)
        low, _, _ = composite(source, flare, [1, 0.5, 0.3], 0.1, 2.0)
        high, _, _ = composite(source, flare, [1, 0.5, 0.3], 0.4, 2.0)
    assert untouched.tobytes() == source.tobytes()
    assert np.all(np.asarray(high) >= np.asarray(low))
    assert np.any(np.asarray(high) > np.asarray(low))


def test_geometry_aligns_pattern_core_with_selected_light(tmp_path):
    with Image.open(pattern(tmp_path / "pattern.png")) as flare:
        transformed, _ = transform_pattern(flare, (128, 96), (33, 62), np.random.default_rng(10))
    brightness = np.asarray(transformed).max(axis=2)
    y, x = np.unravel_index(brightness.argmax(), brightness.shape)
    assert abs(x - 33) <= 8 and abs(y - 62) <= 8


def test_asset_floor_is_removed_before_rotation_without_a_rectangular_glow():
    values = np.full((128, 128, 3), 32, np.uint8)
    values[60:68, 60:68] = 240
    prepared, metadata = preprocess_flare_asset(Image.fromarray(values), gamma=2.0)
    cleaned = np.asarray(prepared)
    assert np.count_nonzero(cleaned[:60]) == 0
    assert np.count_nonzero(cleaned[68:]) == 0
    assert cleaned[64, 64, 0] >= 235
    transformed, _ = transform_pattern(prepared, (256, 256), (128, 128), np.random.default_rng(17))
    moved = np.asarray(transformed)
    yy, xx = np.indices(moved.shape[:2])
    assert moved[(xx-128)**2+(yy-128)**2 > 70**2].max() == 0
    assert metadata["dark_floor_linear_rgb"] == pytest.approx([(32 / 255)**2] * 3)


def test_border_feather_is_zero_smooth_and_preserves_the_center():
    # A few black pixels establish a zero sensor floor, while glow reaches edges.
    values = np.full((256, 256, 3), 180, np.uint8)
    values[0:32, 0:32] = 0
    prepared, metadata = preprocess_flare_asset(Image.fromarray(values), gamma=2.0)
    cleaned = np.asarray(prepared)
    assert not cleaned[0].any() and not cleaned[-1].any()
    assert not cleaned[:, 0].any() and not cleaned[:, -1].any()
    assert np.array_equal(cleaned[128, 128], values[128, 128])
    edge = cleaned[128, :52, 0].astype(float)
    assert np.all(np.diff(edge) >= 0)
    # Check smoothness in the linear working space, including at black padding.
    linear = (edge / 255)**2
    assert np.diff(linear).max() < 0.025
    assert linear[1] - linear[0] < 0.001
    assert metadata["border_feather_fraction"] == 0.2


def test_sampling_uses_unclipped_light_neighbors():
    values = np.full((64, 64, 3), 10, dtype=np.uint8)
    values[28:37, 28:37] = [220, 110, 55]
    values[31:34, 31:34] = [255, 255, 255]
    color, clipped = sample_light_color(Image.fromarray(values), (32, 32))
    assert not clipped
    assert np.allclose(color, [1.0, 0.5, 0.25], atol=0.005)


def test_fully_clipped_color_is_flagged():
    color, clipped = sample_light_color(Image.new("RGB", (64, 64), "white"), (32, 32))
    assert clipped and np.array_equal(color, [1, 1, 1])


@pytest.mark.parametrize("halo", [(220, 110, 55), (30, 220, 60), (220, 30, 40)])
def test_clipped_core_expands_to_nearby_orange_green_or_red_halo(halo):
    values = np.zeros((512, 512, 3), dtype=np.uint8)
    yy, xx = np.indices(values.shape[:2])
    distance = (xx - 256)**2 + (yy - 256)**2
    values[distance <= 32**2] = halo
    values[distance <= 12**2] = 255
    color, uncertain = sample_light_color(Image.fromarray(values), (256, 256))
    assert not uncertain
    np.testing.assert_allclose(color, np.asarray(halo) / max(halo), atol=1e-4)


def test_clipped_core_does_not_use_dark_colored_background_as_light_hue():
    values = np.zeros((512, 512, 3), dtype=np.uint8)
    values[:, :] = [0, 4, 0]
    values[240:273, 240:273] = 255
    color, uncertain = sample_light_color(Image.fromarray(values), (256, 256))
    assert uncertain and np.array_equal(color, [1, 1, 1])


def test_approval_is_required_preserves_original_and_never_overwrites(tmp_path):
    source_path = write_image(tmp_path / "city/a.jpg")
    flare_path = pattern(tmp_path / "flare.png")
    source, info, exif = read_photo(source_path)
    original_hash = sha256(source_path)
    record = {"key": "city/a", "path": source_path}
    candidate = make_candidate(source, flare_path, (32, 32), [1, 0.5, 0.1], 1, 42)
    output = tmp_path / "approved"
    with pytest.raises(ValueError, match="approval"):
        save_approved(output, record, source, info, exif, candidate)
    assert not output.exists()
    saved = save_approved(output, record, source, info, exif, candidate, approved=True)
    assert saved["approved"] is True
    assert saved["reference_is_clean_ground_truth"] is False
    assert sha256(source_path) == original_hash
    assert (output / "input/city/a.png").is_file()
    assert Image.open(output / "reference/city/a.png").tobytes() == source.tobytes()
    metadata = json.loads((output / "metadata/city/a.json").read_text())
    assert metadata["source_sha256"] == original_hash
    assert metadata["synthesis"]["seed"] == 42
    with pytest.raises(FileExistsError, match="will not overwrite"):
        save_approved(output, record, source, info, exif, candidate, approved=True)


def test_changed_source_cannot_be_approved(tmp_path):
    source_path = write_image(tmp_path / "city/a.png")
    source, info, exif = read_photo(source_path)
    candidate = make_candidate(source, pattern(tmp_path / "flare.png"), (32, 32), [1, 1, 1], 1, 42)
    write_image(source_path, color=(50, 60, 70))
    with pytest.raises(ValueError, match="Source changed"):
        save_approved(tmp_path / "output", {"path": source_path, "key": "city/a"},
                      source, info, exif, candidate, approved=True)


def test_exif_orientation_and_gps_survive_approved_png_export(tmp_path):
    source_path = tmp_path / "source.jpg"
    exif = Image.Exif()
    exif[274] = 6
    exif[34853] = {1: "N", 2: (44.0, 58.0, 30.0), 3: "W", 4: (93.0, 15.0, 0.0)}
    Image.new("RGB", (80, 64), (30, 40, 50)).save(source_path, exif=exif)
    source, info, normalized_exif = read_photo(source_path)
    assert source.size == (64, 80)
    assert info["gps"]["latitude"] == pytest.approx(44 + 58 / 60 + 30 / 3600)
    assert info["gps"]["longitude"] == pytest.approx(-93.25)
    candidate = make_candidate(source, pattern(tmp_path / "flare.png"), (32, 32), [1, 1, 1], 1, 42)
    output = tmp_path / "output"
    save_approved(output, {"path": source_path, "key": "city/gps"}, source, info,
                  normalized_exif, candidate, approved=True)
    for name in ("input", "reference", "flare"):
        result, saved_info, _ = read_photo(output / name / "city/gps.png")
        assert result.size == (64, 80)
        assert saved_info["gps"] == info["gps"]


def test_source_icc_profile_is_preserved_on_all_candidate_exports(tmp_path):
    from PIL import ImageCms
    source_path = tmp_path / "city/profile.jpg"
    source_path.parent.mkdir(parents=True)
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    Image.new("RGB", (64, 64), (90, 100, 110)).save(source_path, icc_profile=profile)
    sources = collect_sources([source_path.parent])
    output = tmp_path / "pending"
    generate_candidates(sources, [pattern(tmp_path / "asset.png")], output)
    metadata = json.loads((output / "metadata/city/profile.json").read_text())
    import hashlib
    assert metadata["source_icc_sha256"] == hashlib.sha256(profile).hexdigest()
    for name in ("input", "reference", "flare"):
        with Image.open(output / name / "city/profile.png") as result:
            assert result.info["icc_profile"] == profile


def test_preview_color_conversion_uses_explicit_source_profile_without_mutating_pixels(monkeypatch):
    from PIL import ImageCms
    image = Image.new("RGB", (64, 64), (50, 100, 150))
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    calls = []
    def convert(tile, input_profile, output_profile, outputMode):
        calls.append((tile.size, input_profile.tobytes(), outputMode))
        return Image.new("RGB", tile.size, (11, 22, 33))
    monkeypatch.setattr(ImageCms, "profileToProfile", convert)
    thumbnail = preview_thumbnail(image, (16, 16), profile)
    assert calls == [((16, 16), profile, "RGB")]
    assert thumbnail.getpixel((0, 0)) == (11, 22, 33)
    assert image.size == (64, 64) and image.getpixel((0, 0)) == (50, 100, 150)


@pytest.fixture
def display_p3_icc():
    # Standalone camera ICC metadata: tests do not require the collected photos.
    import base64
    return base64.b64decode(
        "AAACGGFwcGwEAAAAbW50clJHQiBYWVogB+YAAQABAAAAAAAAYWNzcEFQUEwAAAAAQVBQTAAAAAAAAAAAAAAAAAAAAAAAAPbWAAEAAAAA0y1hcHBsAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAKZGVzYwAAAPwAAAAwY3BydAAAASwAAABQd3RwdAAAAXwAAAAUclhZWgAAAZAAAAAUZ1hZWgAAAaQAAAAUYlhZWgAAAbgAAAAUclRSQwAAAcwAAAAgY2hhZAAAAewAAAAsYlRSQwAAAcwAAAAgZ1RSQwAAAcwAAAAgbWx1YwAAAAAAAAABAAAADGVuVVMAAAAUAAAAHABEAGkAcwBwAGwAYQB5ACAAUAAzbWx1YwAAAAAAAAABAAAADGVuVVMAAAA0AAAAHABDAG8AcAB5AHIAaQBnAGgAdAAgAEEAcABwAGwAZQAgAEkAbgBjAC4ALAAgADIAMAAyADJYWVogAAAAAAAA9tUAAQAAAADTLFhZWiAAAAAAAACD3wAAPb////+7WFlaIAAAAAAAAEq/AACxNwAACrlYWVogAAAAAAAAKDgAABELAADIuXBhcmEAAAAAAAMAAAACZmYAAPKnAAANWQAAE9AAAApbc2YzMgAAAAAAAQxCAAAF3v//8yYAAAeTAAD9kP//+6L///2jAAAD3AAAwG4="
    )


def test_picker_color_display_p3_roundtrip(display_p3_icc):
    srgb = np.array([210, 130, 70], dtype=np.float32)
    source_rgb = _convert_rgb_color(srgb, to_icc=display_p3_icc)
    assert np.max(np.abs(source_rgb - srgb)) > 5  # Meaningfully different gamut.
    recovered = _convert_rgb_color(source_rgb, from_icc=display_p3_icc)
    assert recovered == pytest.approx(srgb, abs=1)


@pytest.mark.parametrize("tagged", [False, True])
def test_manual_picker_converts_swatch_and_selection_and_preserves_cancel(monkeypatch, display_p3_icc, tagged):
    import io
    from PIL import ImageCms
    from tkinter import colorchooser
    profile = display_p3_icc if tagged else None
    app = object.__new__(ReviewApp)
    app.source = Image.new("RGB", (8, 8))
    if profile:
        app.source.info["icc_profile"] = profile
    app.color = np.array([1, 0.85, 0.7], dtype=np.float32)
    app.clipped = True
    rendered = []
    app.render = lambda: rendered.append(True)
    initial_rgb = tuple(np.rint(app.color * 255).astype(int))
    chosen = (210, 130, 70)
    if profile:
        source_profile = ImageCms.ImageCmsProfile(io.BytesIO(profile))
        srgb_profile = ImageCms.createProfile("sRGB")
        expected_initial = ImageCms.profileToProfile(Image.new("RGB", (1, 1), initial_rgb),
            source_profile, srgb_profile, outputMode="RGB").getpixel((0, 0))
        expected_source = ImageCms.profileToProfile(Image.new("RGB", (1, 1), chosen),
            srgb_profile, source_profile, outputMode="RGB").getpixel((0, 0))
    else:
        expected_initial, expected_source = initial_rgb, chosen
    calls = []
    def select(initial, **kwargs):
        calls.append(initial)
        return chosen, "#d28246"
    monkeypatch.setattr(colorchooser, "askcolor", select)
    app.choose_color()
    assert calls == ["#" + "".join(f"{channel:02x}" for channel in expected_initial)]
    assert app.color == pytest.approx(np.asarray(expected_source) / max(expected_source))
    assert app.clipped is False and rendered == [True]
    before = app.color.copy()
    app.clipped = True
    monkeypatch.setattr(colorchooser, "askcolor", lambda *args, **kwargs: (None, None))
    app.choose_color()
    assert np.array_equal(app.color, before)
    assert app.clipped is True and rendered == [True]


@pytest.mark.parametrize("color,strength,gamma", [([0, 0, 0], 1, 2), ([1, float('nan'), 0], 1, 2),
                                                 ([1, 1, 1], -1, 2), ([1, 1, 1], 1, 0)])
def test_invalid_photometric_settings_rejected(color, strength, gamma):
    image = Image.new("RGB", (64, 64))
    with pytest.raises(ValueError):
        composite(image, image, color, strength, gamma)


def batch_fixture(tmp_path):
    write_image(tmp_path / "city/a.png")
    write_image(tmp_path / "city/b.png", color=(10, 20, 30))
    sources = collect_sources([tmp_path / "city"])
    return sources, [pattern(tmp_path / "assets/flare.png")]


def test_batch_writes_only_pending_full_size_candidates_and_resumes_limit(tmp_path):
    sources, flares = batch_fixture(tmp_path)
    output = tmp_path / "pending"
    originals = {row["key"]: sha256(row["path"]) for row in sources}
    first = generate_candidates(sources, flares, output, seed=91, strength=1.5, limit=1)
    assert first["generated"] == 1 and first["approved"] == 0
    first_hash = sha256(output / "input/city/a.png")
    result = generate_candidates(sources, flares, output, seed=91, strength=1.5)
    assert result["generated"] == 2 and result["approved"] == 0 and result["originals_unchanged"]
    assert sha256(output / "input/city/a.png") == first_hash
    assert len(candidate_sources(output)) == 2
    for row in sources:
        key = row["key"]
        assert sha256(row["path"]) == originals[key]
        metadata = json.loads((output / "metadata" / f"{key}.json").read_text())
        assert metadata["approved"] is False and metadata["review_status"] == "pending"
        assert "approved_at_utc" not in metadata
        assert metadata["synthesis"]["light_selection"] == "automatic_brightest_region"
        for name in ("input", "reference", "flare"):
            with Image.open(output / name / f"{key}.png") as image:
                assert image.size == (64, 64)
    assert (output / "previews/city/a.jpg").is_file()
    assert (output / "contact-sheets/page-001.jpg").is_file()
    assert not (tmp_path / "approved").exists()


def test_pending_loader_displays_exact_pixels_without_regeneration(tmp_path):
    sources, flares = batch_fixture(tmp_path)
    output = tmp_path / "pending"
    generate_candidates(sources, flares, output, limit=1)
    source, info, exif, candidate = load_saved_candidate(output, sources[0])
    with Image.open(output / "input/city/a.png") as stored:
        assert candidate["image"].tobytes() == stored.tobytes()
    # Exercise the actual UI transition without creating a GUI or approving it.
    app = object.__new__(ReviewApp)
    app.sources, app.index, app.output, app.candidate_root = sources[:1], -1, tmp_path / "approved", output
    shown = []
    app.display_candidate = lambda: shown.append(app.candidate["image"].tobytes())
    app.regenerate = lambda: pytest.fail("Review must not regenerate the saved proposal")
    app.next_image()
    assert shown == [candidate["image"].tobytes()]
    assert app.candidate_seed == candidate["metadata"]["seed"]
    assert app.flare_path == flares[0].resolve()
    assert not app.output.exists()


@pytest.mark.parametrize("changed", ["seed", "strength", "source", "asset", "overrides"])
def test_batch_refuses_changed_generation_config(tmp_path, changed):
    sources, flares = batch_fixture(tmp_path)
    output = tmp_path / "pending"
    generate_candidates(sources, flares, output, limit=1)
    args = {}
    if changed == "seed":
        args["seed"] = 93
    elif changed == "strength":
        args["strength"] = 2.0
    elif changed == "source":
        write_image(sources[0]["path"], color=(60, 10, 10))
    elif changed == "asset":
        write_image(flares[0], color=(80, 50, 20))
    else:
        args["light_overrides"] = {"city/a": {"normalized_xy": [0.5, 0.5]}}
    with pytest.raises(ValueError, match="different sources, assets, or settings"):
        generate_candidates(sources, flares, output, **args)


def test_changed_synthesis_algorithm_cannot_silently_resume_old_candidates(tmp_path):
    sources, flares = batch_fixture(tmp_path)
    output = tmp_path / "pending"
    generate_candidates(sources, flares, output, limit=1)
    config_path = output / "batch_config.json"
    config = json.loads(config_path.read_text())
    config["synthesis_version"] = "old-single-radius"
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="different sources, assets, or settings"):
        generate_candidates(sources, flares, output)


def test_two_workers_produce_same_pixels_as_serial_generation(tmp_path):
    sources, flares = batch_fixture(tmp_path)
    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    generate_candidates(sources, flares, serial, workers=1)
    generate_candidates(sources, flares, parallel, workers=2)
    for record in sources:
        for name in ("input", "reference", "flare"):
            relative = Path(name) / f"{record['key']}.png"
            assert sha256(serial / relative) == sha256(parallel / relative)


def test_pending_output_hashes_are_verified_before_review_or_resume(tmp_path):
    sources, flares = batch_fixture(tmp_path)
    output = tmp_path / "pending"
    generate_candidates(sources, flares, output, limit=1)
    write_image(output / "input/city/a.png", color=(200, 0, 0))
    with pytest.raises(ValueError, match="hash mismatch"):
        load_saved_candidate(output, sources[0])
    with pytest.raises(ValueError, match="hash mismatch"):
        generate_candidates(sources, flares, output)


def test_light_override_changes_location_and_color_without_approving(tmp_path):
    sources, flares = batch_fixture(tmp_path)
    output = tmp_path / "pending"
    overrides = {"city/a": {"normalized_xy": [0.25, 0.75], "rgb": [255, 128, 64]}}
    generate_candidates(sources, flares, output, limit=1, light_overrides=overrides)
    metadata = json.loads((output / "metadata/city/a.json").read_text())
    synthesis = metadata["synthesis"]
    assert synthesis["light_xy"] == [16, 47]
    assert synthesis["light_rgb"] == pytest.approx([1, 128/255, 64/255])
    assert synthesis["light_selection"] == "manual_override"
    assert synthesis["light_color_selection"] == "manual_rgb"
    assert metadata["approved"] is False


@pytest.mark.parametrize("override", [
    {"missing": {"normalized_xy": [0.5, 0.5]}},
    {"city/a": {"normalized_xy": [1.5, 0.5]}},
    {"city/a": {"normalized_xy": [0.5, 0.5], "rgb": [0, 0, 0]}},
    {"city/a": {"normalized_xy": [0.5, float("nan")]}},
])
def test_invalid_light_overrides_rejected_before_writing(tmp_path, override):
    sources, flares = batch_fixture(tmp_path)
    output = tmp_path / "pending"
    with pytest.raises(ValueError):
        generate_candidates(sources, flares, output, light_overrides=override)
    assert not output.exists()
