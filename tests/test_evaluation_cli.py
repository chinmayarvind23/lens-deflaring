"""Saved-image evaluation integration checks without model downloads."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from lucid_controlnet import evaluation


ROOT = Path(__file__).resolve().parents[1]


def write_image(path, pixels=80, shape=(32, 32, 3)):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.full(shape, pixels, dtype=np.uint8) if np.isscalar(pixels) else np.asarray(pixels, dtype=np.uint8)
    Image.fromarray(array).save(path)
    return path


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def arguments(gt, prediction, output, *extra, no_lpips=True):
    values = ["--ground_truth", str(gt), "--generated", str(prediction), "--output_dir", str(output)]
    if no_lpips:
        values.append("--no_lpips")
    values.extend(str(value) for value in extra)
    return evaluation.build_parser().parse_args(values)


def read_json(path):
    def nonstandard_constant(value):
        pytest.fail(f"Invalid JSON numeric constant {value}: {path}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=nonstandard_constant)


def image_row(output, index=0):
    return read_json(Path(output) / "per_image.json")["images"][index]


def file_pair(tmp_path, reference=80, prediction=80):
    return (write_image(tmp_path / "truth.png", reference),
            write_image(tmp_path / "restored.png", prediction), tmp_path / "report")


def annotations(tmp_path, *, signs=None, predicted=None, key="restored"):
    signs = signs if signs is not None else [
        {"id": "speed", "bbox": [2, 3, 24, 25], "text": "SPEED LIMIT 35", "kind": "speed_limit"}]
    predicted = predicted if predicted is not None else {"speed": "SPEED LIMIT 50"}
    truth = write_json(tmp_path / "annotations.json", {"schema_version": 1, "images": {key: signs}})
    output = write_json(tmp_path / "predicted-text.json", {"schema_version": 1, "images": {key: predicted}})
    return truth, output


def test_file_pair_different_names_writes_complete_json_csv_and_preserves_sources(tmp_path):
    gt, prediction, output = file_pair(tmp_path)
    before = {path: digest(path) for path in (gt, prediction)}
    summary = evaluation.run_evaluation(arguments(gt, prediction, output))
    assert summary["image_count"] == 1
    assert math.isinf(summary["metrics"]["psnr"]["mean"])
    assert {path: digest(path) for path in before} == before

    row = image_row(output)
    assert row["key"] == "restored"
    assert row["metrics"]["psnr"] == "Infinity"
    assert row["metrics"]["ssim"] == pytest.approx(1)
    assert row["metrics"]["lpips_vgg"] is None
    assert "disabled" in row["unavailable"]["lpips_vgg"]
    assert row["metrics"]["psnr_flare"] is None
    assert row["residual_diagnostics"] is None
    assert row["sign_text_pass"] is None
    assert row["sign_text_failure_flag"] is None
    assert row["files"]["generated"]["sha256"] == before[prediction]
    assert row["files"]["ground_truth"]["sha256"] == before[gt]

    protocol = read_json(output / "protocol.json")
    assert protocol["spatial_resize"] == "none"
    assert protocol["pixel_range"] == [0, 1]
    assert protocol["color_space"] == "srgb"
    assert protocol["models"] == {}
    assert "not physical proof" in protocol["residual"]
    assert read_json(output / "completion.json") == {"status": "complete", "image_count": 1}
    assert read_json(output / "summary.json")["metrics"]["psnr"]["mean"] == "Infinity"
    assert not (output / "failure.json").exists()
    assert not list(output.glob("*.partial"))
    with (output / "scores.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["key"] == "restored" and rows[0]["psnr"] == "Infinity"
    assert rows[0]["lpips_vgg"] == ""


def test_real_script_entrypoint_runs_without_lpips_or_optional_models(tmp_path):
    gt, prediction, output = file_pair(tmp_path, prediction=90)
    process = subprocess.run([sys.executable, str(ROOT / "evaluate_restoration.py"),
                              "--gt", str(gt), "--prediction", str(prediction),
                              "--no_lpips", "--output_dir", str(output)],
                             cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert process.returncode == 0, process.stderr
    assert "Reports saved to" in process.stdout
    assert read_json(output / "completion.json")["image_count"] == 1


def test_folder_matching_preserves_nested_keys_and_allows_different_extensions(tmp_path):
    gt, prediction = tmp_path / "gt", tmp_path / "generated"
    write_image(gt / "road/a.png")
    write_image(gt / "b.png")
    write_image(prediction / "road/a.bmp")
    write_image(prediction / "b.bmp")
    output = tmp_path / "report"
    evaluation.run_evaluation(arguments(gt, prediction, output))
    assert [row["key"] for row in read_json(output / "per_image.json")["images"]] == ["b", "road/a"]
    assert read_json(output / "summary.json")["image_count"] == 2


@pytest.mark.parametrize("extra_side", ["gt", "generated"])
def test_folder_key_mismatch_fails_before_writing_reports(tmp_path, extra_side):
    gt, prediction = tmp_path / "gt", tmp_path / "generated"
    write_image(gt / "a.png")
    write_image(prediction / "a.png")
    write_image(tmp_path / extra_side / "extra.png")
    output = tmp_path / "report"
    with pytest.raises(ValueError, match="Unmatched"):
        evaluation.run_evaluation(arguments(gt, prediction, output))
    assert not output.exists()


def test_ambiguous_duplicate_stems_are_rejected(tmp_path):
    gt, prediction = tmp_path / "gt", tmp_path / "generated"
    write_image(gt / "a.png")
    write_image(prediction / "a.png")
    write_image(prediction / "a.bmp")
    with pytest.raises(ValueError, match="Ambiguous"):
        evaluation.run_evaluation(arguments(gt, prediction, tmp_path / "report"))


def test_unaligned_pair_fails_with_failure_marker_and_never_resizes(tmp_path):
    gt, prediction, output = file_pair(tmp_path)
    write_image(prediction, shape=(31, 32, 3))
    before = {path: digest(path) for path in (gt, prediction)}
    with pytest.raises(ValueError, match="Unaligned.*no automatic resizing"):
        evaluation.run_evaluation(arguments(gt, prediction, output))
    failure = read_json(output / "failure.json")
    assert failure["status"] == "failed" and failure["completed_images"] == 0
    assert not (output / "completion.json").exists()
    assert not (output / "summary.json").exists()
    assert {path: digest(path) for path in before} == before


def test_partial_run_failure_records_completed_image_count(tmp_path):
    gt, prediction = tmp_path / "gt", tmp_path / "generated"
    for key in ("a", "b"):
        write_image(gt / f"{key}.png")
        write_image(prediction / f"{key}.png", shape=(32, 32, 3) if key == "a" else (20, 32, 3))
    output = tmp_path / "report"
    with pytest.raises(ValueError, match="Unaligned"):
        evaluation.run_evaluation(arguments(gt, prediction, output))
    assert read_json(output / "failure.json")["completed_images"] == 1
    assert not (output / "completion.json").exists()


def test_fixed_region_psnr_uses_only_selected_rgb_samples_and_reports_coverage(tmp_path):
    truth = np.zeros((32, 32, 3), dtype=np.uint8)
    restored = truth.copy()
    restored[4, 4, 0] = 255
    gt, prediction, output = file_pair(tmp_path, truth, restored)
    flare = np.zeros((32, 32), dtype=np.uint8)
    flare[4, 4] = 255
    sign = np.zeros_like(flare)
    sign[4:6, 4:6] = 255
    flare_path = write_image(tmp_path / "flare.png", flare)
    sign_path = write_image(tmp_path / "sign.png", sign)
    evaluation.run_evaluation(arguments(gt, prediction, output,
        "--flare_mask", flare_path, "--sign_mask", sign_path))
    row = image_row(output)
    assert row["metrics"]["psnr_flare"] == pytest.approx(10 * math.log10(3))
    assert row["metrics"]["psnr_sign"] == pytest.approx(10 * math.log10(12))
    assert row["metrics"]["psnr"] == pytest.approx(10 * math.log10(32 * 32 * 3))
    assert row["metrics"]["psnr_background"] == "Infinity"
    assert row["sign_flare_coverage"]["sign_coverage_fraction"] == 0.25
    assert row["files"]["flare_mask"]["selected_pixels"] == 1


def test_empty_flare_mask_is_unavailable_not_perfect_psnr(tmp_path):
    gt, prediction, output = file_pair(tmp_path, prediction=90)
    flare = write_image(tmp_path / "flare.png", np.zeros((32, 32), dtype=np.uint8))
    sign = write_image(tmp_path / "sign.png", np.full((32, 32), 255, dtype=np.uint8))
    evaluation.run_evaluation(arguments(gt, prediction, output, "--flare_mask", flare, "--sign_mask", sign))
    row = image_row(output)
    assert row["metrics"]["psnr_flare"] is None
    assert "empty support" in row["unavailable"]["psnr_flare"]
    assert row["metrics"]["psnr_background"] == row["metrics"]["psnr"]
    assert row["sign_flare_coverage"]["sign_coverage_fraction"] == 0
    summary = read_json(output / "summary.json")
    assert summary["metrics"]["psnr_flare"]["evaluated_images"] == 0
    assert summary["metrics"]["psnr_flare"]["missing_images"] == 1


def test_empty_sign_mask_reports_unavailable_coverage_without_aborting(tmp_path):
    gt, prediction, output = file_pair(tmp_path)
    flare = write_image(tmp_path / "flare.png", np.full((32, 32), 255, dtype=np.uint8))
    sign = write_image(tmp_path / "sign.png", np.zeros((32, 32), dtype=np.uint8))
    evaluation.run_evaluation(arguments(gt, prediction, output, "--flare_mask", flare, "--sign_mask", sign))
    row = image_row(output)
    assert row["metrics"]["psnr_sign"] is None
    assert row["sign_flare_coverage"] is None
    assert "sign_flare_coverage" in row["unavailable"]
    assert (output / "completion.json").exists()


def test_soft_mask_needs_explicit_threshold(tmp_path):
    gt, prediction, output = file_pair(tmp_path)
    soft = write_image(tmp_path / "soft.png", np.full((32, 32), 127, dtype=np.uint8))
    with pytest.raises(ValueError, match="not binary"):
        evaluation.run_evaluation(arguments(gt, prediction, output, "--flare_mask", soft))
    accepted = tmp_path / "thresholded"
    evaluation.run_evaluation(arguments(gt, prediction, accepted, "--flare_mask", soft, "--mask_threshold", 0.4))
    assert image_row(accepted)["files"]["flare_mask"]["selected_pixels"] == 32 * 32
    assert image_row(accepted)["files"]["flare_mask"]["threshold"] == 0.4


@pytest.mark.parametrize("mode", ["P", "RGB"])
def test_transparent_palette_and_rgb_masks_are_rejected(tmp_path, mode):
    gt, prediction, output = file_pair(tmp_path)
    mask_path = tmp_path / "transparent-mask.png"
    mask = Image.new(mode, (32, 32), color=0 if mode == "P" else (0, 0, 0))
    if mode == "P":
        mask.putpalette([0, 0, 0, 255, 255, 255] + [0] * (256 * 3 - 6))
    mask.save(mask_path, transparency=0 if mode == "P" else (0, 0, 0))
    with pytest.raises(ValueError, match="Transparent masks"):
        evaluation.run_evaluation(arguments(gt, prediction, output, "--flare_mask", mask_path))
    assert read_json(output / "failure.json")["status"] == "failed"
    assert not (output / "completion.json").exists()


def test_changed_speed_limit_flags_failed_sign_even_with_perfect_image_scores(tmp_path):
    gt, prediction, output = file_pair(tmp_path)
    truth, text = annotations(tmp_path)
    evaluation.run_evaluation(arguments(gt, prediction, output, "--annotations", truth, "--predicted_transcripts", text))
    row = image_row(output)
    assert row["metrics"]["psnr"] == "Infinity"
    assert row["metrics"]["ssim"] == pytest.approx(1)
    assert row["sign_text_pass"] is False
    assert row["sign_text_failure_flag"] is True
    result = row["signs"][0]
    assert result["reference_text"] == "SPEED LIMIT 35"
    assert result["prediction_text"] == "SPEED LIMIT 50"
    assert result["scores"]["edits"] == 2
    assert result["scores"]["cer"] == pytest.approx(2 / len("SPEED LIMIT 35"))
    assert result["speed_limit_failure"] and result["digit_change"] and result["text_failure"]
    summary = read_json(output / "summary.json")
    assert summary["sign_text"]["exact_match_accuracy"] == 0
    assert summary["sign_text"]["speed_limit_failures"] == 1
    assert summary["sign_text"]["images_with_text_failure"] == 1
    assert summary["success_probability"] is None


def test_changed_speed_limit_units_fail_even_when_digits_stay_the_same(tmp_path):
    gt, prediction, output = file_pair(tmp_path)
    signs = [{"id": "speed", "bbox": [2, 3, 24, 25], "text": "SPEED LIMIT 35 MPH", "kind": "speed_limit"}]
    truth, text = annotations(tmp_path, signs=signs, predicted={"speed": "SPEED LIMIT 35 KM/H"})
    evaluation.run_evaluation(arguments(gt, prediction, output, "--annotations", truth, "--predicted_transcripts", text))
    result = image_row(output)["signs"][0]
    assert result["digit_change"] is False
    assert result["text_failure"] is True
    assert result["speed_limit_failure"] is True
    assert read_json(output / "summary.json")["sign_text"]["speed_limit_failures"] == 1


def test_missing_predicted_text_stays_unknown_instead_of_passing(tmp_path):
    gt, prediction, output = file_pair(tmp_path)
    truth, _ = annotations(tmp_path)
    evaluation.run_evaluation(arguments(gt, prediction, output, "--annotations", truth))
    row = image_row(output)
    assert row["sign_text_pass"] is None and row["sign_text_failure_flag"] is None
    assert row["signs"][0]["scores"] is None
    assert row["signs"][0]["text_failure"] is None
    assert "unavailable_reason" in row["signs"][0]
    summary = read_json(output / "summary.json")["sign_text"]
    assert summary["evaluated_signs"] == 0 and summary["missing_signs"] == 1
    assert summary["exact_match_accuracy"] is None


def test_ocr_receives_only_the_generated_sign_crop_and_uses_verified_reference(tmp_path, monkeypatch):
    from lucid_controlnet import evaluation_backends

    gt, prediction, output = file_pair(tmp_path, reference=64, prediction=128)
    truth, _ = annotations(tmp_path)
    calls = []

    def recognize(crop, language, config):
        calls.append((crop.copy(), language, config))
        return "SPEED LIMIT 35"

    monkeypatch.setattr(evaluation_backends, "ocr_text", recognize)
    monkeypatch.setattr(evaluation_backends, "ocr_provenance", lambda **kwargs: {"engine": "test-double", **kwargs})
    evaluation.run_evaluation(arguments(gt, prediction, output, "--annotations", truth, "--ocr", "tesseract"))
    assert len(calls) == 1
    crop, language, config = calls[0]
    assert crop.shape == (22, 22, 3)
    assert np.allclose(crop, 128 / 255)  # Do not OCR the target and silently use that as truth.
    assert language == "eng" and config == "--psm 6"
    row = image_row(output)
    assert row["sign_text_pass"] is True
    assert row["signs"][0]["text_source"] == "tesseract_prediction_crop"
    assert row["signs"][0]["reference_text"] == "SPEED LIMIT 35"
    assert read_json(output / "protocol.json")["ocr"]["engine"] == "test-double"


@pytest.mark.parametrize("prediction_map", [
    {}, {"extra": "35"}, {"speed": "35", "extra": "50"}, {"speed": 35},
])
def test_predicted_transcript_ids_and_string_type_are_strict(tmp_path, prediction_map):
    gt, prediction, output = file_pair(tmp_path)
    truth, text = annotations(tmp_path, predicted=prediction_map)
    with pytest.raises(ValueError, match="IDs|strings"):
        evaluation.run_evaluation(arguments(gt, prediction, output, "--annotations", truth, "--predicted_transcripts", text))
    assert not output.exists()


def test_unknown_annotated_image_key_is_rejected(tmp_path):
    gt, prediction, output = file_pair(tmp_path)
    truth, text = annotations(tmp_path, key="not_this_image")
    with pytest.raises(ValueError, match="unknown image keys"):
        evaluation.run_evaluation(arguments(gt, prediction, output, "--annotations", truth, "--predicted_transcripts", text))


def test_duplicate_json_sign_ids_are_rejected_before_last_value_wins(tmp_path):
    gt, prediction, output = file_pair(tmp_path)
    truth, text = annotations(tmp_path)
    text.write_text('{"schema_version":1,"images":{"restored":{"speed":"35","speed":"50"}}}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        evaluation.run_evaluation(arguments(gt, prediction, output, "--annotations", truth, "--predicted_transcripts", text))


def test_corpus_cer_is_character_weighted_and_bbox_coverage_is_explicit(tmp_path):
    gt, prediction, output = file_pair(tmp_path)
    signs = [{"id": "short", "bbox": [0, 0, 4, 4], "text": "A"},
             {"id": "long", "bbox": [10, 10, 24, 24], "text": "ABCDEFGHIJKLMNOPQRS"}]
    truth, text = annotations(tmp_path, signs=signs,
                              predicted={"short": "B", "long": "ABCDEFGHIJKLMNOPQRS"})
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[:2, :4] = 255
    flare = write_image(tmp_path / "flare.png", mask)
    evaluation.run_evaluation(arguments(gt, prediction, output, "--annotations", truth,
        "--predicted_transcripts", text, "--flare_mask", flare))
    summary = read_json(output / "summary.json")
    assert summary["sign_text"]["corpus_cer"] == pytest.approx(1 / 20)
    assert summary["sign_text"]["exact_match_accuracy"] == 0.5
    row = image_row(output)
    assert row["signs"][0]["coverage_region"] == "bounding_box"
    assert row["signs"][0]["flare_coverage"]["sign_coverage_fraction"] == 0.5
    assert row["signs"][1]["flare_coverage"]["sign_coverage_fraction"] == 0


def test_empty_bbox_sign_mask_intersection_is_unavailable_not_fatal(tmp_path):
    gt, prediction, output = file_pair(tmp_path)
    truth, text = annotations(tmp_path)
    sign = np.zeros((32, 32), dtype=np.uint8)
    sign[28:, 28:] = 255  # A valid global mask but no overlap with this annotated box.
    sign_path = write_image(tmp_path / "sign.png", sign)
    flare = write_image(tmp_path / "flare.png", np.full((32, 32), 255, dtype=np.uint8))
    evaluation.run_evaluation(arguments(gt, prediction, output, "--annotations", truth,
        "--predicted_transcripts", text, "--flare_mask", flare, "--sign_mask", sign_path))
    row = image_row(output)
    assert row["signs"][0]["flare_coverage"] is None
    assert row["sign_text_failure_flag"] is True
    assert (output / "completion.json").exists()


def test_original_input_saves_clipped_flare_and_signed_difference_without_source_mutation(tmp_path):
    gt, prediction, output = file_pair(tmp_path, reference=80, prediction=100)
    original_pixels = np.full((32, 32, 3), 120, dtype=np.uint8)
    original_pixels[0, 0] = 80
    original = write_image(tmp_path / "original.png", original_pixels)
    before = {path: digest(path) for path in (gt, prediction, original)}
    evaluation.run_evaluation(arguments(gt, prediction, output, "--input", original, "--save_flare_layers"))
    row = image_row(output)
    assert row["residual_diagnostics"]["brightened_pixel_fraction"] == pytest.approx(1 / (32 * 32))
    signed = np.load(output / row["derived_files"]["signed_residual"], allow_pickle=False)
    assert signed.dtype == np.float32 and signed.shape == (32, 32, 3)
    assert signed[0, 0, 0] == pytest.approx(-20 / 255)
    assert signed[2, 2, 0] == pytest.approx(20 / 255)
    with Image.open(output / row["derived_files"]["predicted_flare"]) as saved:
        layer = np.asarray(saved)
    assert (layer[0, 0] == 0).all() and (layer[2, 2] == 20).all()
    assert {path: digest(path) for path in before} == before


def test_ensemble_sample_standard_deviation_includes_main_prediction_and_saves_map(tmp_path):
    gt, prediction, output = file_pair(tmp_path, reference=128, prediction=64)
    second = write_image(tmp_path / "second.png", 128)
    third = write_image(tmp_path / "third.png", 192)
    sign = write_image(tmp_path / "sign.png", np.full((32, 32), 255, dtype=np.uint8))
    evaluation.run_evaluation(arguments(gt, prediction, output, "--ensemble", second, third,
        "--save_uncertainty_maps", "--sign_mask", sign))
    dispersion = image_row(output)["prediction_dispersion"]
    assert dispersion["members_including_main"] == 3 and dispersion["variance_ddof"] == 1
    assert dispersion["mean_channel_std"] == pytest.approx(64 / 255, abs=1e-7)
    assert dispersion["sign_mean_channel_std"] == pytest.approx(64 / 255, abs=1e-7)
    assert "not a calibrated" in dispersion["interpretation"]
    saved = np.load(output / "prediction_std/restored.npy", allow_pickle=False)
    assert saved.shape == (32, 32, 3) and saved.dtype == np.float32
    assert np.allclose(saved, 64 / 255, atol=1e-7)


@pytest.mark.parametrize("alias_kind", ["main", "repeated_extra", "relative_alias"])
def test_duplicate_ensemble_file_arguments_fail_before_reports(tmp_path, alias_kind):
    gt, prediction, output = file_pair(tmp_path)
    other = write_image(tmp_path / "another-prediction.png", 90)
    if alias_kind == "main":
        members = [prediction]
    elif alias_kind == "repeated_extra":
        members = [other, other]
    else:
        intermediate = tmp_path / "intermediate"
        intermediate.mkdir()
        members = [other, intermediate / ".." / other.name]
    with pytest.raises(ValueError, match="Ensemble predictions must be distinct files"):
        evaluation.run_evaluation(arguments(gt, prediction, output, "--ensemble", *members))
    assert not output.exists()


def test_hard_link_to_main_prediction_is_rejected_as_an_ensemble_alias(tmp_path):
    gt, prediction, output = file_pair(tmp_path)
    alias = tmp_path / "prediction-hard-link.png"
    try:
        os.link(prediction, alias)
    except OSError as error:
        pytest.skip(f"This filesystem cannot create a hard link: {error}")
    assert alias.resolve() != prediction.resolve()
    assert alias.samefile(prediction)
    with pytest.raises(ValueError, match="Ensemble predictions must be distinct files"):
        evaluation.run_evaluation(arguments(gt, prediction, output, "--ensemble", alias))
    assert not output.exists()


@pytest.mark.parametrize("reuse_main", [True, False])
def test_duplicate_ensemble_directory_members_are_checked_per_image(tmp_path, reuse_main):
    gt, prediction, other = tmp_path / "gt", tmp_path / "generated", tmp_path / "other"
    for key in ("a", "nested/b"):
        write_image(gt / f"{key}.png")
        write_image(prediction / f"{key}.png")
        write_image(other / f"{key}.png", 90)
    members = [prediction] if reuse_main else [other, other]
    output = tmp_path / "report"
    with pytest.raises(ValueError, match="Ensemble predictions must be distinct files"):
        evaluation.run_evaluation(arguments(gt, prediction, output, "--ensemble", *members))
    assert not output.exists()


def test_distinct_ensemble_files_with_identical_pixels_are_allowed(tmp_path):
    gt, prediction, output = file_pair(tmp_path)
    second = write_image(tmp_path / "second-run.png", 80)
    third = write_image(tmp_path / "third-run.png", 80)
    assert digest(prediction) == digest(second) == digest(third)
    assert not prediction.samefile(second) and not second.samefile(third)
    evaluation.run_evaluation(arguments(gt, prediction, output, "--ensemble", second, third))
    dispersion = image_row(output)["prediction_dispersion"]
    assert dispersion["members_including_main"] == 3
    assert dispersion["mean_channel_std"] == 0
    assert read_json(output / "summary.json")["success_probability"] is None


def test_existing_report_is_never_overwritten(tmp_path):
    gt, prediction, output = file_pair(tmp_path)
    args = arguments(gt, prediction, output)
    evaluation.run_evaluation(args)
    before = {path: digest(path) for path in output.rglob("*") if path.is_file()}
    with pytest.raises(ValueError, match="new or empty"):
        evaluation.run_evaluation(args)
    assert {path: digest(path) for path in before} == before


def test_report_directory_cannot_be_inside_an_input_tree(tmp_path):
    gt, prediction = tmp_path / "gt", tmp_path / "prediction"
    write_image(gt / "a.png")
    write_image(prediction / "a.png")
    output = prediction / "report"
    with pytest.raises(ValueError, match="outside image/mask input"):
        evaluation.run_evaluation(arguments(gt, prediction, output))
    assert not output.exists()


def test_requested_lpips_and_nr_models_receive_decoded_pairs_and_report_directions(tmp_path):
    gt, prediction, output = file_pair(tmp_path, reference=64, prediction=128)
    seen = {}

    class FakeModels:
        def __init__(self, **kwargs):
            seen["options"] = kwargs

        def score(self, generated, ground_truth=None):
            seen["generated"] = generated.copy()
            seen["reference"] = ground_truth.copy()
            return {"lpips_vgg": 0.2, "musiq": 70.0, "niqe": 3.0, "brisque": 18.0}

        def provenance(self):
            return {"backend": "test-double", "loaded": "generated" in seen}

    args = arguments(gt, prediction, output, "--nr_metrics", "musiq", "niqe", "brisque", no_lpips=False)
    evaluation.run_evaluation(args, model_factory=FakeModels)
    assert seen["options"] == {"device": "cpu", "lpips": True, "nr_metrics": ("musiq", "niqe", "brisque")}
    assert seen["generated"].shape == (32, 32, 3)
    assert np.allclose(seen["generated"], 128 / 255)
    assert np.allclose(seen["reference"], 64 / 255)
    assert image_row(output)["metrics"]["lpips_vgg"] == 0.2
    summary = read_json(output / "summary.json")["metrics"]
    assert summary["musiq"]["direction"] == "higher"
    assert summary["niqe"]["direction"] == summary["brisque"]["direction"] == "lower"
    assert read_json(output / "protocol.json")["models"]["loaded"] is True
