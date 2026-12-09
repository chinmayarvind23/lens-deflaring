import math

import numpy as np
import pytest

from lucid_controlnet.evaluation_metrics import (
    flare_coverage, mse, psnr, residual_diagnostics, ssim, text_scores,
)


def image(value=0.0, shape=(17, 19, 3)):
    return np.full(shape, value, dtype=np.float64)


def test_psnr_identity_and_known_constant_error():
    assert math.isinf(psnr(image(), image()))
    assert psnr(image(), image(0.1)) == pytest.approx(20)
    assert mse(image(), image(0.1)) == pytest.approx(0.01)
    assert psnr(image(), image(1)) == 0


def test_psnr_mask_normalizes_selected_pixels_and_all_rgb_channels():
    reference, prediction = image(), image()
    prediction[3, 4, 0] = 1
    region = np.zeros(reference.shape[:2], dtype=bool)
    region[3, 4] = True
    assert mse(reference, prediction, region) == pytest.approx(1 / 3)
    assert psnr(reference, prediction, region) == pytest.approx(10 * math.log10(3))
    assert mse(reference, prediction) == pytest.approx(1 / (17 * 19 * 3))
    assert psnr(reference, prediction, np.ones_like(region)) == psnr(reference, prediction)
    region[3, 4], region[4, 4] = False, True
    assert math.isinf(psnr(reference, prediction, region))


@pytest.mark.parametrize("bad", [
    np.zeros((10, 10)), np.zeros((10, 10, 1)), np.zeros((0, 10, 3)),
    image(float("nan")), image(float("inf")), image(-0.01), image(1.01),
    np.full((17, 19, 3), "0"), np.zeros((17, 19, 3), dtype=complex),
])
def test_invalid_images_are_rejected(bad):
    with pytest.raises(ValueError):
        psnr(bad, image())


def test_pair_dimension_mismatch_is_rejected():
    with pytest.raises(ValueError, match="identical aligned dimensions"):
        mse(image(), image(shape=(19, 17, 3)))


@pytest.mark.parametrize("bad", [
    np.zeros((17, 19)), np.full((17, 19), 0.5), np.full((17, 19), 255),
    np.ones((17, 19, 1)), np.ones((19, 17)), np.full((17, 19), np.nan),
])
def test_empty_soft_or_misaligned_psnr_masks_are_rejected(bad):
    with pytest.raises(ValueError):
        psnr(image(), image(), bad)


def test_ssim_identity_and_analytic_constant_images():
    random = np.random.default_rng(42).random((29, 31, 3))
    assert ssim(random, random) == pytest.approx(1, abs=1e-12)
    assert ssim(image(0.2), image(0.4)) == pytest.approx((2 * 0.2 * 0.4 + 0.01**2) / (0.2**2 + 0.4**2 + 0.01**2))
    assert ssim(image(), image(1)) == pytest.approx(0.01**2 / (1 + 0.01**2))


def test_ssim_matches_independent_two_dimensional_opencv_reference():
    import cv2

    first = np.random.default_rng(17).random((23, 27, 3))
    second = np.clip(first * 0.7 + np.random.default_rng(4).random(first.shape) * 0.3, 0, 1)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = kernel @ kernel.T
    scores = []
    for channel in range(3):
        x, y = first[..., channel], second[..., channel]
        smooth = lambda value: cv2.filter2D(value, -1, window)[5:-5, 5:-5]
        mx, my = smooth(x), smooth(y)
        vx, vy, cxy = smooth(x*x) - mx*mx, smooth(y*y) - my*my, smooth(x*y) - mx*my
        scores.append(np.mean(((2*mx*my + 0.01**2) * (2*cxy + 0.03**2)) /
                              ((mx*mx + my*my + 0.01**2) * (vx + vy + 0.03**2))))
    assert ssim(first, second) == pytest.approx(np.mean(scores), abs=1e-12)


def test_ssim_preserves_rgb_and_requires_declared_window_size():
    first, second = image(0.5), image(0.5)
    second[..., 0] = 0
    expected = (0.01**2 / (0.5**2 + 0.01**2) + 2) / 3
    assert ssim(first, second) == pytest.approx(expected)
    assert ssim(image(shape=(11, 11, 3)), image(shape=(11, 11, 3))) == pytest.approx(1)
    with pytest.raises(ValueError, match="at least 11"):
        ssim(image(shape=(10, 20, 3)), image(shape=(10, 20, 3)))


def test_changed_speed_limit_fails_text_and_digit_matching():
    scores = text_scores("SPEED LIMIT 35", "SPEED LIMIT 85")
    assert scores["edits"] == 1
    assert scores["reference_chars"] == len("SPEED LIMIT 35")
    assert scores["cer"] == pytest.approx(1 / len("SPEED LIMIT 35"))
    assert not scores["exact_match"]
    assert not scores["digit_sequence_match"]


def test_text_digit_comparison_preserves_zeros_groups_and_order():
    for first, second in [("05", "5"), ("1 23", "12 3"), ("20 50", "50 20")]:
        assert not text_scores(first, second)["digit_sequence_match"]
    assert text_scores("35 MPH", "35 KM/H")["digit_sequence_match"]
    assert not text_scores("35 MPH", "35 KM/H")["exact_match"]
    assert not text_scores("STOP", "STOP 10")["digit_sequence_match"]


def test_text_symbols_unicode_normalization_and_empty_reference_are_explicit():
    assert text_scores("左←", "左→")["cer"] == 0.5
    assert not text_scores("  SPEED\n３５ ", "speed 35")["exact_match"]
    normalized = text_scores("  SPEED\n３５ ", "speed 35", normalization="normalized")
    assert normalized["exact_match"] and normalized["digit_sequence_match"]
    assert text_scores("", "")["cer"] == 0
    assert text_scores("", "35")["cer"] is None
    assert text_scores("A", "AAAA")["cer"] == 3
    assert text_scores("abc", "")["edits"] == 3
    with pytest.raises(ValueError, match="strings"):
        text_scores(35, "35")
    with pytest.raises(ValueError, match="normalization"):
        text_scores("35", "35", "guess")


def test_residual_distinguishes_signed_brightening_from_nonnegative_flare():
    original, prediction = image(0.2), image(0.4)
    report = residual_diagnostics(original, prediction)
    assert report["signed_mean"] == pytest.approx(-0.2)
    assert report["brightened_pixel_fraction"] == 1
    assert report["brightening_mean"] == pytest.approx(0.2)
    assert report["brightening_max"] == pytest.approx(0.2)
    assert report["brightened_pixel_fraction_above_threshold"] == 1
    assert report["predicted_flare_mean"] == 0
    assert report["predicted_flare_pixel_fraction"] == 0
    assert report["flare_laplacian_variance"] == 0


def test_sharp_removed_edges_have_more_laplacian_energy_than_constant_layer():
    prediction = image(0.2)
    smooth = image(0.4)
    edged = image(0.2)
    edged[:, 9:, :] = 0.4
    flat = residual_diagnostics(smooth, prediction)
    edge = residual_diagnostics(edged, prediction)
    assert flat["flare_laplacian_variance"] == pytest.approx(0, abs=1e-30)
    assert edge["flare_laplacian_variance"] > flat["flare_laplacian_variance"]
    assert edge["flare_laplacian_mean_square"] > 0


def test_residual_brightening_threshold_does_not_treat_one_code_value_as_large_change():
    original = image(0.2).astype(np.float32)
    prediction = original.copy()
    prediction[2, 2] += np.float32(1 / 255)
    prediction[3, 3] += np.float32(2 / 255)
    report = residual_diagnostics(original, prediction)
    assert report["brightened_pixel_fraction"] == pytest.approx(2 / (17 * 19))
    assert report["brightened_pixel_fraction_above_threshold"] == pytest.approx(1 / (17 * 19))


def test_residual_roi_laplacian_does_not_create_artificial_mask_boundaries():
    sign = np.zeros((17, 19), dtype=bool)
    sign[5:10, 6:11] = True
    report = residual_diagnostics(image(0.4), image(0.2), sign_mask=sign)
    assert report["sign_pixels"] == 25
    assert report["sign_laplacian_pixels"] == 9
    assert report["sign_predicted_flare_mean"] == pytest.approx(0.2)
    assert report["sign_flare_laplacian_variance"] == pytest.approx(0, abs=1e-30)
    sign[:] = False
    sign[5, 5] = True
    single = residual_diagnostics(image(0.4), image(0.2), sign_mask=sign)
    assert single["sign_pixels"] == 1
    assert single["sign_laplacian_pixels"] == 0
    assert single["sign_flare_laplacian_variance"] is None


def test_empty_optional_residual_region_is_undefined_not_perfect():
    report = residual_diagnostics(image(0.4), image(0.2), gt=image(0.1),
                                  flare_mask=np.zeros((17, 19), dtype=bool))
    assert report["flare_region_pixels"] == 0
    assert report["flare_region_predicted_flare_mean"] is None
    assert report["flare_region_flare_laplacian_variance"] is None
    assert report["flare_region_clipped_flare_reference_mse"] is None


def test_gt_residual_errors_and_identity_are_consistent_with_restoration_error():
    original, truth, prediction = image(0.7), image(0.3), image(0.4)
    report = residual_diagnostics(original, prediction, gt=truth,
                                  sign_mask=np.ones((17, 19), dtype=bool))
    assert report["signed_residual_mse_equals_restoration_mse"] == pytest.approx(mse(truth, prediction))
    assert report["clipped_flare_reference_mse"] == pytest.approx(0.01)
    assert report["sign_clipped_flare_reference_mse"] == pytest.approx(0.01)
    identical = residual_diagnostics(original, truth, gt=truth)
    assert identical["clipped_flare_reference_mse"] == 0
    assert identical["clipped_flare_reference_laplacian_mse"] == 0
    # Exposure mismatch can make both clipped layers zero despite reconstruction error.
    bright = residual_diagnostics(image(0.1), image(0.7), gt=image(0.5))
    assert bright["clipped_flare_reference_mse"] == 0
    assert bright["signed_residual_mse_equals_restoration_mse"] == pytest.approx(0.04)


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), "guess"])
def test_invalid_residual_threshold_is_rejected(threshold):
    with pytest.raises(ValueError, match="brightening_threshold"):
        residual_diagnostics(image(), image(), brightening_threshold=threshold)


def test_tiny_residual_image_is_rejected():
    with pytest.raises(ValueError, match="at least 3"):
        residual_diagnostics(image(shape=(2, 2, 3)), image(shape=(2, 2, 3)))


def test_flare_coverage_reports_geometry_without_readability_threshold():
    sign = np.zeros((4, 4), dtype=bool)
    sign[1:3, 1:3] = True
    flare = np.zeros_like(sign)
    flare[1] = True
    report = flare_coverage(flare, sign)
    assert report == {"sign_pixels": 4, "flare_pixels": 4, "overlap_pixels": 2,
                      "sign_coverage_fraction": 0.5, "entire_sign_covered": False}
    assert flare_coverage(np.ones_like(sign), sign)["entire_sign_covered"]
    assert flare_coverage(np.zeros_like(sign), sign)["sign_coverage_fraction"] == 0
    with pytest.raises(ValueError, match="at least one"):
        flare_coverage(flare, np.zeros_like(sign))
