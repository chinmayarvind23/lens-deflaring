"""Numerical evaluation helpers with explicit image and region conventions.

Images are aligned HWC RGB arrays in [0, 1]. These functions never resize,
register, gamma-linearize, color-correct, or infer a flare mask. PSNR uses peak
value 1. SSIM uses Wang et al.'s local formula with an 11x11 Gaussian window,
sigma 1.5, population moments, a valid five-pixel border, and an RGB mean.
These are this evaluator's declared conventions, not an assertion that an
unspecified paper evaluation protocol has been exactly reproduced.

The residual diagnostics are descriptive heuristics, not calibrated uncertainty
or proof that scene structure was removed. Real flare can have sharp features,
and legitimate exposure restoration can brighten pixels. In particular, the
negative part of input-minus-prediction must be measured BEFORE clipping the
predicted flare layer. Display-RGB subtraction is not a radiance decomposition.
"""

import math
import re
import unicodedata

import numpy as np


def _image(value, name):
    array = np.asarray(value)
    if (array.ndim != 3 or array.shape[2] != 3
            or array.shape[0] < 1 or array.shape[1] < 1):
        raise ValueError(f"{name} must be a nonempty HWC RGB image")
    if (not np.issubdtype(array.dtype, np.number)
            or np.issubdtype(array.dtype, np.complexfloating)):
        raise ValueError(f"{name} must contain real numeric values")
    if not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
        raise ValueError(f"{name} must contain finite RGB values in [0, 1]")
    return array


def _pair(reference, prediction):
    reference, prediction = _image(reference, "reference"), _image(prediction, "prediction")
    if reference.shape != prediction.shape:
        raise ValueError("Reference and prediction must have identical aligned dimensions")
    return reference, prediction


def _mask(value, shape, *, name="mask", allow_empty=True):
    array = np.asarray(value)
    if array.ndim != 2 or array.shape != tuple(shape):
        raise ValueError(f"{name} must have the image's HW dimensions")
    if (array.dtype != np.bool_
            and (not np.issubdtype(array.dtype, np.number)
                 or np.issubdtype(array.dtype, np.complexfloating))):
        raise ValueError(f"{name} must be boolean or binary 0/1")
    if not np.isfinite(array).all() or not np.logical_or(array == 0, array == 1).all():
        raise ValueError(f"{name} must be boolean or binary 0/1; threshold explicitly before evaluation")
    array = array.astype(bool, copy=False)
    if not allow_empty and not array.any():
        raise ValueError(f"{name} must select at least one pixel")
    return array


def mse(reference, prediction, mask=None):
    """Float64 RGB MSE, normalized by selected pixels times three channels."""
    reference, prediction = _pair(reference, prediction)
    region = _mask(mask, reference.shape[:2], allow_empty=False) if mask is not None else None
    pixels = reference.shape[0] * reference.shape[1] if region is None else int(region.sum())
    squared_error = 0.0
    # Work one channel at a time to avoid an extra full-size float64 RGB array.
    for channel in range(3):
        difference = np.subtract(reference[..., channel], prediction[..., channel], dtype=np.float64)
        if region is not None:
            difference = difference[region]
        squared_error += float(np.sum(np.square(difference), dtype=np.float64))
    return squared_error / (3 * pixels)


def psnr(reference, prediction, mask=None):
    """PSNR in dB with peak 1; identical images have positive infinity.

    Passing a supplied flare mask computes region-normalized PSNRflare. An
    empty mask is undefined and raises rather than receiving a perfect score.
    """
    error = mse(reference, prediction, mask)
    return math.inf if error == 0 else -10.0 * math.log10(error)


def _gaussian_valid(channel):
    coordinates = np.arange(-5, 6, dtype=np.float64)
    weights = np.exp(-(coordinates ** 2) / (2 * 1.5 ** 2))
    weights /= weights.sum()
    horizontal = np.lib.stride_tricks.sliding_window_view(channel, 11, axis=1)
    filtered = np.einsum("...k,k->...", horizontal, weights, optimize=False)
    vertical = np.lib.stride_tricks.sliding_window_view(filtered, 11, axis=0)
    return np.einsum("...k,k->...", vertical, weights, optimize=False)


def ssim(reference, prediction):
    """Mean RGB SSIM with Gaussian 11x11/sigma1.5 and population covariance.

    Only windows entirely inside the image are evaluated. Images smaller than
    11 pixels in either dimension are rejected; no smaller window is substituted.
    No extra benchmark crop or luminance conversion is applied.
    """
    reference, prediction = _pair(reference, prediction)
    if min(reference.shape[:2]) < 11:
        raise ValueError("SSIM requires at least 11 pixels in both dimensions")
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    scores = []
    for channel in range(3):
        first = np.asarray(reference[..., channel], dtype=np.float64)
        second = np.asarray(prediction[..., channel], dtype=np.float64)
        mean_first, mean_second = _gaussian_valid(first), _gaussian_valid(second)
        mean_product = mean_first * mean_second
        variance_first = np.maximum(_gaussian_valid(first * first) - mean_first ** 2, 0)
        variance_second = np.maximum(_gaussian_valid(second * second) - mean_second ** 2, 0)
        covariance = _gaussian_valid(first * second) - mean_product
        numerator = (2 * mean_product + c1) * (2 * covariance + c2)
        denominator = (mean_first ** 2 + mean_second ** 2 + c1) * (variance_first + variance_second + c2)
        scores.append(float(np.mean(numerator / denominator, dtype=np.float64)))
    return float(np.mean(scores))


def _normalize_text(value, normalization):
    if not isinstance(value, str):
        raise ValueError("Sign transcripts must be strings so leading zeros are preserved")
    if normalization == "strict":
        return value
    if normalization == "normalized":
        return " ".join(unicodedata.normalize("NFKC", value).casefold().split())
    raise ValueError("Text normalization must be 'strict' or 'normalized'")


def _levenshtein(reference, prediction):
    # Levenshtein is symmetric; put the shorter sequence in the working row.
    if len(reference) < len(prediction):
        reference, prediction = prediction, reference
    previous = list(range(len(prediction) + 1))
    for index, first in enumerate(reference, 1):
        current = [index]
        for offset, second in enumerate(prediction, 1):
            current.append(min(current[-1] + 1, previous[offset] + 1,
                               previous[offset - 1] + (first != second)))
        previous = current
    return previous[-1]


def text_scores(reference, prediction, normalization="strict"):
    """Character error rate and exact matching against a supplied transcript.

    CER is Levenshtein edits/reference Unicode code points and can exceed 1.
    Strict matching preserves case, spaces, punctuation, symbols, and zeros.
    Optional normalization explicitly applies NFKC, casefold, and whitespace
    collapse. With an empty reference, CER is 0 for an empty prediction and
    undefined (None) otherwise; edits are still returned for aggregation.

    Digit groups are compared as ordered STRINGS, so 05 != 5 and ['1','23'] !=
    ['12','3']. Matching digits alone does not establish a correct sign.
    """
    reference = _normalize_text(reference, normalization)
    prediction = _normalize_text(prediction, normalization)
    edits = _levenshtein(reference, prediction)
    reference_digits, prediction_digits = re.findall(r"\d+", reference), re.findall(r"\d+", prediction)
    return {
        "edits": edits,
        "reference_chars": len(reference),
        "prediction_chars": len(prediction),
        "cer": edits / len(reference) if reference else (0.0 if not prediction else None),
        "exact_match": reference == prediction,
        "digit_sequence_match": reference_digits == prediction_digits,
        "reference_digit_groups": len(reference_digits),
        "prediction_digit_groups": len(prediction_digits),
    }


def _luminance(rgb):
    # Display-RGB luma, not linear luminance or a physical radiance estimate.
    return np.einsum("...c,c->...", rgb, np.array([0.299, 0.587, 0.114]), optimize=False)


def _laplacian(luma):
    return (luma[:-2, 1:-1] + luma[2:, 1:-1] + luma[1:-1, :-2]
            + luma[1:-1, 2:] - 4 * luma[1:-1, 1:-1])


def _stencil_centers(region):
    """Centers whose complete four-neighbor Laplacian stencil lies in the ROI."""
    return (region[1:-1, 1:-1] & region[:-2, 1:-1] & region[2:, 1:-1]
            & region[1:-1, :-2] & region[1:-1, 2:])


def _residual_region(signed, laplacian, region, threshold):
    values = signed.reshape(-1, 3) if region is None else signed[region]
    count = len(values)
    centers = None if region is None else _stencil_centers(region)
    derivative = laplacian.ravel() if centers is None else laplacian[centers]
    result = {"pixels": count, "laplacian_pixels": int(derivative.size)}
    if count:
        negative = values < 0
        positive = values > 0
        result.update({
            "signed_mean": float(values.mean()),
            "brightened_pixel_fraction": float(np.any(negative, axis=1).mean()),
            "brightening_mean": float(-values[negative].sum(dtype=np.float64) / values.size),
            "brightening_max": float(max(0.0, -values.min())),
            "brightened_pixel_fraction_above_threshold": float(np.any(values < -(threshold + 1e-7), axis=1).mean()),
            "predicted_flare_mean": float(values[positive].sum(dtype=np.float64) / values.size),
            "predicted_flare_pixel_fraction": float(np.any(positive, axis=1).mean()),
        })
    else:
        for key in ("signed_mean", "brightened_pixel_fraction", "brightening_mean", "brightening_max",
                    "brightened_pixel_fraction_above_threshold", "predicted_flare_mean", "predicted_flare_pixel_fraction"):
            result[key] = None
    result["flare_laplacian_variance"] = float(derivative.var()) if derivative.size else None
    result["flare_laplacian_mean_square"] = float(np.mean(derivative ** 2)) if derivative.size else None
    return result


def residual_diagnostics(input_image, prediction, gt=None, sign_mask=None, flare_mask=None,
                         brightening_threshold=1.0 / 255.0):
    """Raw residual diagnostics; no probability or automatic failure decision.

    Fhat=max(0,input-prediction) is formed per RGB channel. Its display-luma
    four-neighbor Laplacian uses the valid one-pixel interior. Variance and
    mean-square response describe high-frequency content in that clipped layer.
    ROI derivatives require the complete stencil inside the ROI; the layer is
    never zeroed outside a mask, which would create artificial mask edges.

    Brightening is measured separately on the SIGNED RGB difference, both for
    any negative channel and above brightening_threshold (default 1/255, plus
    1e-7 float32 comparison tolerance). The latter is a declared reporting
    threshold, not an established physical or perceptual acceptance threshold.

    With GT, clipped-layer errors and Laplacian differences are reference-based
    diagnostics. Signed-residual MSE is algebraically identical to restoration
    MSE and is explicitly named as such rather than treated as independent
    evidence of flare removal. Alignment/exposure assumptions still apply.
    """
    input_image, prediction = _pair(input_image, prediction)
    if min(input_image.shape[:2]) < 3:
        raise ValueError("Residual Laplacian diagnostics require at least 3 pixels in both dimensions")
    if (not isinstance(brightening_threshold, (int, float, np.number))
            or not np.isfinite(brightening_threshold) or not 0 <= brightening_threshold <= 1):
        raise ValueError("brightening_threshold must be finite and in [0, 1]")
    regions = {}
    for name, value in (("sign", sign_mask), ("flare_region", flare_mask)):
        if value is not None:
            regions[name] = _mask(value, input_image.shape[:2], name=f"{name} mask")
    signed = np.subtract(input_image, prediction, dtype=np.float64)
    predicted_flare = np.maximum(signed, 0)
    laplacian = _laplacian(_luminance(predicted_flare))
    result = _residual_region(signed, laplacian, None, float(brightening_threshold))
    result["brightening_threshold"] = float(brightening_threshold)
    result["brightening_threshold_tolerance"] = 1e-7
    for prefix, region in regions.items():
        result.update({f"{prefix}_{key}": value for key, value in
                       _residual_region(signed, laplacian, region, float(brightening_threshold)).items()})
    if gt is not None:
        input_image, gt = _pair(input_image, gt)
        reference_signed = np.subtract(input_image, gt, dtype=np.float64)
        reference_flare = np.maximum(reference_signed, 0)
        reference_laplacian = _laplacian(_luminance(reference_flare))
        result["signed_residual_mse_equals_restoration_mse"] = mse(gt, prediction)
        result["clipped_flare_reference_mse"] = mse(reference_flare, predicted_flare)
        result["clipped_flare_reference_laplacian_mse"] = float(np.mean((reference_laplacian - laplacian) ** 2))
        for prefix, region in regions.items():
            result[f"{prefix}_clipped_flare_reference_mse"] = (
                mse(reference_flare, predicted_flare, region) if region.any() else None)
            centers = _stencil_centers(region)
            result[f"{prefix}_clipped_flare_reference_laplacian_mse"] = (
                float(np.mean((reference_laplacian[centers] - laplacian[centers]) ** 2))
                if centers.any() else None)
    return result


def flare_coverage(flare_mask, sign_mask):
    """Area of a supplied sign mask overlapped by a supplied binary flare mask.

    This is geometric coverage, not an occlusion, severity, readability, or
    uncertainty score. There is no arbitrary good/bad percentage threshold.
    """
    sign = np.asarray(sign_mask)
    if sign.ndim != 2:
        raise ValueError("sign mask must have HW dimensions")
    sign = _mask(sign, sign.shape, name="sign mask", allow_empty=False)
    flare = _mask(flare_mask, sign.shape, name="flare mask")
    sign_pixels = int(sign.sum())
    overlap = int(np.count_nonzero(sign & flare))
    return {"sign_pixels": sign_pixels, "flare_pixels": int(flare.sum()),
            "overlap_pixels": overlap, "sign_coverage_fraction": overlap / sign_pixels,
            "entire_sign_covered": overlap == sign_pixels}
