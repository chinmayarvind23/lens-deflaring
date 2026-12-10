"""Restoration losses for RGB predictions and targets in [0, 1]."""
import math

import torch
import torch.nn.functional as F


def _check_images(prediction, target):
    if prediction.ndim != 4 or prediction.shape != target.shape:
        raise ValueError("Prediction and target must have identical BCHW shapes")


def _prepare_mask(mask, prediction):
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    expected = (prediction.shape[0], 1, *prediction.shape[2:])
    if tuple(mask.shape) != expected:
        raise ValueError(f"Mask must have shape {expected} (or BHW)")
    # Masks are labels, never part of the learned computation.
    return mask.detach().to(device=prediction.device, dtype=torch.float32)


def region_mse(prediction, target, mask):
    """Mean MSE per nonempty region, independent of the sign's pixel area.

    ``mask`` is B1HW or BHW, with values in [0, 1]. Soft edges are supported.
    Images with an empty region are excluded from the mean. If all regions are
    empty, the result is a differentiable zero. Accumulation uses float32 even
    under mixed precision so large pixel counts do not overflow float16.
    """
    _check_images(prediction, target)
    mask = _prepare_mask(mask, prediction)
    error = (prediction.float() - target.detach().float()).square()
    weights = mask.sum(dim=(1, 2, 3)) * prediction.shape[1]
    totals = (error * mask).sum(dim=(1, 2, 3))
    valid = weights > 0
    per_image = totals / weights.clamp_min(torch.finfo(torch.float32).eps)
    return (per_image * valid).sum() / valid.sum().clamp_min(1)


def region_gradient_l1(prediction, target, mask):
    """Mean L1 between image gradients inside each nonempty region (sign edge loss).

    Horizontal and vertical neighbour differences are compared per RGB channel, as in
    TextDiff's gradient-profile loss, so letter and symbol strokes are supervised
    directly rather than through brightness. A difference counts with the smaller mask
    weight of its two pixels, so edges just outside the sign are ignored. Normalization
    matches ``region_mse``: per image, independent of sign area, empty images excluded.
    """
    _check_images(prediction, target)
    mask = _prepare_mask(mask, prediction)
    prediction, target = prediction.float(), target.detach().float()
    totals = weights = 0
    for dim in (-1, -2):
        size = prediction.shape[dim]
        first, rest = (lambda x: x.narrow(dim, 0, size - 1)), (lambda x: x.narrow(dim, 1, size - 1))
        error = ((rest(prediction) - first(prediction)) - (rest(target) - first(target))).abs()
        pair_mask = torch.minimum(rest(mask), first(mask))
        totals = totals + (error * pair_mask).sum(dim=(1, 2, 3))
        weights = weights + pair_mask.sum(dim=(1, 2, 3)) * prediction.shape[1]
    valid = weights > 0
    per_image = totals / weights.clamp_min(torch.finfo(torch.float32).eps)
    return (per_image * valid).sum() / valid.sum().clamp_min(1)


def restoration_loss(prediction, target, lpips_model=None, mask=None, baseline=None,
                     lambda_l2=1.0, lambda_lpips=1.0, lambda_sign=0.0,
                     lambda_outside=0.0, lambda_sign_edge=0.0):
    """L2 + LPIPS, optionally sign supervision, sign edges and outside-base preservation.

    The outside loss compares to the detached *base LUCID output*, not to the
    original flared input. The caller should freeze the supplied LPIPS network;
    its forward pass must remain differentiable with respect to the prediction.
    Returns ``(total, detached_metrics)``. Zero-weight terms are not evaluated.
    """
    _check_images(prediction, target)
    weights = (lambda_l2, lambda_lpips, lambda_sign, lambda_outside, lambda_sign_edge)
    if any(not math.isfinite(value) or value < 0 for value in weights):
        raise ValueError("Loss weights must be finite and nonnegative")
    if not any(weights):
        raise ValueError("At least one loss weight must be positive")
    if lambda_lpips and lpips_model is None:
        raise ValueError("Positive lambda_lpips requires a frozen LPIPS model")
    if (lambda_sign or lambda_outside or lambda_sign_edge) and mask is None:
        raise ValueError("Sign, sign edge and outside losses require sign masks")
    if lambda_outside and baseline is None:
        raise ValueError("Outside loss requires the frozen base LUCID prediction")

    zero = prediction.float().sum() * 0.0
    l2 = F.mse_loss(prediction.float(), target.detach().float()) if lambda_l2 else zero
    lpips = (lpips_model(prediction.float() * 2 - 1, target.detach().float() * 2 - 1).mean()
             if lambda_lpips else zero)
    sign = region_mse(prediction, target, mask) if lambda_sign else zero
    outside = (region_mse(prediction, baseline, 1 - _prepare_mask(mask, prediction))
               if lambda_outside else zero)
    sign_edge = region_gradient_l1(prediction, target, mask) if lambda_sign_edge else zero
    total = (lambda_l2 * l2 + lambda_lpips * lpips + lambda_sign * sign + lambda_outside * outside
             + lambda_sign_edge * sign_edge)
    metrics = {"loss": total.detach(), "l2": l2.detach(), "lpips": lpips.detach(),
               "sign": sign.detach(), "outside": outside.detach(), "sign_edge": sign_edge.detach()}
    return total, metrics
