import pytest
import torch
from torch import nn

from lucid_controlnet.losses import region_mse, restoration_loss


def test_region_loss_is_independent_of_sign_area_and_excludes_empty_images():
    prediction = torch.ones(3, 3, 4, 4, requires_grad=True)
    target = torch.zeros_like(prediction)
    mask = torch.zeros(3, 1, 4, 4)
    mask[0, :, :1, :1] = 1
    mask[1, :, :, :] = 1
    loss = region_mse(prediction, target, mask)
    assert loss.item() == 1.0
    loss.backward()
    assert prediction.grad[0].abs().sum().item() == pytest.approx(1.0)
    assert prediction.grad[1].abs().sum().item() == pytest.approx(1.0)
    assert prediction.grad[2].count_nonzero().item() == 0


def test_empty_region_returns_differentiable_zero():
    prediction = torch.ones(2, 3, 4, 4, requires_grad=True)
    loss = region_mse(prediction, torch.zeros_like(prediction), torch.zeros(2, 4, 4))
    assert loss.item() == 0
    loss.backward()
    assert prediction.grad.count_nonzero().item() == 0


def test_soft_region_masks_have_weighted_normalization():
    prediction = torch.tensor([[[[1.0, 2.0]]]])
    loss = region_mse(prediction, torch.zeros_like(prediction), torch.tensor([[[[0.25, 0.75]]]]))
    assert loss.item() == pytest.approx(3.25)


def test_outside_loss_uses_baseline_and_stops_gradients_to_targets():
    prediction = torch.ones(1, 3, 2, 2, requires_grad=True)
    target = torch.zeros_like(prediction, requires_grad=True)
    baseline = torch.full_like(prediction, 0.5, requires_grad=True)
    mask = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]])
    loss, metrics = restoration_loss(prediction, target, mask=mask, baseline=baseline,
                                     lambda_l2=0, lambda_lpips=0, lambda_sign=2,
                                     lambda_outside=3)
    assert loss.item() == pytest.approx(2 * 1 + 3 * 0.25)
    assert metrics["outside"].item() == pytest.approx(0.25)
    assert all(not item.requires_grad for item in metrics.values())
    loss.backward()
    assert prediction.grad.abs().sum() > 0
    assert target.grad is None
    assert baseline.grad is None


class RecordingLPIPS(nn.Module):
    def forward(self, prediction, target):
        self.input_range = (prediction.detach().min().item(), prediction.detach().max().item())
        self.target_range = (target.detach().min().item(), target.detach().max().item())
        return (prediction - target).square().mean(dim=(1, 2, 3), keepdim=True)


def test_lpips_inputs_are_neg_one_to_one_and_prediction_gets_gradients():
    lpips = RecordingLPIPS()
    prediction = torch.tensor([[[[0.0, 1.0]]]], requires_grad=True)
    target = torch.full_like(prediction, 0.5)
    loss, metrics = restoration_loss(prediction, target, lpips_model=lpips, lambda_l2=0)
    assert lpips.input_range == (-1.0, 1.0)
    assert lpips.target_range == (0.0, 0.0)
    assert metrics["lpips"].item() == 1
    loss.backward()
    assert prediction.grad.abs().sum() > 0


@pytest.mark.parametrize("kwargs,match", [
    ({}, "LPIPS model"),
    ({"lambda_lpips": 0, "lambda_sign": 1}, "sign masks"),
    ({"lambda_lpips": 0, "lambda_outside": 1, "mask": torch.ones(1, 1, 2, 2)}, "base LUCID"),
    ({"lambda_l2": -1}, "nonnegative"),
    ({"lambda_l2": float("nan")}, "finite"),
    ({"lambda_l2": 0, "lambda_lpips": 0}, "At least one"),
])
def test_invalid_loss_settings_are_rejected(kwargs, match):
    image = torch.zeros(1, 3, 2, 2)
    with pytest.raises(ValueError, match=match):
        restoration_loss(image, image, **kwargs)


def test_float16_region_sum_does_not_overflow():
    prediction = torch.ones(1, 3, 256, 256, dtype=torch.float16)
    assert region_mse(prediction, torch.zeros_like(prediction), torch.ones(1, 1, 256, 256)).item() == 1


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError, match="BCHW"):
        region_mse(torch.zeros(1, 3, 2, 2), torch.zeros(1, 3, 2, 1), torch.ones(1, 1, 2, 2))
    with pytest.raises(ValueError, match="Mask must"):
        region_mse(torch.zeros(1, 3, 2, 2), torch.zeros(1, 3, 2, 2), torch.ones(1, 3, 2, 2))


def test_sign_edge_loss_compares_gradients_only_inside_the_sign():
    from lucid_controlnet.losses import region_gradient_l1
    target = torch.zeros(1, 3, 4, 4)
    target[..., :, 2:] = 1  # one vertical edge between columns 1 and 2
    mask = torch.ones(1, 1, 4, 4)
    # A uniform brightness shift has the same gradients: no edge loss.
    assert region_gradient_l1(target + 0.3, target, mask).item() == pytest.approx(0, abs=1e-6)
    # A blurred edge has different gradients, so it is penalized.
    blurred = target.clone()
    blurred[..., :, 1] = 0.5
    blurred[..., :, 2] = 0.5
    assert region_gradient_l1(blurred, target, mask).item() > 0
    # Outside the sign the same blur is ignored, and empty images give a zero.
    outside = torch.zeros(1, 1, 4, 4)
    outside[..., :, 3:] = 1
    assert region_gradient_l1(blurred, target, outside).item() == pytest.approx(0, abs=1e-6)
    prediction = blurred.clone().requires_grad_(True)
    loss = region_gradient_l1(prediction, target, torch.zeros(1, 4, 4))
    assert loss.item() == 0
    loss.backward()
    assert prediction.grad.count_nonzero().item() == 0


def test_sign_edge_term_is_weighted_reported_and_needs_masks():
    prediction = torch.rand(2, 3, 8, 8, requires_grad=True)
    target = torch.rand(2, 3, 8, 8, requires_grad=True)
    mask = torch.ones(2, 1, 8, 8)
    loss, metrics = restoration_loss(prediction, target, mask=mask, lambda_l2=0, lambda_lpips=0,
                                     lambda_sign_edge=0.5)
    assert loss.item() == pytest.approx(0.5 * metrics["sign_edge"].item())
    loss.backward()
    assert prediction.grad.abs().sum() > 0
    assert target.grad is None
    with pytest.raises(ValueError, match="require sign masks"):
        restoration_loss(prediction, target, lambda_l2=0, lambda_lpips=0, lambda_sign_edge=1)
