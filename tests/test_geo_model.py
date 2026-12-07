"""Geographic conditioning must learn without modifying frozen LUCID weights."""
from copy import deepcopy

import pytest
import torch

from lucid_controlnet.controlnet import LUCIDControlNet
from lucid_controlnet.model import LUCIDControlNetModel
from test_controlnet import inputs, make_unet
from test_model import tiny_model


@pytest.fixture(autouse=True)
def small_cpu_workload():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(17)
    yield
    torch.set_num_threads(previous)


def geographic_model(checkpointing=False, dimension=6):
    model = tiny_model(checkpointing)
    model.controlnet = LUCIDControlNet(model.unet, geo_embedding_dim=dimension)
    if checkpointing:
        model.controlnet.enable_gradient_checkpointing()
    model.model_config["geo_embedding_dim"] = dimension
    model.train()
    return model


@pytest.mark.parametrize("dimension", [-1, True, 2.5, "8"])
def test_invalid_dimension_rejected_before_loading_weights(dimension):
    with pytest.raises(ValueError, match="geo_embedding_dim"):
        LUCIDControlNet(make_unet(), geo_embedding_dim=dimension)
    with pytest.raises(ValueError, match="geo_embedding_dim"):
        LUCIDControlNetModel(geo_embedding_dim=dimension)


@pytest.mark.parametrize("checkpointing", [False, True])
def test_geo_zero_init_matches_base_and_image_loss_trains_projection(checkpointing):
    model = geographic_model(checkpointing)
    frozen_before = {name: value.clone() for name, value in model.state_dict().items()
                     if not name.startswith("controlnet.")}
    projection_before = deepcopy(model.controlnet.geo_projection.state_dict())
    image = torch.rand(1, 3, 64, 64)
    geographic = torch.randn(1, 6)
    optimizer = torch.optim.AdamW(model.controlnet_parameters(), lr=1e-3, weight_decay=0)
    result = model(image, geo_embedding=geographic, return_baseline=True)
    torch.testing.assert_close(result["enhanced_image"], result["baseline_image"], rtol=0, atol=0)
    assert all(parameter.requires_grad for parameter in model.controlnet.geo_projection.parameters())
    (result["enhanced_image"] - image).square().mean().backward()
    # Zero residual heads block deeper gradients on update 1, as in ControlNet.
    assert all(parameter.grad is not None and parameter.grad.abs().sum() == 0
               for parameter in model.controlnet.geo_projection.parameters())
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    result = model(image, geo_embedding=geographic)
    (result["enhanced_image"] - image).square().mean().backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               and parameter.grad.abs().sum() > 0
               for parameter in model.controlnet.geo_projection.parameters())
    assert all(parameter.grad is None for name, parameter in model.named_parameters()
               if not name.startswith("controlnet."))
    optimizer.step()
    assert any(not torch.equal(value, model.controlnet.geo_projection.state_dict()[name])
               for name, value in projection_before.items())
    for name, value in frozen_before.items():
        torch.testing.assert_close(value, model.state_dict()[name], rtol=0, atol=0)


def expose_residuals(branch):
    """Expose learned features so geographic influence is not hidden by zero heads."""
    with torch.no_grad():
        for head in [*branch.controlnet_down_blocks, branch.controlnet_mid_block]:
            head.weight[:, :, 0, 0].copy_(torch.eye(head.out_channels))


def test_geography_reaches_down_and_middle_blocks_in_adjacent_state_order():
    branch = LUCIDControlNet(make_unet(), geo_embedding_dim=6).eval()
    expose_residuals(branch)
    sample, text, control = inputs(batch=2)
    geographic = torch.randn(2, 6)
    with torch.no_grad():
        together_down, together_mid = branch(sample, 199, text, control, geographic)
        for index in range(2):
            part = slice(2 * index, 2 * index + 2)
            down, mid = branch(sample[part], 199, text[part], control[index:index + 1],
                               geographic[index:index + 1])
            for together, separate in zip(together_down, down):
                torch.testing.assert_close(together[part], separate, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(together_mid[part], mid, rtol=1e-5, atol=1e-5)

        changed = geographic.clone()
        changed[1] = -changed[1]
        other_down, other_mid = branch(sample, 199, text, control, changed)
        # Scene 0 must be entirely unchanged by scene 1's location.
        for original, other in zip(together_down, other_down):
            torch.testing.assert_close(original[:2], other[:2], rtol=0, atol=0)
        torch.testing.assert_close(together_mid[:2], other_mid[:2], rtol=0, atol=0)
        assert any((original[2:] - other[2:]).abs().max() > 1e-6
                   for original, other in zip(together_down, other_down))
        assert (together_mid[2:] - other_mid[2:]).abs().max() > 1e-6


@pytest.mark.parametrize("geographic", [
    None, torch.ones(2, 6), torch.ones(1, 5), torch.ones(1, 1, 6),
    torch.zeros(1, 6), torch.ones(1, 6, dtype=torch.int64),
    torch.full((1, 6), float("nan")), torch.full((1, 6), float("inf")),
    torch.full((1, 6), 1e300, dtype=torch.float64),
])
def test_invalid_geography_fails_explicitly(geographic):
    model = geographic_model()
    with pytest.raises(ValueError, match="geo_embedding"):
        model(torch.rand(1, 3, 64, 64), geo_embedding=geographic)


def test_geography_cannot_silently_enter_non_geographic_model():
    with pytest.raises(ValueError, match="geography disabled"):
        tiny_model()(torch.rand(1, 3, 64, 64), geo_embedding=torch.randn(1, 6))


def test_large_finite_vectors_normalize_without_overflow():
    branch = LUCIDControlNet(make_unet(), geo_embedding_dim=6).eval()
    expose_residuals(branch)
    sample, text, control = inputs()
    geographic = torch.tensor([[1, -1, .5, -.25, .125, -.0625]])
    with torch.no_grad():
        expected_down, expected_mid = branch(sample, 199, text, control, geographic)
        down, mid = branch(sample, 199, text, control, geographic * 1e38)
    for expected, actual in zip(expected_down, down):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(mid, expected_mid, rtol=1e-5, atol=1e-5)


def test_geographic_checkpoint_round_trip_and_mismatch_rejection(tmp_path):
    model = geographic_model()
    destination = tmp_path / "geographic.pt"
    model.save_controlnet(destination, metadata={"step": 2})
    payload = torch.load(destination, weights_only=True)
    assert payload["model_config"]["geo_embedding_dim"] == 6
    assert any(key.startswith("geo_projection.") for key in payload["controlnet"])
    reloaded = geographic_model()
    assert reloaded.load_controlnet(destination) == {"step": 2}
    for name, value in model.controlnet.state_dict().items():
        torch.testing.assert_close(value, reloaded.controlnet.state_dict()[name], rtol=0, atol=0)
    image, geographic = torch.rand(1, 3, 64, 64), torch.randn(1, 6)
    with torch.no_grad():
        torch.manual_seed(23)
        expected = model(image, geo_embedding=geographic)["enhanced_image"]
        torch.manual_seed(23)
        actual = reloaded(image, geo_embedding=geographic)["enhanced_image"]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for incompatible in (tiny_model(), geographic_model(dimension=7)):
        with pytest.raises(ValueError, match="geo_embedding_dim"):
            incompatible.load_controlnet(destination)


def test_legacy_plain_checkpoint_still_loads_but_not_into_geo_model(tmp_path):
    model = tiny_model()
    destination = tmp_path / "legacy.pt"
    model.save_controlnet(destination)
    payload = torch.load(destination, weights_only=True)
    assert "geo_embedding_dim" not in payload["model_config"]
    tiny_model().load_controlnet(destination)
    with pytest.raises(ValueError, match="geo_embedding_dim"):
        geographic_model().load_controlnet(destination)


def test_base_only_preview_needs_no_geographic_vector():
    model = geographic_model().eval()
    image, geographic = torch.rand(1, 3, 64, 64), torch.randn(1, 6)
    with torch.no_grad():
        torch.manual_seed(23)
        paired = model(image, geo_embedding=geographic, return_baseline=True)
        torch.manual_seed(23)
        base = model(image, conditioning_scale=0)
    torch.testing.assert_close(base["enhanced_image"], paired["baseline_image"], rtol=0, atol=0)
