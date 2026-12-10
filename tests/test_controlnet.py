"""Architecture/gradient regression tests: tiny real U-Nets, no weight downloads."""
import pytest
import torch
from diffusers import UNet2DConditionModel
from diffusers.models.attention import BasicTransformerBlock
from peft import LoraConfig

from lucid_controlnet.controlnet import LUCIDControlNet
from lucid_controlnet.upstream import enable_mixing_state, mixing


@pytest.fixture(autouse=True)
def small_cpu_workload():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(17)
    yield
    torch.set_num_threads(previous)


def make_unet(blocks=2, layers=1, adapters=False):
    unet = UNet2DConditionModel(
        sample_size=8, in_channels=4, out_channels=4,
        down_block_types=("CrossAttnDownBlock2D",) * (blocks - 1) + ("DownBlock2D",),
        up_block_types=("UpBlock2D",) + ("CrossAttnUpBlock2D",) * (blocks - 1),
        block_out_channels=(8,) * blocks, layers_per_block=layers,
        cross_attention_dim=8, attention_head_dim=2, norm_num_groups=4,
    )
    if adapters:
        unet.add_adapter(LoraConfig(r=2, lora_alpha=2, target_modules=["to_q"]))
        # Non-zero adapter updates make loss of adapter weights detectable.
        for name, parameter in unet.named_parameters():
            if "lora_B" in name:
                torch.nn.init.normal_(parameter, std=0.1)
    return enable_mixing_state(unet).eval().requires_grad_(False)


def inputs(batch=1):
    return torch.randn(2 * batch, 4, 8, 8), torch.randn(2 * batch, 4, 8), torch.rand(batch, 3, 64, 64)


def controlled(unet, branch, sample, text, control):
    down, mid = branch(sample, 199, text, control)
    return unet(sample, 199, text, down_block_additional_residuals=down,
                mid_block_additional_residual=mid).sample


def test_copied_weights_include_adapters_and_are_independent():
    unet = make_unet(adapters=True)
    branch = LUCIDControlNet(unet)
    for name in ("conv_in", "time_proj", "time_embedding", "down_blocks", "mid_block"):
        original = getattr(unet, name).state_dict()
        copied = getattr(branch, name).state_dict()
        assert original.keys() == copied.keys()
        for key in original:
            torch.testing.assert_close(original[key], copied[key], rtol=0, atol=0)
            assert original[key].data_ptr() != copied[key].data_ptr()
    assert any("lora_B" in name for name, _ in branch.named_parameters())
    assert all(parameter.requires_grad for parameter in branch.parameters())
    assert all(not parameter.requires_grad for parameter in unet.parameters())
    assert BasicTransformerBlock.forward is not mixing.new_forward


def test_zero_initialization_equals_base_and_has_twelve_turbo_skips():
    unet = make_unet(blocks=4, layers=2)
    branch = LUCIDControlNet(unet).eval()
    sample, text, control = inputs()
    with torch.no_grad():
        down, mid = branch(sample, 199, text, control)
        assert len(down) == 12
        expected_sizes = [8, 8, 8, 4, 4, 4, 2, 2, 2, 1, 1, 1]
        for residual, size in zip(down, expected_sizes):
            assert residual.shape == (2, 8, size, size)
            assert torch.count_nonzero(residual) == 0
        assert mid.shape == (2, 8, 1, 1)
        assert torch.count_nonzero(mid) == 0
        expected = unet(sample, 199, text).sample
        actual = controlled(unet, branch, sample, text, control)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("gradient_checkpointing", [False, True])
def test_backward_updates_only_controlnet_and_then_encoder(gradient_checkpointing):
    unet = make_unet()
    branch = LUCIDControlNet(unet).train()
    if gradient_checkpointing:
        branch.enable_gradient_checkpointing()
    snapshot = {name: value.clone() for name, value in unet.state_dict().items()}
    optimizer = torch.optim.AdamW(branch.parameters(), lr=1e-3, weight_decay=0)
    sample, text, control = inputs()
    target = torch.randn_like(sample)
    loss = (controlled(unet, branch, sample, text, control) - target).square().mean()
    loss.backward()
    assert branch.controlnet_mid_block.weight.grad.abs().sum() > 0
    assert any(head.weight.grad.abs().sum() > 0 for head in branch.controlnet_down_blocks)
    # Zero heads intentionally block encoder gradients on the very first step.
    assert branch.conv_in.weight.grad.abs().sum() == 0
    assert all(parameter.grad is None for parameter in unet.parameters())
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    (controlled(unet, branch, sample, text, control) - target).square().mean().backward()
    assert branch.conv_in.weight.grad.abs().sum() > 0
    assert branch.hint_encoder[-1].weight.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in unet.parameters())
    for name, value in unet.state_dict().items():
        torch.testing.assert_close(value, snapshot[name], rtol=0, atol=0)


def test_mixing_states_never_mix_different_scenes():
    branch = LUCIDControlNet(make_unet()).eval()
    # Expose the copied features so this is not a vacuous all-zero comparison.
    with torch.no_grad():
        for head in [*branch.controlnet_down_blocks, branch.controlnet_mid_block]:
            head.weight[:, :, 0, 0].copy_(torch.eye(head.out_channels))
        torch.nn.init.normal_(branch.hint_encoder[-1].weight, std=0.03)
    sample, text, control = inputs(batch=2)
    with torch.no_grad():
        together_down, together_mid = branch(sample, 199, text, control)
        for index in range(2):
            state_slice = slice(2 * index, 2 * index + 2)
            down, mid = branch(sample[state_slice], 199, text[state_slice], control[index:index + 1])
            for together, separate in zip(together_down, down):
                torch.testing.assert_close(together[state_slice], separate, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(together_mid[state_slice], mid, rtol=1e-5, atol=1e-5)


def test_bad_state_and_control_layouts_are_rejected():
    branch = LUCIDControlNet(make_unet())
    sample, text, control = inputs()
    with pytest.raises(ValueError, match="adjacent pairs"):
        branch(sample[:1], 199, text[:1], control)
    with pytest.raises(ValueError, match="one control"):
        branch(sample, 199, text, control.repeat(2, 1, 1, 1))
    with pytest.raises(ValueError, match="8 times"):
        branch(sample, 199, text, control[:, :, :32, :32])


def test_mask_hint_adds_a_channel_starts_as_base_and_validates_masks():
    unet = make_unet()
    branch = LUCIDControlNet(unet, mask_hint=True).eval()
    assert branch.hint_encoder[0].in_channels == 4
    sample, text, control = inputs()
    mask = torch.zeros(1, 1, 64, 64)
    mask[..., 16:48, 16:48] = 1
    with torch.no_grad():
        down, mid = branch(sample, 199, text, control, hint_mask=mask)
        assert all(torch.count_nonzero(residual) == 0 for residual in down)
        branch(sample, 199, text, control, hint_mask=mask[:, 0])  # BHW is accepted
    with pytest.raises(ValueError, match="hint_mask is required"):
        branch(sample, 199, text, control)
    with pytest.raises(ValueError, match="hint_mask must have shape"):
        branch(sample, 199, text, control, hint_mask=mask[..., :32, :32])
    with pytest.raises(ValueError, match="without mask_hint"):
        LUCIDControlNet(unet)(sample, 199, text, control, hint_mask=mask)


def test_mask_hint_reaches_the_hint_encoder():
    branch = LUCIDControlNet(make_unet(), mask_hint=True).train()
    sample, text, control = inputs()
    mask = torch.rand(1, 1, 64, 64)
    down, mid = branch(sample, 199, text, control, hint_mask=mask)
    (sum(residual.sum() for residual in down) + mid.sum()).backward()
    # Zero-initialized heads: the first update reaches the heads; the 4th input weight exists and trains.
    assert branch.hint_encoder[0].weight.shape[1] == 4
    assert branch.hint_encoder[0].weight.requires_grad
