"""Exercise the image-loss path without downloading multi-gigabyte weights."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from diffusers import DDPMScheduler, UNet2DConditionModel

from lucid_controlnet.controlnet import LUCIDControlNet
from lucid_controlnet.model import LUCIDControlNetModel
from lucid_controlnet.upstream import LUCIDRestorationModel, enable_mixing_state


class TinyVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Conv2d(3, 4, 1)
        self.decoder = nn.Conv2d(4, 3, 1)
        self.config = SimpleNamespace(scaling_factor=0.18215)

    def encode(self, image):
        hidden = self.encoder(image)
        self.encoder.current_down_blocks = (hidden,)
        hidden = F.avg_pool2d(hidden, 8)
        return SimpleNamespace(latent_dist=SimpleNamespace(sample=lambda: hidden + 0.01 * torch.randn_like(hidden)))

    def decode(self, latent):
        pixels = F.interpolate(self.decoder(latent), scale_factor=8, mode="nearest")
        skip = self.decoder.incoming_skip_acts[0][:, :3]
        return SimpleNamespace(sample=(pixels * 0.01 + skip * 0.1))


class TinyText(nn.Embedding):
    def forward(self, tokens):
        return (super().forward(tokens),)


class TinyFlare(nn.Conv2d):
    def forward(self, image):
        background = super().forward(image).sigmoid()
        return background.mean(1, keepdim=True), background, image * 0.1, None


def tiny_model(checkpointing=False):
    torch.manual_seed(42)
    model = LUCIDControlNetModel.__new__(LUCIDControlNetModel)
    nn.Module.__init__(model)
    model.unet = UNet2DConditionModel(
        sample_size=8, in_channels=4, out_channels=4,
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
        block_out_channels=(8, 16), layers_per_block=1,
        norm_num_groups=4, cross_attention_dim=16, attention_head_dim=2,
    )
    enable_mixing_state(model.unet)
    model.vae = TinyVAE()
    model.text_encoder = TinyText(10, 16)
    model.flare_disentanglement_net = TinyFlare(3, 3, 1)
    model.tokenizer = SimpleNamespace(model_max_length=4)
    # Bypass external tokenizer while retaining frozen text parameters.
    model._encode_prompt = lambda prompt, batch: model.text_encoder(torch.ones(batch, 4, dtype=torch.long))[0]
    model.background_with_noise_injection = lambda image, context, background, flare: background + torch.randn_like(background) * 0.01
    model.sched = DDPMScheduler(num_train_timesteps=1000, clip_sample=False)
    model.sched.set_timesteps(1)
    model.register_buffer("timesteps", torch.tensor([199]))
    model.controlnet = LUCIDControlNet(model.unet)
    model.gradient_checkpointing = checkpointing
    if checkpointing:
        model.controlnet.enable_gradient_checkpointing()
    model.model_config = {"timestep": 199, "enable_colorfix": True}
    model.train()
    return model


@pytest.mark.parametrize("checkpointing", [False, True])
def test_image_loss_reaches_only_controlnet_and_zero_init_matches_base(checkpointing):
    torch.set_num_threads(1)
    model = tiny_model(checkpointing)
    frozen_before = {name: value.clone() for name, value in model.state_dict().items()
                     if not name.startswith("controlnet.")}
    assert all(not parameter.requires_grad for name, parameter in model.named_parameters()
               if not name.startswith("controlnet."))
    assert not model.unet.training and not model.vae.training
    assert model.controlnet.training

    image = torch.rand(1, 3, 64, 64)
    result = model(image, return_baseline=True)
    torch.testing.assert_close(result["enhanced_image"], result["baseline_image"], rtol=0, atol=0)
    assert not result["baseline_image"].requires_grad
    loss = F.mse_loss(result["enhanced_image"], image)
    loss.backward()
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0
               for parameter in model.controlnet.parameters())
    assert all(parameter.grad is None for name, parameter in model.named_parameters()
               if not name.startswith("controlnet."))
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all()
               for parameter in model.controlnet.parameters())
    optimizer = torch.optim.AdamW(model.controlnet_parameters(), lr=1e-3)
    optimizer.step()
    for name, value in frozen_before.items():
        torch.testing.assert_close(value, model.state_dict()[name], rtol=0, atol=0)


def test_save_load_contains_only_controlnet_and_restores_metadata(tmp_path):
    model = tiny_model()
    destination = tmp_path / "controlnet.pt"
    model.save_controlnet(destination, metadata={"step": 12})
    payload = torch.load(destination, weights_only=True)
    assert set(payload) == {"format_version", "model_config", "metadata", "controlnet"}
    assert model.load_controlnet(destination) == {"step": 12}
    model.model_config["timestep"] = 20
    with pytest.raises(ValueError, match="timestep"):
        model.load_controlnet(destination)


def test_base_only_call_matches_paired_baseline_for_same_rng():
    model = tiny_model().eval()
    image = torch.rand(1, 3, 64, 64)
    torch.manual_seed(123)
    with torch.no_grad():
        paired = model(image, return_baseline=True)
        torch.manual_seed(123)
        base = model(image, conditioning_scale=0)
    torch.testing.assert_close(paired["baseline_image"], base["enhanced_image"], rtol=0, atol=0)


def test_paired_baseline_replays_scheduler_noise():
    model = tiny_model().eval()
    # Amplify the real scheduler's terminal variance floor so different draws
    # cannot disappear through float32 rounding and falsely pass equality.
    model.sched._get_variance = lambda *args, **kwargs: torch.tensor(0.01)
    with torch.no_grad():
        paired = model(torch.rand(1, 3, 64, 64), return_baseline=True)
    torch.testing.assert_close(paired["enhanced_image"], paired["baseline_image"], rtol=0, atol=0)


def test_diffusion_baseline_matches_original_lucid_implementation():
    model = tiny_model().eval()
    states = torch.rand(2, 2, 3, 64, 64) * 2 - 1
    captions = torch.randn(2, 4, 16)
    with torch.no_grad():
        torch.manual_seed(234)
        original = LUCIDRestorationModel._forward_diffusion(model, states, captions)[:, 0] * 0.5 + 0.5
        torch.manual_seed(234)
        wrapped, _ = model._forward_diffusion(states, captions, conditioning_scale=0)
    torch.testing.assert_close(wrapped, original, rtol=0, atol=0)


def test_flare_large_batchnorm_buffers_remain_fp32_and_bypass_autocast():
    class LargeBufferFlare(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.BatchNorm2d(3)
            self.norm.running_var.fill_(7.5e11)
            self.norm.running_mean.fill_(8.1e5)
            self.autocast_states = []

        def forward(self, image):
            self.autocast_states.append(torch.is_autocast_enabled("cpu"))
            background = self.norm(image).sigmoid()
            return background.mean(1, keepdim=True), background, image * 0.1, None

    model = tiny_model().eval()
    model.flare_disentanglement_net = LargeBufferFlare()
    model._freeze_base()
    flare = model.flare_disentanglement_net
    for dtype in (torch.float16, torch.bfloat16):
        model._cast_frozen_components(dtype)
        assert flare.norm.running_var.dtype == torch.float32
        assert flare.norm.weight.dtype == torch.float32
        assert torch.isfinite(flare.norm.running_var).all()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        result = model(torch.rand(1, 3, 64, 64))
    assert flare.autocast_states == [False]
    assert torch.isfinite(result["enhanced_image"]).all()


def test_invalid_checkpoint_fails_before_network_access(tmp_path):
    with pytest.raises(FileNotFoundError, match="LUCID"):
        LUCIDControlNetModel(lucid_checkpoint=tmp_path / "missing.pt")


def test_mask_hint_model_requires_mask_and_checkpoints_record_it(tmp_path):
    model = tiny_model()
    model.controlnet = LUCIDControlNet(model.unet, mask_hint=True)
    model.model_config["mask_hint"] = True
    image = torch.rand(1, 3, 64, 64)
    mask = torch.ones(1, 1, 64, 64)
    model.eval()
    with torch.no_grad():
        with pytest.raises(ValueError, match="pass hint_mask"):
            model(image)
        model(image, hint_mask=mask)
        model(image, conditioning_scale=0)  # base LUCID needs no mask
    destination = tmp_path / "mask.pt"
    model.save_controlnet(destination)
    plain = tiny_model()
    with pytest.raises(ValueError, match="mask_hint differs"):
        plain.load_controlnet(destination)
    with torch.no_grad(), pytest.raises(ValueError, match="without mask_hint"):
        plain.eval()(image, hint_mask=mask)
