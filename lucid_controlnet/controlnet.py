"""A trainable copy of LUCID's denoising encoder, with ControlNet residuals.

The copied encoder is the U-Net down path and middle block, not the VAE.
Copy after loading LUCID: deepcopy preserves its trained weights and adapters.
"""
from copy import deepcopy

import torch
from diffusers.models.attention import BasicTransformerBlock
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .upstream import enable_mixing_state


def zero_module(module):
    """Zero weights and biases without breaking their future gradients."""
    for parameter in module.parameters():
        nn.init.zeros_(parameter)
    return module


class HintEncoder(nn.Sequential):
    """Map RGB (optionally + sign mask) in [0, 1] to the VAE's 1/8 spatial resolution."""

    def __init__(self, output_channels, input_channels=3):
        super().__init__(
            nn.Conv2d(input_channels, 16, 3, padding=1), nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
            nn.Conv2d(32, 96, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(96, 96, 3, padding=1), nn.SiLU(),
            nn.Conv2d(96, 256, 3, stride=2, padding=1), nn.SiLU(),
            zero_module(nn.Conv2d(256, output_channels, 3, padding=1)),
        )


class LUCIDControlNet(nn.Module):
    """Produce zero-initialized residuals in LUCID's adjacent two-state order.

    Args:
        unet: The fully loaded LUCID U-Net. No modules are shared with it.
        geo_embedding_dim: Geographic vector width, or zero to disable geography.
        mask_hint: Also feed a one-channel sign mask to the hint encoder, so the
            branch knows where the sign is (TextDiff's mask guidance).

    Inputs to forward are latent samples and text embeddings with batch ``2*B``
    and RGB controls with batch ``B``. The latter are repeated as
    ``[control_0, control_0, control_1, control_1, ...]``. This matches LUCID's
    ``[background_0, reference_0, background_1, reference_1, ...]`` ordering.
    """

    def __init__(self, unet, geo_embedding_dim=0, mask_hint=False):
        super().__init__()
        if not isinstance(mask_hint, bool):
            raise ValueError("mask_hint must be a boolean")
        self.mask_hint = mask_hint
        if (isinstance(geo_embedding_dim, bool) or not isinstance(geo_embedding_dim, int)
                or geo_embedding_dim < 0):
            raise ValueError("geo_embedding_dim must be a nonnegative integer")
        self.geo_embedding_dim = geo_embedding_dim
        for name in ("class_embedding", "add_embedding", "encoder_hid_proj"):
            if getattr(unet, name, None) is not None:
                raise ValueError(f"LUCIDControlNet does not support U-Net {name}")
        if unet.config.get("time_cond_proj_dim") is not None:
            raise ValueError("LUCIDControlNet expects SD-Turbo without timestep conditioning")
        if any(block.only_cross_attention for block in unet.modules()
               if isinstance(block, BasicTransformerBlock)):
            raise ValueError("LUCID mixing-state attention requires self-attention")
        if unet.mid_block is None:
            raise ValueError("LUCIDControlNet requires a U-Net middle block")

        self.center_input_sample = unet.config.center_input_sample
        self.conv_in = deepcopy(unet.conv_in)
        self.time_proj = deepcopy(unet.time_proj)
        self.time_embedding = deepcopy(unet.time_embedding)
        self.time_embed_act = deepcopy(getattr(unet, "time_embed_act", None))
        self.down_blocks = deepcopy(unet.down_blocks)
        self.mid_block = deepcopy(unet.mid_block)
        self.gradient_checkpointing = False
        self.geo_projection = None
        if geo_embedding_dim:
            time_channels = self.time_embedding.linear_2.out_features
            # The geographic encoder supplies frozen, cached vectors. This MLP
            # learns their influence on every copied down/middle ResNet through
            # its time-conditioning input. No geographic signal enters the base
            # U-Net directly. Output residual heads below remain zero initialized.
            self.geo_projection = nn.Sequential(
                nn.Linear(geo_embedding_dim, time_channels), nn.SiLU(),
                nn.Linear(time_channels, time_channels),
            )

        # Derive the skip topology from the actual loaded model. SD-Turbo has
        # 1 conv_in + 8 resnet + 3 downsample outputs, hence 12 residual heads.
        channels = [self.conv_in.out_channels]
        for block in self.down_blocks:
            channels.extend(resnet.out_channels for resnet in block.resnets)
            if block.downsamplers is not None:
                channels.extend([channels[-1]] * len(block.downsamplers))
        self.controlnet_down_blocks = nn.ModuleList(
            zero_module(nn.Conv2d(channel, channel, 1)) for channel in channels
        )
        self.controlnet_mid_block = zero_module(nn.Conv2d(channels[-1], channels[-1], 1))
        self.hint_encoder = HintEncoder(self.conv_in.out_channels, 4 if mask_hint else 3)
        reference = next(self.conv_in.parameters())
        for module in (self.hint_encoder, self.controlnet_down_blocks, self.controlnet_mid_block):
            module.to(device=reference.device, dtype=reference.dtype)
        if self.geo_projection is not None:
            self.geo_projection.to(device=reference.device, dtype=reference.dtype)

        # The original is commonly frozen before copying. All parameters of the
        # independent ControlNet must train, including the copied base weights.
        self.requires_grad_(True)
        enable_mixing_state(self)

    def enable_gradient_checkpointing(self):
        self.gradient_checkpointing = True

    def disable_gradient_checkpointing(self):
        self.gradient_checkpointing = False

    def validate_geo_embedding(self, geo_embedding, batch_size):
        """Reject absent/mispaired geography instead of silently training without it."""
        if not self.geo_embedding_dim:
            if geo_embedding is not None:
                raise ValueError("geo_embedding was supplied to a model with geography disabled")
            return
        if geo_embedding is None:
            raise ValueError("geo_embedding is required for geographic ControlNet")
        if (not isinstance(geo_embedding, torch.Tensor) or not geo_embedding.is_floating_point()
                or geo_embedding.ndim != 2
                or tuple(geo_embedding.shape) != (batch_size, self.geo_embedding_dim)):
            raise ValueError(f"geo_embedding must be a floating tensor with shape [B, {self.geo_embedding_dim}]")
        if not torch.isfinite(geo_embedding.float()).all():
            raise ValueError("geo_embedding must contain only finite float32 values")
        if not (geo_embedding.float().abs().amax(dim=-1) > 0).all():
            raise ValueError("geo_embedding must contain a nonzero vector for every image")

    def forward(self, sample, timestep, encoder_hidden_states, control_image, geo_embedding=None,
                hint_mask=None):
        if sample.ndim != 4 or sample.shape[0] % 2:
            raise ValueError("Latent sample batch must contain adjacent pairs (2*B)")
        if control_image.ndim != 4 or control_image.shape[1] != 3:
            raise ValueError("control_image must have shape [B, 3, H, W]")
        if sample.shape[0] != 2 * control_image.shape[0]:
            raise ValueError("Expected one control image for each two-state latent pair")
        if encoder_hidden_states.shape[0] != sample.shape[0]:
            raise ValueError("Text embedding batch must match the two-state latent batch")
        if tuple(control_image.shape[-2:]) != tuple(8 * dim for dim in sample.shape[-2:]):
            raise ValueError("Control image dimensions must be 8 times latent dimensions")
        self.validate_geo_embedding(geo_embedding, control_image.shape[0])
        if self.mask_hint:
            if hint_mask is None:
                raise ValueError("hint_mask is required for a mask-hint ControlNet")
            if hint_mask.ndim == 3:
                hint_mask = hint_mask.unsqueeze(1)
            expected = (control_image.shape[0], 1, *control_image.shape[-2:])
            if tuple(hint_mask.shape) != expected:
                raise ValueError(f"hint_mask must have shape {expected} (or BHW)")
            control_image = torch.cat([control_image, hint_mask.to(control_image)], dim=1)
        elif hint_mask is not None:
            raise ValueError("hint_mask was supplied to a model without mask_hint")

        if self.center_input_sample:
            sample = 2 * sample - 1.0
        timesteps = torch.as_tensor(timestep, device=sample.device)
        if timesteps.ndim == 0:
            timesteps = timesteps[None]
        if timesteps.ndim != 1 or timesteps.numel() not in (1, sample.shape[0]):
            raise ValueError("timestep must be scalar or have one value per latent state")
        timesteps = timesteps.expand(sample.shape[0])
        embedding = self.time_embedding(self.time_proj(timesteps).to(sample.dtype))
        if self.time_embed_act is not None:
            embedding = self.time_embed_act(embedding)
        if self.geo_projection is not None:
            # Normalize in float32, including under mixed precision. Scaling by
            # the row maximum first prevents overflow for large finite vectors.
            geographic = geo_embedding.to(device=sample.device, dtype=torch.float32)
            geographic = geographic / geographic.abs().amax(dim=-1, keepdim=True)
            geographic = F.normalize(geographic, dim=-1)
            geographic = self.geo_projection(geographic.to(dtype=embedding.dtype))
            embedding = embedding + geographic.repeat_interleave(2, dim=0)

        sample = self.conv_in(sample)
        hint = self.hint_encoder(control_image.to(device=sample.device, dtype=sample.dtype))
        sample = sample + hint.repeat_interleave(2, dim=0)
        down_samples = (sample,)
        use_checkpoint = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        for block in self.down_blocks:
            # Bind each block now: checkpoint may call this closure in backward
            # after the loop has advanced to another block.
            def run_down(hidden, temb, text, block=block):
                if getattr(block, "has_cross_attention", False):
                    return block(hidden_states=hidden, temb=temb, encoder_hidden_states=text)
                return block(hidden_states=hidden, temb=temb)

            if use_checkpoint:
                sample, residuals = checkpoint(
                    run_down, sample, embedding, encoder_hidden_states, use_reentrant=False
                )
            else:
                sample, residuals = run_down(sample, embedding, encoder_hidden_states)
            down_samples += residuals

        def run_mid(hidden, temb, text):
            if getattr(self.mid_block, "has_cross_attention", False):
                return self.mid_block(hidden, temb, encoder_hidden_states=text)
            return self.mid_block(hidden, temb)

        if use_checkpoint:
            sample = checkpoint(run_mid, sample, embedding, encoder_hidden_states, use_reentrant=False)
        else:
            sample = run_mid(sample, embedding, encoder_hidden_states)
        if len(down_samples) != len(self.controlnet_down_blocks):
            raise RuntimeError("Copied U-Net skip topology does not match residual heads")
        down_residuals = tuple(head(value) for head, value in zip(self.controlnet_down_blocks, down_samples))
        return down_residuals, self.controlnet_mid_block(sample)
