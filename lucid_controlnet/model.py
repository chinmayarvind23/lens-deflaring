"""Frozen, two-state LUCID restoration with a trainable ControlNet encoder.

The upstream constructor hardcodes CUDA. This loader builds the same components
on CPU, loads the restoration checkpoint *before* copying its encoder, and keeps
autograd through the frozen U-Net/VAE decoders so image losses reach ControlNet.
"""
from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from peft import LoraConfig
from transformers import AutoTokenizer, CLIPTextModel

from .controlnet import LUCIDControlNet
from .upstream import (
    LUCIDRestorationModel,
    FlareDisentanglementNetwork,
    enable_mixing_state,
    load_flare_state,
    load_lucid_components,
    my_vae_encoder_fwd,
    my_vae_decoder_fwd,
)

DEFAULT_PROMPT = "enhance this low-light image"


class LUCIDControlNetModel(LUCIDRestorationModel):
    """Positive restoration mode, with RGB inputs and outputs in [0, 1].

    Only ``controlnet`` has trainable parameters. ``frozen_dtype`` optionally
    reduces frozen U-Net/text storage; the VAE and flare network stay float32.
    Use autocast for mixed precision training, retaining float32 master weights
    in ControlNet. Ground-truth images are deliberately absent from this API.
    """

    def __init__(
        self,
        base_model_name_or_path="stabilityai/sd-turbo",
        lucid_checkpoint=None,
        flare_checkpoint=None,
        timestep=199,
        gradient_checkpointing=False,
        enable_colorfix=True,
        local_files_only=False,
        frozen_dtype=None,
        geo_embedding_dim=0,
        mask_hint=False,
    ):
        nn.Module.__init__(self)
        if (isinstance(geo_embedding_dim, bool) or not isinstance(geo_embedding_dim, int)
                or geo_embedding_dim < 0):
            raise ValueError("geo_embedding_dim must be a nonnegative integer")
        for name, path in (("LUCID", lucid_checkpoint), ("flare", flare_checkpoint)):
            if path is None or not Path(path).is_file():
                raise FileNotFoundError(f"A pretrained {name} checkpoint is required: {path}")

        self.model_config = {
            "base_model_name_or_path": str(base_model_name_or_path),
            "lucid_checkpoint": str(lucid_checkpoint),
            "flare_checkpoint": str(flare_checkpoint),
            "timestep": int(timestep),
            "enable_colorfix": bool(enable_colorfix),
            "geo_embedding_dim": geo_embedding_dim,
            "mask_hint": bool(mask_hint),
        }
        kwargs = {"local_files_only": local_files_only}
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name_or_path, subfolder="tokenizer", **kwargs)
        self.text_encoder = CLIPTextModel.from_pretrained(base_model_name_or_path, subfolder="text_encoder", **kwargs)
        self.sched = DDPMScheduler.from_pretrained(base_model_name_or_path, subfolder="scheduler", **kwargs)
        if not 0 <= timestep < self.sched.config.num_train_timesteps:
            raise ValueError("timestep must be within the SD-Turbo scheduler training range")
        self.sched.set_timesteps(1, device="cpu")
        self.register_buffer("timesteps", torch.tensor([timestep], dtype=torch.long), persistent=False)

        self.vae = AutoencoderKL.from_pretrained(base_model_name_or_path, subfolder="vae", **kwargs)
        self.vae.encoder.forward = my_vae_encoder_fwd.__get__(self.vae.encoder, type(self.vae.encoder))
        self.vae.decoder.forward = my_vae_decoder_fwd.__get__(self.vae.decoder, type(self.vae.decoder))
        # These are the four pretrained LUCID skip projections, not new adapters.
        for index, (source, destination) in enumerate(((512, 512), (256, 512), (128, 512), (128, 256)), 1):
            setattr(self.vae.decoder, f"skip_conv_{index}", nn.Conv2d(source, destination, 1, bias=False))
        self.vae.decoder.ignore_skip = False
        self.vae.decoder.gamma = 0.2

        self.unet = UNet2DConditionModel.from_pretrained(base_model_name_or_path, subfolder="unet", **kwargs)
        state = torch.load(str(lucid_checkpoint), map_location="cpu", weights_only=True)
        required = {"rank_vae", "vae_lora_target_modules", "state_dict_vae", "state_dict_unet"}
        if not isinstance(state, dict) or not required.issubset(state):
            raise ValueError(f"LUCID checkpoint must contain {sorted(required)}")
        self.vae.add_adapter(
            LoraConfig(r=state["rank_vae"], init_lora_weights="gaussian", target_modules=state["vae_lora_target_modules"]),
            adapter_name="vae_skip",
        )
        # Released LUCID checkpoints contain a full U-Net. If another checkpoint
        # uses PEFT U-Net adapters, require its configuration instead of silently
        # discarding those weights or guessing a LoRA scaling factor.
        if any("lora_" in key for key in state["state_dict_unet"]):
            adapter_configs = state.get("unet_lora_configs")
            if not adapter_configs:
                raise ValueError("U-Net LoRA weights require checkpoint metadata 'unet_lora_configs' "
                                 "mapping adapter names to PEFT LoraConfig dictionaries")
            for adapter_name, config in adapter_configs.items():
                self.unet.add_adapter(LoraConfig(**config), adapter_name=adapter_name)
        load_lucid_components(self.vae, self.unet, state)
        del state
        enable_mixing_state(self.unet)

        self.flare_disentanglement_net = FlareDisentanglementNetwork()
        flare_state = torch.load(str(flare_checkpoint), map_location="cpu", weights_only=True)
        load_flare_state(self.flare_disentanglement_net, flare_state)
        del flare_state
        self.enable_colorfix = enable_colorfix
        self.colorfix_config = {
            "mask_threshold": 0.05, "erosion_kernel": 3, "dilation_kernel": 5,
            "use_largest_cc": True, "blur_kernel": 15, "blur_sigma": 5.0,
            "min_area_ratio": 0.0001,
        }

        # Copy loaded, float32 LUCID weights, including any adapter modules.
        self.controlnet = LUCIDControlNet(self.unet, geo_embedding_dim=geo_embedding_dim,
                                          mask_hint=bool(mask_hint))
        self.gradient_checkpointing = bool(gradient_checkpointing)
        if gradient_checkpointing:
            self.controlnet.enable_gradient_checkpointing()
        if frozen_dtype is not None:
            self._cast_frozen_components(frozen_dtype)
        self._freeze_base()
        self.train()

    def _cast_frozen_components(self, dtype):
        # The released flare checkpoint has BatchNorm running_var ~7.5e11 and
        # running_mean ~8.1e5. Even its buffers overflow when cast to float16.
        # Keep both flare storage and execution in fp32, independent of autocast.
        for module in (self.unet, self.text_encoder):
            module.to(dtype=dtype)

    def _freeze_base(self):
        for module in (self.unet, self.vae, self.text_encoder, self.flare_disentanglement_net):
            module.requires_grad_(False)
            module.eval()

    def train(self, mode=True):
        super().train(mode)
        self._freeze_base()
        self.controlnet.train(mode)
        return self

    def set_train(self):
        return self.train()

    def set_eval(self):
        return self.eval()

    def controlnet_parameters(self):
        return self.controlnet.parameters()

    @torch.no_grad()
    def _encode_prompt(self, prompt, batch_size):
        if isinstance(prompt, str):
            prompt = [prompt] * batch_size
        if len(prompt) != batch_size:
            raise ValueError("Provide one prompt per input image")
        tokens = self.tokenizer(prompt, max_length=self.tokenizer.model_max_length,
                                padding="max_length", truncation=True, return_tensors="pt").input_ids
        return self.text_encoder(tokens.to(self.timesteps.device))[0]

    def _predict_and_decode(self, z, captions, skips, down=None, mid=None, scheduler_generator=None):
        """Frozen weights still differentiate their outputs w.r.t. residuals."""
        def predict(latents, *residuals):
            kwargs = {}
            if residuals:
                kwargs = {"down_block_additional_residuals": tuple(residuals[:-1]),
                          "mid_block_additional_residual": residuals[-1]}
            return self.unet(latents.to(dtype=self.unet.dtype), self.timesteps,
                             encoder_hidden_states=captions.to(dtype=self.unet.dtype), **kwargs).sample

        residuals = () if down is None else (*down, mid)
        use_checkpoint = self.gradient_checkpointing and torch.is_grad_enabled() and down is not None
        prediction = checkpoint(predict, z, *residuals, use_reentrant=False) if use_checkpoint else predict(z, *residuals)
        # The scheduler is not an nn.Module and is not moved by model.to(...).
        self.sched.alphas_cumprod = self.sched.alphas_cumprod.to(z.device)
        self.sched.one = self.sched.one.to(z.device)
        denoised = self.sched.step(prediction.float(), self.timesteps, z.float(),
                                   generator=scheduler_generator, return_dict=True).prev_sample

        def decode(latents):
            # Capture this forward's skip tensors, including during recomputation.
            self.vae.decoder.incoming_skip_acts = skips
            with torch.autocast(device_type=latents.device.type, enabled=False):
                return self.vae.decode(latents.float() / self.vae.config.scaling_factor).sample

        decoded = checkpoint(decode, denoised, use_reentrant=False) if use_checkpoint else decode(denoised)
        return decoded.clamp(-1, 1).reshape(-1, 2, *decoded.shape[1:])[:, 0] * 0.5 + 0.5

    def _forward_diffusion(self, x, caption_enc, control_image=None,
                           conditioning_scale=1.0, return_baseline=False, geo_embedding=None,
                           hint_mask=None):
        if x.shape[1] != 2:
            raise ValueError("LUCID mixing-state attention requires exactly two states per scene")
        with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
            flat = x.flatten(0, 1).float()
            z = self.vae.encode(flat).latent_dist.sample() * self.vae.config.scaling_factor
            # Each decoder state receives the first (background) encoder's skips.
            skips = tuple(skip[::2].repeat_interleave(2, dim=0)
                          for skip in self.vae.encoder.current_down_blocks)
        captions = caption_enc.repeat_interleave(2, dim=0)
        baseline = None
        paired_generator = None
        if return_baseline or conditioning_scale == 0:
            # DDPM still draws noise for t > 0 even when previous_t < 0 (its
            # variance is clamped to a tiny positive floor). Replay that draw
            # for the controlled prediction, without consuming global RNG twice.
            paired_generator = torch.Generator(device=z.device)
            rng_state = torch.cuda.get_rng_state(z.device) if z.is_cuda else torch.get_rng_state()
            paired_generator.set_state(rng_state)
            with torch.no_grad():
                baseline = self._predict_and_decode(z, captions, skips)
        if conditioning_scale == 0:
            return baseline, baseline
        if control_image is None:
            raise ValueError("A control image is required when ControlNet is active")
        control_dtype = next(self.controlnet.parameters()).dtype
        down, mid = self.controlnet(z.to(dtype=control_dtype), self.timesteps,
                                   encoder_hidden_states=captions.to(dtype=control_dtype),
                                   control_image=control_image.to(dtype=control_dtype),
                                   geo_embedding=geo_embedding,
                                   hint_mask=None if hint_mask is None else hint_mask.to(dtype=control_dtype))
        down = tuple(residual.to(dtype=self.unet.dtype) * conditioning_scale for residual in down)
        mid = mid.to(dtype=self.unet.dtype) * conditioning_scale
        return self._predict_and_decode(z, captions, skips, down, mid, paired_generator), baseline

    def forward(self, input_image, control_image=None, prompt=DEFAULT_PROMPT,
                conditioning_scale=1.0, return_baseline=False, geo_embedding=None, hint_mask=None):
        """``hint_mask`` (B1HW or BHW, sign = 1) is required by, and only accepted by,
        a ControlNet built with ``mask_hint=True``. An all-zero mask means "no sign"."""
        if input_image.ndim != 4 or input_image.shape[1] != 3:
            raise ValueError("input_image must have shape B x 3 x H x W")
        if any(size % 64 or size < 64 for size in input_image.shape[-2:]):
            raise ValueError("Image height and width must be positive multiples of 64")
        control_image = input_image if control_image is None else control_image
        if control_image.shape != input_image.shape:
            raise ValueError("Input and control images must have matching B x 3 x H x W shapes")
        if conditioning_scale != 0:
            self.controlnet.validate_geo_embedding(geo_embedding, input_image.shape[0])
            if self.controlnet.mask_hint and hint_mask is None:
                raise ValueError("This ControlNet uses a sign-mask hint; pass hint_mask")
        if hint_mask is not None and not self.controlnet.mask_hint:
            raise ValueError("hint_mask was supplied to a model without mask_hint")
        with torch.no_grad():
            with torch.autocast(device_type=input_image.device.type, enabled=False):
                context, background, flare, _ = self.flare_disentanglement_net(input_image.float())
            processed = self.background_with_noise_injection(input_image.float(), context.float(),
                                                             background.float(), flare.float())
            states = torch.stack([processed * 2 - 1, input_image.float() * 2 - 1], dim=1)
            captions = self._encode_prompt(prompt, input_image.shape[0])
        enhanced, baseline = self._forward_diffusion(states, captions, control_image,
                                                     conditioning_scale, return_baseline, geo_embedding,
                                                     hint_mask)
        result = {"enhanced_image": enhanced, "background_context": context,
                  "background": background, "flare": flare, "processed_lq_image": processed}
        if return_baseline:
            result["baseline_image"] = baseline
        return result

    def save_controlnet(self, path, metadata=None):
        """Save only the new branch; frozen model weights stay in source checkpoints."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"format_version": 1, "model_config": self.model_config,
                   "metadata": metadata or {},
                   "controlnet": {key: value.detach().cpu() for key, value in self.controlnet.state_dict().items()}}
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)

    def load_controlnet(self, path):
        state = torch.load(str(path), map_location="cpu", weights_only=True)
        if state.get("format_version") != 1 or "controlnet" not in state:
            raise ValueError("Not a supported LUCID ControlNet checkpoint")
        for key in ("timestep", "enable_colorfix"):
            if state["model_config"].get(key) != self.model_config.get(key):
                raise ValueError(f"ControlNet checkpoint {key} differs from the loaded base configuration")
        saved_geo_dim = state["model_config"].get("geo_embedding_dim", 0)
        if saved_geo_dim != self.controlnet.geo_embedding_dim:
            raise ValueError("ControlNet checkpoint geo_embedding_dim differs from the loaded model "
                             f"({saved_geo_dim} vs {self.controlnet.geo_embedding_dim})")
        saved_mask_hint = state["model_config"].get("mask_hint", False)
        if saved_mask_hint != self.controlnet.mask_hint:
            raise ValueError("ControlNet checkpoint mask_hint differs from the loaded model "
                             f"({saved_mask_hint} vs {self.controlnet.mask_hint}); "
                             "pass --mask_hint exactly when the checkpoint was trained with it")
        self.controlnet.load_state_dict(state["controlnet"], strict=True)
        self._freeze_base()
        return state.get("metadata", {})
