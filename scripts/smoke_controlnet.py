"""Exercise official pretrained LUCID + ControlNet using synthetic test images.

This checks implementation invariants, not restoration quality or fine-tuning
performance. No user dataset or model checkpoint is modified.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

# Make direct invocation from any working directory find the project package.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch

from lucid_controlnet.cli import add_model_arguments, model_kwargs, to_pil
from lucid_controlnet.model import LUCIDControlNetModel


def parameter_digest(module):
    """Hash every parameter bit in bounded chunks, including frozen adapters."""
    digest = hashlib.sha256()
    for name, parameter in module.named_parameters():
        digest.update(f"{name}:{parameter.dtype}:{tuple(parameter.shape)}\n".encode())
        flat = parameter.detach().reshape(-1)
        for offset in range(0, flat.numel(), 1_048_576):
            chunk = flat[offset:offset + 1_048_576].contiguous().view(torch.uint8).cpu()
            digest.update(chunk.numpy().tobytes())
    return digest.hexdigest()


def frozen_digests(model):
    return {name: parameter_digest(getattr(model, name))
            for name in ("unet", "vae", "text_encoder", "flare_disentanglement_net")}


def tensor_summary(value):
    """Keep useful numerical evidence even when the final output is non-finite."""
    value = value.detach()
    finite = torch.isfinite(value)
    valid = value[finite].float()
    return {
        "shape": list(value.shape), "dtype": str(value.dtype),
        "finite_elements": finite.sum().item(), "total_elements": value.numel(),
        "nan_elements": torch.isnan(value).sum().item(),
        "positive_inf_elements": torch.isposinf(value).sum().item(),
        "negative_inf_elements": torch.isneginf(value).sum().item(),
        "finite_min": valid.min().item() if valid.numel() else None,
        "finite_max": valid.max().item() if valid.numel() else None,
    }


def require(condition, message):
    # Unlike bare assert, these checks also run under python -O.
    if not condition:
        raise AssertionError(message)


def run(args, report):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("--device cuda requested, but CUDA is unavailable")
    if device.type == "cpu" and args.mixed_precision == "fp16":
        raise ValueError("Use --mixed_precision no or bf16 on CPU")
    if device.type == "cuda" and args.mixed_precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This CUDA device does not support bfloat16")
    if args.resolution < 64 or args.resolution % 64:
        raise ValueError("--resolution must be a positive multiple of 64")
    if args.cpu_threads < 1:
        raise ValueError("--cpu_threads must be positive")
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats(device)
    precision = {"no": None, "fp16": torch.float16, "bf16": torch.bfloat16}[args.mixed_precision]

    print("Loading official pretrained components and copying the ControlNet encoder...", flush=True)
    model = LUCIDControlNetModel(**model_kwargs(args, frozen_dtype=precision)).to(device)
    model.eval()
    named_parameters = list(model.named_parameters())
    frozen = [(name, value) for name, value in named_parameters if not name.startswith("controlnet.")]
    branch = [(name, value) for name, value in named_parameters if name.startswith("controlnet.")]
    require(bool(frozen) and bool(branch), "Both frozen base and ControlNet must have parameters")
    require(all(not value.requires_grad for _, value in frozen), "A base-model parameter is trainable")
    require(all(value.requires_grad for _, value in branch), "A ControlNet parameter is unexpectedly frozen")
    require(all(value.grad is None for _, value in frozen), "Base-model gradients exist before the test")
    report["parameters"] = {
        "frozen": sum(value.numel() for _, value in frozen),
        "trainable_controlnet": sum(value.numel() for _, value in branch),
        "controlnet_dtype": str(next(model.controlnet.parameters()).dtype),
        "unet_dtype": str(model.unet.dtype),
    }
    report["model_config"] = model.model_config
    require(len(model.controlnet.controlnet_down_blocks) == 12,
            "Official SD-Turbo must expose 12 ControlNet down residuals")
    for head in (*model.controlnet.controlnet_down_blocks, model.controlnet.controlnet_mid_block,
                 model.controlnet.hint_encoder[-1]):
        require(all(torch.count_nonzero(parameter).item() == 0 for parameter in head.parameters()),
                "A ControlNet output projection was not zero-initialized")

    print("Hashing all frozen parameters and checking exact initial base equivalence...", flush=True)
    report["frozen_sha256_before"] = frozen_digests(model)
    image = torch.rand(1, 3, args.resolution, args.resolution, device=device) * 0.4 + 0.05
    target = torch.rand_like(image)
    to_pil(image[0]).save(args.output_dir / "synthetic_input.png")
    to_pil(target[0]).save(args.output_dir / "synthetic_target.png")
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=precision, enabled=precision is not None):
        initial = model(image, prompt=args.prompt, return_baseline=True)
    enhanced, baseline = initial["enhanced_image"], initial["baseline_image"]
    report["initial_tensors"] = {
        name: tensor_summary(value) for name, value in initial.items() if torch.is_tensor(value)
    }
    require(enhanced.shape == image.shape, "Restoration output dimensions differ from the input")
    require(torch.isfinite(enhanced).all().item() and torch.isfinite(baseline).all().item(),
            "Initial restoration contains non-finite values; inspect initial_tensors in report.json "
            "to distinguish preprocessing failure from diffusion/decoding failure. "
            "For fp16 overflow, rerun with bf16 on supported hardware or no mixed precision.")
    maximum_difference = (enhanced - baseline).abs().max().item()
    report["initial_max_absolute_difference"] = maximum_difference
    require(torch.equal(enhanced, baseline), "Zero-initialized ControlNet changed the base output")
    to_pil(enhanced[0]).save(args.output_dir / "initial_controlnet.png")
    to_pil(baseline[0]).save(args.output_dir / "initial_base.png")
    del initial, enhanced, baseline

    if args.backward:
        print("Backpropagating one synthetic MSE loss and applying one SGD step...", flush=True)
        model.train()
        require(all(not value.requires_grad for _, value in frozen), "model.train() unfroze the base")
        optimizer = torch.optim.SGD(model.controlnet_parameters(), lr=1e-3, momentum=0, weight_decay=0)
        optimizer_ids = {id(value) for group in optimizer.param_groups for value in group["params"]}
        require(optimizer_ids == {id(value) for _, value in branch},
                "Optimizer parameters are not exactly the ControlNet parameters")
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and precision == torch.float16,
                                     init_scale=128.0)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=precision, enabled=precision is not None):
            output = model(image, prompt=args.prompt)["enhanced_image"]
            loss = (output.float() - target.float()).square().mean()
        require(torch.isfinite(loss).item(), "Synthetic loss is not finite")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        require(all(value.grad is None for _, value in frozen), "Backward created a frozen-base gradient")
        norms = []
        for name, value in branch:
            if value.grad is not None:
                require(torch.isfinite(value.grad).all().item(), f"Non-finite ControlNet gradient: {name}")
                norms.append(value.grad.detach().float().norm())
        require(bool(norms), "Backward produced no ControlNet gradients")
        gradient_norm = torch.stack(norms).norm().item()
        require(gradient_norm > 0, "All ControlNet gradients are zero")
        head_name, head = next(
            ((name, value) for name, value in branch
             if ("controlnet_down_blocks." in name or "controlnet_mid_block." in name)
             and value.grad is not None and torch.count_nonzero(value.grad).item() > 0),
            (None, None),
        )
        require(head is not None, "No zero-initialized output projection received a gradient")
        head_before = head.detach().clone()
        scaler.step(optimizer)
        scaler.update()
        require(not torch.equal(head.detach(), head_before), "SGD did not change the selected ControlNet projection")
        require(torch.isfinite(head).all().item(), "SGD produced non-finite ControlNet weights")
        report["backward"] = {
            "loss": loss.detach().item(), "controlnet_gradient_norm": gradient_norm,
            "changed_parameter": head_name,
            "changed_parameter_max_absolute_delta": (head.detach() - head_before).abs().max().item(),
            "frozen_parameter_gradients": 0,
            "optimizer": "SGD(lr=0.001, momentum=0, weight_decay=0)",
        }
        del head_before, output, loss
        optimizer.zero_grad(set_to_none=True)
    else:
        report["backward"] = {"requested": False, "verified": False}

    print("Verifying every frozen parameter is bitwise unchanged...", flush=True)
    report["frozen_sha256_after"] = frozen_digests(model)
    require(report["frozen_sha256_before"] == report["frozen_sha256_after"],
            "At least one frozen base parameter changed")
    require(all(value.grad is None for _, value in frozen), "Frozen parameters have gradients at test completion")
    report["frozen_parameters_bitwise_unchanged"] = True
    if device.type == "cuda":
        report["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        report["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
    report["status"] = "passed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.set_defaults(resolution=64)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mixed_precision", choices=("no", "fp16", "bf16"), default="no")
    parser.add_argument("--backward", action="store_true", help="Also check gradients and one SGD update")
    parser.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cpu_threads", type=int, default=4)
    parser.add_argument("--output_dir", type=Path, default=Path("runs/smoke"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "running", "purpose": "Synthetic implementation test, not an image-quality evaluation",
        "device": args.device, "resolution": args.resolution, "mixed_precision": args.mixed_precision,
        "seed": args.seed, "gradient_checkpointing": args.gradient_checkpointing,
        "torch_version": torch.__version__, "backward_requested": args.backward,
    }
    started = time.perf_counter()
    report_path = args.output_dir / "report.json"
    try:
        run(args, report)
    except Exception as error:
        report["status"] = "failed"
        report["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter() - started
        if args.device == "cuda" and torch.cuda.is_initialized():
            report["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            report["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Smoke test {report['status']}: {report_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
