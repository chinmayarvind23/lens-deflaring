"""Fine-tune only the copied ControlNet encoder on paired LUCID images."""
import argparse
import json
import math
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import GradientAccumulationPlugin, set_seed
from PIL import Image
from torch.utils.data import DataLoader

from lucid_controlnet.cli import add_model_arguments, model_kwargs, to_pil
from lucid_controlnet.data import PairedSigns
from lucid_controlnet.geography import geographic_kwargs, validate_geo_arguments
from lucid_controlnet.losses import restoration_loss
from lucid_controlnet.model import LUCIDControlNetModel


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--target_dir", required=True)
    parser.add_argument("--control_dir")
    parser.add_argument("--mask_dir")
    parser.add_argument("--val_dir", help="Directory containing input/ and gt/, optionally control/ and mask/")
    parser.add_argument("--val_geo_embeddings_dir", help="Matching location vectors for --val_dir/input")
    parser.add_argument("--output_dir", default="runs/lucid_controlnet")
    parser.add_argument("--controlnet_checkpoint", help="Warm start branch weights; starts a new optimizer")
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"], default="no")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution even when CUDA is available")
    parser.add_argument("--cpu_threads", type=int, help="Number of PyTorch CPU compute threads")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--checkpointing_steps", type=int, default=250)
    parser.add_argument("--validation_steps", type=int, default=250)
    parser.add_argument("--max_validation_images", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--lambda_l2", type=float, default=1.0)
    parser.add_argument("--lambda_lpips", type=float, default=1.0)
    parser.add_argument("--lambda_sign", type=float, default=0.0)
    parser.add_argument("--lambda_outside", type=float, default=0.0)
    parser.add_argument("--lambda_sign_edge", type=float, default=0.0,
                        help="L1 on image gradients inside the sign mask (TextDiff-style edge loss)")
    args = parser.parse_args()
    validate_geo_arguments(args, parser)
    for name in ("batch_size", "gradient_accumulation_steps", "max_steps", "checkpointing_steps",
                 "validation_steps", "max_validation_images"):
        if getattr(args, name) < 1:
            parser.error(f"--{name} must be positive")
    weights = [args.lambda_l2, args.lambda_lpips, args.lambda_sign, args.lambda_outside, args.lambda_sign_edge]
    if not all(math.isfinite(weight) for weight in weights) or min(weights) < 0 or sum(weights) == 0:
        parser.error("Loss weights must be nonnegative with at least one positive weight")
    if (args.lambda_sign or args.lambda_outside or args.lambda_sign_edge) and not args.mask_dir:
        parser.error("--mask_dir is required for sign/sign edge/outside losses")
    if args.mask_hint and not args.mask_dir:
        parser.error("--mask_hint requires --mask_dir")
    if args.mask_hint and args.val_dir and not (Path(args.val_dir) / "mask").is_dir():
        parser.error("--mask_hint requires --val_dir/mask for validation")
    if (not math.isfinite(args.learning_rate) or not math.isfinite(args.max_grad_norm)
            or args.learning_rate <= 0 or args.num_workers < 0 or args.max_grad_norm <= 0):
        parser.error("learning_rate/max_grad_norm must be positive and num_workers nonnegative")
    if args.cpu_threads is not None and args.cpu_threads < 1:
        parser.error("--cpu_threads must be positive")
    return args


@torch.no_grad()
def validate(model, dataset, accelerator, args, step):
    """Fixed seed, same latent draws for baseline and adapted comparisons."""
    model.eval()
    folder = Path(args.output_dir) / "validation" / f"step-{step:06d}"
    folder.mkdir(parents=True, exist_ok=True)
    mse = 0.0
    count = min(len(dataset), args.max_validation_images)
    devices = []
    if accelerator.device.type == "cuda":
        # A single-GPU Accelerator reports torch.device("cuda") with index None; fork_rng needs an index.
        index = accelerator.device.index
        devices = [torch.cuda.current_device() if index is None else index]
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(args.seed)
        for i in range(count):
            item = dataset[i]
            source = item["input"].unsqueeze(0).to(accelerator.device)
            control = item["control"].unsqueeze(0).to(accelerator.device)
            with accelerator.autocast():
                hint = item["mask"].unsqueeze(0).to(accelerator.device) if args.mask_hint else None
                result = model(source, control_image=control, prompt=args.prompt, return_baseline=True,
                               hint_mask=hint, **geographic_kwargs(item, accelerator.device, batched=False))
            pred = result["enhanced_image"][0].float().cpu()
            mse += (pred - item["target"]).square().mean().item()
            tiles = [item["input"], result["baseline_image"][0], pred, item["target"]]
            panel = Image.new("RGB", (args.resolution * 4, args.resolution))
            for column, tile in enumerate(tiles):
                panel.paste(to_pil(tile), (column * args.resolution, 0))
            path = folder / f"{item['key']}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            panel.save(path)
    metrics = {"step": step, "mse": mse / count, "images": count,
               "panel_order": ["input", "frozen LUCID", "ControlNet LUCID", "target"]}
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    accelerator.print(f"Validation step {step}: MSE={metrics['mse']:.6f}")
    model.train()


def main():
    args = parse_args()
    if args.cpu_threads is not None:
        torch.set_num_threads(args.cpu_threads)
    # Continue accumulation across epoch boundaries, including very small datasets.
    accumulation = GradientAccumulationPlugin(num_steps=args.gradient_accumulation_steps,
                                               sync_with_dataloader=False)
    accelerator = Accelerator(cpu=args.cpu, mixed_precision=args.mixed_precision,
                              gradient_accumulation_plugin=accumulation)
    accelerator.print(f"Training device: {accelerator.device}; CPU threads: {torch.get_num_threads()}", flush=True)
    if accelerator.device.type != "cuda" and args.mixed_precision != "no":
        raise ValueError("Use --mixed_precision no on CPU")
    set_seed(args.seed)
    dataset = PairedSigns(args.input_dir, args.target_dir, args.control_dir, args.mask_dir,
                          resolution=args.resolution, training=True,
                          geo_embeddings_dir=args.geo_embeddings_dir, geo_embedding_dim=args.geo_embedding_dim)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                        pin_memory=accelerator.device.type == "cuda")
    validation = None
    if args.val_dir:
        val = Path(args.val_dir)
        validation = PairedSigns(val / "input", val / "gt",
                                 val / "control" if (val / "control").is_dir() else None,
                                 val / "mask" if (val / "mask").is_dir() else None,
                                 resolution=args.resolution, geo_embeddings_dir=args.val_geo_embeddings_dir,
                                 geo_embedding_dim=args.geo_embedding_dim)
    output = Path(args.output_dir)
    manifests = None
    if dataset.geography is not None:
        manifests = {"train": dataset.geography.manifest,
                     "val": validation.geography.manifest if validation is not None else None}
        train_identity = manifests["train"]["encoder"] if manifests["train"] else None
        val_identity = manifests["val"]["encoder"] if manifests["val"] else None
        if train_identity is not None and val_identity is not None and train_identity != val_identity:
            raise ValueError("Training and validation use different geographic encoders")
    if accelerator.is_main_process:
        output.mkdir(parents=True, exist_ok=True)
        (output / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n")
        if manifests is not None:
            (output / "geographic_provenance.json").write_text(json.dumps(manifests, indent=2) + "\n")
    dtype = {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.mixed_precision]
    model = LUCIDControlNetModel(**model_kwargs(args, frozen_dtype=dtype))
    if args.controlnet_checkpoint:
        model.load_controlnet(args.controlnet_checkpoint)
    model.train()
    trainable = list(model.controlnet_parameters())
    expected = {id(p) for p in trainable}
    assert {id(p) for p in model.parameters() if p.requires_grad} == expected
    accelerator.print(f"Pairs: {len(dataset)}; trainable ControlNet parameters: {sum(p.numel() for p in trainable):,}")
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=0.01)
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    perceptual = None
    if args.lambda_lpips:
        import lpips
        perceptual = lpips.LPIPS(net="vgg").to(accelerator.device).eval().requires_grad_(False)
    step = 0
    optimizer.zero_grad(set_to_none=True)
    running = {}
    microsteps = 0
    while step < args.max_steps:
        for batch in loader:
            with accelerator.accumulate(model):
                with accelerator.autocast():
                    result = model(batch["input"], control_image=batch["control"], prompt=args.prompt,
                                   return_baseline=args.lambda_outside > 0,
                                   hint_mask=batch["mask"] if args.mask_hint else None,
                                   **geographic_kwargs(batch))
                    loss, metrics = restoration_loss(
                        result["enhanced_image"], batch["target"], lpips_model=perceptual,
                        mask=batch.get("mask"), baseline=result.get("baseline_image"),
                        lambda_l2=args.lambda_l2, lambda_lpips=args.lambda_lpips,
                        lambda_sign=args.lambda_sign, lambda_outside=args.lambda_outside,
                        lambda_sign_edge=args.lambda_sign_edge)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss; retry with --mixed_precision no")
                accelerator.backward(loss)
                for name, value in metrics.items():
                    running[name] = running.get(name, 0.0) + value.item()
                microsteps += 1
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(trainable, args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if not accelerator.sync_gradients:
                continue
            if accelerator.optimizer_step_was_skipped:
                accelerator.print("AMP overflow: skipped optimizer update")
                continue
            step += 1
            record = {"step": step, **{key: value / microsteps for key, value in running.items()}}
            running, microsteps = {}, 0
            if accelerator.is_main_process:
                with (output / "train.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")
            if step == 1 or step % 10 == 0:
                accelerator.print(f"Step {step}/{args.max_steps}: loss={record['loss']:.6f}")
            save_now = step % args.checkpointing_steps == 0 or step == args.max_steps
            val_now = validation is not None and (step % args.validation_steps == 0 or step == args.max_steps)
            if save_now or val_now:
                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    unwrapped = accelerator.unwrap_model(model)
                    if save_now:
                        unwrapped.save_controlnet(output / f"controlnet-{step:06d}.pt",
                                                  metadata={"step": step, "args": vars(args)})
                    if val_now:
                        validate(unwrapped, validation, accelerator, args, step)
                accelerator.wait_for_everyone()
            if step >= args.max_steps:
                break
    accelerator.print(f"Saved ControlNet weights in {output.resolve()}")
    accelerator.end_training()


if __name__ == "__main__":
    main()
