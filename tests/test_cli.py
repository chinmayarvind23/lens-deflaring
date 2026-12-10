"""Exercise real CLI loops without downloading or allocating the full model."""
import json
from pathlib import Path
import sys

import pytest
import torch
from PIL import Image
from torch import nn

import infer_controlnet
import train_controlnet
from lucid_controlnet.cli import to_pil


def set_arguments(monkeypatch, program, *arguments):
    monkeypatch.setattr(sys, "argv", [program, *map(str, arguments)])


def make_image(path, size=(64, 64), color=(127, 127, 127)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


@pytest.mark.parametrize("arguments", [
    ["--batch_size", "0"],
    ["--gradient_accumulation_steps", "0"],
    ["--max_steps", "0"],
    ["--checkpointing_steps", "0"],
    ["--validation_steps", "0"],
    ["--learning_rate", "0"],
    ["--num_workers", "-1"],
    ["--cpu_threads", "0"],
    ["--cpu_threads", "-1"],
    ["--max_grad_norm", "0"],
    ["--lambda_l2", "-1"],
    ["--lambda_l2", "0", "--lambda_lpips", "0"],
    ["--lambda_sign", "1"],
    ["--lambda_outside", "1"],
    ["--lambda_sign_edge", "1"],
    ["--lambda_sign_edge", "-1", "--mask_dir", "unused-mask"],
    ["--mask_hint"],
])
def test_training_rejects_invalid_settings(monkeypatch, arguments):
    set_arguments(monkeypatch, "train_controlnet.py", "--input_dir", "unused",
                  "--target_dir", "unused-target", *arguments)
    with pytest.raises(SystemExit) as error:
        train_controlnet.parse_args()
    assert error.value.code == 2


@pytest.mark.parametrize("name,value", [
    ("--learning_rate", "nan"), ("--learning_rate", "inf"),
    ("--max_grad_norm", "nan"), ("--max_grad_norm", "inf"),
    ("--lambda_l2", "nan"), ("--lambda_lpips", "inf"),
])
def test_training_rejects_nonfinite_settings(monkeypatch, name, value):
    set_arguments(monkeypatch, "train_controlnet.py", "--input_dir", "unused",
                  "--target_dir", "unused-target", name, value)
    with pytest.raises(SystemExit) as error:
        train_controlnet.parse_args()
    assert error.value.code == 2


class TinyRestorer(nn.Module):
    """Same training API, with one trainable weight and one frozen weight."""
    def __init__(self, **kwargs):
        super().__init__()
        self.controlnet = nn.Linear(1, 1, bias=False)
        nn.init.constant_(self.controlnet.weight, 0.1)
        self.base = nn.Parameter(torch.tensor(0.25), requires_grad=False)
        self.history = []
        self.loaded = None

    def controlnet_parameters(self):
        return self.controlnet.parameters()

    def forward(self, image, control_image=None, prompt=None,
                conditioning_scale=1.0, return_baseline=False, hint_mask=None):
        assert torch.equal(image, control_image)
        self.history.append({"training": self.training, "scale": conditioning_scale,
                             "weight": self.controlnet.weight.detach().item()})
        prediction = image * 0 + self.controlnet.weight.view(1, 1, 1, 1)
        result = {"enhanced_image": prediction}
        if return_baseline:
            result["baseline_image"] = image * 0 + self.base
        return result

    def load_controlnet(self, path):
        self.loaded = str(path)

    def save_controlnet(self, path, metadata=None):
        torch.save({"controlnet": self.controlnet.state_dict(), "metadata": metadata}, path)


def test_training_accumulates_updates_saves_and_validates(monkeypatch, tmp_path):
    for index in range(6):
        make_image(tmp_path / "input" / f"{index}.png")
        make_image(tmp_path / "gt" / f"{index}.png")
    make_image(tmp_path / "val" / "input" / "scene" / "a.png")
    make_image(tmp_path / "val" / "gt" / "scene" / "a.png")
    model = TinyRestorer()
    monkeypatch.setattr(train_controlnet, "LUCIDControlNetModel", lambda **kwargs: model)
    accelerator_type = train_controlnet.Accelerator
    accelerator_arguments = []
    def make_accelerator(**kwargs):
        accelerator_arguments.append(dict(kwargs))
        kwargs["cpu"] = True
        return accelerator_type(**kwargs)
    monkeypatch.setattr(train_controlnet, "Accelerator", make_accelerator)
    output = tmp_path / "run"
    set_arguments(monkeypatch, "train_controlnet.py", "--input_dir", tmp_path / "input",
                  "--target_dir", tmp_path / "gt", "--val_dir", tmp_path / "val",
                  "--output_dir", output, "--resolution", "64", "--lambda_lpips", "0",
                  "--max_steps", "2", "--gradient_accumulation_steps", "2",
                  "--learning_rate", "0.01", "--checkpointing_steps", "1",
                  "--validation_steps", "1", "--cpu", "--cpu_threads", "2")
    previous_threads = torch.get_num_threads()
    try:
        train_controlnet.main()
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(previous_threads)
    assert accelerator_arguments[0]["cpu"] is True
    updates = [call for call in model.history if call["training"]]
    assert len(updates) == 4
    assert updates[0]["weight"] == updates[1]["weight"]
    assert updates[2]["weight"] == updates[3]["weight"]
    assert updates[2]["weight"] != updates[1]["weight"]
    assert model.controlnet.weight.item() != updates[-1]["weight"]
    assert model.base.item() == 0.25 and model.base.grad is None
    records = [json.loads(line) for line in (output / "train.jsonl").read_text().splitlines()]
    assert [record["step"] for record in records] == [1, 2]
    assert (output / "config.json").is_file()
    for step in (1, 2):
        checkpoint = torch.load(output / f"controlnet-{step:06d}.pt", weights_only=True)
        assert checkpoint["metadata"]["step"] == step
        folder = output / "validation" / f"step-{step:06d}"
        with Image.open(folder / "scene" / "a.png") as image:
            assert image.size == (256, 64)
        assert json.loads((folder / "metrics.json").read_text())["images"] == 1


@pytest.mark.parametrize("with_checkpoint", [False, True])
def test_inference_preserves_nested_names_and_original_dimensions(monkeypatch, tmp_path, with_checkpoint):
    source = tmp_path / "input" / "scene" / "a.png"
    make_image(source, size=(96, 160))
    original_bytes = source.read_bytes()
    model = TinyRestorer()
    monkeypatch.setattr(infer_controlnet, "LUCIDControlNetModel", lambda **kwargs: model)
    checkpoint_args = ["--controlnet_checkpoint", str(tmp_path / "control.pt")] if with_checkpoint else []
    output = tmp_path / "results"
    set_arguments(monkeypatch, "infer_controlnet.py", "--input_dir", tmp_path / "input",
                  "--output_dir", output, "--resolution", "64", "--device", "cpu",
                  "--save_baseline", "--conditioning_scale", "1.75", *checkpoint_args)
    infer_controlnet.main()
    for folder in ("restored", "baseline"):
        with Image.open(output / folder / "scene" / "a.png") as image:
            assert image.size == (96, 160)
    assert source.read_bytes() == original_bytes
    assert model.history[0]["scale"] == (1.75 if with_checkpoint else 0.0)
    assert model.loaded == (str(tmp_path / "control.pt") if with_checkpoint else None)


@pytest.mark.parametrize("input_relative,output_relative", [
    ("input", "input"), ("input", "input/results"), ("results/restored", "results"),
])
def test_inference_rejects_paths_that_can_overwrite_source_images(monkeypatch, tmp_path,
                                                               input_relative, output_relative):
    source = tmp_path / input_relative
    make_image(source / "a.png")
    model = TinyRestorer()
    monkeypatch.setattr(infer_controlnet, "LUCIDControlNetModel", lambda **kwargs: model)
    set_arguments(monkeypatch, "infer_controlnet.py", "--input_dir", source,
                  "--output_dir", tmp_path / output_relative, "--resolution", "64", "--device", "cpu")
    with pytest.raises(SystemExit) as error:
        infer_controlnet.main()
    assert error.value.code == 2
    assert not model.history


@pytest.mark.parametrize("scale", ["nan", "inf", "-1"])
def test_inference_rejects_nonfinite_or_negative_conditioning_scale(monkeypatch, tmp_path, scale):
    make_image(tmp_path / "input" / "a.png")
    model = TinyRestorer()
    monkeypatch.setattr(infer_controlnet, "LUCIDControlNetModel", lambda **kwargs: model)
    set_arguments(monkeypatch, "infer_controlnet.py", "--input_dir", tmp_path / "input",
                  "--output_dir", tmp_path / "results", "--resolution", "64", "--device", "cpu",
                  "--conditioning_scale", scale)
    with pytest.raises(SystemExit) as error:
        infer_controlnet.main()
    assert error.value.code == 2
    assert not model.history


def test_image_export_clamps_and_rounds_without_retaining_gradients():
    image = torch.tensor([[[-1.0, 1.1]], [[0.5, 0.0]], [[1.0, 0.25]]], requires_grad=True)
    output = to_pil(image)
    assert output.size == (2, 1)
    assert output.getpixel((0, 0)) == (0, 128, 255)
    assert output.getpixel((1, 0)) == (255, 0, 64)


def test_inference_with_mask_hint_passes_masks_and_empty_masks(monkeypatch, tmp_path):
    make_image(tmp_path / "input" / "a.png")
    make_image(tmp_path / "input" / "b.png")
    Image.new("L", (64, 64), 255).save(tmp_path / "mask_a.png")
    (tmp_path / "mask").mkdir()
    (tmp_path / "mask_a.png").rename(tmp_path / "mask" / "a.png")
    seen = []

    class MaskRestorer(TinyRestorer):
        def forward(self, image, control_image=None, prompt=None, conditioning_scale=1.0,
                    return_baseline=False, hint_mask=None):
            seen.append(hint_mask)
            return super().forward(image, control_image, prompt, conditioning_scale, return_baseline)

    model = MaskRestorer()
    monkeypatch.setattr(infer_controlnet, "LUCIDControlNetModel", lambda **kwargs: model)
    set_arguments(monkeypatch, "infer_controlnet.py", "--input_dir", tmp_path / "input",
                  "--output_dir", tmp_path / "results", "--resolution", "64", "--device", "cpu",
                  "--controlnet_checkpoint", tmp_path / "control.pt", "--mask_hint",
                  "--mask_dir", tmp_path / "mask")
    infer_controlnet.main()
    assert [tuple(mask.shape) for mask in seen] == [(1, 1, 64, 64)] * 2
    assert seen[0].min() == 1 and seen[1].max() == 0


@pytest.mark.parametrize("arguments", [["--mask_hint"], ["--mask_dir", "unused-mask"]])
def test_inference_mask_options_must_be_used_together(monkeypatch, tmp_path, arguments):
    make_image(tmp_path / "input" / "a.png")
    set_arguments(monkeypatch, "infer_controlnet.py", "--input_dir", tmp_path / "input",
                  "--output_dir", tmp_path / "results", "--resolution", "64", "--device", "cpu", *arguments)
    with pytest.raises(SystemExit) as error:
        infer_controlnet.main()
    assert error.value.code == 2
