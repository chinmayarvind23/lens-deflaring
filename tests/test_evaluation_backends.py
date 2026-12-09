"""Backend protocol tests without downloads or a system OCR dependency."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lucid_controlnet import evaluation_backends as backends


class RecordingMetric(torch.nn.Module):
    def __init__(self, output=3.0):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))
        self.calls = []
        self.output = output

    def forward(self, *args):
        self.calls.append(([item.clone() for item in args], torch.is_grad_enabled(), self.training))
        return args[0].new_tensor(self.output).reshape(1, 1)


@pytest.fixture
def fake_libraries(monkeypatch, tmp_path):
    models, configurations = {}, {}

    def lpips_factory(**kwargs):
        configurations["lpips"] = kwargs
        models["lpips_vgg"] = RecordingMetric()
        return models["lpips_vgg"]

    def pyiqa_factory(name, **kwargs):
        configurations[name] = kwargs
        models[name] = RecordingMetric(-2.0 if name == "brisque" else 7.0)
        return models[name]

    libraries = {
        "torch": torch,
        "lpips": SimpleNamespace(LPIPS=lpips_factory, __file__=str(tmp_path / "lpips" / "__init__.py")),
        "pyiqa": SimpleNamespace(create_metric=pyiqa_factory),
    }
    monkeypatch.setattr(backends, "_dependency", lambda name, hint: libraries[name])
    monkeypatch.setattr(backends, "_version", lambda name: "0.1.15" if name == "pyiqa" else "test-version")
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path / "hub"))
    return models, configurations


def test_lpips_matches_lucid_vgg_normalization_and_keeps_native_size(fake_libraries):
    models, options = fake_libraries
    evaluator = backends.ImageQualityModels()
    prediction = np.zeros((35, 49, 3), np.float64)
    prediction[0, 0] = 1
    reference = np.full_like(prediction, 0.5)
    assert not models  # Constructing the wrapper does not import/load weights.
    assert evaluator.score(prediction, reference) == {"lpips_vgg": 3.0}
    inputs, grad_enabled, training = models["lpips_vgg"].calls[0]
    assert options["lpips"]["net"] == "vgg"
    assert options["lpips"]["version"] == "0.1"
    assert options["lpips"]["pnet_rand"] is False
    assert inputs[0].shape == (1, 3, 35, 49)
    assert inputs[0].dtype == torch.float32
    assert inputs[0].min() == -1 and inputs[0].max() == 1
    assert torch.count_nonzero(inputs[1]) == 0
    assert not grad_enabled and not training
    assert all(not parameter.requires_grad for parameter in models["lpips_vgg"].parameters())
    evaluator.score(prediction, reference)
    assert len(models["lpips_vgg"].calls) == 2


def test_nr_defaults_and_score_directions_are_recorded_without_clamping(fake_libraries):
    models, options = fake_libraries
    evaluator = backends.ImageQualityModels(lpips=False, nr_metrics=backends.NR_METRICS)
    image = np.full((192, 288, 3), 0.5, np.float32)
    assert evaluator.score(image) == {"musiq": 7.0, "niqe": 7.0, "brisque": -2.0}
    assert options["musiq"]["pretrained"] == "koniq10k"
    assert options["niqe"]["color_space"] == "yiq"
    assert options["niqe"]["crop_border"] == 0
    for model in models.values():
        arguments, grad_enabled, training = model.calls[0]
        assert arguments[0].shape == (1, 3, 192, 288)
        assert arguments[0].min() == arguments[0].max() == 0.5
        assert not grad_enabled and not training
    provenance = evaluator.provenance()
    assert provenance["external_resize"] is False
    assert provenance["metrics"]["musiq"]["lower_is_better"] is False
    assert provenance["metrics"]["niqe"]["lower_is_better"] is True
    assert provenance["metrics"]["brisque"]["lower_is_better"] is True
    assert provenance["versions"]["pyiqa"] == "0.1.15"


def test_disabled_models_need_no_torch_or_optional_backend(monkeypatch):
    monkeypatch.setattr(backends, "_dependency", lambda *args: pytest.fail("Unexpected dependency load"))
    evaluator = backends.ImageQualityModels(lpips=False)
    assert evaluator.score(np.zeros((1, 1, 3), dtype=np.float32)) == {}
    assert evaluator.provenance()["metrics"] == {}


@pytest.mark.parametrize("image", [
    np.zeros((20, 20), np.float32),
    np.zeros((20, 20, 4), np.float32),
    np.zeros((20, 20, 3), np.uint8),
    np.full((20, 20, 3), np.nan),
    np.full((20, 20, 3), -0.001),
    np.full((20, 20, 3), 1.001),
])
def test_invalid_image_protocol_is_rejected_before_dependency_load(image, monkeypatch):
    monkeypatch.setattr(backends, "_dependency", lambda *args: pytest.fail("Unexpected dependency load"))
    with pytest.raises(ValueError, match="RGB"):
        backends.ImageQualityModels().score(image, image)


def test_lpips_requires_aligned_reference_and_usable_size(fake_libraries):
    image = np.zeros((20, 20, 3), np.float32)
    evaluator = backends.ImageQualityModels()
    with pytest.raises(ValueError, match="ground-truth"):
        evaluator.score(image)
    with pytest.raises(ValueError, match="identical dimensions"):
        evaluator.score(image, image[:19])
    with pytest.raises(ValueError, match=">=16"):
        evaluator.score(image[:15], image[:15])


@pytest.mark.parametrize("metric,size,match", [
    ("niqe", (96, 96), "two complete"),
    ("niqe", (95, 1000), "two complete"),
    ("brisque", (15, 32), ">=16"),
    ("musiq", (31, 64), ">=32"),
])
def test_nr_small_image_guardrails(metric, size, match, fake_libraries):
    with pytest.raises(ValueError, match=match):
        backends.ImageQualityModels(lpips=False, nr_metrics=[metric]).score(np.zeros((*size, 3), np.float32))


def test_niqe_accepts_two_full_blocks_without_resizing(fake_libraries):
    evaluator = backends.ImageQualityModels(lpips=False, nr_metrics=["niqe"])
    assert evaluator.score(np.zeros((96, 192, 3), np.float32)) == {"niqe": 7.0}


@pytest.mark.parametrize("kwargs", [{"nr_metrics": "niqe"}, {"nr_metrics": ["fake"]},
                                    {"nr_metrics": ["niqe", "niqe"]}, {"device": "auto"},
                                    {"device": "cuda:-1"}, {"lpips": "yes"}])
def test_invalid_backend_configuration(kwargs):
    with pytest.raises(ValueError):
        backends.ImageQualityModels(**kwargs)


def test_requested_cuda_is_not_silently_replaced_by_cpu(fake_libraries, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    evaluator = backends.ImageQualityModels(device="cuda")
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        evaluator.score(np.zeros((16, 16, 3), np.float32), np.zeros((16, 16, 3), np.float32))


def test_wrong_pyiqa_version_fails_explicitly(fake_libraries, monkeypatch):
    monkeypatch.setattr(backends, "_version", lambda name: "0.1.13")
    with pytest.raises(RuntimeError, match="require pyiqa==0.1.15"):
        backends.ImageQualityModels(lpips=False, nr_metrics=["niqe"]).score(np.zeros((192, 192, 3), np.float32))


def test_nonfinite_backend_output_cannot_become_zero(fake_libraries):
    models, _ = fake_libraries
    evaluator = backends.ImageQualityModels(lpips=False, nr_metrics=["niqe"])
    evaluator._load()
    models["niqe"].output = float("nan")
    with pytest.raises(ValueError, match="undefined/nonfinite"):
        evaluator.score(np.zeros((192, 192, 3), np.float32))


def test_checkpoint_provenance_hashes_actual_bytes(tmp_path):
    path = tmp_path / "weights.pt"
    path.write_bytes(b"abc")
    record = backends._checkpoint(path)
    assert record["bytes"] == 3
    assert record["sha256"] == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert backends._checkpoint(tmp_path / "missing.pt")["available"] is False


def test_missing_optional_dependency_has_install_instructions(monkeypatch):
    def unavailable(name):
        raise ImportError("optional dependency absent")
    monkeypatch.setattr(backends.importlib, "import_module", unavailable)
    with pytest.raises(RuntimeError, match="Install requested backend"):
        backends._dependency("unavailable", "Install requested backend")


def test_ocr_keeps_internal_lines_and_uses_only_supplied_crop(monkeypatch):
    observed = {}

    def recognize(image, **kwargs):
        observed.update(size=image.size, pixel=image.getpixel((0, 0)), **kwargs)
        return "SPEED\nLIMIT\n35\n\x0c"

    library = SimpleNamespace(image_to_string=recognize, TesseractNotFoundError=FileNotFoundError,
                              TesseractError=RuntimeError)
    monkeypatch.setattr(backends, "_dependency", lambda *args: library)
    result = backends.ocr_text(np.full((24, 30, 3), 0.5, np.float32), language="eng", config="--psm 6")
    assert result == "SPEED\nLIMIT\n35"
    assert observed == {"size": (30, 24), "pixel": (128, 128, 128), "lang": "eng", "config": "--psm 6"}


def test_ocr_missing_system_engine_is_actionable(monkeypatch):
    def recognize(*args, **kwargs):
        raise FileNotFoundError("no tesseract")
    library = SimpleNamespace(image_to_string=recognize, TesseractNotFoundError=FileNotFoundError,
                              TesseractError=RuntimeError)
    monkeypatch.setattr(backends, "_dependency", lambda *args: library)
    with pytest.raises(RuntimeError, match="manually verified"):
        backends.ocr_text(np.zeros((20, 20, 3), np.float32))
