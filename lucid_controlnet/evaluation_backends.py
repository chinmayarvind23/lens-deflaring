"""Optional pretrained IQA and OCR backends, loaded only when requested.

All public image arguments are HWC RGB floating-point arrays in [0, 1]. This
module never resizes, crops, gamma-converts, or silently clips them. LPIPS uses
VGG with explicitly selected v0.1 weights. LUCID selects VGG but leaves the
LPIPS version at its library default. NR metrics use IQA-PyTorch 0.1.15.
NR quality predictions are not probabilities of successful flare removal and
cannot establish that a restored sign's text is correct.
"""
from __future__ import annotations

import hashlib
import importlib
from importlib import metadata
from pathlib import Path

import numpy as np


PYIQA_VERSION = "0.1.15"
NR_METRICS = ("musiq", "niqe", "brisque")
NR_CONFIGS = {
    "musiq": {"pretrained": "koniq10k", "longer_side_lengths": [224, 384],
              "max_seq_len_from_original_res": -1},
    "niqe": {"test_y_channel": True, "color_space": "yiq", "crop_border": 0,
             "version": "original"},
    "brisque": {"test_y_channel": True, "version": "original"},
}
NR_CHECKPOINTS = {
    "musiq": "musiq_koniq_ckpt-e95806b9.pth",
    "niqe": "niqe_modelparameters.mat",
    "brisque": "brisque_svm_weights.pth",
}


def _version(distribution):
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def _rgb(image, name):
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3 or min(array.shape[:2]) < 1:
        raise ValueError(f"{name} must be a nonempty HWC RGB image")
    if not np.issubdtype(array.dtype, np.floating):
        raise ValueError(f"{name} must contain floating-point RGB values in [0, 1]")
    if not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
        raise ValueError(f"{name} must contain finite RGB values in [0, 1]")
    return np.ascontiguousarray(array, dtype=np.float32)


def _dependency(name, install_hint):
    try:
        return importlib.import_module(name)
    except (ImportError, OSError) as error:
        raise RuntimeError(f"Cannot import optional backend {name!r}. {install_hint} "
                           f"Original error: {error}") from error


def _checkpoint(path):
    """Record actual cached bytes rather than treating a mutable URL as a pin."""
    path = Path(path)
    if not path.is_file():
        return {"path": str(path), "available": False}
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path.resolve()), "available": True,
            "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


class ImageQualityModels:
    """Reusable, inference-only LPIPS/NR models for one-image-at-a-time scoring.

    Models load lazily on the first ``score`` call. Explicitly requested metrics
    fail if dependencies, weights, or mathematically usable inputs are missing.
    Disabling every metric keeps PyTorch and all optional backends unloaded.
    """

    def __init__(self, device="cpu", lpips=True, nr_metrics=()):
        if not isinstance(lpips, bool):
            raise ValueError("lpips must be True or False")
        if isinstance(nr_metrics, str):
            raise ValueError("nr_metrics must be a sequence of metric names")
        requested = tuple(nr_metrics)
        if len(set(requested)) != len(requested) or set(requested) - set(NR_METRICS):
            raise ValueError(f"nr_metrics must contain unique names from {NR_METRICS}")
        self.device_name = str(device)
        if self.device_name != "cpu" and not (
                self.device_name == "cuda" or
                self.device_name.startswith("cuda:") and self.device_name[5:].isdigit()):
            raise ValueError("device must be 'cpu', 'cuda', or 'cuda:<index>'")
        self.use_lpips = lpips
        self.nr_metrics = requested
        self.models = {}
        self._torch = None
        self._device = None
        self._files = {}
        self._versions = {}

    def _load(self):
        if self._torch is not None or not (self.use_lpips or self.nr_metrics):
            return
        torch = _dependency("torch", "Install the project's PyTorch runtime first.")
        device = torch.device(self.device_name)
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA was requested but is unavailable; select --device cpu")
            if device.index is not None and device.index >= torch.cuda.device_count():
                raise ValueError(f"CUDA device index {device.index} is unavailable")
        # Publish initialized models only after every requested backend succeeds.
        models, files, versions = {}, {}, {"torch": torch.__version__,
                                          "torchvision": _version("torchvision")}
        if self.use_lpips:
            library = _dependency("lpips", "Install lpips==0.1.4 (requirements-controlnet.txt).")
            model = library.LPIPS(net="vgg", version="0.1", pretrained=True,
                                  pnet_rand=False, eval_mode=True, verbose=False)
            models["lpips_vgg"] = model.to(device).eval().requires_grad_(False)
            versions["lpips"] = _version("lpips")
            files["lpips_vgg"] = [
                Path(library.__file__).parent / "weights" / "v0.1" / "vgg.pth",
                Path(torch.hub.get_dir()) / "checkpoints" / "vgg16-397923af.pth",
            ]
        if self.nr_metrics:
            library = _dependency("pyiqa", "Install requirements-evaluation.txt; do not upgrade the training stack.")
            installed = _version("pyiqa")
            if installed != PYIQA_VERSION:
                raise RuntimeError(f"These NR metric settings require pyiqa=={PYIQA_VERSION}; "
                                   f"installed version is {installed!r}. Install requirements-evaluation.txt.")
            versions["pyiqa"] = installed
            versions["scipy"] = _version("scipy")
            versions["numpy"] = np.__version__
            for name in self.nr_metrics:
                model = library.create_metric(name, device=device, as_loss=False,
                                              **NR_CONFIGS[name])
                models[name] = model.eval().requires_grad_(False)
                files[name] = [Path(torch.hub.get_dir()) / "pyiqa" / NR_CHECKPOINTS[name]]
        self.models, self._files, self._versions = models, files, versions
        self._torch, self._device = torch, device

    def score(self, prediction, ground_truth=None):
        prediction = _rgb(prediction, "prediction")
        if ground_truth is not None:
            ground_truth = _rgb(ground_truth, "ground_truth")
            if prediction.shape != ground_truth.shape:
                raise ValueError("Prediction and ground truth must have identical dimensions")
        if self.use_lpips and ground_truth is None:
            raise ValueError("LPIPS requires a ground-truth image")
        height, width = prediction.shape[:2]
        if self.use_lpips and min(height, width) < 16:
            raise ValueError("LPIPS VGG requires both dimensions >=16; images are not resized")
        if "niqe" in self.nr_metrics and (height // 96) * (width // 96) < 2:
            raise ValueError("NIQE requires at least two complete 96x96 blocks (for covariance); "
                             "use a larger native image, not an upscaled sign crop")
        if "brisque" in self.nr_metrics and min(height, width) < 16:
            raise ValueError("BRISQUE scoring requires both dimensions >=16 for its two scales")
        if "musiq" in self.nr_metrics and min(height, width) < 32:
            raise ValueError("MUSIQ scoring requires both dimensions >=32 for native patches")
        self._load()
        if not self.models:
            return {}
        torch = self._torch
        predicted = torch.from_numpy(prediction.transpose(2, 0, 1).copy()).unsqueeze(0).to(self._device)
        result = {}
        with torch.no_grad():
            for name, model in self.models.items():
                if name == "lpips_vgg":
                    target = torch.from_numpy(ground_truth.transpose(2, 0, 1).copy()).unsqueeze(0).to(self._device)
                    value = model(predicted * 2 - 1, target * 2 - 1)
                else:
                    value = model(predicted)
                if not torch.is_tensor(value) or value.numel() != 1:
                    raise RuntimeError(f"{name} backend returned a non-scalar result")
                number = float(value.detach().cpu().item())
                if not np.isfinite(number):
                    raise ValueError(f"{name} is undefined/nonfinite for this image; "
                                     "degenerate or insufficient image statistics must not be reported as zero")
                result[name] = number
        return result

    def provenance(self):
        """Return protocol and actual initialized backend/checkpoint provenance."""
        metrics = {}
        names = (["lpips_vgg"] if self.use_lpips else []) + list(self.nr_metrics)
        for name in names:
            settings = ({"net": "vgg", "version": "0.1", "input_range": [-1, 1]}
                        if name == "lpips_vgg" else {**NR_CONFIGS[name], "input_range": [0, 1]})
            metrics[name] = {"backend": "lpips" if name == "lpips_vgg" else "pyiqa",
                             "lower_is_better": name != "musiq", "settings": settings,
                             "initialized": name in self.models,
                             "checkpoints": [_checkpoint(path) for path in self._files.get(name, [])]}
        return {"device": self.device_name, "versions": dict(self._versions),
                "external_resize": False, "metrics": metrics,
                "musiq_preprocessing": "Native-resolution patches plus upstream aspect-preserving 224/384 scales; no external resize or original-token cap.",
                "niqe_preprocessing": "YIQ luminance, two scales, complete 96x96 blocks; upstream discards bottom/right incomplete blocks.",
                "nr_scores_are_flare_uncertainty_probabilities": False,
                "nr_note": "Generic image-quality scores do not measure sign correctness or flare coverage.",
                "pyiqa_source": f"https://github.com/chaofengc/IQA-PyTorch/tree/v{PYIQA_VERSION}"}


def ocr_text(image, language="eng", config="--psm 6"):
    """Read a caller-selected sign crop; OCR output is not verified ground truth.

    The caller must crop the intended sign and supply independently verified
    reference text. Internal line breaks are retained. Only Tesseract's terminal
    CR/LF/form-feed characters are removed. No confidence is used as correctness.
    """
    from PIL import Image
    array = _rgb(image, "OCR image")
    if not isinstance(language, str) or not language.strip():
        raise ValueError("OCR language must be a nonempty Tesseract language identifier")
    if not isinstance(config, str):
        raise ValueError("OCR config must be a string")
    library = _dependency("pytesseract", "Install requirements-evaluation.txt and the Tesseract executable.")
    pixels = np.rint(array * 255).astype(np.uint8)
    try:
        output = library.image_to_string(Image.fromarray(pixels),
                                         lang=language, config=config)
    except library.TesseractNotFoundError as error:
        raise RuntimeError("Tesseract executable was not found. Install Tesseract and put it on PATH, "
                           "or provide manually verified generated-image transcripts instead.") from error
    except library.TesseractError as error:
        raise RuntimeError(f"Tesseract OCR failed; check the requested language data and config: {error}") from error
    return output.rstrip("\r\n\f")


def ocr_provenance(language="eng", config="--psm 6"):
    library = _dependency("pytesseract", "Install requirements-evaluation.txt and Tesseract.")
    try:
        version = str(library.get_tesseract_version())
    except library.TesseractNotFoundError as error:
        raise RuntimeError("Tesseract executable was not found on PATH") from error
    return {"engine": "tesseract", "engine_version": version,
            "pytesseract_version": _version("pytesseract"), "language": language,
            "config": config, "input": "caller-provided sign crop, RGB uint8",
            "reference_text_source": "independently verified annotation, never OCR-derived ground truth"}
