import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest
import torch

from lucid_controlnet.data import PairedSigns
from lucid_controlnet.geography import GeoEmbeddings
from scripts.prepare_geo_embeddings import read_locations, prepare_embeddings, extract_locations_from_manifest
import train_controlnet
import infer_controlnet


def image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (100, 120, 140)).save(path)


def locations(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["key", "latitude", "longitude"])
        writer.writerows(rows)


def test_geographic_dataset_keeps_image_vector_pairing_and_returns_independent_tensors(tmp_path):
    for key, value in (("north/a.1", 1), ("south/a.1", 2)):
        image(tmp_path / "input" / f"{key}.png")
        image(tmp_path / "target" / f"{key}.png")
        vector_path = tmp_path / "geo" / f"{key}.npy"
        vector_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(vector_path, np.full(256, value, np.float32))
    data = PairedSigns(tmp_path / "input", tmp_path / "target", resolution=64, training=True,
                       geo_embeddings_dir=tmp_path / "geo", geo_embedding_dim=256)
    assert data[0]["key"] == "north/a.1"
    assert torch.equal(data[0]["geo_embedding"], torch.ones(256))
    assert torch.equal(data[1]["geo_embedding"], torch.full((256,), 2.0))
    data[0]["geo_embedding"].zero_()
    assert data[0]["geo_embedding"].sum() == 256


@pytest.mark.parametrize("vector", [np.zeros(256), np.ones(255), np.ones((1, 256)),
                                    np.full(256, np.nan), np.full(256, np.inf), np.ones(256, dtype=int)])
def test_invalid_geo_vectors_fail_before_training(tmp_path, vector):
    np.save(tmp_path / "a.npy", vector)
    with pytest.raises(ValueError, match="Geographic embedding"):
        GeoEmbeddings(tmp_path, ["a"], 256)


def test_missing_or_extra_geo_vectors_fail(tmp_path):
    np.save(tmp_path / "extra.npy", np.ones(256))
    with pytest.raises(ValueError, match="Unmatched geographic.*Missing.*a.*extra"):
        GeoEmbeddings(tmp_path, ["a"], 256)


def test_hidden_images_do_not_break_geo_pairing(tmp_path):
    image(tmp_path / "input/a.png")
    image(tmp_path / "input/.hidden.png")
    image(tmp_path / "input/__MACOSX/a.png")
    geo = tmp_path / "geo"
    geo.mkdir()
    np.save(geo / "a.npy", np.ones(256, np.float32))
    data = PairedSigns(tmp_path / "input", resolution=64, geo_embeddings_dir=geo, geo_embedding_dim=256)
    assert data.keys == ["a"]


@pytest.mark.parametrize("rows,match", [
    ([("a", 91, 0)], "Invalid WGS84"),
    ([("a", 0, -181)], "Invalid WGS84"),
    ([("a", "nan", 0)], "Invalid WGS84"),
    ([("a", 1, 2), ("a.png", 1, 2)], "Duplicate location"),
    ([("b", 1, 2)], "Unmatched locations"),
    ([("../a", 1, 2)], "Invalid relative"),
])
def test_invalid_csv_fails(tmp_path, rows, match):
    source = tmp_path / "locations.csv"
    locations(source, rows)
    with pytest.raises(ValueError, match=match):
        read_locations(source, ["a"])


def test_csv_preserves_an_exact_key_that_happens_to_end_in_an_image_extension(tmp_path):
    source = tmp_path / "locations.csv"
    locations(source, [("a.png", 44, -93)])
    assert read_locations(source, ["a.png"])[0]["key"] == "a.png"


def test_embedding_generation_uses_lon_lat_and_validates_cache(tmp_path):
    source = tmp_path / "source"
    image(source / "input" / "a.png")
    image(source / "input" / "nested" / "b.png")
    csv_path = source / "locations.csv"
    locations(csv_path, [("nested/b.png", 33.4484, -112.074), ("a", 44.9778, -93.265)])
    original = csv_path.read_bytes()
    calls = []

    def encoder(coords):
        calls.append(coords.clone())
        assert coords.dtype == torch.float64 and not torch.is_grad_enabled()
        return torch.cat([coords, torch.ones(len(coords), 254)], dim=1)

    cache = tmp_path / "cache"
    manifest = prepare_embeddings(source / "input", csv_path, cache, encoder=encoder)
    assert torch.equal(calls[0], torch.tensor([[-93.265, 44.9778], [-112.074, 33.4484]], dtype=torch.float64))
    assert manifest["embedding_dim"] == 256
    assert manifest["encoder"]["normalization"] == "L2"
    assert csv_path.read_bytes() == original
    np.testing.assert_allclose(np.linalg.norm(np.load(cache / "a.npy")), 1.0, rtol=1e-6)
    assert prepare_embeddings(source / "input", csv_path, cache, encoder=encoder) == manifest
    assert GeoEmbeddings(cache, ["a", "nested/b"], 256).manifest == manifest
    assert len(calls) == 1
    np.save(cache / "a.npy", np.ones(256))
    with pytest.raises(ValueError, match="SHA256"):
        prepare_embeddings(source / "input", csv_path, cache, encoder=encoder)
    with pytest.raises(ValueError, match="SHA256"):
        GeoEmbeddings(cache, ["a", "nested/b"], 256)


def test_changed_coordinates_cannot_silently_reuse_cache(tmp_path):
    source = tmp_path / "source"
    image(source / "input" / "a.png")
    csv_path = source / "locations.csv"
    locations(csv_path, [("a", 44, -93)])
    cache = tmp_path / "cache"
    prepare_embeddings(source / "input", csv_path, cache, encoder=lambda c: torch.ones(len(c), 256))
    locations(csv_path, [("a", 33, -112)])
    with pytest.raises(ValueError, match="do not match these coordinates"):
        prepare_embeddings(source / "input", csv_path, cache)


def test_exif_gps_is_read_from_original_input_not_target_or_staged_png(tmp_path):
    from PIL.TiffImagePlugin import IFDRational
    original = tmp_path / "original.jpg"
    exif = Image.Exif()
    exif[34853] = {1: "N", 2: (IFDRational(44), IFDRational(30), IFDRational(0)),
                   3: "W", 4: (IFDRational(93), IFDRational(15), IFDRational(0))}
    Image.new("RGB", (64, 64)).save(original, exif=exif)
    before = original.read_bytes()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"splits": {"train": [{"key": "scene/a",
        "sources": {"input": {"path": str(original)}, "target": {"path": "target-must-not-be-opened.png"}}}]}}))
    output = tmp_path / "gps" / "locations.csv"
    assert extract_locations_from_manifest(manifest, "train", output) == 1
    assert read_locations(output, ["scene/a"]) == [{"key": "scene/a", "latitude": 44.5, "longitude": -93.25}]
    assert extract_locations_from_manifest(manifest, "train", output) == 1
    assert original.read_bytes() == before


def test_missing_exif_never_creates_placeholder_coordinates(tmp_path):
    source = tmp_path / "no-gps.png"
    image(source)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"splits": {"train": [{"key": "no-gps", "sources": {"input": {"path": str(source)}}}]}}))
    output = tmp_path / "locations.csv"
    with pytest.raises(ValueError, match="Missing/invalid capture GPS.*no-gps"):
        extract_locations_from_manifest(manifest, "train", output)
    assert not output.exists()


class GeographicTinyRestorer(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        assert kwargs["geo_embedding_dim"] == 256
        self.controlnet = torch.nn.Linear(256, 1, bias=False)
        torch.nn.init.constant_(self.controlnet.weight, 0.0001)
        self.base = torch.nn.Parameter(torch.tensor(0.1), requires_grad=False)
        self.seen = []

    def controlnet_parameters(self):
        return self.controlnet.parameters()

    def forward(self, inputs, geo_embedding=None, return_baseline=False, **kwargs):
        assert geo_embedding.shape == (len(inputs), 256)
        self.seen.append((self.training, geo_embedding.detach().cpu().clone()))
        pred = self.controlnet(geo_embedding).view(-1, 1, 1, 1).expand_as(inputs)
        result = {"enhanced_image": pred}
        if return_baseline:
            result["baseline_image"] = inputs * 0 + self.base
        return result

    def save_controlnet(self, path, metadata=None):
        torch.save(self.controlnet.state_dict(), path)

    def load_controlnet(self, path):
        self.controlnet.load_state_dict(torch.load(path, weights_only=True))


def test_geo_vector_survives_real_training_validation_and_reload_cli(monkeypatch, tmp_path):
    for split, value in (("train", 1), ("val", 2)):
        for folder in ("input", "gt"):
            image(tmp_path / split / folder / "a.png")
        geo = tmp_path / split / "geo"
        geo.mkdir()
        np.save(geo / "a.npy", np.full(256, value, dtype=np.float32))
    created = []
    def factory(**kwargs):
        instance = GeographicTinyRestorer(**kwargs)
        created.append(instance)
        return instance
    monkeypatch.setattr(train_controlnet, "LUCIDControlNetModel", factory)
    monkeypatch.setattr(infer_controlnet, "LUCIDControlNetModel", factory)
    out = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["train_controlnet.py", "--input_dir", str(tmp_path / "train/input"),
        "--target_dir", str(tmp_path / "train/gt"), "--val_dir", str(tmp_path / "val"),
        "--geo_embeddings_dir", str(tmp_path / "train/geo"), "--val_geo_embeddings_dir", str(tmp_path / "val/geo"),
        "--geo_embedding_dim", "256", "--output_dir", str(out), "--resolution", "64", "--cpu",
        "--max_steps", "2", "--lambda_lpips", "0"])
    train_controlnet.main()
    training = [g for active, g in created[0].seen if active]
    validation = [g for active, g in created[0].seen if not active]
    assert len(training) == 2 and all(torch.equal(g, torch.ones(1, 256)) for g in training)
    assert len(validation) == 1 and torch.equal(validation[0], torch.full((1, 256), 2.0))
    assert created[0].base.grad is None
    monkeypatch.setattr(sys, "argv", ["infer_controlnet.py", "--input_dir", str(tmp_path / "val/input"),
        "--geo_embeddings_dir", str(tmp_path / "val/geo"), "--geo_embedding_dim", "256",
        "--controlnet_checkpoint", str(out / "controlnet-000002.pt"), "--output_dir", str(tmp_path / "inference"),
        "--resolution", "64", "--device", "cpu", "--save_baseline"])
    infer_controlnet.main()
    assert torch.equal(created[1].seen[0][1], validation[0])
    assert (tmp_path / "inference/restored/a.png").is_file()


@pytest.mark.parametrize("arguments", [
    ["--geo_embedding_dim", "256"], ["--geo_embeddings_dir", "unused"],
    ["--geo_embedding_dim", "-1"], ["--val_geo_embeddings_dir", "unused"],
    ["--geo_embedding_dim", "256", "--geo_embeddings_dir", "unused", "--val_dir", "unused"],
])
def test_geo_cli_rejects_incomplete_configuration(monkeypatch, arguments):
    monkeypatch.setattr(sys, "argv", ["train_controlnet.py", "--input_dir", "unused", "--target_dir", "unused", *arguments])
    with pytest.raises(SystemExit):
        train_controlnet.parse_args()
