"""Aggregation of per-model evaluator reports: statistics, groups and paired comparisons."""
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("aggregate_evaluation", ROOT / "scripts" / "aggregate_evaluation.py")
aggregate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aggregate)


def test_sign_test_matches_binomial_values():
    assert aggregate.sign_test(0, 0) is None
    assert aggregate.sign_test(5, 0) == 2 / 32
    assert aggregate.sign_test(3, 3) == 1.0


def test_values_parse_like_the_evaluator_writes_them():
    assert aggregate.number("Infinity") == math.inf
    assert aggregate.number("") is None and aggregate.number("True") is None
    assert aggregate.number("0.25") == 0.25


def test_infinite_scores_stay_visible_instead_of_being_averaged():
    rng = np.random.default_rng(0)
    stats = aggregate.describe([1.0, math.inf], rng)
    assert stats["mean"] == math.inf and stats["infinite_values"] == 1
    stats = aggregate.describe([1.0, 2.0, 3.0], rng)
    assert stats["mean"] == 2.0 and stats["median"] == 2.0 and stats["ci_low"] <= 2.0 <= stats["ci_high"]


def write_report(folder, scores):
    folder.mkdir(parents=True)
    with (folder / "scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["key", "psnr", "lpips_vgg"])
        writer.writeheader()
        for key, (psnr, lpips) in scores.items():
            writer.writerow({"key": key, "psnr": psnr, "lpips_vgg": lpips})
    (folder / "per_image.json").write_text(json.dumps({"images": [{"key": k, "signs": []} for k in scores]}))


def test_groups_and_paired_wins_follow_metric_direction(tmp_path, monkeypatch):
    bundle = tmp_path / "eval61"
    for name in ("input", "sign_mask"):
        (bundle / name).mkdir(parents=True)
    for key in ("a", "b", "c"):
        Image.new("RGB", (16, 16)).save(bundle / "input" / f"{key}.png")
        Image.new("L", (16, 16), 255).save(bundle / "sign_mask" / f"{key}.png")
    (bundle / "splits.json").write_text(json.dumps({"all": ["a", "b", "c"], "subset": ["a", "b"], "notes": "n"}))
    write_report(tmp_path / "eval" / "base", {"a": (20, 0.3), "b": (20, 0.3), "c": (20, 0.3)})
    # Better PSNR (higher) and better LPIPS (lower) on a and b, worse on c.
    write_report(tmp_path / "eval" / "model", {"a": (22, 0.2), "b": (21, 0.1), "c": (19, 0.4)})
    monkeypatch.setattr(sys, "argv", ["x", "--eval_dir", str(tmp_path / "eval"), "--models", "base", "model",
                                      "--bundle", str(bundle), "--out", str(tmp_path / "report")])
    aggregate.main()
    with (tmp_path / "report" / "paired_vs_base_all.csv").open() as stream:
        rows = {row["metric"]: row for row in csv.DictReader(stream)}
    assert (rows["psnr"]["wins"], rows["psnr"]["losses"]) == ("2", "1")
    assert (rows["lpips_vgg"]["wins"], rows["lpips_vgg"]["losses"]) == ("2", "1")
    assert float(rows["psnr"]["mean_difference"]) == pytest.approx(2 / 3)  # (+2 +1 -1) / 3
    with (tmp_path / "report" / "summary_subset.csv").open() as stream:
        subset = [row for row in csv.DictReader(stream) if row["model"] == "model" and row["metric"] == "psnr"]
    assert subset[0]["n"] == "2" and float(subset[0]["mean"]) == 21.5
    assert "Group `subset` (2 photos)" in (tmp_path / "report" / "report.md").read_text()
