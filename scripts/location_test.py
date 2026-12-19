import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def infer(args, input_dir, geo_dir, out):
    if out.is_dir() and len(list((out / "restored").glob("*.png"))) == len(list(Path(input_dir).glob("*.png"))):
        return
    shutil.rmtree(out, ignore_errors=True)
    cmd = [sys.executable, str(ROOT / "infer_controlnet.py"), "--input_dir", str(input_dir), "--output_dir", str(out),
           "--controlnet_checkpoint", str(args.checkpoint), "--geo_embedding_dim", "256",
           "--geo_embeddings_dir", str(geo_dir), "--mixed_precision", args.mixed_precision, "--resolution", "512",
           "--seed", "42", "--prompt", "enhance this low-light image"]
    if args.local_files_only:
        cmd.append("--local_files_only")
    subprocess.run(cmd, check=True, cwd=ROOT)


def load(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255


def change(a_dir, b_dir, names):
    return [float(np.abs(load(a_dir / n) - load(b_dir / n)).mean() * 255) for n in names]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--bundle", type=Path, required=True, help="Evaluation bundle with input/ and geo/")
    p.add_argument("--geo_train_dir", type=Path, required=True, help="Geo training-set embeddings (manifest.json)")
    p.add_argument("--val_dir", type=Path, required=True, help="Argoverse validation pairs: input/ and output/")
    p.add_argument("--geo_val_dir", type=Path, required=True, help="Their embeddings (manifest.json)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mixed_precision", default="bf16", choices=["no", "fp16", "bf16"])
    p.add_argument("--local_files_only", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    result = {}

    # Test 1: our photos, one Miami vector for all.
    train = json.loads((a.geo_train_dir / "manifest.json").read_text())["records"]
    miami = next(r for r in train if 25 < r["latitude"] < 26.5)
    wrong = a.out / "geo-miami"
    shutil.rmtree(wrong, ignore_errors=True)
    wrong.mkdir()
    for f in (a.bundle / "geo").glob("*.npy"):
        shutil.copy(a.geo_train_dir / miami["file"], wrong / f.name)
    infer(a, a.bundle / "input", a.bundle / "geo", a.out / "photos-true")
    infer(a, a.bundle / "input", wrong, a.out / "photos-miami")
    names = sorted(p.name for p in (a.out / "photos-true" / "restored").glob("*.png"))
    d = change(a.out / "photos-true" / "restored", a.out / "photos-miami" / "restored", names)
    result["photos"] = {"photos": len(d), "miami_key": miami["key"], "miami_lat_lon": [miami["latitude"], miami["longitude"]],
                        "mean_change_255": round(float(np.mean(d)), 4), "max_change_255": round(max(d), 4)}

    # Test 2: Argoverse validation scenes, a vector from another city.
    recs = json.loads((a.geo_val_dir / "manifest.json").read_text())["records"]
    order = sorted(recs, key=lambda r: r["latitude"])
    n = len(order)
    swapped = a.out / "geo-val-swapped"
    shutil.rmtree(swapped, ignore_errors=True)
    swapped.mkdir()
    for i, r in enumerate(order):
        shutil.copy(a.geo_val_dir / order[(i + n // 2) % n]["file"], swapped / r["file"])
    infer(a, a.val_dir / "input", a.geo_val_dir, a.out / "val-true")
    infer(a, a.val_dir / "input", swapped, a.out / "val-swapped")
    names = sorted(p.name for p in (a.out / "val-true" / "restored").glob("*.png"))
    mse = {tag: float(np.mean([((load(a.out / f"val-{tag}" / "restored" / x) - load(a.val_dir / "output" / x)) ** 2).mean()
                               for x in names])) for tag in ("true", "swapped")}
    d = change(a.out / "val-true" / "restored", a.out / "val-swapped" / "restored", names)
    result["argoverse_val"] = {"scenes": len(d), "mean_change_255": round(float(np.mean(d)), 4),
                               "max_change_255": round(max(d), 4), "mse_true": round(mse["true"], 6),
                               "mse_swapped": round(mse["swapped"], 6)}
    (a.out / "location_test.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
