import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def load(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", type=Path, required=True, help="Evaluation bundle with target/ and splits.json")
    p.add_argument("--outputs", type=Path, required=True, help="<outputs>/<model>/<seed_dir>/restored/<key>.png")
    p.add_argument("--models", nargs="+", default=["base", "run2", "run4", "geo", "run5"])
    p.add_argument("--seed_dir", default="seed42")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    keys = json.loads((a.bundle / "splits.json").read_text())["all"]
    result = {}
    for m in a.models:
        before, after = [], []
        for k in keys:
            t = load(a.bundle / "target" / f"{k}.png")
            o = load(a.outputs / m / a.seed_dir / "restored" / f"{k}.png")
            g = (o * t).sum((0, 1)) / np.maximum((o * o).sum((0, 1)), 1e-9)
            before.append(((o - t) ** 2).mean())
            after.append(((np.clip(o * g, 0, 1) - t) ** 2).mean())
        b, c = float(np.mean(before)), float(np.mean(after))
        result[m] = {"photos": len(keys), "mse": round(b, 4), "mse_gain_matched": round(c, 4),
                     "drop_percent": round(100 * (1 - c / b), 1)}
        print(f"{m:5s} MSE {b:.4f} -> {c:.4f} after gain matching ({result[m]['drop_percent']}% lower), {len(keys)} photos")
    out = a.out or a.outputs / "brightness_check.json"
    out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
