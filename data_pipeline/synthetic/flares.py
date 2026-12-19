import sys
from pathlib import Path

import numpy as np
from PIL import ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from augment_flares import collect_flares, make_candidate, sample_light_color, to_array  # noqa: E402,F401
from make_flare_variants import glare_fraction  # noqa: E402,F401

WEIGHT = {"street_lamp": 3, "headlight": 3, "traffic_light": 1.5, "taillight": 1}  # which lights flare most


def bright_spots_off_sign(image, sign_box, count=3, spacing=40):
    """Brightest spots, ignoring the (lit) sign plate and a margin around it: a sign is not a light source."""
    values = to_array(image.filter(ImageFilter.GaussianBlur(2)))
    brightness = values @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    if sign_box is not None:
        x0, y0, x1, y1 = sign_box
        mx, my = 0.5 * (x1 - x0), 0.5 * (y1 - y0)
        brightness[max(0, int(y0 - my)):int(y1 + my) + 1, max(0, int(x0 - mx)):int(x1 + mx) + 1] = 0
    spots = []
    for index in np.argsort(brightness, axis=None)[::-1]:
        y, x = np.unravel_index(index, brightness.shape)
        if all((x - sx) ** 2 + (y - sy) ** 2 >= spacing ** 2 for sx, sy in spots):
            spots.append((int(x), int(y)))
            if len(spots) == count:
                break
    return spots


def pick_light(sources, image, rng, sign_box=None):
    if sources:
        w = np.array([WEIGHT[s["kind"]] for s in sources], float)
        s = sources[int(rng.choice(len(sources), p=w / w.sum()))]
        x = int(np.clip(s["cx"], 0, image.width - 1))
        y = int(np.clip(s["cy"], 0, image.height - 1))
        return (x, y), s["kind"]
    spots = bright_spots_off_sign(image, sign_box)
    return spots[int(rng.integers(len(spots)))], "brightest_spot"
