import importlib.util
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("flare_psnr", ROOT / "scripts" / "flare_psnr.py")
flare_psnr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(flare_psnr)


def test_masked_psnr_matches_flare7k_definition():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
    b = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
    mask = np.zeros((16, 16))
    mask[4:10, 2:8] = 1
    # Flare7K: mse(a*m, b*m) / (255^2 * sum(m)/(H*W)) == squared error inside the mask / (3 * pixels * 255^2)
    inside = (a[mask > 0].astype(float) - b[mask > 0]) ** 2
    expected = 10 * math.log10(1 / (inside.mean() / 255 ** 2))
    assert math.isclose(flare_psnr.flare7k_masked_psnr(a, b, mask), expected, rel_tol=1e-12)
    assert flare_psnr.flare7k_masked_psnr(a, b, np.zeros((16, 16))) is None
    assert flare_psnr.flare7k_masked_psnr(a, a, mask) == math.inf


def test_colour_mask_round_trips_through_flare7k_decoding():
    light = np.zeros((4, 4), bool)
    light[0, 0] = True
    glare = np.zeros((4, 4), bool)
    glare[0, :2] = glare[1, 1] = True
    masks = flare_psnr.flare7k_extract_mask(flare_psnr.colour_mask(light, glare))
    assert masks["glare"].sum() == 2 and masks["glare"][0, 0] == 0  # light source wins over glare
    assert masks["global"][0, 0] == 0 and masks["global"].sum() == 15
    assert not masks["streak"].any()


def test_light_source_mask_ignores_isolated_hot_pixels():
    image = np.zeros((40, 40, 3), np.uint8)
    image[5, 5] = 255  # single hot pixel: removed by the opening
    image[20:26, 20:26] = 255  # lamp core: kept and dilated
    light = flare_psnr.light_source_mask(image, threshold=0.97, dilate=9)
    assert not light[5, 5]
    assert light[20:26, 20:26].all() and light[17, 17] and not light[10, 10]
