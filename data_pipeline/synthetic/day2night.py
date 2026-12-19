import sys
from pathlib import Path

import numpy as np
import scipy.io

D2N = None
LocalLight = generate_random_light = None


def configure(day2night_dir):
    """Import the relighting helpers from a clone of SamsungLabs/day-to-night."""
    global D2N, LocalLight, generate_random_light
    D2N = Path(day2night_dir).resolve()
    if str(D2N) not in sys.path:
        sys.path.insert(0, str(D2N))
    from utils.relight import LocalLight, generate_random_light  # noqa: F811
    globals().update(LocalLight=LocalLight, generate_random_light=generate_random_light)


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def night_illuminants():
    data = scipy.io.loadmat(str(D2N / "utils" / "gray_card_illum_dict.mat"))["night_dict"].astype(float)
    data = data / data[:, 1:2]  # normalise by green, as prepare_data.py does
    return data.mean(0), np.cov(data.T)


def gaussian(H, W, cy, cx, sy, sx):
    y = np.arange(H, dtype=np.float32)[:, None]
    x = np.arange(W, dtype=np.float32)[None, :]
    return np.exp(-0.5 * (((y - cy) / max(sy, 1)) ** 2 + ((x - cx) / max(sx, 1)) ** 2))


def disk(H, W, cy, cx, ry, rx, soft=0.25):
    y = np.arange(H, dtype=np.float32)[:, None]
    x = np.arange(W, dtype=np.float32)[None, :]
    d = np.sqrt(((y - cy) / max(ry, 1)) ** 2 + ((x - cx) / max(rx, 1)) ** 2)
    return np.clip((1 + soft - d) / soft, 0, 1)


def sign_mask(rgb, box, feather=1.5, return_ok=False):
    """Soft mask of the sign plate inside its box (GrabCut from the box); ellipse if GrabCut fails.
    return_ok=True also returns whether GrabCut succeeded (False = ellipse fallback)."""
    import cv2
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    mask = np.zeros((H, W), np.uint8)
    img = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)[..., ::-1].copy()
    try:
        pad = 2
        rect = (max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad) - max(0, x0 - pad), min(H, y1 + pad) - max(0, y0 - pad))
        bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(img, mask, rect, bg, fg, 5, cv2.GC_INIT_WITH_RECT)
        m = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.float32)
    except cv2.error:
        m = np.zeros((H, W), np.float32)
    box_area = max(1, (x1 - x0) * (y1 - y0))
    ok = m.sum() >= 0.3 * box_area
    if not ok:                                   # GrabCut missed: fall back to an ellipse in the box
        m = (disk(H, W, (y0 + y1) / 2, (x0 + x1) / 2, (y1 - y0) / 2, (x1 - x0) / 2, soft=0.05) > 0.5).astype(np.float32)
    else:                                        # keep the biggest blob only (the plate, not bits of background)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
        if n > 2:
            m = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), feather)
    return (m, ok) if return_ok else m


LAMP_COLOURS = [np.array([1.0, 0.62, 0.28]), np.array([1.0, 0.85, 0.6]), np.array([0.95, 0.97, 1.0])]  # sodium, warm LED, cool LED


def plan_light_sources(detections, H, W, linear, rng, sign_box=None):
    """Turn detector boxes into emitters: list of dicts (kind, cy, cx, ry, rx, colour)."""
    out = []
    for d in detections or []:
        x0, y0, x1, y1 = d["box"]
        if sign_box is not None:                    # the sign itself is sometimes taken for a light
            sx0, sy0, sx1, sy1 = sign_box
            ix = max(0, min(x1, sx1) - max(x0, sx0)) * max(0, min(y1, sy1) - max(y0, sy0))
            if ix > 0.3 * (x1 - x0) * (y1 - y0):
                continue
        w, h = x1 - x0, y1 - y0
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if d["kind"] == "street_lamp":
            if h >= 1.5 * w:                        # whole pole detected: lamp head sits at the top
                r = max(3, min(w * 0.6, H * 0.012))
                cy, cx = y0 + r, cx
            elif w * h < 0.004 * H * W:             # small box: the lamp head itself
                r = max(3, min(w, h) * 0.4)
            else:
                continue                            # big wide box: unreliable
            if cy > 0.6 * H:
                continue                            # lamps are high up; low boxes are cars etc.
            out.append(dict(kind="street_lamp", cy=cy, cx=cx, ry=r * 0.6, rx=r,
                            colour=LAMP_COLOURS[rng.randrange(3)]))
        elif d["kind"] in ("headlight", "taillight"):
            if max(w, h) > 0.15 * W:                # a whole bumper / rear end / hood, not a lamp
                continue
            ry, rx = h * 0.35, w * 0.4
            k = min(1.0, 0.025 * W / max(ry, rx))   # real lamps here are ~6-10 px; cap the core at ~13 px
            colour = np.array([0.92, 0.97, 1.0]) if d["kind"] == "headlight" else np.array([1.0, 0.06, 0.03])
            out.append(dict(kind=d["kind"], cy=cy, cx=cx, ry=ry * k, rx=rx * k, colour=colour))
        elif d["kind"] == "traffic_light":
            vertical = h >= w
            n = 3
            cells = [(y0 + h * (i + 0.5) / n, cx) if vertical else (cy, x0 + w * (i + 0.5) / n) for i in range(n)]
            # pick the lens that already looks lit in daylight, else a random one
            def score(c, ch):
                yy, xx = int(np.clip(c[0], 0, H - 1)), int(np.clip(c[1], 0, W - 1))
                px = linear[max(0, yy - 2):yy + 3, max(0, xx - 2):xx + 3].reshape(-1, 3).mean(0)
                return px[ch] - px.mean()
            red, green = score(cells[0], 0), score(cells[-1], 1)
            if max(red, green) > 0.03:
                idx = 0 if red >= green else n - 1
            else:
                idx = rng.choice([0, 1, n - 1])
            colour = [np.array([1.0, 0.08, 0.04]), np.array([1.0, 0.55, 0.05]), np.array([0.1, 1.0, 0.55])][min(idx, 2)]
            r = min((w if vertical else h) * 0.25, 0.015 * W)
            out.append(dict(kind="traffic_light", cy=cells[idx][0], cx=cells[idx][1], ry=r, rx=r, colour=colour))
    return out


def synth_night_strong(rgb, rng, illum_mean, illum_cov, sign_box=None, detections=None, num_lights=4, num_sat_lights=4,
                       dim=(0.015, 0.04), light_gain=(0.03, 0.12), sign_level=(0.12, 0.25), sign_plate=(0.35, 0.55),
                       sky_dim=0.15, noise=0.004):
    """Night version for display: strong global dim (3-4 stops) and additive coloured lights.
    illumination = ambient + sum(gain_i * colour_i * mask_i); output = linear_day * illumination.
    Uses the repo's night illuminant statistics and its Gaussian light shapes. Detected street lamps, head/tail lights
    and traffic lights (light_sources.py) are switched on: an emitter + halo, and light cast onto the scene."""
    np.random.seed(rng.randrange(2**31))
    linear = srgb_to_linear(rgb)
    H, W = linear.shape[:2]
    # Sky is a light source in daytime photos: bright, low-saturation or blue pixels in the upper frame get darker.
    bright = linear.max(2)
    sat = linear.max(2) - linear.min(2)
    blue = (linear[..., 2] > linear[..., 0] * 1.05)
    rows = np.linspace(1.0, 0.0, H)[:, None] ** 0.7
    sky = np.clip((bright - 0.2) / 0.3, 0, 1) * np.where(blue | (sat < 0.12), 1.0, 0.3) * rows
    plate, plate_ok = sign_mask(rgb, sign_box, return_ok=True) if sign_box is not None else (None, False)
    if plate is not None:                                    # a white sign is not sky
        sky = sky * (1 - plate)
    linear_dimmed = linear * (1 - (1 - sky_dim) * sky[..., None])
    sources = plan_light_sources(detections, H, W, linear, rng, sign_box)
    n_random = max(1, num_lights - len(sources) // 2)        # fewer made-up lights when real ones are present
    n_bulbs = max(0, num_sat_lights - len(sources))
    illums = np.clip(np.random.multivariate_normal(illum_mean, illum_cov, n_random + n_bulbs + 1), 0.05, None)
    avg = illums.mean(0)
    wb = avg / avg[1]                                        # camera white balance divides by this later
    illumination = np.ones_like(linear) * rng.uniform(*dim) * illums[0][None, None, :]
    for i in range(1, n_random):
        light = generate_random_light(id_=i, illuminant=illums[i], image_shape=(H, W), min_light_size=0.15, max_light_size=0.45)
        illumination += rng.uniform(*light_gain) * light.get_translated_mask((H, W))[..., None] * illums[i][None, None, :]
    # light cast by real sources onto the scene (multiplicative, before white balance)
    for s in sources:
        c = s["colour"] * wb
        if s["kind"] == "street_lamp":                       # pool of light below the lamp
            drop = rng.uniform(0.15, 0.3) * H
            pool = gaussian(H, W, s["cy"] + drop, s["cx"], drop * 0.9, drop * 0.8)
            illumination += rng.uniform(0.15, 0.35) * pool[..., None] * c
        elif s["kind"] == "headlight":                       # beam spreading down toward the road/camera
            pool = gaussian(H, W, s["cy"] + 0.08 * H, s["cx"], 0.07 * H, 0.12 * W)
            illumination += rng.uniform(0.15, 0.3) * pool[..., None] * c
        elif s["kind"] == "taillight":
            pool = gaussian(H, W, s["cy"] + 3 * s["ry"], s["cx"], 4 * s["ry"], 5 * s["rx"])
            illumination += 0.05 * pool[..., None] * c
        else:                                                # traffic light: faint coloured spill
            pool = gaussian(H, W, s["cy"], s["cx"], 6 * s["ry"], 6 * s["rx"])
            illumination += 0.04 * pool[..., None] * c
    if sign_box is not None:                                 # light on the sign, scaled so it is lit but not burnt out
        x0, y0, x1, y1 = [int(v) for v in sign_box]
        x0, y0 = min(max(x0, 0), W - 2), min(max(y0, 0), H - 2)     # boxes can poke outside the crop
        x1, y1 = min(max(x1, x0 + 2), W), min(max(y1, y0 + 2), H)
        side = int(max(x1 - x0, y1 - y0) * 3)
        light = LocalLight(id_=99, color=illums[-1], scale=1.0, location=[int((y0 + y1) / 2), int((x0 + x1) / 2)],
                           size=[side, side])
        sign_lum = float(np.percentile(linear[y0:y1, x0:x1].max(2), 90))
        gain = np.clip(rng.uniform(*sign_level) / max(sign_lum, 0.05) / illums[-1][1], 0.1, 1.2)
        illumination += gain * light.get_translated_mask((H, W))[..., None] * illums[-1][None, None, :]
        # the plate itself is retro-reflective: brighten only the sign's own pixels, up to a set level
        if not plate_ok:                                     # no clean plate cut-out: boosting an ellipse
            plate = np.zeros_like(plate)                     # would light a visible disc of background
        lit = float(np.percentile((linear * illumination)[y0:y1, x0:x1].max(2), 90))
        boost = max(0.0, rng.uniform(*sign_plate) - lit) / max(sign_lum, 0.05)
        illumination += boost * plate[..., None] * (wb / wb[1])[None, None, :]
    night = linear_dimmed * illumination
    for k in range(n_bulbs):  # small saturated bulbs, as in the repo
        bulb = generate_random_light(id_=100 + k, illuminant=illums[n_random + k], image_shape=(H, W),
                                     min_light_size=0.02, max_light_size=0.05, sat=True)
        night += rng.uniform(1, 3) * bulb.get_translated_mask((H, W))[..., None] * illums[n_random + k][None, None, :]
    night = night / wb[None, None, :]
    # emitters and halos, added after white balance so their colour is what we chose
    for s in sources:
        core = disk(H, W, s["cy"], s["cx"], s["ry"], s["rx"])
        r = max(s["ry"], s["rx"])
        halo_scale = {"street_lamp": 2.5, "headlight": 1.8, "taillight": 1.8, "traffic_light": 2.0}[s["kind"]]
        sigma = min(r * halo_scale, 0.03 * W)
        halo = gaussian(H, W, s["cy"], s["cx"], sigma, sigma)
        strength = {"street_lamp": 0.45, "headlight": 0.35, "taillight": 0.25, "traffic_light": 0.25}[s["kind"]]
        night += (3.0 * core[..., None] + strength * halo[..., None]) * s["colour"]
    night = night + np.random.normal(0, noise, night.shape) * np.sqrt(np.clip(night, 1e-4, 1))  # mild shot noise
    return linear_to_srgb(np.clip(night, 0, 1)), {"avg_illuminant": avg.round(3).tolist(),
                                                  "sources": [{k: (v.round(3).tolist() if isinstance(v, np.ndarray) else round(float(v), 1) if k != "kind" else v)
                                                               for k, v in s.items()} for s in sources]}
