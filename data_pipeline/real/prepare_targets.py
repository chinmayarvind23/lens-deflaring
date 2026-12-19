import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

MIN_CC = 0.80
# Sign boxes (x0, y0, x1, y1 in the 512 px frame) set by hand where the automatic boxes also caught
# re-rendered background (trees, road, lamps) or split a sign. Checked visually on the review sheet.
OVERRIDES = {
    "20261123_180527": [[195, 194, 316, 393]],
    "20261204_171956": [[251, 224, 316, 305]],
    "20261204_172214": [[193, 198, 325, 362]],
    "20261204_172804": [[141, 106, 318, 448]],
    "20261204_172841": [[230, 203, 336, 313]],
    "20261204_174005": [[179, 202, 253, 272], [100, 229, 158, 276]],
    "20261204_175001": [[190, 345, 275, 478]],
    "20261204_175309": [[183, 188, 333, 376]],
    "20261205_222748": [[294, 321, 377, 416]],
    "20261205_222933": [[170, 280, 280, 460]],
    "20261205_223040": [[42, 377, 133, 450]],
    "20261205_223355": [[144, 355, 209, 437]],
    "20261205_223501": [[176, 275, 261, 357]],
    "20261205_223622": [[276, 328, 356, 422]],
    "20261205_223802": [[200, 375, 268, 450]],
    "20261205_224141": [[296, 190, 426, 480]],
    "20261205_222714": [[176, 310, 276, 480]],
    "20261204_173737": [[185, 192, 360, 374]],
    "IMG_4728": [[148, 192, 315, 490]],
}
SIZE = 512


def ecc(fixed, moving, mask=None, iterations=200):
    """Affine warp mapping `moving` onto `fixed` (both BGR uint8). Returns (cc, warp)."""
    g1 = cv2.cvtColor(fixed, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    g2 = cv2.cvtColor(moving, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, 1e-6)
    cc, warp = cv2.findTransformECC(g1, g2, warp, cv2.MOTION_AFFINE, criteria, mask, 5)
    return cc, warp


def warp_to(moving, warp):
    return cv2.warpAffine(moving, warp, (SIZE, SIZE), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def diff_map(a, b):
    d = np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(2)
    return cv2.GaussianBlur(d, (0, 0), 2)


def boxes_from(diff, threshold, min_area, pad):
    binary = (diff > threshold).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    boxes = []
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        boxes.append([int(max(0, x - pad)), int(max(0, y - pad)), int(min(SIZE, x + w + pad)), int(min(SIZE, y + h + pad))])
    return merge(boxes)


def merge(boxes):
    """Merge overlapping boxes until none overlap."""
    changed = True
    while changed:
        changed = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del boxes[j]
                    changed = True
                    break
            if changed:
                break
    return boxes


def feathered(boxes, feather=4):
    mask = np.zeros((SIZE, SIZE), np.float32)
    for x0, y0, x1, y1 in boxes:
        mask[y0:y1, x0:x1] = 1
    if feather:
        mask = cv2.GaussianBlur(mask, (0, 0), feather)
        for x0, y0, x1, y1 in boxes:  # keep the box interior fully replaced
            mask[y0 + feather * 2:y1 - feather * 2, x0 + feather * 2:x1 - feather * 2] = 1
    return mask


def sign_shape(diff, boxes):
    """Within each box, the convex outline of the pixels ChatGPT changed (the sign face), so the
    re-toned background around a sign is not pasted. Falls back to the box if nothing stands out."""
    mask = np.zeros((SIZE, SIZE), np.uint8)
    for x0, y0, x1, y1 in boxes:
        sub = diff[y0:y1, x0:x1]
        threshold = max(15.0, 0.4 * float(np.percentile(sub, 99)))
        binary = cv2.morphologyEx((sub > threshold).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
        region = np.zeros_like(binary)
        for i in range(1, count):
            if stats[i, 4] >= 0.03 * binary.size:
                points = cv2.findNonZero((labels == i).astype(np.uint8))
                cv2.fillConvexPoly(region, cv2.convexHull(points), 1)
        if not region.any():
            region[:] = 1
        mask[y0:y1, x0:x1] |= region
    return cv2.dilate(mask, np.ones((5, 5), np.uint8)).astype(np.float32)


def process(key, args):
    lucid = cv2.imread(str(args.lucid_dir / f"{key}.png"))
    gpt_path = next(p for p in sorted(args.edited_dir.glob(f"{key}.*"))
                    if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})  # skip restore_sign.py's .json
    gpt_raw = cv2.imread(str(gpt_path))
    info = {"key": key, "target_size": gpt_raw.shape[1::-1]}
    if lucid is None or lucid.shape[:2] != (SIZE, SIZE):
        raise ValueError(f"Missing or unexpected LUCID output for {key}")
    if gpt_raw.shape[:2] == (SIZE, SIZE):
        # Group A: edited locally (or untouched); the target already is LUCID + sign.
        diff = diff_map(lucid, gpt_raw)
        boxes = boxes_from(diff, args.local_threshold, 30, 6)
        info.update(group="A", boxes=boxes)
        return gpt_raw, feathered(boxes, 0) if boxes else np.zeros((SIZE, SIZE), np.float32), info
    gpt = cv2.resize(gpt_raw, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    try:
        cc, warp = ecc(lucid, gpt)
    except cv2.error:
        cc = 0.0
    info["cc"] = round(float(cc), 3)
    if cc < MIN_CC:
        info["group"] = "C"
        return None, None, info
    aligned = warp_to(gpt, warp)
    diff = diff_map(lucid, aligned)
    threshold = max(args.min_threshold, float(np.percentile(diff, args.percentile)))
    boxes = OVERRIDES.get(key) or boxes_from(diff, threshold, args.min_area, 8)
    target = lucid.astype(np.float32)
    patch_source = aligned.astype(np.float32)
    # Refine alignment locally for each box so the pasted sign sits exactly on LUCID's.
    refined = aligned.copy()
    for x0, y0, x1, y1 in boxes:
        region = np.zeros((SIZE, SIZE), np.uint8)
        region[max(0, y0 - 16):y1 + 16, max(0, x0 - 16):x1 + 16] = 255
        try:
            _, local = ecc(lucid, aligned, region, 100)
            refined[y0:y1, x0:x1] = warp_to(aligned, local)[y0:y1, x0:x1]
        except cv2.error:
            pass
    patch_source = refined.astype(np.float32)
    shape = sign_shape(diff, boxes)
    mask = np.clip(cv2.GaussianBlur(shape, (0, 0), 1.5) * 1.2, 0, 1)  # soft edge, solid interior
    target = target * (1 - mask[..., None]) + patch_source * mask[..., None]
    info.update(group="B", threshold=round(threshold, 1), boxes=boxes, manual_boxes=key in OVERRIDES)
    return np.clip(target, 0, 255).astype(np.uint8), (mask > 0.5).astype(np.float32), info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=Path, default=Path("data/train"),
                        help="Photo pairs in LUCID's 512 frame: input/, output/ and val/ (as in data/train)")
    parser.add_argument("--lucid_dir", type=Path, required=True, help="Plain LUCID outputs, <key>.png")
    parser.add_argument("--edited_dir", type=Path, required=True, help="Accepted edits saved by restore_sign.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sheet", type=Path, help="Review sheet (default <out>/review.jpg)")
    parser.add_argument("--percentile", type=float, default=97.5)
    parser.add_argument("--min_threshold", type=float, default=25)
    parser.add_argument("--local_threshold", type=float, default=6)
    parser.add_argument("--min_area", type=int, default=150)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; remove it first")
    args.sheet = args.sheet or args.out / "review.jpg"
    log, tiles = [], []
    for split, src in [("train", args.pairs), ("val", args.pairs / "val")]:
        dest = args.out if split == "train" else args.out / "val"
        for path in sorted((src / "input").glob("*.png")):
            key = path.stem
            target, mask, info = process(key, args)
            info["split"] = split
            log.append(info)
            lucid = cv2.imread(str(args.lucid_dir / f"{key}.png"))
            old_path = src / "output" / path.name  # earlier target, shown for dropped photos when present
            old = cv2.resize(cv2.imread(str(old_path)), (SIZE, SIZE)) if old_path.exists() else lucid
            if target is None:
                tiles.append((key, info, lucid, old, None))
                continue
            for name in ("input", "output", "mask"):
                (dest / name).mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest / "input" / path.name)
            cv2.imwrite(str(dest / "output" / path.name), target)
            cv2.imwrite(str(dest / "mask" / path.name), (mask * 255).astype(np.uint8))
            tiles.append((key, info, lucid, target, mask))
    (args.out / "targets_v2_log.json").write_text(json.dumps(log, indent=1))
    rows = []
    for key, info, lucid, target, mask in tiles:
        view = target.copy()
        if mask is not None:
            for x0, y0, x1, y1 in info.get("boxes", []):
                cv2.rectangle(view, (x0, y0), (x1, y1), (0, 255, 0), 2)
        label = f"{info['split']} {key} [{info['group']}]" + (" DROPPED" if mask is None else "")
        row = np.hstack([lucid, view])
        cv2.putText(row, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
        cv2.putText(row, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        rows.append(cv2.resize(row, (640, 320)))
    if len(rows) % 2:
        rows.append(np.zeros_like(rows[0]))
    sheet = np.vstack([np.hstack(rows[i:i + 2]) for i in range(0, len(rows), 2)])
    cv2.imwrite(str(args.sheet), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    counts = {g: sum(1 for x in log if x["group"] == g) for g in "ABC"}
    print(counts, {s: sum(1 for x in log if x["split"] == s and x["group"] != "C") for s in ("train", "val")})
    print("dropped:", [x["key"] for x in log if x["group"] == "C"])
    print("no sign box found:", [x["key"] for x in log if x["group"] != "C" and not x.get("boxes")])


if __name__ == "__main__":
    main()
