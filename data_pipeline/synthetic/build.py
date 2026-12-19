import argparse
import csv
import os
import shutil
import json
import random
import zlib
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# Set by configure() from the command line (defaults under the repository's data/ folder).
MTSD = AV2 = WORK = OUT = FLARES = D2N = None


def configure(a):
    global MTSD, AV2, WORK, OUT, FLARES, D2N
    MTSD, AV2, WORK, OUT, FLARES, D2N = a.mtsd_dir, a.av2_dir, a.work, a.out, a.flare_root, a.day2night_dir
DROP_LABELS = {"warning--traffic-merges-left--g1"}  # shared with a Japanese design (seen in batch 002)


def split_dir(split):
    """Layout the training prep expects (as data_v2): train pairs in data_v4/train, val in data_v4/train/val."""
    return OUT / "train" if split == "train" else OUT / "train" / "val"


def load_records():
    p = WORK / "records.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_records(recs):
    tmp = WORK / "records.json.tmp"
    tmp.write_text(json.dumps(recs, indent=0))
    tmp.replace(WORK / "records.json")


def collect_mtsd(a):
    import mtsd as M
    M.configure(MTSD)
    (WORK / "day").mkdir(parents=True, exist_ok=True)
    index = json.loads((MTSD / "zip_index.json").read_text())
    best = {}
    for s in json.loads((MTSD / "signs.json").read_text()):
        if M.is_us(s["label"]) and s["label"] not in DROP_LABELS and s["side"] >= M.MIN_SIDE and s["key"] in index:
            if s["key"] not in best or s["side"] > best[s["key"]]["side"]:
                best[s["key"]] = s
    recs = load_records()
    todo = [s for s in best.values() if f"mtsd_{s['key']}" not in recs]
    print(f"MTSD: {len(best)} images, {len(todo)} to fetch", flush=True)

    def work(s):
        image = M.fetch(index[s["key"]]).convert("RGB")
        crop, box, region = M.crop_around(image, s["bbox"], s["side"])
        rid = f"mtsd_{s['key']}"
        crop.save(WORK / "day" / f"{rid}.jpg", quality=95)
        return rid, {"source": "mtsd", "split": s["split"], "key": s["key"], "label": s["label"],
                     "sign_box": box, "sign_side_px_original": round(s["side"], 1), "crop_region": region,
                     "image_size": [s["W"], s["H"]], "lat": None, "lon": None}

    with ThreadPoolExecutor(8) as ex:
        for i, (rid, rec) in enumerate(ex.map(work, todo), 1):
            recs[rid] = rec
            if i % 100 == 0:
                save_records(recs)
                print(f"  {i}/{len(todo)}", flush=True)
    save_records(recs)
    print(f"records: {len(recs)}")


def collect_av2(a):
    import argoverse as A
    A.configure(AV2)
    (WORK / "day").mkdir(parents=True, exist_ok=True)
    cands = json.loads((AV2 / "candidates.json").read_text())
    recs = load_records()
    todo = [c for c in cands if f"av2_{c['track']}" not in recs]
    print(f"Argoverse 2: {len(cands)} signs, {len(todo)} to fetch", flush=True)

    def work(c):
        rec, image = A.fetch_one(c)
        x0, y0, x1, y1 = rec["box"]
        side = max(x1 - x0, y1 - y0)
        size = int(min(max(512, 6 * side), image.width, image.height))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        left = int(min(max(cx - size / 2, 0), image.width - size))
        top = int(min(max(cy - size / 2, 0), image.height - size))
        f = 512 / size
        crop = image.crop((left, top, left + size, top + size)).resize((512, 512), Image.LANCZOS)
        rid = f"av2_{c['track']}"
        crop.save(WORK / "day" / f"{rid}.jpg", quality=95)
        box = [round((x0 - left) * f, 1), round((y0 - top) * f, 1), round((x1 - left) * f, 1), round((y1 - top) * f, 1)]
        return rid, {"source": "argoverse2", "split": "val" if c["split"] == "val" else "train", "key": c["track"],
                     "label": c["category"], "sign_box": box, "sign_side_px_original": c["side_px"],
                     "crop_region": [left, top, size], "image_size": [image.width, image.height],
                     "log": c["log"], "camera": c["camera"], "camera_ts": rec["camera_ts"], "city": c["city"],
                     "lat": c["lat"], "lon": c["lon"]}

    with ThreadPoolExecutor(6) as ex:
        for i, (rid, rec) in enumerate(ex.map(work, todo), 1):
            recs[rid] = rec
            if i % 100 == 0:
                save_records(recs)
                print(f"  {i}/{len(todo)}", flush=True)
    save_records(recs)
    for f in (AV2 / "images").glob("*.jpg"):  # full frames no longer needed (several signs can share one)
        f.unlink()
    print(f"records: {len(recs)}")


def lights(a):
    import torch
    from transformers import Owlv2ForObjectDetection, Owlv2Processor
    import lights as L
    torch.set_num_threads(a.threads)
    recs = load_records()
    path = WORK / "lights.json"
    found = json.loads(path.read_text()) if path.exists() else {}
    todo = [r for r in sorted(recs) if r not in found]
    print(f"lights: {len(todo)} to detect", flush=True)
    processor = L.Owlv2Processor.from_pretrained(L.MODEL)
    model = L.Owlv2ForObjectDetection.from_pretrained(L.MODEL).eval()
    for i, rid in enumerate(todo, 1):
        found[rid] = L.detect(model, processor, Image.open(WORK / "day" / f"{rid}.jpg").convert("RGB"))
        if i % 25 == 0 or i == len(todo):
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(found))
            tmp.replace(path)
            print(f"  {i}/{len(todo)}", flush=True)


FLARE_AREA_MAX = 0.2  # flares brightening more than 20% of the image are burst-like hazes (checked on a sheet)
VISIBLE_MIN = 0.15  # OWLv2 "road sign" score inside the Argoverse plate box (tuned on 40 crops by eye)


def verify(a):
    """Argoverse 3D labels include signs hidden behind cars, poles or people. Keep an Argoverse sign only if OWLv2
    finds a road sign overlapping its projected plate box (IoU >= 0.3) with score >= VISIBLE_MIN."""
    import torch
    import lights as L
    torch.set_num_threads(a.threads)
    recs = load_records()
    path = WORK / "visible.json"
    seen = json.loads(path.read_text()) if path.exists() else {}
    todo = [r for r in sorted(recs) if recs[r]["source"] == "argoverse2" and r not in seen]
    queries = ["a road sign", "a stop sign", "an orange construction sign", "a traffic sign on a pole"]
    processor = L.Owlv2Processor.from_pretrained(L.MODEL)
    model = L.Owlv2ForObjectDetection.from_pretrained(L.MODEL).eval()
    for i, rid in enumerate(todo, 1):
        image = Image.open(WORK / "day" / f"{rid}.jpg").convert("RGB")
        inputs = processor(text=[queries], images=image, return_tensors="pt")
        with torch.no_grad():
            out = model(**inputs)
        post = getattr(processor, "post_process_grounded_object_detection", None) or processor.post_process_object_detection
        res = post(out, threshold=0.02, target_sizes=torch.tensor([[512, 512]]))[0]  # see lights.detect
        box = recs[rid]["sign_box"]
        seen[rid] = round(max([sc for b, sc in zip(res["boxes"].tolist(), res["scores"].tolist())
                               if L.iou(b, box) >= 0.3] or [0.0]), 3)
        if i % 25 == 0 or i == len(todo):
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(seen))
            tmp.replace(path)
            print(f"  {i}/{len(todo)}", flush=True)
    kept = sum(v >= VISIBLE_MIN for v in seen.values())
    print(f"visible: {kept}/{len(seen)} Argoverse signs kept")


_G = {}


def _init_worker(paths):
    global OUT, WORK
    OUT, WORK, flare_root, d2n = paths
    import day2night as D
    import flares as F
    D.configure(d2n)
    _G.update(D=D, F=F, flares=F.collect_flares(flare_root), illum=D.night_illuminants())


def _render(job):
    rid, rec, dets = job
    D, F = _G["D"], _G["F"]
    seed = zlib.crc32(rid.encode())
    out_dir = split_dir(rec["split"])
    names = {k: out_dir / k / f"{rid}.png" for k in ("input", "output", "mask")}
    if all(p.exists() for p in names.values()) or (out_dir / "input" / f"{rid}__f1.png").exists():
        return rid, None
    import cv2
    # GrabCut (sign_mask, called twice below) seeds k-means from OpenCV's per-process RNG. The original
    # data_v4 build did not reset it, so a sign mask there depended on how many jobs its worker process had
    # already run. Reset to a fresh process's state per job: deterministic for any --workers, and
    # identical to the original for every job that ran first in its worker.
    cv2.setRNGSeed(0)
    day = Image.open(WORK / "day" / f"{rid}.jpg").convert("RGB")
    rgb = np.asarray(day, dtype=np.float32) / 255
    box = rec["sign_box"]
    night, info = D.synth_night_strong(rgb, random.Random(seed), *_G["illum"], box, dets)
    night_img = Image.fromarray((night * 255 + 0.5).astype(np.uint8))
    plate_soft, plate_ok = D.sign_mask(rgb, box, return_ok=True)
    plate = plate_soft > 0.5
    mask = Image.fromarray((plate * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5))  # dilate ~2 px
    rng = np.random.default_rng(seed)
    for attempt in range(1, 31):
        light, kind = F.pick_light(info["sources"], night_img, rng, box)
        colour, _ = F.sample_light_color(night_img, light)
        flare = _G["flares"][int(rng.integers(len(_G["flares"])))]
        strength = float(rng.uniform(1.0, 2.0))
        cand = F.make_candidate(night_img, flare, light, colour, strength, int(rng.integers(2**31)))
        glare = F.glare_fraction(night_img, cand["image"])
        diff = (np.asarray(cand["image"], np.float32) - np.asarray(night_img, np.float32)).max(2) / 255
        area = float((diff > 0.1).mean())          # share of the image the flare visibly brightens
        if glare <= 0.01 and area <= FLARE_AREA_MAX:
            break
    for p in names.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    night_img.save(names["output"])
    mask.save(names["mask"])
    cand["image"].save(names["input"])
    meta = {"night": info, "light_kind": kind, "glare_fraction": glare, "flare_area": round(area, 4),
            "attempts": attempt, "mask_grabcut_ok": bool(plate_ok),
            "mask_fraction": round(float(plate.mean()), 4),
            **{k: v for k, v in cand["metadata"].items() if k in ("flare_path", "light_xy", "light_rgb", "strength", "seed")}}
    return rid, meta


def _flare_once(night_img, sources, box, rng, avoid=()):
    """One Flare7K++ flare under the burst (max_glare) and haze (FLARE_AREA_MAX) limits, preferring a light
    position not used yet (avoid: list of (x, y))."""
    F = _G["F"]
    for attempt in range(1, 31):
        for _ in range(10):                          # look for a light not already flared in this pair
            light, kind = F.pick_light(sources, night_img, rng, box)
            if all((light[0] - x) ** 2 + (light[1] - y) ** 2 > 20 ** 2 for x, y in avoid):
                break
        colour, _ = F.sample_light_color(night_img, light)
        flare = _G["flares"][int(rng.integers(len(_G["flares"])))]
        strength = float(rng.uniform(1.0, 2.0))
        cand = F.make_candidate(night_img, flare, light, colour, strength, int(rng.integers(2**31)))
        glare = F.glare_fraction(night_img, cand["image"])
        diff = (np.asarray(cand["image"], np.float32) - np.asarray(night_img, np.float32)).max(2) / 255
        area = float((diff > 0.1).mean())
        if glare <= 0.01 and area <= FLARE_AREA_MAX:
            break
    meta = {"light_kind": kind, "glare_fraction": glare, "flare_area": round(area, 4), "attempts": attempt,
            **{k: v for k, v in cand["metadata"].items() if k in ("flare_path", "light_xy", "light_rgb", "strength", "seed")}}
    return cand["image"], meta


def _variants(job):
    """Extra flare versions of one training pair: input <rid>__f{v}.png; output and mask hard-linked to __f1."""
    rid, sources, box, first_light, n = job
    d = split_dir("train")
    night_img = Image.open(d / "output" / f"{rid}__f1.png").convert("RGB")
    used, metas = [tuple(first_light)], []
    for v in range(2, n + 1):
        name = f"{rid}__f{v}.png"
        if (d / "input" / name).exists():
            continue
        rng = np.random.default_rng(zlib.crc32(f"{rid}__f{v}".encode()))
        image, meta = _flare_once(night_img, sources, box, rng, used)
        used.append(tuple(meta["light_xy"]))
        for k in ("output", "mask"):
            target = d / k / name
            if not target.exists():
                (d / k / f"{rid}__f1.png").link_to(target) if hasattr(Path, "link_to") else \
                    target.hardlink_to(d / k / f"{rid}__f1.png")
        image.save(d / "input" / name)
        metas.append({"id": name[:-4], "rid": rid, "variant": v, **meta})
    return metas


def variants(a):
    """Train only: rename each pair to <rid>__f1 and add flare variants __f2..__fN (val keeps one flare)."""
    recs = load_records()
    metas = {}
    for line in (WORK / "render_meta.jsonl").read_text().splitlines():
        if line.strip():
            m = json.loads(line)
            metas[m["id"]] = m
    d = split_dir("train")
    jobs = []
    for rid in sorted(recs):
        if recs[rid]["split"] != "train":
            continue
        if (d / "input" / f"{rid}.png").exists():
            for k in ("input", "output", "mask"):
                (d / k / f"{rid}.png").rename(d / k / f"{rid}__f1.png")
        if (d / "input" / f"{rid}__f1.png").exists():
            jobs.append((rid, metas[rid]["night"]["sources"], recs[rid]["sign_box"], metas[rid]["light_xy"], a.n))
    print(f"variants: {len(jobs)} training pairs -> {a.n} flares each", flush=True)
    with Pool(a.workers, initializer=_init_worker, initargs=((OUT, WORK, FLARES, D2N),)) as pool, (WORK / "variants_meta.jsonl").open("a") as log:
        for i, ms in enumerate(pool.imap_unordered(_variants, jobs, chunksize=4), 1):
            for m in ms:
                log.write(json.dumps(m) + "\n")
            log.flush()
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)


def render(a):
    recs = load_records()
    found = json.loads((WORK / "lights.json").read_text())
    metas_path = WORK / "render_meta.jsonl"
    vis_path = WORK / "visible.json"
    visible = json.loads(vis_path.read_text()) if vis_path.exists() else {}
    keep = lambda rid: recs[rid]["source"] != "argoverse2" or visible.get(rid, 0.0) >= VISIBLE_MIN
    jobs = [(rid, recs[rid], found[rid]) for rid in sorted(recs) if rid in found and keep(rid)]
    print(f"render: {len(jobs)} images with lights detected (of {len(recs)})", flush=True)
    with Pool(a.workers, initializer=_init_worker, initargs=((OUT, WORK, FLARES, D2N),)) as pool, metas_path.open("a") as log:
        for i, (rid, meta) in enumerate(pool.imap_unordered(_render, jobs, chunksize=4), 1):
            if meta is not None:
                log.write(json.dumps({"id": rid, **meta}) + "\n")
                log.flush()
            if i % 100 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)


def finalize(a):
    recs = load_records()
    metas = {}
    for line in (WORK / "render_meta.jsonl").read_text().splitlines():
        if line.strip():
            m = json.loads(line)
            metas[m["id"]] = m
    visible = json.loads((WORK / "visible.json").read_text())
    manifest = {"description": "Build the synthetic training set: night road-sign pairs from MTSD (US sign designs) and Argoverse 2 (with GPS).", "visible_min": VISIBLE_MIN, "pairs": []}
    vpath = WORK / "variants_meta.jsonl"
    vmetas = {}
    if vpath.exists():
        for line in vpath.read_text().splitlines():
            if line.strip():
                m = json.loads(line)
                vmetas[m["id"]] = m
    for split in ("train", "val"):
        rows = []
        for path in sorted((split_dir(split) / "input").glob("*.png")):
            stem = path.stem
            rid, sep, v = stem.rpartition("__f")  # MTSD keys can contain "__f" themselves
            if not (sep and v.isdigit() and rid in recs):
                rid, v = stem, ""
            r = recs[rid]
            if r["source"] == "argoverse2" and visible.get(rid, 0.0) < VISIBLE_MIN:
                continue
            variant = int(v) if v else 1
            meta = vmetas.get(stem) if variant > 1 else metas.get(rid, {})
            manifest["pairs"].append({"id": stem, "rid": rid, "flare_variant": variant, **r,
                                      **{k: val for k, val in (meta or {}).items() if k not in ("id", "rid", "variant")}})
            if r["lat"] is not None:
                rows.append((stem, r["lat"], r["lon"]))
        with (split_dir(split) / "locations.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["key", "latitude", "longitude"])
            w.writerows(rows)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    counts = {}
    for p in manifest["pairs"]:
        k = (p["split"], p["source"])
        counts[k] = counts.get(k, 0) + 1
    print(counts)
    # sample sheet: day | output (night) | input (flared) | mask, 8 random pairs
    rng = random.Random(0)
    picks = rng.sample(manifest["pairs"], min(8, len(manifest["pairs"])))
    T = 256
    sheet = Image.new("RGB", (4 * T, len(picks) * T))
    for i, p in enumerate(picks):
        d = split_dir(p["split"])
        ims = [Image.open(WORK / "day" / f"{p['rid']}.jpg"), Image.open(d / "output" / f"{p['id']}.png"),
               Image.open(d / "input" / f"{p['id']}.png"), Image.open(d / "mask" / f"{p['id']}.png").convert("RGB")]
        for j, im in enumerate(ims):
            sheet.paste(im.convert("RGB").resize((T, T)), (j * T, i * T))
        ImageDraw.Draw(sheet).text((4, i * T + 4), f"{p['source']} {p['split']}", fill="yellow")
    sheet.save(OUT / "samples.jpg", quality=90)


def geo(a):
    """Argoverse-only subset (every key in locations.csv) for the location-guided run, hard-linked from OUT."""
    shutil.rmtree(a.geo_out, ignore_errors=True)  # cheap to remake: links only
    for split in ("train", "val"):
        src = split_dir(split)
        dst = a.geo_out / src.relative_to(OUT)
        with (src / "locations.csv").open() as f:
            keys = [row["key"] for row in csv.DictReader(f)]
        assert len(keys) == len(set(keys)), "duplicate keys in locations.csv"
        for sub in ("input", "output", "mask"):
            (dst / sub).mkdir(parents=True, exist_ok=True)
            for k in keys:
                try:
                    os.link(src / sub / f"{k}.png", dst / sub / f"{k}.png")
                except OSError:  # another filesystem
                    shutil.copy2(src / sub / f"{k}.png", dst / sub / f"{k}.png")
        shutil.copy2(src / "locations.csv", dst / "locations.csv")
        print(split, len(keys), "pairs ->", dst)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["collect-mtsd", "collect-av2", "lights", "verify", "render", "variants", "finalize", "geo"])
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--n", type=int, default=3, help="flare variants per training pair (variants stage)")
    p.add_argument("--data", type=Path, default=Path("data"), help="root for the defaults below")
    p.add_argument("--mtsd_dir", type=Path, help="urls.txt, signs.json, zip_index.json (default <data>/mtsd)")
    p.add_argument("--av2_dir", type=Path, help="Argoverse candidates.json and meta/ (default <data>/argoverse)")
    p.add_argument("--work", type=Path, help="daytime crops and stage records (default <data>/synth_work)")
    p.add_argument("--out", type=Path, help="finished dataset (default <data>/synthetic)")
    p.add_argument("--geo_out", type=Path, help="Argoverse-only subset for the Geo run (default <data>/synthetic_geo)")
    p.add_argument("--flare_root", type=Path, help="Flare7K++ (default <data>/Flare7Kpp)")
    p.add_argument("--day2night_dir", type=Path, help="SamsungLabs/day-to-night clone (default <data>/day-to-night)")
    a = p.parse_args()
    for name, default in [("mtsd_dir", "mtsd"), ("av2_dir", "argoverse"), ("work", "synth_work"), ("out", "synthetic"), ("geo_out", "synthetic_geo"),
                          ("flare_root", "Flare7Kpp"), ("day2night_dir", "day-to-night")]:
        if getattr(a, name) is None:
            setattr(a, name, a.data / default)
    configure(a)
    {"collect-mtsd": collect_mtsd, "collect-av2": collect_av2, "lights": lights, "verify": verify, "render": render, "variants": variants,
     "finalize": finalize, "geo": geo}[a.stage](a)


if __name__ == "__main__":
    main()
