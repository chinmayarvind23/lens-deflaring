import argparse
import json
import re
import threading
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image
from pyproj import Proj

BUCKET = "https://argoverse.s3.us-east-1.amazonaws.com"
PREFIX = "datasets/av2/sensor/{split}/"
CAMS = ["ring_front_center", "ring_front_left", "ring_front_right", "ring_side_left", "ring_side_right",
        "ring_rear_left", "ring_rear_right"]
UTM_ZONE = {"ATX": 14, "DTW": 17, "MIA": 17, "PAO": 10, "PIT": 17, "WDC": 18}
ORIGIN = {"ATX": (30.27464237939507, -97.7404457407424), "DTW": (42.29993066912924, -83.17555750783717),
          "MIA": (25.77452579915163, -80.19656914449405), "PAO": (37.416065, -122.13571963362166),
          "PIT": (40.44177902989321, -80.01294377242584), "WDC": (38.889377, -77.0355047439081)}
MIN_SIDE = 50
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
session = requests.Session()
ROOT = Path("data/argoverse")  # meta/, images/, candidates.json, scanned.json


def configure(av2_dir):
    global ROOT
    ROOT = Path(av2_dir)


def s3_list(prefix, delimiter=None):
    keys, token = [], None
    while True:
        params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if delimiter:
            params["delimiter"] = delimiter
        if token:
            params["continuation-token"] = token
        root = ET.fromstring(session.get(BUCKET + "/", params=params, timeout=60).content)
        if delimiter:
            keys += [e.text for e in root.findall("s3:CommonPrefixes/s3:Prefix", NS)]
        else:
            keys += [e.text for e in root.findall("s3:Contents/s3:Key", NS)]
        nxt = root.find("s3:NextContinuationToken", NS)
        if nxt is None:
            return keys
        token = nxt.text


def get(key, dest):
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = session.get(f"{BUCKET}/{key}", timeout=120)
    r.raise_for_status()
    tmp = dest.with_name(dest.name + f".{threading.get_ident()}.tmp")   # atomic: threads may share a file
    tmp.write_bytes(r.content)
    tmp.replace(dest)
    return dest


def quat_to_R(qw, qx, qy, qz):
    return np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                     [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                     [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


def city_to_wgs84(xy, city):
    proj = Proj(proj="utm", zone=UTM_ZONE[city], ellps="WGS84", datum="WGS84", units="m")
    e0, n0 = proj(ORIGIN[city][1], ORIGIN[city][0])
    lon, lat = proj(xy[0] + e0, xy[1] + n0, inverse=True)
    return round(lat, 7), round(lon, 7)


def fetch_meta(split, log):
    base = PREFIX.format(split=split) + log + "/"
    d = ROOT / "meta" / log
    for f in ["annotations.feather", "calibration/egovehicle_SE3_sensor.feather", "calibration/intrinsics.feather",
              "city_SE3_egovehicle.feather"]:
        get(base + f, d / Path(f).name)
    city_file = d / "city.txt"
    if not city_file.exists():
        maps = s3_list(base + "map/")
        city = next(re.search(r"____([A-Z]{3})_city", k).group(1) for k in maps if "log_map_archive" in k)
        city_file.write_text(city)
    return d


def pose_lookup(poses, ts):
    i = int(np.argmin(np.abs(poses.timestamp_ns.values - ts)))
    r = poses.iloc[i]
    return quat_to_R(r.qw, r.qx, r.qy, r.qz), np.array([r.tx_m, r.ty_m, r.tz_m])


def box_corners(r):
    """Corners of the sign PLATE: the cuboid covers plate + pole, so take its top part, as tall as it is wide.
    Returns corners (ego frame) and the plate's facing direction (+x of the cuboid points out of the sign face:
    checked on a sheet, fronts have x . ray < 0, backs > 0)."""
    R = quat_to_R(r.qw, r.qx, r.qy, r.qz)
    l, w, h = r.length_m / 2, r.width_m / 2, r.height_m / 2
    ph = min(r.height_m, r.width_m * 1.05)
    c = np.array([[sx * l, sy * w, z] for sx in (-1, 1) for sy in (-1, 1) for z in (h - ph, h)])
    return c @ R.T + np.array([r.tx_m, r.ty_m, r.tz_m]), R[:, 0]


def project(points_ego, extr, intr):
    R, t = extr
    pc = (points_ego - t) @ R                                          # ego -> camera (x right, y down, z fwd)
    if (pc[:, 2] < 1.0).any():
        return None, None
    u = intr.fx_px * pc[:, 0] / pc[:, 2] + intr.cx_px
    v = intr.fy_px * pc[:, 1] / pc[:, 2] + intr.cy_px
    return np.array([u.min(), v.min(), u.max(), v.max()]), pc


def scan_log(split, log):
    d = fetch_meta(split, log)
    city = (d / "city.txt").read_text()
    ann = pd.read_feather(d / "annotations.feather")
    ann = ann[ann.category.isin(["SIGN", "STOP_SIGN"])]
    if ann.empty:
        return []
    extr = {r.sensor_name: (quat_to_R(r.qw, r.qx, r.qy, r.qz), np.array([r.tx_m, r.ty_m, r.tz_m]))
            for r in pd.read_feather(d / "egovehicle_SE3_sensor.feather").itertuples()}
    intr = {r.sensor_name: r for r in pd.read_feather(d / "intrinsics.feather").itertuples()}
    poses = pd.read_feather(d / "city_SE3_egovehicle.feather")
    best = {}
    for r in ann.itertuples():
        corners, normal = box_corners(r)
        centre = corners.mean(0)
        for cam in CAMS:
            box, _ = project(corners, extr[cam], intr[cam])
            if box is None:
                continue
            W, H = intr[cam].width_px, intr[cam].height_px
            if box[0] < 10 or box[1] < 10 or box[2] > W - 10 or box[3] > H - 10:
                continue
            ray = centre - extr[cam][1]
            facing = -float(normal @ ray / np.linalg.norm(ray))      # > 0: we see the front
            side = float(max(box[2] - box[0], box[3] - box[1]))
            if facing < 0.7 or side < MIN_SIDE:
                continue
            if r.track_uuid not in best or side > best[r.track_uuid]["side_px"]:
                Rc, tc = pose_lookup(poses, r.timestamp_ns)
                xy = (Rc @ centre + tc)[:2]
                lat, lon = city_to_wgs84(xy, city)
                best[r.track_uuid] = {"split": split, "log": log, "city": city, "track": r.track_uuid,
                                      "category": r.category, "timestamp_ns": int(r.timestamp_ns), "camera": cam,
                                      "side_px": round(side, 1), "facing": round(facing, 3),
                                      "dims_m": [round(r.length_m, 2), round(r.width_m, 2), round(r.height_m, 2)],
                                      "lat": lat, "lon": lon}
    return list(best.values())


def cmd_scan(a):
    logs = [p.rstrip("/").split("/")[-1] for p in s3_list(PREFIX.format(split=a.split), "/")]
    rng = np.random.default_rng(a.seed)
    logs = list(rng.permutation(logs)[:a.logs])
    out = ROOT / "candidates.json"
    scanned = ROOT / "scanned.json"
    cands = json.loads(out.read_text()) if out.exists() else []
    done = {c["log"] for c in cands} | set(json.loads(scanned.read_text()) if scanned.exists() else [])
    todo = [l for l in logs if l not in done]
    with ThreadPoolExecutor(8) as ex:
        for log, res in zip(todo, ex.map(lambda l: scan_log(a.split, l), todo)):
            cands += res
            done.add(log)
            print(log, len(res), flush=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cands, indent=1))
    scanned.write_text(json.dumps(sorted(done)))
    print(f"{len(cands)} candidate signs from {len(done)} logs")


def fetch_one(c):
    """Download the camera frame nearest to the annotation and re-project the plate box into it."""
    d = ROOT / "meta" / c["log"]
    base = PREFIX.format(split=c["split"]) + c["log"] + "/"
    listing = d / f"{c['camera']}_ts.json"
    if not listing.exists():
        keys = s3_list(base + f"sensors/cameras/{c['camera']}/")
        tmp = listing.with_name(listing.name + f".{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps([int(Path(k).stem) for k in keys]))
        tmp.replace(listing)
    stamps = np.array(json.loads(listing.read_text()))
    ts = int(stamps[np.argmin(np.abs(stamps - c["timestamp_ns"]))])
    img_path = get(base + f"sensors/cameras/{c['camera']}/{ts}.jpg", ROOT / "images" / f"{c['log']}_{c['camera']}_{ts}.jpg")
    # re-project with the ego pose at the camera timestamp (signs are static)
    ann = pd.read_feather(d / "annotations.feather")
    r = ann[(ann.track_uuid == c["track"]) & (ann.timestamp_ns == c["timestamp_ns"])].iloc[0]
    poses = pd.read_feather(d / "city_SE3_egovehicle.feather")
    corners, _ = box_corners(r)
    Ra, ta = pose_lookup(poses, c["timestamp_ns"])
    Rb, tb = pose_lookup(poses, ts)
    corners = ((corners @ Ra.T + ta) - tb) @ Rb
    e = pd.read_feather(d / "egovehicle_SE3_sensor.feather").set_index("sensor_name").loc[c["camera"]]
    intr = pd.read_feather(d / "intrinsics.feather").set_index("sensor_name").loc[c["camera"]]
    box, _ = project(corners, (quat_to_R(e.qw, e.qx, e.qy, e.qz), np.array([e.tx_m, e.ty_m, e.tz_m])), intr)
    image = Image.open(img_path).convert("RGB")
    return dict(c, camera_ts=ts, image=img_path.name, box=[round(float(v), 1) for v in box],
                brightness=round(float(np.asarray(image.convert("L")).mean()), 1)), image


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("--split", default="train")
    s.add_argument("--logs", type=int, default=80)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--av2_dir", type=Path, default=ROOT)
    a = p.parse_args()
    configure(a.av2_dir)
    cmd_scan(a)


if __name__ == "__main__":
    main()
