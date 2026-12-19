import argparse
import io
import json
import re
import struct
import zipfile
import zlib
from pathlib import Path

import requests
from PIL import Image

# Positions of the image zips in urls.txt (0-based, MTSD download-page order).
ZIP_LINES = {"test": 2, "train.0": 3, "train.1": 4, "train.2": 5, "val": 6}
ANNOTATION_ZIP = "mtsd_v2_fully_annotated_annotation.zip"
# Sign properties that make a sign unusable as a clean target (amodal, partly hidden, ambiguous, not a sign face...).
BAD_PROPERTIES = ("barrier", "occluded", "out-of-frame", "exterior", "ambiguous", "direction-or-information",
                  "highway", "dummy")
# US-only variants. Labels shared with European designs (yield, no-entry, red-ring no-turn signs, blue
# one-way/bicycle/pedestrian signs, red-ring no-parking g2) are left out; STOP looks the same everywhere.
US_EXACT = {
    "regulatory--stop--g1", "regulatory--one-way-left--g2", "regulatory--one-way-right--g2",
    "regulatory--keep-right--g4", "warning--pedestrians-crossing--g4", "warning--texts--g2", "warning--school-zone--g2",
    "warning--traffic-signals--g3", "warning--traffic-merges-right--g1", "warning--traffic-merges-left--g1",
    "warning--added-lane-right--g1", "regulatory--lane-control--g1", "regulatory--left-turn-yield-on-green--g1",
    "regulatory--dual-lanes-go-straight-on-right--g1", "regulatory--no-parking-or-no-stopping--g1",
    "regulatory--no-stopping--g4", "regulatory--texts-four-lines--g1"}
MIN_SIDE = 60
CROP = 512
session = requests.Session()
ZIPS = {}


def configure(mtsd_dir):
    """Read the signed image-zip links from <mtsd_dir>/urls.txt."""
    urls = (Path(mtsd_dir) / "urls.txt").read_text().split()
    ZIPS.clear()
    ZIPS.update({name: urls[line] for name, line in ZIP_LINES.items()})


def is_us(label):
    return label in US_EXACT or re.match(r"regulatory--maximum-speed-limit-\d+--g[23]$", label)


def build_signs(mtsd_dir):
    """One row per usable sign in the train and val splits (panoramas and 'other-sign' left out)."""
    z = zipfile.ZipFile(Path(mtsd_dir) / ANNOTATION_ZIP)
    root = "mtsd_v2_fully_annotated/"
    split = {k: s for s in ("train", "val") for k in z.read(root + f"splits/{s}.txt").decode().split()}
    signs = []
    for info in z.infolist():
        if not (info.filename.startswith(root + "annotations/") and info.filename.endswith(".json")):
            continue
        key = info.filename.rsplit("/", 1)[1][:-5]
        if key not in split:
            continue
        ann = json.loads(z.read(info))
        if ann.get("ispano"):
            continue
        for o in ann["objects"]:
            if o["label"] == "other-sign" or any(o["properties"][p] for p in BAD_PROPERTIES):
                continue
            b = o["bbox"]
            signs.append({"key": key, "split": split[key], "label": o["label"],
                          "side": min(b["xmax"] - b["xmin"], b["ymax"] - b["ymin"]),
                          "bbox": {k: b[k] for k in ("xmin", "ymin", "xmax", "ymax")},
                          "W": ann["width"], "H": ann["height"]})
    (Path(mtsd_dir) / "signs.json").write_text(json.dumps(signs))
    print(f"{len(signs)} signs -> {Path(mtsd_dir) / 'signs.json'}")


class RemoteFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = int(session.head(url, timeout=60).headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else n
        if n <= 0 or self.pos >= self.size:
            return b""
        r = session.get(self.url, headers={"Range": f"bytes={self.pos}-{min(self.pos + n, self.size) - 1}"}, timeout=120)
        r.raise_for_status()
        self.pos += len(r.content)
        return r.content

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def build_index(mtsd_dir):
    """Offset of every image inside the remote zips, so single images can be fetched later."""
    index = {}
    for name, url in ZIPS.items():
        if name == "test":
            continue  # no public labels for test
        for info in zipfile.ZipFile(RemoteFile(url)).infolist():
            if info.filename.lower().endswith(".jpg"):
                index[Path(info.filename).stem] = [name, info.header_offset, info.compress_size, info.compress_type]
        print(name, len(index), flush=True)
    (Path(mtsd_dir) / "zip_index.json").write_text(json.dumps(index))


def fetch(entry):
    name, offset, size, method = entry
    for attempt in range(5):
        try:
            r = session.get(ZIPS[name], headers={"Range": f"bytes={offset}-{offset + 30 + 1024 + size}"}, timeout=120)
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 4:
                raise
    data = r.content
    name_len, extra_len = struct.unpack("<HH", data[26:30])
    body = data[30 + name_len + extra_len:30 + name_len + extra_len + size]
    if method == zipfile.ZIP_DEFLATED:
        body = zlib.decompress(body, -15)
    return Image.open(io.BytesIO(body)).convert("RGB")


def crop_around(image, bbox, side):
    """Square crop about 6x the sign's size (at least 512 px), resized to 512."""
    W, H = image.size
    size = int(min(max(CROP, 6 * side), W, H))
    cx, cy = (bbox["xmin"] + bbox["xmax"]) / 2, (bbox["ymin"] + bbox["ymax"]) / 2
    left = int(min(max(cx - size / 2, 0), W - size))
    top = int(min(max(cy - size / 2, 0), H - size))
    crop = image.crop((left, top, left + size, top + size)).resize((CROP, CROP), Image.LANCZOS)
    scale = CROP / size
    box = [(bbox["xmin"] - left) * scale, (bbox["ymin"] - top) * scale, (bbox["xmax"] - left) * scale, (bbox["ymax"] - top) * scale]
    return crop, [round(v, 1) for v in box], [left, top, size]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["signs", "index"])
    parser.add_argument("--mtsd_dir", type=Path, default=Path("data/mtsd"))
    args = parser.parse_args()
    if args.step == "signs":
        build_signs(args.mtsd_dir)
    else:
        configure(args.mtsd_dir)
        build_index(args.mtsd_dir)
