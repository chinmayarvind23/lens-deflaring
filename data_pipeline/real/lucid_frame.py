import argparse
import sys
from pathlib import Path

from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from make_flare_variants import lucid_frame  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("photo_dir", type=Path, help="Searched recursively for JPEG/PNG/HEIC")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--subdir", default="", help="e.g. input")
    parser.add_argument("--val_keys", type=Path, help="Text file, one held-out photo key per line")
    a = parser.parse_args()
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except ImportError:
        pass
    val = set(a.val_keys.read_text().split()) if a.val_keys else set()
    photos = sorted(p for p in a.photo_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".heic"})
    for p in photos:
        dest = (a.out_dir / "val" if p.stem in val else a.out_dir) / a.subdir
        dest.mkdir(parents=True, exist_ok=True)
        lucid_frame(ImageOps.exif_transpose(Image.open(p)).convert("RGB")).save(dest / f"{p.stem}.png")
    print(f"{len(photos)} photos -> {a.out_dir} ({sum(p.stem in val for p in photos)} in val/)")


if __name__ == "__main__":
    main()
