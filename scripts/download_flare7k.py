"""Download the official Flare7K++ archive and extract compound flare patterns."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import time
import zipfile

import requests

SOURCE_PAGE = "https://github.com/ykdai/Flare7K#data-download"
URL = "https://drive.usercontent.google.com/download?id=1PPXWxn7gYvqwHX301SuWmjI7IUUtqxab&export=download&confirm=t"
ARCHIVE_BYTES = 3989962884


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(archive):
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.is_file():
        if archive.stat().st_size != ARCHIVE_BYTES or not zipfile.is_zipfile(archive):
            raise ValueError(f"Existing archive is not the expected complete ZIP: {archive}")
        return
    partial = archive.with_suffix(archive.suffix + ".part")
    previous_report = 0
    for attempt in range(1, 7):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset == ARCHIVE_BYTES:
            break
        if offset > ARCHIVE_BYTES:
            raise ValueError(f"Partial archive is larger than expected: {partial}")
        try:
            with requests.get(URL, headers={"Range": f"bytes={offset}-", "Accept-Encoding": "identity"},
                              stream=True, timeout=(30, 90)) as response:
                response.raise_for_status()
                if response.status_code != 206:
                    raise ValueError("Official Drive endpoint did not return a resumable binary download")
                expected = f"bytes {offset}-"
                if not response.headers.get("Content-Range", "").startswith(expected):
                    raise ValueError("Download server returned an unexpected byte range")
                if int(response.headers["Content-Range"].split("/")[-1]) != ARCHIVE_BYTES:
                    raise ValueError("Official archive size changed; review the new archive before downloading")
                with partial.open("ab") as stream:
                    for block in response.iter_content(4 * 1024 * 1024):
                        if not block:
                            continue
                        stream.write(block)
                        offset += len(block)
                        if offset > ARCHIVE_BYTES:
                            raise ValueError("Download exceeded declared archive size")
                        if time.monotonic() - previous_report >= 10:
                            print(f"Downloaded {offset / 1e9:.2f}/{ARCHIVE_BYTES / 1e9:.2f} GB", flush=True)
                            previous_report = time.monotonic()
        except requests.RequestException as error:
            if attempt == 6:
                raise
            print(f"Download interrupted; resuming (attempt {attempt + 1}/6): {error}", flush=True)
            time.sleep(min(attempt * 2, 10))
    if partial.stat().st_size != ARCHIVE_BYTES or not zipfile.is_zipfile(partial):
        raise ValueError("Downloaded archive is incomplete or not a ZIP")
    partial.replace(archive)


def selected_path(name):
    name = name.replace("\\", "/")
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or ":" in name:
        raise ValueError(f"Unsafe ZIP path: {name}")
    if any(part.startswith(".") or part == "__MACOSX" for part in path.parts):
        return None
    for marker in ("Flare7K/Scattering_Flare/Compound_Flare/", "Flare-R/Compound_Flare/"):
        if marker in name and path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            # Official releases may wrap the dataset in an outer directory.
            return PurePosixPath(name[name.index(marker):])
    return None


def extract(archive, destination):
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    entries = []
    with zipfile.ZipFile(archive) as zipped:
        selected = [(item, selected_path(item.filename)) for item in zipped.infolist() if not item.is_dir()]
        selected = [(item, relative) for item, relative in selected if relative is not None]
        if not selected:
            raise ValueError("Official ZIP contains no recognized compound flare patterns")
        if len({str(relative).casefold() for _, relative in selected}) != len(selected):
            raise ValueError("Ambiguous output paths in official ZIP")
        for index, (item, relative) in enumerate(selected, 1):
            target = destination / str(relative)
            if destination not in target.resolve().parents:
                raise ValueError("ZIP output escapes the requested data directory")
            if target.exists():
                with target.open("rb") as stream:
                    import zlib
                    crc = 0
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        crc = zlib.crc32(block, crc)
                if target.stat().st_size != item.file_size or crc != item.CRC:
                    raise ValueError(f"Existing extracted asset differs from archive: {target}")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_suffix(target.suffix + ".part")
                with zipped.open(item) as source, temporary.open("wb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
                temporary.replace(target)  # ZipFile verifies the entry CRC while reading.
            entries.append({"path": str(relative), "bytes": item.file_size, "zip_crc32": item.CRC})
            if index == 1 or index % 500 == 0 or index == len(selected):
                print(f"Extracted/verified {index}/{len(selected)} compound patterns", flush=True)
    manifest = {"source_page": SOURCE_PAGE, "archive_url": URL, "archive_bytes": archive.stat().st_size,
                "archive_sha256": sha256(archive), "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                "pattern_count": len(entries), "patterns": entries}
    (destination / "download_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=Path, default=Path("data/Flare7Kpp"))
    parser.add_argument("--archive", type=Path, default=Path("data/Flare7Kpp-download/Flare7K++.zip"))
    args = parser.parse_args()
    download(args.archive)
    manifest = extract(args.archive, args.output_dir)
    print(json.dumps({"pattern_count": manifest["pattern_count"], "output_dir": str(args.output_dir.resolve())}))


if __name__ == "__main__":
    main()
