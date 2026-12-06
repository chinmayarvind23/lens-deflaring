"""Download the official LUCID components and record their exact Hub revisions."""
import argparse
import fnmatch
import hashlib
import json
from pathlib import Path
import subprocess
import time

import requests
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url, snapshot_download


def ranged_download(repo, revision, info, destination):
    """Resume large public files over bounded requests, then verify their LFS SHA."""
    destination = Path(destination) / info.rfilename
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected_hash = info.lfs.sha256 if info.lfs is not None else None
    def verify(path):
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if expected_hash and digest.hexdigest() != expected_hash:
            raise ValueError(f"SHA256 mismatch: {path}; remove this file and retry")
    if destination.is_file() and destination.stat().st_size == info.size:
        verify(destination)
        return
    partial = destination.with_suffix(destination.suffix + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > info.size:
        raise ValueError(f"Oversized partial download: {partial}")
    url = hf_hub_url(repo, info.rfilename, revision=revision) + "?download=true"
    with requests.Session() as session, partial.open("ab") as handle:
        while offset < info.size:
            end = min(offset + 32 * 1024 * 1024, info.size) - 1
            for attempt in range(5):
                try:
                    with session.get(url, headers={"Range": f"bytes={offset}-{end}"},
                                     stream=True, timeout=(20, 60)) as response:
                        response.raise_for_status()
                        expected_range = f"bytes {offset}-{end}/{info.size}"
                        if response.status_code != 206 or response.headers.get("Content-Range") != expected_range:
                            raise RuntimeError(f"Server did not honor the requested byte range for {info.rfilename}")
                        data = response.content
                        if len(data) != end - offset + 1:
                            raise IOError("Incomplete ranged response")
                    handle.write(data)
                    handle.flush()
                    offset = end + 1
                    break
                except (requests.RequestException, IOError):
                    if attempt == 4:
                        raise
                    time.sleep(min(2 ** attempt, 8))
            if offset == info.size or offset % (256 * 1024 * 1024) == 0:
                print(f"{info.rfilename}: {offset / 1e9:.2f}/{info.size / 1e9:.2f} GB", flush=True)
    verify(partial)
    partial.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", default="code/LUCID/checkpoints")
    parser.add_argument("--sd_revision", default="main")
    parser.add_argument("--lucid_revision", default="main")
    parser.add_argument("--ranged_download", action="store_true",
                        help="Use resumable 32 MiB requests when large Hub transfers stall")
    args = parser.parse_args()
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    # Keep downloaded artifacts out of the nested repository's working tree.
    checkout = Path(__file__).resolve().parents[1] / "code" / "LUCID"
    if root.resolve() == (checkout / "checkpoints").resolve() and (checkout / ".git").exists():
        result = subprocess.run(["git", "rev-parse", "--git-path", "info/exclude"], cwd=checkout,
                                capture_output=True, text=True, check=True)
        exclude = Path(result.stdout.strip())
        if not exclude.is_absolute():
            exclude = checkout / exclude
        exclude.parent.mkdir(parents=True, exist_ok=True)
        previous = exclude.read_text() if exclude.exists() else ""
        if "/checkpoints/" not in previous.splitlines():
            exclude.write_text(previous.rstrip() + "\n/checkpoints/\n")
    specs = [
        ("OpticAI/LUCID", args.lucid_revision, root,
         ["LUCID_main/model_40000.pkl", "Flare_Disentangle/latest.pth"]),
        ("stabilityai/sd-turbo", args.sd_revision, root / "sd-turbo",
         ["model_index.json", "scheduler/*", "tokenizer/*",
          "text_encoder/config.json", "text_encoder/model.safetensors",
          "unet/config.json", "unet/diffusion_pytorch_model.safetensors",
          "vae/config.json", "vae/diffusion_pytorch_model.safetensors"]),
    ]
    manifest = {}
    for repo, revision, destination, patterns in specs:
        info = HfApi().model_info(repo, revision=revision, files_metadata=args.ranged_download)
        commit = info.sha
        print(f"Downloading {repo}@{commit} to {destination}", flush=True)
        if args.ranged_download:
            for entry in info.siblings:
                if not any(fnmatch.fnmatch(entry.rfilename, pattern) for pattern in patterns):
                    continue
                if entry.size > 32 * 1024 * 1024:
                    ranged_download(repo, commit, entry, destination)
                else:
                    hf_hub_download(repo, entry.rfilename, revision=commit, local_dir=str(destination))
        else:
            snapshot_download(repo, revision=commit, local_dir=str(destination),
                              allow_patterns=patterns, max_workers=2)
        manifest[repo] = {"revision": commit, "directory": str(destination.resolve())}
        (root / "download_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    required = [root / "LUCID_main/model_40000.pkl", root / "Flare_Disentangle/latest.pth",
                root / "sd-turbo/unet/diffusion_pytorch_model.safetensors",
                root / "sd-turbo/vae/diffusion_pytorch_model.safetensors",
                root / "sd-turbo/text_encoder/model.safetensors"]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"The repository did not contain required checkpoint: {path}")
    print("All required checkpoints are available.")


if __name__ == "__main__":
    main()
