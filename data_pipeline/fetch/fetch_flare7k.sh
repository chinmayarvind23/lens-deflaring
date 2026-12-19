#!/usr/bin/env bash
# Flare7K++ compound flare patterns (5,962 files; about 4 GB download) -> data/Flare7Kpp. Resumable.
# Skips the download when data/Flare7Kpp already holds every pattern listed in its manifest.
set -euo pipefail
cd "$(dirname "$0")/../.."
if python3 - <<'PY'
import json, sys
from pathlib import Path
root = Path("data/Flare7Kpp")
try:
    m = json.loads((root / "download_manifest.json").read_text())
except (OSError, ValueError):
    sys.exit(1)
ok = m.get("pattern_count") == 5962 and all((root / p["path"]).is_file() and (root / p["path"]).stat().st_size == p["bytes"]
                                            for p in m["patterns"])
sys.exit(0 if ok else 1)
PY
then
    echo "Flare7K++ already complete in data/Flare7Kpp"
    exit 0
fi
python3 scripts/download_flare7k.py --output_dir data/Flare7Kpp "$@"
