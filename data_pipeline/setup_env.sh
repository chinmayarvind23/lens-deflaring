#!/usr/bin/env bash
# Python environment for the synthetic pipeline -> .venv-data/ (CPU only, about 1.7 GB).
# Same package versions the report's synthetic sets were built with (see requirements.txt).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3.12}
command -v "$PY" >/dev/null || PY=python3
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 12), "needs Python 3.12 (found %d.%d)" % sys.version_info[:2]'
[ -x .venv-data/bin/python ] || "$PY" -m venv .venv-data
.venv-data/bin/pip install -q --upgrade pip
.venv-data/bin/pip install -q torch==2.15.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
.venv-data/bin/pip install -q -r data_pipeline/requirements.txt
.venv-data/bin/python -c "import torch, torchvision, transformers, numpy, cv2; print('ok: torch', torch.__version__, '| torchvision', torchvision.__version__, '| transformers', transformers.__version__, '| numpy', numpy.__version__, '| opencv', cv2.__version__)"
