"""Load the pinned checkout without globally modifying diffusers attention."""
import importlib
import sys
from pathlib import Path

from diffusers.models.attention import BasicTransformerBlock

ROOT = Path(__file__).resolve().parents[1]
LUCID_ROOT = ROOT / "code" / "LUCID"
if not (LUCID_ROOT / "src" / "mixing_state.py").is_file():
    raise RuntimeError("LUCID is missing. Run: git submodule update --init --recursive")
sys.path.insert(0, str(LUCID_ROOT))

# Upstream replaces the class-wide forward at import. Scope it to our two U-Nets.
_original_forward = BasicTransformerBlock.forward
try:
    mixing = importlib.import_module("src.mixing_state")
finally:
    BasicTransformerBlock.forward = _original_forward

from src.model_cfg import LUCIDRestorationModel, my_vae_encoder_fwd, my_vae_decoder_fwd
from src.Flare_Disentangle import FlareDisentanglementNetwork
from src.utils.checkpoint import load_flare_state, load_lucid_components


def enable_mixing_state(module):
    """Each adjacent pair in flattened B*2 is one scene, never two scenes."""
    for block in module.modules():
        if isinstance(block, BasicTransformerBlock):
            block.forward = mixing.new_forward.__get__(block, type(block))
    return module
