"""Locates the original ICON code (Yang et al., LiuYangMage/in-context-operator-networks, fetched by
setup_icon.sh at the pinned commit) and puts its `icon-lm/` folder on the import path, so this experiment uses
their data loader, sequence builder, masks, optimiser and analysis keys unmodified."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
ICON_COMMIT = "b994edd0c31aaeb41cf481d80ac48fd4e84a1560"
ICON_ROOT = os.environ.get("ICON_CODE", os.path.join(_HERE, "..", "vendor", "in-context-operator-networks"))
ICON_LM = os.path.abspath(os.path.join(ICON_ROOT, "icon-lm"))
if not os.path.isdir(ICON_LM):
    raise ImportError(f"ICON code not found at {ICON_LM}; run setup_icon.sh or set ICON_CODE.")
sys.path.insert(0, os.path.join(_HERE, "compat"))   # jax.config shim for their JAX-0.4.13 imports
sys.path.insert(0, ICON_LM)
import sitecustomize  # noqa: E402,F401  (registers jax.config before their modules import it)

CONFIG_DATA = os.path.join(ICON_LM, "config_data")
CONFIG_MODEL = os.path.join(ICON_LM, "config_model")
