"""Compatibility shim for running the original ICON code (LiuYangMage/in-context-operator-networks, written for
JAX 0.4.13) unmodified on JAX 0.4.30: newer JAX no longer exposes `jax.config` as a module, so their
`from jax.config import config` fails. This registers the module path; it changes no behaviour."""
import sys
import types

try:
    import jax

    if "jax.config" not in sys.modules or not hasattr(sys.modules["jax.config"], "config"):
        _m = types.ModuleType("jax.config")
        _m.config = jax.config
        sys.modules["jax.config"] = _m
except Exception:  # noqa: BLE001  (jax absent: nothing to shim)
    pass
