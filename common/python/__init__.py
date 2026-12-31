"""Shared matrix, loss, routing, index and attention primitives."""
from importlib import import_module as _import_module

from .. import glm_a5 as _a5
from ..glm_v5 import (
    # Keep existing imports for operators now owned by GLM 5.4.
    lightning_indexer, quant_lightning_indexer, quant_sparse_flash_attention,
    sparse_flash_attention, sparse_flash_attention_grad,
    mixed_qsfa_gather,
)

__all__ = [k for k in globals() if not k.startswith("_")]
__all__ += [k for k, path in _a5._LOCAL.items() if path.startswith("common.") and k not in __all__]
__all__ += ["mxfp4_grouped_swiglu"]
__all__ += ["training", "npu_mla_prolog_v3", "npu_grouped_matmul", "npu_quant_matmul"]


def __getattr__(name):
    if name == "training":
        return _import_module(".training", __name__)
    if name in __all__:
        return getattr(_a5, name)
    raise AttributeError(name)
