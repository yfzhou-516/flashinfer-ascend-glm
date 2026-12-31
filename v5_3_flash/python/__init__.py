"""Flash-specific KDA, KPool, mHC, NoPE and MXFP4 operators."""
from importlib import import_module as _import_module

from .. import glm_a5 as _a5

__all__ = [k for k, path in _a5._LOCAL.items() if path.startswith("v5_3_flash.")]
__all__ += [
    "training", "key_pool", "pool_key_indexer", "npu_kv_quant_sparse_flash_attention_vllm",
    "chunk_kda_fwd", "chunk_kda_bwd", "causal_conv1d_bwd",
    "mhc_pre_sinkhorn", "mhc_post", "mhc_pre_sinkhorn_backward", "mhc_post_backward",
]


def __getattr__(name):
    if name == "training":
        return _import_module(".training", __name__)
    if name in __all__:
        return getattr(_a5, name)
    raise AttributeError(name)
