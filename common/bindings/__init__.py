"""A5-only GLM integrations. Import vendor runtimes only when an operator is requested."""
from importlib import import_module

from flashinfer.glm_v5 import (
    atten_epilogue,
    mla_prolog_opt,
    qli_prolog,
)

attention_epilogue = atten_epilogue
mla_prolog = mla_prolog_opt

_MODULES = {
    "linear": (
        "gemm grouped_matmul grouped_matmul_swiglu_quant grouped_matmul_swiglu_quant_v2 "
        "topk"
    ),
    "loss": "cross_entropy vocab_parallel_cross_entropy",
    "indexer": "indexer_kl_loss",
    "fla": "run_chunk_kda run_chunk_kda_c32 run_recurrent_kda",
    "kda": "chunk_kda recurrent_kda kda_output_norm",
    "state": "gather_initial_states scatter_states",
    "conv": "causal_conv1d",
    "conv_state": "copy_conv_state",
    "recoverssm": "kda_recoverssm_verify allocate_kda_verify_caches",
    "output_writeback": "write_recurrent_output",
    "kpool_adapter": "pool_key_indexer_nonempty prepare_keypool_state gather_retained_hidden",
    "kpool_triton": "pack_keypool_indices write_keypool_caches",
    "pool_compress": "glm5_next_kpool_tail_compress_and_write_cache_triton",
    "pool_torch_indexer": "glm5_next_lightning_indexer_triton",
    "tail": "append_causal_tail",
    "mhc": "hc_expand hc_pre hc_post hc_post_pre hc_contract",
    "moe": "moe_topk swiglu shared_expert grouped_experts",
    "nope": "mla_prolog_nope kpool_query attention_epilogue_nope",
}
_PATHS = {mod: ("common." if mod in ("moe", "indexer", "loss", "linear") else "v5_3_flash.") + mod
          for mod in _MODULES}
_LOCAL = {name: _PATHS[mod] for mod, names in _MODULES.items() for name in names.split()}
_LOCAL["mxfp4_grouped_swiglu"] = "v5_3_flash.moe"
_EXTERNAL = {
    "fla_npu.ops.ascendc": "chunk_kda_fwd chunk_kda_bwd causal_conv1d_fn causal_conv1d_update causal_conv1d_bwd",
    "torch_npu": (
        "npu_fused_cross_entropy_loss_with_max_sum npu_fused_linear_cross_entropy_loss_with_max_sum_backward "
        "npu_quant_matmul npu_grouped_matmul_swiglu_quant npu_cross_entropy_loss "
        "npu_cross_entropy_loss_backward "
        "npu_mla_prolog_v3 npu_moe_init_routing_v2 npu_moe_token_permute npu_moe_token_unpermute "
        "npu_moe_distribute_dispatch_v2 npu_moe_distribute_combine_v2 npu_grouped_matmul "
        "npu_grouped_matmul_swiglu_quant_v2 npu_swiglu_mx_quant npu_moe_gating_top_k"
    ),
    "cann_ops_transformer.ops": (
        "sparse_lightning_indexer_kl_loss_grad "
        "sparse_lightning_indexer_kl_loss_grad_metadata "
        "mhc_pre_sinkhorn mhc_pre_sinkhorn_backward mhc_post mhc_post_backward "
        "moe_init_routing_grad moe_finalize_routing_grad"
    ),
    "cann_ops_transformer": "key_pool pool_key_indexer",
    "_C_ascend": (
        "moe_gating_top_k_hash npu_swiglu_group_quant npu_hc_pre_v2 npu_hc_post "
        "npu_kv_quant_sparse_flash_attention_vllm"
    ),
}
_VENDOR = {name: mod for mod, names in _EXTERNAL.items() for name in names.split()}

__all__ = [
    "training", "mla_prolog", "mla_prolog_opt", "qli_prolog", "attention_epilogue", "atten_epilogue",
    *_LOCAL, *_VENDOR,
]


def __getattr__(name):
    if name == "training":
        return import_module(".training", __name__)
    if name in _LOCAL:
        target = import_module("flashinfer." + _LOCAL[name])
    elif name in _PATHS:
        return import_module("flashinfer." + _PATHS[name])
    elif name in _VENDOR:
        module = _VENDOR[name]
        if module != "_C_ascend":
            target = import_module(module)
        if name in ("key_pool", "pool_key_indexer") or module == "_C_ascend":
            import torch
            target = torch.ops.cann_ops_transformer if module == "cann_ops_transformer" else torch.ops._C_ascend
    else:
        raise AttributeError(name)
    value = getattr(target, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
