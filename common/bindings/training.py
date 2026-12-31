"""Backward-compatible training exports. New code may import the scenario packages."""
from ..common.training import (
    attention_epilogue, cross_entropy, gemm, grouped_matmul, indexer_kl_loss,
    mla_prolog, moe, moe_topk, qli_prolog, topk, vocab_parallel_cross_entropy,
)
from ..v5_3_flash.training import (
    causal_conv1d, gated_rmsnorm, hc_post, hc_pre, kda, key_pool, pool_key_indexer,
    sinkhorn,
)

__all__ = [name for name in globals() if not name.startswith("_")]
