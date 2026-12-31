# SFAG on Ascend 950

**GLM 5.4 · Pass 1 · Training backward · SFAG**

Sparse flash attention backward implemented with CATLASS DSL.

```python
from flashinfer.catlass_dsl.models.glm_v5.sparse_flash_attention_grad import run_sfag

dq, dk, dv, d_query_rope, d_key_rope = run_sfag(
    query, shared_kv, sparse_indices, d_out, attn_out,
    softmax_max, softmax_sum, query_rope, key_rope, scale,
)
```

Use `flashinfer.v5_4.sparse_flash_attention_grad` for GLM 5.4 training. The same function remains available under `flashinfer.glm_v5` and `flashinfer.common`. It supports
only the `BSND` layout, `float16` and `bfloat16` tensors, `B` in `[1, 4096]`,
`N1=64`, one KV head, `D=512`, optional paired 64-dimensional RoPE,
`TopK` in `{1024, 2048, ..., 8192}`, sparse block size 1, and right-aligned
causal selection without sinks. K and V share storage in the primary fused path.
Indexed KV gradients use nondeterministic FP32 accumulation.

The implementation requires an Ascend 950 device, TorchNPU and
`ascend-catlass`. The repository targets version 2.3.0.
