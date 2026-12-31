# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash split projections from Ascend SFA and the KPool indexer."""
import torch
import torch.nn.functional as F


def _linear(module, x):
    # vLLM TP layers may return (output, bias). GLM projections are bias-free.
    result = module(x)
    return result[0] if isinstance(result, tuple) else result


def _head_mm(x, weight):
    if x.device.type == "npu" and x.dtype in (torch.bfloat16, torch.float16) and x.size(0) < 65536:
        import torch_npu
        if hasattr(torch_npu, "npu_transpose_batchmatmul"):
            return torch_npu.npu_transpose_batchmatmul(
                x, weight, perm_x1=(1, 0, 2), perm_x2=(0, 1, 2), perm_y=(1, 0, 2)
            )
    return torch.bmm(x.transpose(0, 1), weight).transpose(0, 1)


def mla_prolog_nope(hidden, fused_qkv_a_proj, q_norm, kv_norm, q_b_proj, w_uk_t,
                    cache, slots, *, hif8_scale_reciprocal=None):
    """Local, non-PCP Flash path. Return absorbed Q and normalized low-rank Q.

    Supply one valid physical slot per row. Cache layout is BF16 or strided
    HIF8 using the vLLM-Ascend DSA cache writer. Packed C8 is separate.
    """
    if hidden.ndim != 2 or hidden.size(1) != 4096 or w_uk_t.shape[1:] != (256, 512):
        raise ValueError("expected GLM Flash hidden [T,4096] and W_UK_T [N,256,512]")
    if cache.size(-1) != 512 or slots.numel() != hidden.size(0) or slots.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected a 512-channel latent cache and one integer slot per token")
    q, kv = _linear(fused_qkv_a_proj, hidden).split((1536, 512), dim=-1)
    q = q_norm(q)
    values = kv_norm(kv)
    if hif8_scale_reciprocal is not None:
        if cache.dtype != torch.uint8 or values.device.type != "npu":
            raise ValueError("HIF8 requires raw byte cache on Ascend")
        import torch_npu
        values = torch_npu.npu_quantize(
            values.contiguous(), hif8_scale_reciprocal.to(values.dtype), None, torch_npu.hifloat8, -1, False
        )
    elif cache.dtype != values.dtype or not values.is_floating_point():
        raise ValueError("latent cache must match the unquantized KV dtype")
    if not cache.is_contiguous() and hif8_scale_reciprocal is not None:
        page = slots.flatten().long()
        cache[page // cache.size(1), page % cache.size(1), 0, :] = values
    elif cache.device.type == "npu":
        import torch_npu
        torch_npu.npu_scatter_nd_update_(cache.view(-1, 512), slots.reshape(-1, 1), values)
    else:
        cache.view(-1, 512).index_copy_(0, slots.flatten().long(), values)
    projected = _linear(q_b_proj, q).view(hidden.size(0), w_uk_t.size(0), 256)
    return _head_mm(projected, w_uk_t), q


def kpool_query(hidden, q_norm, wq_b, head_weight_f32):
    """Use rows 128: of the combined WK/weight matrix, cached as FP32."""
    if head_weight_f32.shape != (32, 4096) or head_weight_f32.dtype != torch.float32:
        raise ValueError("expected FP32 GLM KPool scoring weights [32,4096]")
    query = _linear(wq_b, q_norm).view(hidden.size(0), 32, 128)
    weights = F.linear(hidden.float(), head_weight_f32).to(query.dtype)
    return query, weights * (128 ** -0.5 * 32 ** -0.5)


def attention_epilogue_nope(latent, w_uv, o_proj):
    """Per-head W_UV followed by the caller's row-parallel output layer."""
    if w_uv.shape[1:] != (512, 256) or latent.shape[1:] != (w_uv.size(0), 512):
        raise ValueError("expected latent [T,N,512] and W_UV [N,512,256]")
    return _linear(o_proj, _head_mm(latent, w_uv).flatten(1))
