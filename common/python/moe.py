# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM inference adaptations of the Ascend router and BF16 MoE MLP."""
import torch
import torch.nn.functional as F


def moe_topk(logits, correction_bias, *, routed_scaling_factor=2.5):
    """GLM single-group sigmoid routing. Apply the scaling factor exactly once."""
    import torch_npu
    if logits.ndim != 2 or logits.size(1) not in (256, 288):
        raise ValueError("expected GLM router logits [T, 256] or [T, 288]")
    if correction_bias is not None and correction_bias.shape != logits.shape[1:]:
        raise ValueError("correction bias must have one value per expert")
    if correction_bias is not None:
        correction_bias = correction_bias.to(logits.dtype)
    weights, ids, _ = torch_npu.npu_moe_gating_top_k(
        logits, k=8, k_group=1, group_count=1, group_select_mode=1, renorm=1,
        norm_type=1, out_flag=False, routed_scaling_factor=routed_scaling_factor,
        eps=1e-20, bias=correction_bias,
    )
    return weights, ids


def swiglu(gate_up, *, limit=None):
    """GLM-5.3-Flash clamps the gate above and the up projection on both sides."""
    if gate_up.size(-1) % 2:
        raise ValueError("expected equal gate and up widths")
    gate, up = gate_up.chunk(2, dim=-1)
    if limit is not None and limit > 0:
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
        gate_up = torch.cat((gate, up), dim=-1)
    if gate_up.device.type == "npu":
        import torch_npu
        return torch_npu.npu_swiglu(gate_up)
    return F.silu(gate) * up


def shared_expert(x, gate_up, down, *, limit=None):
    """Pre-communication shared branch, torch.nn.Linear weight orientation."""
    return F.linear(swiglu(F.linear(x, gate_up), limit=limit), down)


def _gmm(x, weight, groups, group_list_type, dtype):
    import torch_npu
    if group_list_type not in (0, 1):
        raise ValueError("use 0 for cumulative ends or 1 for per-expert counts")
    return torch_npu.npu_grouped_matmul(
        x=[x], weight=[weight], bias=None, split_item=2, group_type=0,
        group_list=groups, group_list_type=group_list_type, output_dtype=dtype,
    )[0]


def grouped_experts(x, w13, w2, groups, *, group_list_type=1, limit=None):
    """BF16 experts on sorted tokens, weights in GMM orientation [E,K,N]."""
    mid = _gmm(x, w13, groups, group_list_type, x.dtype)
    return _gmm(swiglu(mid, limit=limit), w2, groups, group_list_type, x.dtype)
