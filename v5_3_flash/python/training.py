"""Flash-specific training operators."""
import torch
import torch.nn.functional as F

from ..common.training import _acc, _rms

def causal_conv1d(x, weight, bias=None):
    """Depthwise causal convolution + SiLU. Supply independent sequences [B,T,C]."""
    if weight.ndim == 2:
        weight = weight.unsqueeze(1)
    width = weight.size(-1)
    padded = F.pad(x.transpose(1, 2), (width - 1, 0))
    return F.silu(F.conv1d(padded, weight, bias, groups=x.size(2))).transpose(1, 2)


class _FlaChunkKDA(torch.autograd.Function):
    """FLA A5 V2 uses KV states internally and saved head-major intermediates."""

    @staticmethod
    def forward(ctx, q, k, v, gate, beta, a_log, bias, initial, lower, training):
        from fla_npu.ops.ascendc import chunk_kda_fwd

        ctx.set_materialize_grads(False)
        scale = q.shape[-1] ** -0.5
        out, final, gk, aqk, akk, w, _, qg, kg, v_new, h, *_ = chunk_kda_fwd(
            q, k, v, gate, beta, scale, 64, layout="BSND", initial_state=initial,
            output_final_state=True, state_v_first=False, safe_gate=True, lower_bound=lower,
            use_gate_in_kernel=True, A_log=a_log, dt_bias=bias, disable_recompute=training,
            use_qk_l2norm_in_kernel=False, use_beta_sigmoid_in_kernel=False, use_exp2=True,
        )
        if training:
            ctx.scale, ctx.lower = scale, lower
            ctx.save_for_backward(q, k, v, beta, gk, aqk, akk, w, qg, kg, v_new, h, gate, a_log, bias)
        return out, final.transpose(-1, -2).contiguous()

    @staticmethod
    def backward(ctx, d_out, d_final):
        if d_final is not None:
            raise RuntimeError("FLA A5 does not support final-state gradients; use fused=False")
        from fla_npu.ops.ascendc import chunk_kda_bwd

        q, k, v, beta, gk, aqk, akk, w, qg, kg, v_new, h, gate, a_log, bias = ctx.saved_tensors
        dq, dk, dv, db, dg, _, da, dbias = chunk_kda_bwd(
            q, k, v, beta, gk, aqk, akk, w, qg, kg, v_new, h, d_out.contiguous(), ctx.scale,
            raw_g=gate, A_log=a_log, dt_bias=bias, chunk_size=64, layout="BSND",
            safe_gate=True, lower_bound=ctx.lower, use_gate_in_kernel=True,
            disable_recompute=True, state_v_first=False, use_exp2=True,
        )
        return dq, dk, dv, dg, db, da, dbias, None, None, None


def _fla_kda(q, k, v, gate, beta, a_log, dt_bias, initial, lower):
    if any(x.dtype != torch.bfloat16 or x.size(-1) != 128 for x in (q, k, v)):
        raise ValueError("FLA A5 KDA requires BF16 Q/K/V and 128-wide heads")
    if lower is None or not -5.0 <= lower < 0:
        raise ValueError("FLA A5 KDA requires -5 <= lower_bound < 0")
    training = torch.is_grad_enabled() and any(
        x is not None and x.requires_grad for x in (q, k, v, gate, beta, a_log, dt_bias, initial)
    )
    if initial is not None:
        if training:
            raise ValueError("FLA A5 backward requires zero initial state; omit initial_state or use fused=False")
        initial = initial.float().transpose(-1, -2).clone(memory_format=torch.contiguous_format)
    # Keep norm and sigmoid differentiable outside FLA. A5 backward takes effective beta.
    return _FlaChunkKDA.apply(
        F.normalize(q.float(), dim=-1).bfloat16().contiguous(),
        F.normalize(k.float(), dim=-1).bfloat16().contiguous(), v.contiguous(),
        gate.contiguous(), beta.float().sigmoid().contiguous(), a_log.float().reshape(-1).contiguous(),
        dt_bias.float().reshape(-1).contiguous(), initial, lower, training,
    )


def kda(q, k, v, gate, beta, a_log, dt_bias, initial_state=None, *, lower_bound=-5.0, fused=False):
    """BSND bounded-gate KDA. Return output and final [B,H,V,K] state.

    fused=True uses FLA C64 with gradients through the attention output only.
    Use the PyTorch reference for differentiable initial or final states.
    """
    batch, length, heads, dim = q.shape
    if (k.shape != q.shape or gate.shape != q.shape or v.shape[:3] != q.shape[:3]
            or beta.shape != q.shape[:3] or not length):
        raise ValueError("expected nonempty BSND with one beta per token and head")
    if fused:
        return _fla_kda(q, k, v, gate, beta, a_log, dt_bias, initial_state, lower_bound)
    output_dtype = v.dtype
    q, k = (F.normalize(_acc(z), dim=-1, eps=1e-6) for z in (q, k))
    v = _acc(v)
    shifted = _acc(gate) + _acc(dt_bias).reshape(heads, dim)
    a = _acc(a_log).reshape(heads, 1).exp()
    log_decay = (-a * F.softplus(shifted) if lower_bound is None
                 else lower_bound * torch.sigmoid(a * shifted))
    state = (v.new_zeros((batch, heads, v.size(-1), dim)) if initial_state is None
             else _acc(initial_state))
    rate = _acc(beta).sigmoid()
    outputs = []
    for t in range(length):
        state = state * log_decay[:, t].exp().unsqueeze(-2)
        key = k[:, t, :, None, :]
        delta = (v[:, t] - (state * key).sum(-1)) * rate[:, t, :, None]
        state = state + delta.unsqueeze(-1) * key
        outputs.append((state * q[:, t, :, None, :]).sum(-1) * dim**-0.5)
    return torch.stack(outputs, 1).to(output_dtype), state


def gated_rmsnorm(x, gate, weight, *, eps=1e-6):
    return _rms(x, weight, eps) * gate.sigmoid()


def key_pool(hidden, wk, wg, ape, gamma, bias, *, eps=1e-6):
    """One unpadded sequence, WK/WG [D,H]. Return complete pools and unpooled tail keys."""
    pool, width = ape.shape
    key = F.layer_norm(_acc(F.linear(hidden, wk)), (width,), _acc(gamma), _acc(bias), eps)
    gate = _acc(F.linear(hidden, wg))
    count = hidden.size(0) // pool
    stop = count * pool
    weights = (gate[:stop].reshape(count, pool, width) + ape).softmax(dim=1)
    return (key[:stop].reshape(count, pool, width) * weights).sum(1), key[stop:]


def pool_key_indexer(query, pooled, weights, *, pool=4, topk=2048):
    """Single-sequence causal training reference. Scores are differentiable, IDs are discrete.

    weights must already include the GLM head and dot-product scaling.
    Returns [T,num_pools] masked scores and [T,topk+pool-1] token IDs.
    """
    if pool < 1 or topk < 1 or topk % pool or pooled.size(0) != query.size(0) // pool:
        raise ValueError("expected complete pools of this sequence and topk divisible by pool size")
    scores = torch.einsum("thp,th->tp", (_acc(query) @ _acc(pooled).T).relu(), _acc(weights))
    length = torch.arange(1, len(query) + 1, device=query.device)[:, None]
    complete = length // pool
    ids = torch.arange(len(pooled), device=query.device)
    masked = scores.masked_fill(ids >= complete, -torch.inf)
    n = min(topk // pool, len(pooled))
    selected = masked.topk(n, -1).indices
    token_ids = (selected[..., None] * pool + torch.arange(pool, device=query.device)).flatten(1)
    token_ids = F.pad(token_ids, (0, topk + pool - 1 - n * pool), value=-1)
    cols = torch.arange(token_ids.size(1), device=query.device)
    history = (complete * pool).clamp(max=topk)
    tail = cols - history
    fill = torch.where(tail < length % pool, complete * pool + tail, -1)
    return masked, torch.where(cols < history, token_ids, fill).int()


def sinkhorn(logits, *, iterations=20, eps=1e-6):
    if iterations < 1:
        raise ValueError("iterations must be positive")
    p = _acc(logits).softmax(-1) + eps
    p = p / (p.sum(-2, keepdim=True) + eps)
    for _ in range(iterations - 1):
        p = p / (p.sum(-1, keepdim=True) + eps)
        p = p / (p.sum(-2, keepdim=True) + eps)
    return p


def hc_pre(x, phi, alpha, bias, *, iterations=20, rms_eps=1e-5, hc_eps=1e-6, fused=False):
    """Return post, residual mix, layer input in the GLM order."""
    n = x.size(-2)
    if fused:
        from cann_ops_transformer.ops import mhc_pre_sinkhorn
        y, post, mix = mhc_pre_sinkhorn(x, phi, alpha, bias, n, iterations, hc_eps, rms_eps)
        return post.unsqueeze(-1), mix.reshape(*x.shape[:-2], n, n), y
    z = _acc(x).flatten(-2)
    logits = F.linear(z, _acc(phi)) * torch.rsqrt(z.square().mean(-1, keepdim=True) + rms_eps)
    pre, post, res = logits.split([n, n, n*n], dim=-1)
    pre = (pre * alpha[0] + bias[:n]).sigmoid() + hc_eps
    post = 2 * (post * alpha[1] + bias[n:2*n]).sigmoid()
    mix = sinkhorn((res * alpha[2] + bias[2*n:]).unflatten(-1, (n, n)), iterations=iterations, eps=hc_eps)
    return post.unsqueeze(-1), mix, (pre.unsqueeze(-1) * _acc(x)).sum(-2).to(x.dtype)


def hc_post(x, residual, post, comb, *, fused=False):
    if fused:
        from cann_ops_transformer.ops import mhc_post
        if residual.dim() == 3:
            return mhc_post(residual[None], comb[None], x[None], post.squeeze(-1)[None]).squeeze(0)
        return mhc_post(residual, comb, x, post.squeeze(-1))
    return (comb.transpose(-1, -2) @ _acc(residual) + post * _acc(x).unsqueeze(-2)).to(x.dtype)
