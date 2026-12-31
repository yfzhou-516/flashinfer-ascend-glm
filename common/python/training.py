"""Differentiable GLM building blocks. Use floating master weights, never decode caches.

Default paths use ordinary torch operations on the caller's device. Explicit
CANN paths require the provider's A5 wheel with its backward ops installed.
"""
import torch
import torch.nn.functional as F

from .indexer import indexer_kl_loss as indexer_kl_loss
from .linear import gemm as gemm, grouped_matmul as grouped_matmul, topk as topk
from .loss import cross_entropy as cross_entropy, vocab_parallel_cross_entropy as vocab_parallel_cross_entropy


def _acc(x):
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def _rms(x, weight, eps):
    a = _acc(x)
    return (a * torch.rsqrt(a.square().mean(-1, keepdim=True) + eps) * weight).to(x.dtype)


def _rope(x, sin, cos):
    # GLM uses interleaved inputs, split low/high outputs.
    if sin is None or cos is None or sin.shape != cos.shape or sin.shape != (x.size(0), x.size(-1)):
        raise ValueError("expected sin and cos [T, rotary_dim]")
    even, odd = x[..., ::2], x[..., 1::2]
    if x.ndim == 3:
        sin, cos = sin[:, None], cos[:, None]
    sl, sh = sin.chunk(2, -1)
    cl, ch = cos.chunk(2, -1)
    return torch.cat((even * cl - odd * sl, even * sh + odd * ch), -1).to(x.dtype)


def mla_prolog(x, w_dq, w_uq, w_uk, w_dkv, gamma_q, gamma_kv, sin=None, cos=None, *, eps=1e-5):
    """Return absorbed Q, latent K, latent V and normalized Q without in-place writes.

    Projection matrices use [in,out], W_UK uses [heads,nope,latent].
    Omit both tables for Flash. K and Q carry the rotary suffix when present.
    """
    heads, nope, latent = w_uk.shape
    rotary = w_dkv.size(1) - latent
    if rotary < 0 or rotary % 2 or w_uq.size(1) != heads * (nope + rotary):
        raise ValueError("inconsistent per-head and latent dimensions")
    if not rotary and (sin is not None or cos is not None):
        raise ValueError("NoPE does not accept RoPE tables")
    norm = _rms(x @ w_dq, gamma_q, eps)
    q = (norm @ w_uq).unflatten(-1, (heads, nope + rotary))
    kv = x @ w_dkv
    v = _rms(kv[:, :latent], gamma_kv, eps)
    absorbed = torch.einsum("thd,hdl->thl", q[..., :nope], w_uk)
    if not rotary:
        return absorbed, v, v, norm
    return (torch.cat((absorbed, _rope(q[..., nope:], sin, cos)), -1),
            torch.cat((v, _rope(kv[:, latent:], sin, cos)), -1), v, norm)


def qli_prolog(x, norm, w_k, w_q, weight_proj, gamma, bias, sin, cos, hadamard, *, eps=1e-6):
    """Floating Q/K before quantization plus per-head projection. No paged cache."""
    width = w_k.size(1)
    rotary = sin.size(-1)
    if not 0 < rotary <= width or rotary % 2:
        raise ValueError("invalid indexer RoPE width")

    def transform(z):
        return torch.cat((_rope(z[..., :rotary], sin, cos), z[..., rotary:]), -1) @ hadamard

    k = x @ w_k
    k = F.layer_norm(_acc(k), (width,), _acc(gamma), _acc(bias), eps).to(k.dtype)
    q = (norm @ w_q).unflatten(-1, (weight_proj.size(1), width))
    return transform(q), transform(k), _acc(x) @ _acc(weight_proj)


def attention_epilogue(latent, w_uv, w_o):
    """Per-head [N,L,V] V projection followed by [N*V,H] output projection."""
    return torch.einsum("tnl,nlv->tnv", latent, w_uv).flatten(1) @ w_o


def moe_topk(logits, correction_bias=None, *, topk=8, factor=2.5):
    """Bias influences selection only. Normalize the original sigmoid scores."""
    scores = _acc(logits).sigmoid()
    selection = scores if correction_bias is None else scores + correction_bias
    ids = selection.topk(topk, dim=-1).indices
    selected = scores.gather(-1, ids)
    return selected * (factor / selected.sum(-1, keepdim=True).clamp_min(1e-20)), ids


def moe(x, logits, correction_bias, w13, w2, *, shared=None, topk=8, factor=2.5, limit=None):
    """Single-rank reference. Expert weights [E,2I,H] and [E,H,I], shared pair without E."""
    from .moe import shared_expert
    weights, ids = moe_topk(logits, correction_bias, topk=topk, factor=factor)
    if logits.shape != (x.size(0), w13.size(0)) or w2.size(0) != w13.size(0):
        raise ValueError("one router column per expert required")
    result = torch.zeros_like(_acc(x))
    for e in range(w13.size(0)):
        tokens, ranks = torch.where(ids == e)
        if tokens.numel() == 0:
            continue
        branch = shared_expert(x.index_select(0, tokens), w13[e], w2[e], limit=limit)
        contrib = _acc(branch) * weights[tokens, ranks, None]
        result = result.index_add(0, tokens, contrib)
    if shared is not None:
        result = result + _acc(shared_expert(x, *shared, limit=limit))
    return result.to(x.dtype)
