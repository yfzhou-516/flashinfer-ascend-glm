"""Sparse Indexer KL loss and gradients for preselected keys."""
import torch
from torch.autograd.function import once_differentiable


def _check(q, k, w, causal):
    if q.ndim != 3 or k.ndim != 2 or q.shape[:2] != w.shape or q.size(2) != k.size(1):
        raise ValueError("expected q[T,H,D], k[S,D], w[T,H]")
    if not q.size(0) or not k.size(0) or (causal and k.size(0) < q.size(0)):
        raise ValueError("each query must see at least one key")


def _acc(x):
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def _visible(q, k, ids, causal):
    valid = (ids >= 0) & (ids < k.size(0))
    if causal:
        end = torch.arange(q.size(0), device=q.device) + k.size(0) - q.size(0)
        valid = valid & (ids <= end[:, None])
    return valid


def _scores(q, keys, w, valid):
    products = (_acc(q) @ keys).relu()
    logits = (_acc(w).unsqueeze(1) @ products).squeeze(1)
    return logits.masked_fill(~valid, -torch.inf)


def _cann_grad(q, k, w, target, ids, causal):
    from cann_ops_transformer import ops
    heads, dim = q.shape[1:]
    if dim != 128 or q.dtype not in (torch.float16, torch.bfloat16) or q.dtype != k.dtype:
        raise ValueError("A5 requires matching BF16/FP16 q and k with D=128")
    opts = dict(layout_q="BSND", layout_k="BSND", mask_mode=3 if causal else 0, cmp_ratio=1)
    shape = dict(batch_size=1, max_seqlen_q=q.size(0), max_seqlen_k=k.size(0), **opts)
    args = (q[None].contiguous(), k[None, :, None].contiguous(), w[None].float().contiguous())
    p = target[None, :, None].float().contiguous()
    if not 1 <= ids.size(1) <= 2048:
        raise ValueError("A5 sparse indexer supports 1 to 2048 selected keys")
    meta = ops.sparse_lightning_indexer_kl_loss_grad_metadata(heads, 1, dim, topk=ids.size(1), **shape)
    outputs = ops.sparse_lightning_indexer_kl_loss_grad(
        *args, ids[None, :, None].int().contiguous(), p, metadata=meta, **opts
    )
    dq, dk, dw, probabilities = outputs
    return dq[0], dk[0, :, 0], dw[0].to(w.dtype), probabilities[0, :, 0]


class _FusedKL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, w, target, ids, causal):
        dq, dk, dw, probs = _cann_grad(q, k, w, target, ids, causal)
        ctx.save_for_backward(dq, dk, dw)
        # Padding carries zero target mass and may have undefined probabilities.
        logp = probs.masked_fill(target == 0, 1).log()
        return (target * (target.masked_fill(target == 0, 1).log() - logp)).sum()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return (*(g * grad for g in ctx.saved_tensors), None, None, None)


def indexer_kl_loss(q, k, w, attention, *, indices, causal=True, reduction="mean", fused=False):
    """Sparse KL(teacher || indexer) on selected keys.

    Pass [T,K] indices and detached teacher mass in the same order, [T,K] or
    [T,heads,K]. Use -1 only for trailing padding. IDs must be unique per row.
    """
    _check(q, k, w, causal)
    if reduction not in ("mean", "sum"):
        raise ValueError("expected mean over queries or sum")
    if (indices is None or indices.ndim != 2 or indices.shape[0] != q.size(0)
            or indices.dtype not in (torch.int32, torch.int64)):
        raise ValueError("expected [T,K] integer indices")
    if ((indices < -1) | (indices >= k.size(0))).any():
        raise ValueError("index outside key sequence")
    ids = indices.long()
    valid = _visible(q, k, ids, causal)
    target = _acc(attention.detach())
    if target.ndim == 3:
        target = target.sum(1)
    if target.shape != (q.size(0), ids.size(1)) or not target.is_floating_point():
        raise ValueError("expected floating teacher mass aligned to the score columns")
    target = target.masked_fill(~valid, 0)
    mass = target.sum(-1, keepdim=True)
    if (target < 0).any() or not (torch.isfinite(mass) & (mass > 0)).all():
        raise ValueError("teacher must have finite positive mass on every visible row")
    target = target / mass
    if fused:
        ids = ids.masked_fill(~valid, -1)
        if ((ids[:, :-1] == -1) & (ids[:, 1:] != -1)).any():
            raise ValueError("fused indexer needs valid keys before padding")
        total = _FusedKL.apply(q, k, w, target.float(), ids, causal)
    else:
        keys = _acc(k)[ids.masked_fill(~valid, 0)].transpose(-1, -2)
        logits = _scores(q, keys, w, valid)
        logp = logits.log_softmax(-1).masked_fill(~valid, 0)
        total = (target * (target.masked_fill(target == 0, 1).log() - logp)).sum()
    return total / q.size(0) if reduction == "mean" else total
