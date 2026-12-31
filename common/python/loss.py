"""Token-level language-model losses. Caller aligns the next-token labels."""
import torch
import torch.nn.functional as F


def cross_entropy(logits, labels, *, ignore_index=-100, reduction="mean", label_smoothing=0.0, fused=False):
    """Class-index CE on [..., vocab] logits. No implicit shift. Raw CANN outputs are available separately."""
    if logits.ndim < 2 or labels.shape != logits.shape[:-1]:
        raise ValueError("expected one class index per token")
    if labels.dtype not in (torch.int32, torch.int64):
        raise TypeError("labels must be int32 or int64")
    if reduction not in ("sum", "mean", "none") or not 0 <= label_smoothing <= 1:
        raise ValueError("invalid reduction or label_smoothing")
    x = logits.flatten(0, -2).contiguous()
    y = labels.reshape(-1).long().contiguous()
    if fused:
        import torch_npu
        # Avoid feeding negative padding IDs to the A5 vector kernel. Mask loss
        # and upstream gradients before reduction, including in the all-pad case.
        valid = y != ignore_index
        safe = y.masked_fill(~valid, 0)
        if ((safe < 0) | (safe >= x.size(1))).any():
            raise ValueError("label outside vocabulary")
        per_token = torch_npu.npu_cross_entropy_loss(
            x, safe, reduction="none", ignore_index=-100, label_smoothing=label_smoothing,
        )[0].reshape(-1).masked_fill(~valid, 0)
        if reduction == "none":
            loss = per_token
        else:
            total = per_token.sum(dtype=torch.float32)
            loss = (total / valid.sum().clamp_min(1) if reduction == "mean" else total)
            if reduction == "mean":
                loss = loss.masked_fill(~valid.any(), float("nan"))
            loss = loss.to(logits.dtype)
    else:
        loss = F.cross_entropy(x, y, reduction=reduction, ignore_index=ignore_index,
                               label_smoothing=label_smoothing)
    return loss.reshape(labels.shape if reduction == "none" else ())


def vocab_parallel_cross_entropy(logits, labels, *, group=None, ignore_index=-100, reduction="mean"):
    """Equal contiguous vocabulary shards in rank order. Labels are replicated global IDs."""
    import torch.distributed as dist
    if not dist.is_initialized() or dist.get_world_size(group) == 1:
        return cross_entropy(logits, labels, ignore_index=ignore_index, reduction=reduction)
    if logits.ndim < 2 or labels.shape != logits.shape[:-1] or labels.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected integer labels with shape logits.shape[:-1]")
    width = logits.size(-1)
    start = dist.get_rank(group) * width
    valid = labels != ignore_index
    if (valid & ((labels < 0) | (labels >= dist.get_world_size(group) * width))).any():
        raise ValueError("label outside global vocabulary")
    x = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
    maximum = x.detach().amax(-1)
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=group)
    shifted = x - maximum.unsqueeze(-1)
    local = labels.long() - start
    owned = valid & (local >= 0) & (local < width)
    picked = shifted.gather(-1, local.masked_fill(~owned, 0).unsqueeze(-1)).squeeze(-1)
    stats = torch.stack((shifted.exp().sum(-1), picked.masked_fill(~owned, 0)))
    # Each rank differentiates the replicated loss only with respect to its own shard.
    totals = stats.detach().clone()
    dist.all_reduce(totals, group=group)
    z, target = (totals + (stats - stats.detach())).unbind()
    losses = (z.log() - target).masked_fill(~valid, 0)
    if reduction == "none":
        return losses
    if reduction == "sum":
        return losses.sum()
    if reduction == "mean":
        return losses.sum() / valid.sum()
    raise ValueError("invalid reduction")
