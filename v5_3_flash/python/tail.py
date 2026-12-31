# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch


def append_causal_tail(
    indices: torch.Tensor,
    positions: torch.Tensor,
    topk_tokens: int,
    pool_size: int,
) -> None:
    """Append unpooled tokens to the valid prefix required by CANN SFA."""
    tail_width = pool_size - 1
    if tail_width == 0:
        return
    positions = positions.to(torch.int64)
    tail_start = torch.div(positions + 1, pool_size, rounding_mode="floor") * pool_size
    tail_cols = torch.arange(tail_width, device=indices.device, dtype=torch.int64)
    tail_tokens = tail_start.unsqueeze(1) + tail_cols
    tail_values = torch.where(
        tail_cols < (positions + 1 - tail_start).unsqueeze(1),
        tail_tokens,
        -1,
    ).to(indices.dtype)
    # PKI packs complete pools at the front. Short requests have fewer than
    # topk_tokens history entries; placing the tail at that fixed column would
    # leave invalid holes, and SFA would skip the unpooled tokens.
    indices[:, topk_tokens:] = -1
    tail_offsets = tail_start.clamp(max=topk_tokens).unsqueeze(1) + tail_cols
    indices.scatter_(1, tail_offsets, tail_values)
