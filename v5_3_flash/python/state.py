# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend recurrent-state gather/scatter for the GLM-5.3-Flash KDA layers."""

import math

import torch

try:
    from .gather import gather_initial_states as _triton_gather
except ModuleNotFoundError as exc:
    if exc.name != "triton":
        raise
    _triton_gather = None


def gather_initial_states(state, indices, has_initial_state):
    """Read state rows with Triton when available, or torch on FLA-only hosts."""
    if state.device.type == "npu" and _triton_gather is not None:
        return _triton_gather(state, indices, has_initial_state)
    valid = has_initial_state.bool()
    slots = torch.where(valid, indices, 0).long()
    rows = state.index_select(0, slots)
    return torch.where(valid.view(-1, *([1] * (state.ndim - 1))), rows, 0)


def scatter_states(state: torch.Tensor, src: torch.Tensor, indices: torch.Tensor) -> None:
    """Write unique selected state rows without a contiguous copy of the pool."""
    if state.device.type != "npu":
        state.index_copy_(0, indices.to(torch.int64), src)
        return
    if indices.numel() == 0 or math.prod(state.shape[1:]) == 0:
        return
    assert state.ndim >= 2 and src.ndim == state.ndim
    assert indices.ndim == 1 and indices.device == state.device
    assert src.shape == (indices.numel(), *state.shape[1:])
    assert indices.dtype in (torch.int32, torch.int64)
    assert state[0].is_contiguous() and src[0].is_contiguous()
    # Treat each contiguous state as one cache row. These views preserve the
    # page stride and storage offset without copying the padded state pool.
    row_size = math.prod(state.shape[1:])
    import torch_npu
    torch_npu.npu_scatter_nd_update_(
        state.view(state.shape[0], row_size),
        indices.unsqueeze(-1),
        src.view(indices.numel(), row_size),
    )
