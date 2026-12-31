# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Dispatch the full-tile portion of a single-batch BSND training call."""

import torch
import catlass.tla as tla
from catlass.tla.runtime import from_dlpack


def _bind(tensor):
    # Keep the original rank, including flat indices. The caller records the
    # tensors on the launch stream. Only this launch owns the DLPack binding.
    return from_dlpack(tensor, layout_tag=tla.arch.RowMajor)


def _whole_rows(kernel, rows, first_visible, seq, blocks, submit):
    count, width = rows.shape
    chunk = min(16, 32768 // width)
    workers = min(blocks * 2, (count + chunk - 1) // chunk)
    status = torch.empty(workers * 8, dtype=torch.int32, device=rows.device)
    scalars = (tla.Int32(first_visible), tla.Int32(seq))
    constants = (1, count, width, chunk)
    key = ("suffix_check", rows.device, workers, constants)
    submit(key, kernel, (rows.view(-1), status), constants, workers, bind=_bind, scalars=scalars)
    return not status.cpu().numpy()[::8].any()


def launch_full_suffix(query, key, indices, query_rope, key_rope, output, maxima, sums, scale, cores):
    """Write eligible trailing queries and return the row where that suffix starts."""
    seq = query.shape[1]
    width = indices.shape[-1]
    suffix = ((seq - (width - 1)) // cores) * cores
    start = seq - suffix
    if scale <= 0 or start <= 0 or suffix < width:
        return seq

    # The unchecked full-tile kernel needs a data-dependent admission check.
    # Its device-to-host read cannot run during capture: use the native kernel.
    if torch.npu.is_current_stream_capturing():
        return seq

    try:
        from flash_lab_dsl.operators._attention_device import attention_device
        from flash_lab_dsl.operators._sparse_forward._full_kv_check import full_sparse_index_check
        from flash_lab_dsl.operators._sparse_forward._full_kv_kernel import sparse_attention_full_tile_kernel
        from flash_lab_dsl.operators._sparse_forward._smla_launch import _i32_cached
    except ModuleNotFoundError as error:
        if error.name != "flash_lab_dsl":
            raise
        return seq

    from .kernels import _submit

    device = query.device
    blocks = attention_device(device).mixed_blocks
    rows = indices.view(seq, width)[start:]
    if not _whole_rows(full_sparse_index_check, rows, start + 1, seq, blocks, _submit):
        return seq

    # Flash Lab selects its separate-plane variant from the KV width. Both KV
    # arguments alias the model's latent and RoPE is supplied independently.
    content_dim = key.shape[-1]
    rope_dim = key_rope.shape[-1]
    content = key.view(seq, content_dim)
    rotary = key_rope.view(seq, rope_dim)
    # These two length vectors contain only fixed int32 metadata (16 bytes).
    cq = _i32_cached([0, suffix], device)
    co = _i32_cached([0, seq], device)
    stream = torch.npu.current_stream(device)
    cq.record_stream(stream)
    co.record_stream(stream)
    tensors = (
        query[:, start:].view(-1, content_dim),
        content,
        content,
        rows.view(-1),
        query_rope[:, start:].view(-1, rope_dim),
        rotary,
        rotary,
        cq,
        co,
        maxima.flatten(),
        output[:, start:].view(-1, content_dim),
        maxima.view(seq, -1)[start:].flatten(),
        sums.view(seq, -1)[start:].flatten(),
    )
    # Fixed BSND 16K: no sinks, return stats, prefetch Q, separate RoPE,
    # store sums, unpacked KV, eager staging. Same full-tile specialization.
    constants = (width, 0, 1, True, True, True, False, True)
    key_id = ("suffix_full", device, tuple(query.shape), start, content_dim, rope_dim, constants)
    _submit(
        key_id, sparse_attention_full_tile_kernel, tensors, constants, blocks, bind=_bind, scalars=(tla.Float32(scale),)
    )
    return start
