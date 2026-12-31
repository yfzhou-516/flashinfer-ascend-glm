# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused adapters for CANN pooled indexing: inputs, cache writes and indices."""


import torch
import triton
import triton.language as tl

FP8_E4M3_MAX = tl.constexpr(448.0)


@triton.jit(do_not_specialize=["tail_rows", "tail_blocks", "cache_blocks", "INPUT_STRIDE", "INPUT_WIDTH"])
def _write_keypool_caches_kernel(
    tail,
    cache,
    scale_cache,
    key,
    gate,
    pooled,
    pooled_scales,
    writes,
    state_rows,
    state,
    slots,
    tail_rows,
    HEAD_DIM: tl.constexpr,
    PAGE_ROWS: tl.constexpr,
    tail_blocks,
    CAPACITY: tl.constexpr,
    cache_blocks,
    BLOCK_SIZE: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
    POOLED_STRIDE: tl.constexpr,
    INPUT_STRIDE,
    INPUT_WIDTH,
    SPECULATIVE: tl.constexpr,
    FP8: tl.constexpr,
    INT8: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    if row < tail_rows:
        input_row = row // INPUT_WIDTH * INPUT_STRIDE + row % INPUT_WIDTH
        dest = tl.load(writes + input_row).to(tl.int64)
        valid = (dest >= 0) & (dest // PAGE_ROWS < tail_blocks) & (dest % PAGE_ROWS < CAPACITY)
        if SPECULATIVE:
            k = tl.load(key + row * HEAD_DIM + cols, valid & (cols < HEAD_DIM), other=0)
            g = tl.load(
                gate + row * HEAD_DIM + cols - HEAD_DIM, valid & (cols >= HEAD_DIM) & (cols < 2 * HEAD_DIM), other=0
            )
            tail_value = tl.where(cols < HEAD_DIM, k, g)
        else:
            source = tl.load(state_rows + input_row, valid, other=0).to(tl.int64)
            tail_value = tl.load(state + source * 2 * HEAD_DIM + cols, valid & (cols < 2 * HEAD_DIM), other=0)
        tl.store(tail + dest * 2 * HEAD_DIM + cols, tail_value, valid & (cols < 2 * HEAD_DIM))
    else:
        pool_row = row - tail_rows
        slot = tl.load(slots + pool_row).to(tl.int64)
        valid = (slot >= 0) & (slot < cache_blocks * BLOCK_SIZE)
        pool_value = tl.load(pooled + pool_row * POOLED_STRIDE + cols, valid & (cols < HEAD_DIM), other=0)
        if FP8:
            pool_value = pool_value.to(tl.float32)
            maximum = tl.max(tl.abs(pool_value), 0)
            scale = tl.where(maximum > 0, maximum / FP8_E4M3_MAX, 1.0)
            pool_value = pool_value / scale
            tl.store(scale_cache + slot // BLOCK_SIZE * SCALE_STRIDE + slot % BLOCK_SIZE, scale, valid)
        address = cache + slot // BLOCK_SIZE * CACHE_STRIDE + slot % BLOCK_SIZE * HEAD_DIM + cols
        tl.store(address, pool_value, valid & (cols < HEAD_DIM))
        if INT8:
            scale = tl.load(pooled_scales + pool_row, valid, other=1.0)
            scale_address = scale_cache + slot // BLOCK_SIZE * SCALE_STRIDE + slot % BLOCK_SIZE
            tl.store(scale_address, scale, valid)


def write_keypool_caches(
    tail, cache, key, gate, pooled, pooled_slots, writes, state_indices, page_rows, state, scale_cache=None, pooled_scales=None
):
    tail_rows = writes.numel()
    pooled_rows = pooled.shape[0]
    fp8 = cache.dtype == torch.float8_e4m3fn
    int8 = cache.dtype == torch.int8
    if int8 != (pooled_scales is not None):
        raise ValueError("INT8 KPool keys and scales must be provided together.")
    if int8 and (
        scale_cache is None or scale_cache.shape != (*cache.shape[:-1], 1) or pooled_scales.shape != (pooled_rows,)
    ):
        raise ValueError("INT8 KPool scales must match physical cache slots and pooled rows.")
    # Each program writes one row: tail rows first, then pooled rows.
    _write_keypool_caches_kernel[(tail_rows + pooled_rows,)](
        tail,
        cache,
        scale_cache,
        key,
        gate,
        pooled,
        pooled_scales,
        writes,
        state_indices,
        state,
        pooled_slots,
        tail_rows,
        cache.shape[-1],
        page_rows,
        tail.shape[0],
        tail.shape[1],
        cache.shape[0],
        cache.shape[1],
        cache.stride(0),
        scale_cache.stride(0) if scale_cache is not None else 0,
        pooled.stride(0),
        writes.stride(0),
        writes.shape[1],
        key is not None,
        fp8,
        int8,
        triton.next_power_of_2(2 * cache.shape[-1]),
    )


@triton.jit(do_not_specialize=["num_reqs"], do_not_specialize_on_alignment=["positions"])
def _pack_indices_kernel(
    indices,
    positions,
    cumulative,
    output,
    INPUT_STRIDE: tl.constexpr,
    OUTPUT_STRIDE: tl.constexpr,
    TOPK: tl.constexpr,
    POOL_SIZE: tl.constexpr,
    num_reqs,
    OUTPUT_COLS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    valid_row = row < tl.load(cumulative + num_reqs - 1)
    position = tl.load(positions + row, valid_row, other=0).to(tl.int64)
    tail_start = (position + 1) // POOL_SIZE * POOL_SIZE
    history = tl.minimum(tail_start, TOPK).to(tl.int32)
    value = tl.load(indices + row * INPUT_STRIDE + cols, valid_row & (cols < history), other=-1)
    tail_columns = cols - history
    tail_count = (position + 1 - tail_start).to(tl.int32)
    # Keep wide index vectors in int32: Ascend scalarizes int64 vector
    # conversion to the int32 SFA output. Only position arithmetic is int64.
    tail_value = tail_start.to(tl.int32) + tail_columns
    value = tl.where(
        valid_row & (tail_columns >= 0) & (tail_columns < tail_count) & (cols < TOPK + POOL_SIZE - 1),
        tail_value,
        value,
    )
    tl.store(output + row * OUTPUT_STRIDE + cols, value, cols < OUTPUT_COLS)


def pack_keypool_indices(indices, positions, cumulative, topk, pool_size, output_buffer=None):
    width = topk + pool_size - 1
    if indices.dtype != torch.int32 or indices.dim() not in (2, 3) or indices.stride(-1) != 1:
        raise ValueError("expected contiguous int32 index rows")
    if indices.dim() == 3:
        if indices.size(1) != 1:
            raise ValueError("expected a single index head")
        indices = indices[:, 0]
    if indices.size(1) < topk or indices.stride(0) < topk and indices.size(0) > 1:
        raise ValueError("indices do not cover topk")
    if output_buffer is None:
        output_buffer = indices if indices.size(1) >= width else indices.new_empty((indices.size(0), width))
    if (output_buffer.dtype != torch.int32 or output_buffer.device != indices.device
            or output_buffer.ndim != 2 or output_buffer.shape[0] < indices.size(0)
            or output_buffer.shape[1] < width or output_buffer.stride(1) != 1
            or (indices.size(0) > 1 and output_buffer.stride(0) < output_buffer.shape[1])):
        raise ValueError("output_buffer must cover topk plus the unpooled tail")
    output = output_buffer[: indices.shape[0]]
    if not indices.shape[0]:
        return output[:, :width].unsqueeze(1)
    if not cumulative.numel() or positions.numel() < indices.shape[0]:
        raise ValueError("missing cumulative lengths or positions")
    _pack_indices_kernel[(indices.shape[0],)](
        indices,
        positions,
        cumulative,
        output,
        indices.stride(0),
        output.stride(0),
        topk,
        pool_size,
        cumulative.numel(),
        output.shape[1],
        triton.next_power_of_2(output.shape[1]),
    )
    return output[:, : topk + pool_size - 1].unsqueeze(1)
