# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM bounded-gate contracts for the AscendC KDA operators."""

from .state import gather_initial_states, scatter_states
from .fla import run_chunk_kda, run_chunk_kda_c32, run_recurrent_kda

KDA_MAX_RECURRENT_TOKENS = 8


def recurrent_kda(
    q,
    k,
    v,
    raw_gate,
    raw_beta,
    state,
    cu_seqlens,
    state_indices,
    a_log,
    dt_bias,
    lower_bound,
    num_accepted_tokens=None,
    output_buffer=None,
):
    """Update the selected VK state slots, including MTP rejection rollback."""
    num_seqs = cu_seqlens.numel() - 1
    state_indices = state_indices[:num_seqs]
    if num_accepted_tokens is not None:
        num_accepted_tokens = num_accepted_tokens[:num_seqs]
    output = run_recurrent_kda(
        q,
        k,
        v,
        raw_gate,
        raw_beta,
        state,
        cu_seqlens,
        state_indices,
        a_log,
        dt_bias,
        lower_bound=lower_bound,
        beta_is_preprocessed=False,
        num_accepted_tokens=num_accepted_tokens,
    )
    if output_buffer is not None:
        from .output_writeback import write_recurrent_output
        write_recurrent_output(output, output_buffer, cu_seqlens)
        return output_buffer
    return output


def chunk_kda(
    q,
    k,
    v,
    raw_gate,
    raw_beta,
    state,
    state_indices,
    has_initial_state,
    cu_seqlens,
    chunk_indices,
    a_log,
    dt_bias,
    lower_bound,
    *,
    chunk_size=64,
):
    """Prefill with C64 or fused C32. Pass None for FLA to derive chunk indices."""
    if chunk_size not in (32, 64):
        raise ValueError("expected chunk_size=32 or 64")
    initial_state = gather_initial_states(state, state_indices, has_initial_state).float().contiguous()
    if chunk_size == 32:
        output, final_state = run_chunk_kda_c32(
            q, k, v, raw_gate, raw_beta, initial_state, cu_seqlens, chunk_indices,
            a_log, dt_bias, lower_bound=lower_bound,
        )
    else:
        output, final_state = run_chunk_kda(
            q, k, v, raw_gate, raw_beta.float().sigmoid(), initial_state, cu_seqlens, chunk_indices,
            a_log, dt_bias, lower_bound=lower_bound, use_qk_l2norm_in_kernel=True,
        )
    scatter_states(state, final_state.to(state.dtype), state_indices)
    return output


def kda_output_norm(x, gate, weight, *, eps=1e-6):
    """Gated RMSNorm on the final channel dimension."""
    from .training import gated_rmsnorm
    return gated_rmsnorm(x, gate, weight, eps=eps)
