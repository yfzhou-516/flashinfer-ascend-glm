"""Independent CPU golden oracle and deterministic NPU cases for glm_v5.qli_prolog."""

from __future__ import annotations

import torch

from .operator import (
    DEFAULT_LN_EPS,
    HEAD_DIM,
    HIDDEN,
    MX_GROUP,
    Q_HEADS,
    Q_LORA,
    Q_OUT_DIM,
    ROPE_DIM,
    WEIGHT_DIM,
    pack_wq_nz,
)

# Output order: (q_idx_out, q_sc_out, weights_out).
# q_idx_out is canonicalized to dequantized float8_e4m3fn values (without E8M0 scale);
# q_sc_out is canonicalized to uint8 E8M0 exponent codes; weights_out is float32.
TOLERANCES = (
    (0.5, 0.125),
    (1.0, 0.0),
    (2e-3, 2e-3),
)

CASE_PARAMETERS = (
    {"tokens": 1, "seed": 101},
    {"tokens": 4, "seed": 102},
    {"tokens": 7, "seed": 103},
    {"tokens": 16, "seed": 104},
    {"tokens": 36, "seed": 105, "include_negative_slot": True},
    {"tokens": 64, "seed": 106, "ln_eps": 1e-5},
    {"tokens": 160, "seed": 107},
    {"tokens": 320, "seed": 108, "scale_3d": True, "paged_cache": True},
)


def decode_e4m3fn_cpu(fp8_tensor: torch.Tensor) -> torch.Tensor:
    """Decode raw E4M3FN byte bits to FP32 on CPU without device FP8 cast quirks."""
    u = fp8_tensor.detach().cpu().view(torch.uint8).to(torch.int32)
    sign = torch.where((u & 0x80) != 0, -1.0, 1.0)
    exp = (u >> 3) & 0x0F
    man = u & 0x07
    sub = (man.float() / 8.0) * (2.0**-6)
    norm = (1.0 + man.float() / 8.0) * torch.pow(2.0, exp.float() - 7.0)
    val = torch.where(exp == 0, sub, norm) * sign
    is_nan = (exp == 15) & (man == 7)
    return torch.where(is_nan, torch.full_like(val, float("nan")), val)


def decode_mx_cpu(fp8_tensor: torch.Tensor, scale_tensor: torch.Tensor) -> torch.Tensor:
    """Dequantize MXFP8 (E4M3FN data + E8M0 group-32 scales) to FP32 on CPU."""
    vals = decode_e4m3fn_cpu(fp8_tensor)
    sc_u8 = scale_tensor.detach().cpu().view(torch.uint8).to(torch.float32)
    scales = torch.pow(2.0, sc_u8 - 127.0).reshape(-1, 1)
    return (vals.reshape(-1, MX_GROUP) * scales).reshape(fp8_tensor.shape)


def _encode_e4m3fn_rint_cpu(x_f32: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest-even FP32 -> E4M3FN (matching IEEE/Ascend SAT RINT semantics)."""
    x = x_f32.to(torch.float32)
    sign = (x < 0).to(torch.uint8)
    ax = x.abs().clamp(max=448.0)
    # Build exact 127 non-negative finite E4M3FN codebook once on CPU (0..126).
    codes = torch.arange(127, dtype=torch.int32)
    exp = (codes >> 3) & 0x0F
    man = codes & 0x07
    lut = torch.where(
        exp == 0,
        (man.float() / 8.0) * (2.0**-6),
        (1.0 + man.float() / 8.0) * torch.pow(2.0, exp.float() - 7.0),
    )
    flat = ax.reshape(-1)
    idx = torch.searchsorted(lut, flat).clamp(0, 126)
    lo = (idx - 1).clamp(min=0)
    hi = idx
    d_lo = (flat - lut[lo]).abs()
    d_hi = (lut[hi] - flat).abs()
    # Ties round to even code (LSB == 0).
    choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((lo & 1) == 1))
    mag = torch.where(choose_hi, hi, lo).to(torch.uint8).reshape(x.shape)
    out = (sign << 7) | mag
    return torch.where(torch.isnan(x), torch.full_like(out, 0x7F), out)


def dynamic_mx_quant_cpu(x_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent CPU MXFP8 dynamic quantization matching hardware BF16 -> E4M3FN + E8M0."""
    orig_shape = x_bf16.shape
    x = x_bf16.detach().cpu().to(torch.bfloat16)
    # Compute shared E8M0 scale from BF16 raw exponent bits per 32-element block,
    # matching the hardware exponent-extraction formula: scale = max(max_exp, 8) - 8.
    bits = x.view(torch.uint16).to(torch.int32).reshape(-1, MX_GROUP)
    abs_bits = bits & 0x7FFF
    max_bits = abs_bits.max(dim=-1).values
    is_nan = max_bits > 0x7F80
    exp_bits = (max_bits >> 7).clamp(min=8)
    scale_u8 = torch.where(is_nan, torch.full_like(exp_bits, 255), exp_bits - 8).to(torch.uint8)
    # gain = 2^(127 - scale_u8) = 2^(254 - scale_u8 - 127)
    inv_bits = ((254 - scale_u8.to(torch.int32)) << 7).to(torch.uint16).view(torch.bfloat16)
    scaled = (x.reshape(-1, MX_GROUP) * inv_bits.unsqueeze(-1)).clamp(-448.0, 448.0).float()
    fp8_u8 = _encode_e4m3fn_rint_cpu(scaled).reshape(orig_shape)
    sc_shape = (*orig_shape[:-1], orig_shape[-1] // MX_GROUP)
    return fp8_u8, scale_u8.reshape(sc_shape)


def _apply_rope64_cpu(x_bf16: torch.Tensor, sin_bf16: torch.Tensor, cos_bf16: torch.Tensor) -> torch.Tensor:
    """Interleaved 64-dim RoPE on CPU matching the fused kernel BF16 materialization."""
    x64 = x_bf16[..., :ROPE_DIM].float()
    ev = x64[..., 0::2]
    od = x64[..., 1::2]
    sin_f = sin_bf16.float()
    cos_f = cos_bf16.float()
    lo = ev * cos_f[..., :32] - od * sin_f[..., :32]
    hi = ev * sin_f[..., 32:64] + od * cos_f[..., 32:64]
    rot = torch.cat([lo, hi], dim=-1).to(torch.bfloat16)
    return torch.cat([rot, x_bf16[..., ROPE_DIM:]], dim=-1)


def _unpack_wq_cpu(w_q_nz: torch.Tensor, s_wq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    wq_kn = w_q_nz.detach().cpu().view(torch.uint8).permute(1, 2, 0, 3).contiguous().reshape(Q_LORA, Q_OUT_DIM)
    swq_kn = (
        s_wq.detach()
        .cpu()
        .view(torch.uint8)
        .reshape(Q_LORA // (2 * MX_GROUP), Q_OUT_DIM, 2)
        .permute(0, 2, 1)
        .contiguous()
        .reshape(Q_LORA // MX_GROUP, Q_OUT_DIM)
    )
    return wq_kn, swq_kn


def _unpack_swk_cpu(s_wk: torch.Tensor) -> torch.Tensor:
    return (
        s_wk.detach()
        .cpu()
        .view(torch.uint8)
        .reshape(HIDDEN // (2 * MX_GROUP), HEAD_DIM, 2)
        .permute(0, 2, 1)
        .contiguous()
        .reshape(HIDDEN // MX_GROUP, HEAD_DIM)
    )


def golden(
    hidden: torch.Tensor,
    hidden_fp8: torch.Tensor,
    hidden_scale: torch.Tensor,
    q_norm: torch.Tensor,
    q_norm_scale: torch.Tensor,
    w_k: torch.Tensor,
    s_wk: torch.Tensor,
    weight_proj: torch.Tensor,
    w_q_nz: torch.Tensor,
    s_wq: torch.Tensor,
    ln_gamma: torch.Tensor,
    ln_beta: torch.Tensor,
    rope_sin: torch.Tensor,
    rope_cos: torch.Tensor,
    hadamard: torch.Tensor,
    slot_map: torch.Tensor,
    k_cache: torch.Tensor,
    k_sc_cache: torch.Tensor,
    *,
    ln_eps: float = DEFAULT_LN_EPS,
):
    """Independent CPU golden reference returning ``(q_idx_out, q_sc_out, weights_out)``
    and updating ``k_cache`` and ``k_sc_cache`` in place (on CPU copies).
    """
    tokens = int(hidden.shape[0])
    # Separate BF16 head weight projection: [T, 6144] @ [6144, 32] -> [T, 32] FP32
    h_f32 = hidden.detach().cpu().to(torch.bfloat16).float()
    wp_f32 = weight_proj.detach().cpu().to(torch.bfloat16).float()
    weights_out = (h_f32 @ wp_f32).contiguous()

    # Separate MXFP8 K projection: dequant(hidden_fp8, hidden_scale) @ dequant(w_k, s_wk) -> [T, 128] FP32
    h_deq = decode_mx_cpu(
        hidden_fp8.detach().cpu(),
        hidden_scale.detach().cpu().view(torch.uint8).reshape(tokens, -1),
    )
    swk_kn_u8 = _unpack_swk_cpu(s_wk)
    wk_deq = (
        decode_mx_cpu(w_k.detach().cpu().view(torch.uint8).t().contiguous(), swk_kn_u8.t().contiguous())
        .t()
        .contiguous()
    )
    k_proj_f32 = h_deq @ wk_deq  # [T, 128] FP32

    k_ln = torch.nn.functional.layer_norm(
        k_proj_f32,
        (HEAD_DIM,),
        ln_gamma.detach().cpu().float(),
        ln_beta.detach().cpu().float(),
        float(ln_eps),
    ).to(torch.bfloat16)
    sin_bf = rope_sin.detach().cpu().to(torch.bfloat16)
    cos_bf = rope_cos.detach().cpu().to(torch.bfloat16)
    had_bf = hadamard.detach().cpu().to(torch.bfloat16)

    k_rope = _apply_rope64_cpu(k_ln, sin_bf, cos_bf)
    k_had = (k_rope.float() @ had_bf.float()).to(torch.bfloat16)
    k_fp8_u8, k_sc_u8 = dynamic_mx_quant_cpu(k_had)

    slots = slot_map.detach().cpu().to(torch.int64)
    kc_flat = k_cache.view(torch.uint8).reshape(-1, HEAD_DIM)
    ksc_flat = k_sc_cache.view(torch.uint8).reshape(-1, HEAD_DIM // MX_GROUP)
    for idx in range(tokens):
        slot = int(slots[idx].item())
        if slot >= 0:
            kc_flat[slot].copy_(k_fp8_u8[idx])
            ksc_flat[slot].copy_(k_sc_u8[idx])

    # Q branch: MXFP8 dequant -> FP32 matmul -> BF16 -> RoPE64 -> BF16 -> Hadamard -> BF16 -> MXFP8 quant
    q_deq = decode_mx_cpu(q_norm.detach().cpu(), q_norm_scale.detach().cpu().view(torch.uint8).reshape(tokens, -1))
    wq_kn_u8, swq_kn_u8 = _unpack_wq_cpu(w_q_nz, s_wq)
    wq_deq = decode_mx_cpu(wq_kn_u8.t().contiguous(), swq_kn_u8.t().contiguous()).t().contiguous()
    q_proj = (q_deq @ wq_deq).to(torch.bfloat16).reshape(tokens, Q_HEADS, HEAD_DIM)
    q_rope = _apply_rope64_cpu(q_proj, sin_bf[:, None, :], cos_bf[:, None, :])
    q_had = (q_rope.reshape(tokens * Q_HEADS, HEAD_DIM).float() @ had_bf.float()).to(torch.bfloat16)
    q_fp8_u8, q_sc_u8 = dynamic_mx_quant_cpu(q_had)

    q_idx_out = q_fp8_u8.reshape(tokens, Q_HEADS, HEAD_DIM).view(torch.float8_e4m3fn)
    q_sc_out = q_sc_u8.reshape(tokens, Q_HEADS, 2, 2).view(torch.float8_e8m0fnu)
    return q_idx_out, q_sc_out, weights_out


def canonicalize_output(output_index: int, actual: torch.Tensor, reference: torch.Tensor):
    """Map FP8 / E8M0 outputs to comparable numeric CPU tensors for ``assert_close``."""
    if output_index == 0:
        return decode_e4m3fn_cpu(actual), decode_e4m3fn_cpu(reference)
    if output_index == 1:
        return actual.view(torch.uint8).to(torch.int32), reference.view(torch.uint8).to(torch.int32)
    return actual, reference


def make_cpu_inputs(
    *,
    tokens: int,
    seed: int = 42,
    ln_eps: float = DEFAULT_LN_EPS,
    include_negative_slot: bool = False,
    scale_3d: bool = False,
    paged_cache: bool = False,
    cache_pages: int | None = None,
):
    """Build deterministic CPU inputs for ``glm_v5.qli_prolog``."""
    gen = torch.Generator().manual_seed(int(seed))
    hidden = (torch.randn((tokens, HIDDEN), dtype=torch.float32, generator=gen) * 0.25).to(torch.bfloat16)
    hf_u8, hsc_u8 = dynamic_mx_quant_cpu(hidden)
    hidden_fp8 = hf_u8.view(torch.float8_e4m3fn)
    hidden_scale = (
        hsc_u8.reshape(tokens, HIDDEN // (2 * MX_GROUP), 2).view(torch.float8_e8m0fnu)
        if scale_3d
        else hsc_u8.view(torch.float8_e8m0fnu)
    )

    qn_bf = (torch.randn((tokens, Q_LORA), dtype=torch.float32, generator=gen) * 0.25).to(torch.bfloat16)
    qn_u8, qsc_u8 = dynamic_mx_quant_cpu(qn_bf)
    q_norm = qn_u8.view(torch.float8_e4m3fn)
    q_norm_scale = (
        qsc_u8.reshape(tokens, Q_LORA // (2 * MX_GROUP), 2).view(torch.float8_e8m0fnu)
        if scale_3d
        else qsc_u8.view(torch.float8_e8m0fnu)
    )

    # Native MXFP8 ND w_k [6144, 128] + RowMajorMxScaleB s_wk [192, 128] / [96, 128, 2]
    wk_bf_nk = (torch.randn((HEAD_DIM, HIDDEN), dtype=torch.float32, generator=gen) * 0.05).to(torch.bfloat16)
    wk_nk_u8, swk_nk_u8 = dynamic_mx_quant_cpu(wk_bf_nk)
    w_k = wk_nk_u8.t().contiguous().view(torch.float8_e4m3fn)
    swk_packed = swk_nk_u8.reshape(HEAD_DIM, HIDDEN // (2 * MX_GROUP), 2).permute(1, 0, 2).contiguous()
    s_wk = (
        swk_packed.view(torch.float8_e8m0fnu)
        if scale_3d
        else swk_packed.reshape(HIDDEN // MX_GROUP, HEAD_DIM).view(torch.float8_e8m0fnu)
    )
    weight_proj = (torch.randn((HIDDEN, WEIGHT_DIM), dtype=torch.float32, generator=gen) * 0.05).to(torch.bfloat16)

    wq_bf = (torch.randn((Q_OUT_DIM, Q_LORA), dtype=torch.float32, generator=gen) * 0.05).to(torch.bfloat16)
    wq_nk_u8, swq_nk_u8 = dynamic_mx_quant_cpu(wq_bf)
    w_q_nz, s_wq = pack_wq_nz(wq_nk_u8.view(torch.float8_e4m3fn), swq_nk_u8.view(torch.float8_e8m0fnu))
    if scale_3d:
        s_wq = s_wq.view(torch.uint8).reshape(Q_LORA // (2 * MX_GROUP), Q_OUT_DIM, 2).view(torch.float8_e8m0fnu)

    ln_gamma = (torch.randn((HEAD_DIM,), dtype=torch.float32, generator=gen) * 0.2 + 1.0).contiguous()
    ln_beta = (torch.randn((HEAD_DIM,), dtype=torch.float32, generator=gen) * 0.1).contiguous()
    rope_sin = (torch.randn((tokens, ROPE_DIM), dtype=torch.float32, generator=gen) * 0.5).to(torch.bfloat16)
    rope_cos = (torch.randn((tokens, ROPE_DIM), dtype=torch.float32, generator=gen) * 0.5).to(torch.bfloat16)
    hadamard = (torch.randn((HEAD_DIM, HEAD_DIM), dtype=torch.float32, generator=gen) * (HEAD_DIM**-0.5)).to(
        torch.bfloat16
    )

    pages = cache_pages if cache_pages is not None else max(4, (tokens + 127) // 128 + 2)
    num_slots = pages * 128
    perm = torch.randperm(num_slots, generator=gen)[:tokens].to(torch.int32)
    if include_negative_slot and tokens > 0:
        perm[-1] = -1
    slot_map = perm.contiguous()

    if paged_cache:
        k_cache = torch.zeros((pages, 128, HEAD_DIM), dtype=torch.uint8)
        k_sc_cache = torch.zeros((pages, 128, 2, 2), dtype=torch.uint8)
    else:
        k_cache = torch.zeros((num_slots, HEAD_DIM), dtype=torch.uint8)
        k_sc_cache = torch.zeros((num_slots, HEAD_DIM // MX_GROUP), dtype=torch.uint8)

    inputs = (
        hidden,
        hidden_fp8,
        hidden_scale,
        q_norm,
        q_norm_scale,
        w_k,
        s_wk,
        weight_proj,
        w_q_nz,
        s_wq,
        ln_gamma,
        ln_beta,
        rope_sin,
        rope_cos,
        hadamard,
        slot_map,
        k_cache,
        k_sc_cache,
    )
    return inputs, {"ln_eps": float(ln_eps)}


def sample(
    torch_mod,
    torch_npu,
    *,
    tokens: int = 16,
    seed: int = 42,
    ln_eps: float = DEFAULT_LN_EPS,
    include_negative_slot: bool = False,
    scale_3d: bool = False,
    paged_cache: bool = False,
):
    """Build deterministic NPU inputs and independent CPU goldens."""
    cpu_inputs, options = make_cpu_inputs(
        tokens=tokens,
        seed=seed,
        ln_eps=ln_eps,
        include_negative_slot=include_negative_slot,
        scale_3d=scale_3d,
        paged_cache=paged_cache,
    )
    ref_inputs = tuple(t.clone() for t in cpu_inputs)
    expected = golden(*ref_inputs, **options)

    dev = torch_mod.device("npu", torch_npu.npu.current_device())
    npu_inputs = []
    for t in cpu_inputs:
        dev_t = t.to(dev)
        if dev_t.ndim == 4 and torch_npu.get_npu_format(dev_t) != 2:
            dev_t = torch_npu.npu_format_cast(dev_t, 2)
        npu_inputs.append(dev_t)
    return tuple(npu_inputs), options, expected
