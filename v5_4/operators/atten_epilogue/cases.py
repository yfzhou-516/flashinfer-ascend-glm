"""Independent CPU golden oracle and deterministic NPU cases for glm_v5.atten_epilogue."""

from __future__ import annotations

import torch

from .operator import (
    D_KV,
    D_V,
    HEADS,
    HIDDEN,
    MX_GROUP,
    U_DIM,
    U_SC,
    WO_N_BLOCKS,
    pack_wo_nz,
)

# Output: out [T, 6144] bfloat16.
# CPU FP32 matmul reduction order differs from Ascend Cube accumulation across K=512 / K=16384,
# which can occasionally flip a 1-ULP Stage-A MXFP8 quantization tie.
TOLERANCES = ((0.5, 0.05),)

CASE_PARAMETERS = (
    {"tokens": 1, "seed": 101},
    {"tokens": 16, "seed": 102},
    {"tokens": 48, "seed": 103},
    {"tokens": 80, "seed": 104, "wo_2d": True, "scale_3d": True},
    {"tokens": 160, "seed": 105},
    {"tokens": 320, "seed": 106},
    {"tokens": 384, "seed": 107},
)

_E4M3_LUT_CPU = None


def _e4m3_lut():
    global _E4M3_LUT_CPU  # pylint: disable=global-statement
    if _E4M3_LUT_CPU is None:
        codes = torch.arange(127, dtype=torch.int32)
        exp = (codes >> 3) & 0x0F
        man = codes & 0x07
        _E4M3_LUT_CPU = torch.where(
            exp == 0,
            (man.float() / 8.0) * (2.0**-6),
            (1.0 + man.float() / 8.0) * torch.pow(2.0, exp.float() - 7.0),
        )
    return _E4M3_LUT_CPU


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
    lut = _e4m3_lut()
    flat = ax.reshape(-1)
    idx = torch.searchsorted(lut, flat).clamp(0, 126)
    lo = (idx - 1).clamp(min=0)
    hi = idx
    d_lo = (flat - lut[lo]).abs()
    d_hi = (lut[hi] - flat).abs()
    choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((lo & 1) == 1))
    mag = torch.where(choose_hi, hi, lo).to(torch.uint8).reshape(x.shape)
    out = (sign << 7) | mag
    return torch.where(torch.isnan(x), torch.full_like(out, 0x7F), out)


def dynamic_mx_quant_cpu(x_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent CPU MXFP8 dynamic quantization matching hardware BF16 -> E4M3FN + E8M0."""
    orig_shape = x_bf16.shape
    x = x_bf16.detach().cpu().to(torch.bfloat16)
    bits = x.view(torch.uint16).to(torch.int32).reshape(-1, MX_GROUP)
    abs_bits = bits & 0x7FFF
    max_bits = abs_bits.max(dim=-1).values
    is_nan = max_bits > 0x7F80
    exp_bits = (max_bits >> 7).clamp(min=8)
    scale_u8 = torch.where(is_nan, torch.full_like(exp_bits, 255), exp_bits - 8).to(torch.uint8)
    inv_bits = ((254 - scale_u8.to(torch.int32)) << 7).to(torch.uint16).view(torch.bfloat16)
    scaled = (x.reshape(-1, MX_GROUP) * inv_bits.unsqueeze(-1)).clamp(-448.0, 448.0).float()
    fp8_u8 = _encode_e4m3fn_rint_cpu(scaled).reshape(orig_shape)
    sc_shape = (*orig_shape[:-1], orig_shape[-1] // MX_GROUP)
    return fp8_u8, scale_u8.reshape(sc_shape)


def unpack_wo_cpu(w_o_nz: torch.Tensor, s_wo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack ``(w_o_nz, s_wo)`` back to logical ``[HIDDEN, U_DIM]`` and ``[HIDDEN, U_SC]`` uint8."""
    wo_kn = (
        w_o_nz.detach()
        .cpu()
        .view(torch.uint8)
        .reshape(WO_N_BLOCKS, U_DIM // 16, 16, 32)
        .permute(1, 2, 0, 3)
        .contiguous()
        .reshape(U_DIM, HIDDEN)
    )
    swo_kn = (
        s_wo.detach()
        .cpu()
        .view(torch.uint8)
        .reshape(U_SC // 2, HIDDEN, 2)
        .permute(0, 2, 1)
        .contiguous()
        .reshape(U_SC, HIDDEN)
    )
    return wo_kn.t().contiguous(), swo_kn.t().contiguous()


def golden(
    attn_out: torch.Tensor,
    w_uv: torch.Tensor,
    w_o_nz: torch.Tensor,
    s_wo: torch.Tensor,
) -> torch.Tensor:
    """Independent CPU golden reference returning ``out [T, 6144] bfloat16``."""
    tokens = int(attn_out.shape[0])
    # Stage A: multi-head BF16 BMM [64, T, 512] @ [64, 512, 256] -> [T, 16384] BF16
    a_h = attn_out.detach().cpu().to(torch.bfloat16).transpose(0, 1).float()  # [64, T, 512]
    w_h = w_uv.detach().cpu().to(torch.bfloat16).float()  # [64, 512, 256]
    uv_bf16 = torch.bmm(a_h, w_h).to(torch.bfloat16).transpose(0, 1).contiguous().reshape(tokens, U_DIM)

    # Dynamic MXFP8 quantization + dequantization
    aq_u8, asc_u8 = dynamic_mx_quant_cpu(uv_bf16)
    aq_deq = decode_mx_cpu(aq_u8, asc_u8)

    # Stage B: MXFP8 W_O projection [T, 16384] @ [16384, 6144] -> [T, 6144] BF16
    wo_nk_u8, swo_nk_u8 = unpack_wo_cpu(w_o_nz, s_wo)
    wo_deq = decode_mx_cpu(wo_nk_u8, swo_nk_u8)  # [6144, 16384] FP32
    return (aq_deq @ wo_deq.t()).to(torch.bfloat16)


def make_cpu_inputs(
    *,
    tokens: int,
    seed: int = 42,
    wo_2d: bool = False,
    scale_3d: bool = False,
):
    """Build deterministic CPU inputs for ``glm_v5.atten_epilogue``."""
    gen = torch.Generator().manual_seed(int(seed))
    attn_out = (torch.randn((tokens, HEADS, D_KV), dtype=torch.float32, generator=gen) * 0.25).to(torch.bfloat16)
    w_uv = (torch.randn((HEADS, D_KV, D_V), dtype=torch.float32, generator=gen) * 0.05).to(torch.bfloat16)

    # Generate valid finite E4M3FN weights and E8M0 scales directly on CPU for fast test construction.
    sign = torch.randint(0, 2, (HIDDEN, U_DIM), dtype=torch.uint8, generator=gen)
    exp = torch.randint(3, 9, (HIDDEN, U_DIM), dtype=torch.uint8, generator=gen)
    man = torch.randint(0, 8, (HIDDEN, U_DIM), dtype=torch.uint8, generator=gen)
    wo_nk_u8 = (sign << 7) | (exp << 3) | man
    swo_nk_u8 = torch.randint(119, 123, (HIDDEN, U_SC), dtype=torch.uint8, generator=gen)

    w_o_nz, s_wo = pack_wo_nz(wo_nk_u8.view(torch.float8_e4m3fn), swo_nk_u8.view(torch.float8_e8m0fnu))
    if wo_2d:
        w_o_nz = w_o_nz.view(torch.uint8).reshape(WO_N_BLOCKS, U_DIM * 32).view(torch.float8_e4m3fn)
    if scale_3d:
        s_wo = s_wo.view(torch.uint8).reshape(U_SC // 2, HIDDEN, 2).view(torch.float8_e8m0fnu)

    return (attn_out, w_uv, w_o_nz, s_wo), {}


def sample(
    torch_mod,
    torch_npu,
    *,
    tokens: int = 16,
    seed: int = 42,
    wo_2d: bool = False,
    scale_3d: bool = False,
):
    """Build deterministic NPU inputs and independent CPU golden."""
    cpu_inputs, options = make_cpu_inputs(
        tokens=tokens,
        seed=seed,
        wo_2d=wo_2d,
        scale_3d=scale_3d,
    )
    expected = golden(*cpu_inputs)

    dev = torch_mod.device("npu", torch_npu.npu.current_device())
    npu_inputs = []
    for t in cpu_inputs:
        dev_t = t.to(dev)
        if dev_t.ndim == 4 and torch_npu.get_npu_format(dev_t) != 2:
            dev_t = torch_npu.npu_format_cast(dev_t, 2)
        npu_inputs.append(dev_t)
    return tuple(npu_inputs), options, expected
