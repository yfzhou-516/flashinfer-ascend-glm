"""Logical contract for the GLM V5 fused QLI prolog operator.

This operator owns the GLM V5 QLI prologue geometry, prepacked MXFP8 Q weight
layout, interleaved 64-dim RoPE, 128x128 Hadamard transform, MXFP8 dynamic
quantization, and in-place paged/flat FP8 K-cache update. It is therefore
exposed only through ``flashinfer.glm_v5.qli_prolog``.
"""

from __future__ import annotations

import math

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec

OP = "glm_v5.qli_prolog"
HIDDEN = 6144
Q_LORA = 2048
KW_WIDTH = 160
Q_HEADS = 32
HEAD_DIM = 128
WEIGHT_DIM = Q_HEADS  # 32
Q_OUT_DIM = Q_HEADS * HEAD_DIM  # 4096
ROPE_DIM = 64
MX_GROUP = 32
DEFAULT_LN_EPS = 1e-6

INPUT_NAMES = (
    "hidden",
    "hidden_fp8",
    "hidden_scale",
    "q_norm",
    "q_norm_scale",
    "w_k",
    "s_wk",
    "weight_proj",
    "w_q_nz",
    "s_wq",
    "ln_gamma",
    "ln_beta",
    "rope_sin",
    "rope_cos",
    "hadamard",
    "slot_map",
    "k_cache",
    "k_sc_cache",
)
OUTPUT_NAMES = ("q_idx_out", "q_sc_out", "weights_out")

_FP8_DTYPES = ("float8_e4m3fn", "uint8")
_E8M0_DTYPES = ("float8_e8m0fnu", "uint8")
_WQ_NZ_SHAPE = (Q_OUT_DIM // 32, Q_LORA // 16, 16, 32)  # (128, 128, 16, 32)

_INFERENCE_SPEC = InferenceSpec(
    compute_dtype="bfloat16",
    accumulator_dtype="float32",
)


def _dtype_name(tensor) -> str:
    return str(tensor.dtype).removeprefix("torch.")


def _shape(tensor) -> tuple[int, ...]:
    return tuple(int(dim) for dim in tensor.shape)


def _prod(dims: tuple[int, ...]) -> int:
    total = 1
    for d in dims:
        total *= d
    return total


def _is_row_major_layout(tensor, layout: str) -> bool:
    if layout in ("ND", "strided"):
        return True
    # TorchNPU labels freshly allocated 4D row-major tensors as ACL_FORMAT_NCHW (0),
    # which the runtime reports as "unknown"; physical storage is identical to ND.
    if (
        layout == "unknown"
        and len(getattr(tensor, "shape", ())) == 4
        and getattr(getattr(tensor, "device", None), "type", None) in ("npu", "privateuseone")
    ):
        try:
            import torch_npu
        except ImportError:
            return False
        return int(torch_npu.get_npu_format(tensor)) == 0
    return False


def _validate_ln_eps(ln_eps) -> float:
    if type(ln_eps) not in (int, float) or not math.isfinite(ln_eps) or ln_eps <= 0:
        raise ValueError("ln_eps must be a finite positive number")
    return float(ln_eps)


def pack_wq_nz(wq_nk, swq_nk):
    """Prepack logical ``[4096, 2048]`` MXFP8 Q weights and ``[4096, 64]`` E8M0 scales.

    Returns ``(w_q_nz, s_wq)`` with shapes ``[128, 128, 16, 32]`` (``float8_e4m3fn``)
    and ``[64, 4096]`` (``float8_e8m0fnu``) matching the hardware ``nZ`` / ``nNMxScale``
    layout consumed directly by ``flashinfer.glm_v5.qli_prolog``.
    """
    import torch

    if tuple(wq_nk.shape) != (Q_OUT_DIM, Q_LORA):
        raise ValueError(f"wq_nk must have shape {(Q_OUT_DIM, Q_LORA)}, got {tuple(wq_nk.shape)}")
    swq_u8 = swq_nk.view(torch.uint8)
    if swq_u8.numel() != Q_OUT_DIM * (Q_LORA // MX_GROUP):
        raise ValueError(
            f"swq_nk must have {Q_OUT_DIM * (Q_LORA // MX_GROUP)} scale bytes, got shape {tuple(swq_nk.shape)}"
        )
    wq_kn = wq_nk.view(torch.uint8).t().contiguous()
    w_q_nz = (
        wq_kn.reshape(Q_LORA // 16, 16, Q_OUT_DIM // 32, 32).permute(2, 0, 1, 3).contiguous().view(torch.float8_e4m3fn)
    )
    s_wq = (
        swq_u8.reshape(Q_OUT_DIM, (Q_LORA // MX_GROUP) // 2, 2)
        .permute(1, 0, 2)
        .contiguous()
        .reshape(Q_LORA // MX_GROUP, Q_OUT_DIM)
        .view(torch.float8_e8m0fnu)
    )
    return w_q_nz, s_wq


def infer(arguments, layouts):
    """Validate logical metadata and return the invocation contract."""
    ln_eps = _validate_ln_eps(arguments.get("ln_eps", DEFAULT_LN_EPS))
    tensors = tuple(arguments[name] for name in INPUT_NAMES)
    (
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
    ) = tensors

    h_shape = _shape(hidden)
    if len(h_shape) != 2 or h_shape[0] < 1 or h_shape[1] != HIDDEN:
        raise ValueError(f"hidden must have shape [T, {HIDDEN}] with T >= 1, got {h_shape}")
    tokens = h_shape[0]

    fixed_shapes = (
        ("hidden_fp8", hidden_fp8, ((tokens, HIDDEN),)),
        ("hidden_scale", hidden_scale, ((tokens, HIDDEN // MX_GROUP), (tokens, HIDDEN // (2 * MX_GROUP), 2))),
        ("q_norm", q_norm, ((tokens, Q_LORA),)),
        ("q_norm_scale", q_norm_scale, ((tokens, Q_LORA // MX_GROUP), (tokens, Q_LORA // (2 * MX_GROUP), 2))),
        ("w_k", w_k, ((HIDDEN, HEAD_DIM),)),
        ("s_wk", s_wk, ((HIDDEN // MX_GROUP, HEAD_DIM), (HIDDEN // (2 * MX_GROUP), HEAD_DIM, 2))),
        ("weight_proj", weight_proj, ((HIDDEN, WEIGHT_DIM),)),
        ("w_q_nz", w_q_nz, (_WQ_NZ_SHAPE,)),
        ("s_wq", s_wq, ((Q_LORA // MX_GROUP, Q_OUT_DIM), (Q_LORA // (2 * MX_GROUP), Q_OUT_DIM, 2))),
        ("ln_gamma", ln_gamma, ((HEAD_DIM,),)),
        ("ln_beta", ln_beta, ((HEAD_DIM,),)),
        ("rope_sin", rope_sin, ((tokens, ROPE_DIM),)),
        ("rope_cos", rope_cos, ((tokens, ROPE_DIM),)),
        ("hadamard", hadamard, ((HEAD_DIM, HEAD_DIM),)),
        ("slot_map", slot_map, ((tokens,),)),
    )
    for name, tensor, valid_shapes in fixed_shapes:
        if _shape(tensor) not in valid_shapes:
            expected = valid_shapes[0] if len(valid_shapes) == 1 else f"one of {valid_shapes}"
            raise ValueError(f"{name} must have shape {expected}, got {_shape(tensor)}")

    kc_shape = _shape(k_cache)
    if len(kc_shape) < 2 or kc_shape[-1] != HEAD_DIM or _prod(kc_shape[:-1]) < 1:
        raise ValueError(f"k_cache must have shape [..., {HEAD_DIM}] with positive slot count, got {kc_shape}")
    cache_prefix = kc_shape[:-1]
    ksc_shape = _shape(k_sc_cache)
    valid_ksc_shapes = ((*cache_prefix, HEAD_DIM // MX_GROUP), (*cache_prefix, 2, 2))
    if ksc_shape not in valid_ksc_shapes:
        raise ValueError(f"k_sc_cache must have shape one of {valid_ksc_shapes} matching k_cache, got {ksc_shape}")

    if not k_cache.is_contiguous() or not k_sc_cache.is_contiguous():
        raise ValueError("k_cache and k_sc_cache must be contiguous for in-place cache scatter")

    dtype_rules = (
        ("hidden", hidden, ("bfloat16",)),
        ("hidden_fp8", hidden_fp8, _FP8_DTYPES),
        ("hidden_scale", hidden_scale, _E8M0_DTYPES),
        ("q_norm", q_norm, _FP8_DTYPES),
        ("q_norm_scale", q_norm_scale, _E8M0_DTYPES),
        ("w_k", w_k, _FP8_DTYPES),
        ("s_wk", s_wk, _E8M0_DTYPES),
        ("weight_proj", weight_proj, ("bfloat16",)),
        ("w_q_nz", w_q_nz, _FP8_DTYPES),
        ("s_wq", s_wq, _E8M0_DTYPES),
        ("ln_gamma", ln_gamma, ("float32",)),
        ("ln_beta", ln_beta, ("float32",)),
        ("rope_sin", rope_sin, ("bfloat16",)),
        ("rope_cos", rope_cos, ("bfloat16",)),
        ("hadamard", hadamard, ("bfloat16",)),
        ("slot_map", slot_map, ("int32",)),
        ("k_cache", k_cache, _FP8_DTYPES),
        ("k_sc_cache", k_sc_cache, _E8M0_DTYPES),
    )
    for name, tensor, allowed in dtype_rules:
        actual = _dtype_name(tensor)
        if actual not in allowed:
            raise TypeError(f"{name} must have dtype in {allowed}, got {actual}")

    dev = hidden.device
    if getattr(dev, "type", None) is not None and any(tensor.device != dev for tensor in tensors):
        raise ValueError("all qli_prolog tensors must share one device")

    if layouts:
        for name in INPUT_NAMES:
            layout = layouts.get(name)
            if layout is not None and not _is_row_major_layout(arguments.get(name), layout):
                raise ValueError(f"{name} requires row-major ND storage, got physical layout {layout}")

    if getattr(dev, "type", None) in ("npu", "privateuseone"):
        kc_ptr = k_cache.untyped_storage().data_ptr()
        ksc_ptr = k_sc_cache.untyped_storage().data_ptr()
        if kc_ptr == ksc_ptr:
            raise ValueError("k_cache and k_sc_cache must not alias each other")
        for tensor in tensors[:-2]:
            ptr = tensor.untyped_storage().data_ptr()
            if ptr == kc_ptr or ptr == ksc_ptr:
                raise ValueError("in-place cache tensors must not alias read-only inputs")

    return Invocation(
        tensors,
        (
            OutputSpec((tokens, Q_HEADS, HEAD_DIM), "float8_e4m3fn", dev),
            OutputSpec((tokens, Q_HEADS, 2, 2), "float8_e8m0fnu", dev),
            OutputSpec((tokens, Q_HEADS), "float32", dev),
        ),
        {"ln_eps": ln_eps},
        _INFERENCE_SPEC,
    )


def torch_declarations():
    from flashinfer.jit.torch_library import AscendCOp

    from .entry import _device, _device_out, _meta, _meta_out

    inputs = ", ".join(
        ("Tensor(a!) " if name == "k_cache" else "Tensor(b!) " if name == "k_sc_cache" else "Tensor ") + name
        for name in INPUT_NAMES
    )
    schema = (
        f"({inputs}, *, float ln_eps=1e-6, str? backend=None, str? kernel_id=None) "
        f"-> (Tensor q_idx_out, Tensor q_sc_out, Tensor weights_out)"
    )
    out_args = "Tensor(c!) q_idx_out, Tensor(d!) q_sc_out, Tensor(e!) weights_out"
    schema_out = f"({inputs}, {out_args}, *, float ln_eps=1e-6, str? backend=None, str? kernel_id=None) -> ()"
    return (
        AscendCOp(
            "flashinfer::glm_v5_qli_prolog",
            schema,
            _device,
            _meta,
            ("k_cache", "k_sc_cache"),
        ),
        AscendCOp(
            "flashinfer::glm_v5_qli_prolog_out",
            schema_out,
            _device_out,
            _meta_out,
            ("k_cache", "k_sc_cache", "q_idx_out", "q_sc_out", "weights_out"),
        ),
    )


OPERATOR = OperatorDefinition(
    name="qli_prolog",
    domain="glm_v5",
    model="glm_v5",
    op=OP,
    output_names=OUTPUT_NAMES,
    infer=infer,
    public_entry="flashinfer.operators.models.glm_v5.qli_prolog.entry:qli_prolog",
    torch_declarations=torch_declarations,
    description=(
        "GLM V5 fused single-kernel QLI prolog for Ascend 950 (DT/PR): computes "
        "native MXFP8 K projection (ND w_k/s_wk with upstream hidden_fp8/hidden_scale), "
        "separate BF16 head weight projection (weight_proj), LayerNorm, 64-dim interleaved "
        "RoPE, 128x128 Hadamard transform, MXFP8 dynamic quantization, in-place K-cache "
        "scatter (negative slots skip write), and MXFP8 Q projection with on-chip RoPE, "
        "Hadamard, and MXFP8 dynamic quantization. Dynamically adapts to arbitrary "
        "token count T >= 1 and physical hardware Cube core count without core-count "
        "arguments, launches a single kernel per call, and supports NPUGraph capture/replay. "
        "Exposed only at flashinfer.glm_v5.qli_prolog."
    ),
)
