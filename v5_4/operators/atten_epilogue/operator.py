"""Logical contract for the GLM V5 fused attention epilogue operator.

This operator owns the GLM V5 attention epilogue geometry (64 heads, D_KV=512,
D_V=256, U_DIM=16384, HIDDEN=6144), prepacked MXFP8 ``w_o_nz`` / ``s_wo``
layout, on-chip BF16 ``W_UV`` projection, MXFP8 dynamic quantization, and
MXFP8 ``W_O`` output projection. It is exposed only through
``flashinfer.glm_v5.atten_epilogue``.
"""

from __future__ import annotations

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec

OP = "glm_v5.atten_epilogue"
HEADS = 64
D_KV = 512
D_V = 256
U_DIM = HEADS * D_V  # 16384
HIDDEN = 6144
MX_GROUP = 32
U_SC = U_DIM // MX_GROUP  # 512
WO_N_BLOCKS = HIDDEN // 32  # 192

INPUT_NAMES = (
    "attn_out",
    "w_uv",
    "w_o_nz",
    "s_wo",
)
OUTPUT_NAMES = ("out",)

_FP8_DTYPES = ("float8_e4m3fn", "uint8")
_E8M0_DTYPES = ("float8_e8m0fnu", "uint8")
_WO_NZ_SHAPE_4D = (WO_N_BLOCKS, U_DIM // 16, 16, 32)  # (192, 1024, 16, 32)
_WO_NZ_SHAPE_2D = (WO_N_BLOCKS, U_DIM * 32)  # (192, 524288)
_SWO_SHAPE_2D = (U_SC, HIDDEN)  # (512, 6144)
_SWO_SHAPE_3D = (U_SC // 2, HIDDEN, 2)  # (256, 6144, 2)

_INFERENCE_SPEC = InferenceSpec(
    compute_dtype="bfloat16",
    accumulator_dtype="float32",
)


def _dtype_name(tensor) -> str:
    return str(tensor.dtype).removeprefix("torch.")


def _shape(tensor) -> tuple[int, ...]:
    return tuple(int(dim) for dim in tensor.shape)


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


def pack_wo_nz(wo_nk, swo_nk):
    """Prepack logical ``[6144, 16384]`` MXFP8 ``W_O`` weights and ``[6144, 512]`` E8M0 scales.

    Returns ``(w_o_nz, s_wo)`` with shapes ``[192, 1024, 16, 32]`` (``float8_e4m3fn``)
    and ``[512, 6144]`` (``float8_e8m0fnu``) matching the hardware ``nZ`` / ``nNMxScale``
    layout consumed directly by ``flashinfer.glm_v5.atten_epilogue``.
    """
    import torch

    if tuple(wo_nk.shape) != (HIDDEN, U_DIM):
        raise ValueError(f"wo_nk must have shape {(HIDDEN, U_DIM)}, got {tuple(wo_nk.shape)}")
    swo_u8 = swo_nk.view(torch.uint8)
    if swo_u8.numel() != HIDDEN * U_SC:
        raise ValueError(f"swo_nk must have {HIDDEN * U_SC} scale bytes, got shape {tuple(swo_nk.shape)}")
    wo_kn = wo_nk.view(torch.uint8).t().contiguous()
    w_o_nz = wo_kn.reshape(U_DIM // 16, 16, WO_N_BLOCKS, 32).permute(2, 0, 1, 3).contiguous().view(torch.float8_e4m3fn)
    if w_o_nz.device.type in ("npu", "privateuseone"):
        try:
            import torch_npu

            if int(torch_npu.get_npu_format(w_o_nz)) != 2:
                w_o_nz = torch_npu.npu_format_cast(w_o_nz, 2)
        except ImportError:
            pass
    s_wo = (
        swo_u8.reshape(HIDDEN, U_SC // 2, 2)
        .permute(1, 0, 2)
        .contiguous()
        .reshape(U_SC, HIDDEN)
        .view(torch.float8_e8m0fnu)
    )
    return w_o_nz, s_wo


def infer(arguments, layouts):
    """Validate logical metadata and return the invocation contract."""
    tensors = tuple(arguments[name] for name in INPUT_NAMES)
    attn_out, w_uv, w_o_nz, s_wo = tensors

    a_shape = _shape(attn_out)
    if len(a_shape) != 3 or a_shape[0] < 1 or a_shape[1] != HEADS or a_shape[2] != D_KV:
        raise ValueError(f"attn_out must have shape [T, {HEADS}, {D_KV}] with T >= 1, got {a_shape}")
    tokens = a_shape[0]

    fixed_shapes = (
        ("w_uv", w_uv, ((HEADS, D_KV, D_V),)),
        ("w_o_nz", w_o_nz, (_WO_NZ_SHAPE_4D, _WO_NZ_SHAPE_2D)),
        ("s_wo", s_wo, (_SWO_SHAPE_2D, _SWO_SHAPE_3D)),
    )
    for name, tensor, valid_shapes in fixed_shapes:
        if _shape(tensor) not in valid_shapes:
            expected = valid_shapes[0] if len(valid_shapes) == 1 else f"one of {valid_shapes}"
            raise ValueError(f"{name} must have shape {expected}, got {_shape(tensor)}")

    dtype_rules = (
        ("attn_out", attn_out, ("bfloat16",)),
        ("w_uv", w_uv, ("bfloat16",)),
        ("w_o_nz", w_o_nz, _FP8_DTYPES),
        ("s_wo", s_wo, _E8M0_DTYPES),
    )
    for name, tensor, allowed in dtype_rules:
        actual = _dtype_name(tensor)
        if actual not in allowed:
            raise TypeError(f"{name} must have dtype in {allowed}, got {actual}")

    dev = attn_out.device
    if getattr(dev, "type", None) is not None and any(tensor.device != dev for tensor in tensors):
        raise ValueError("all atten_epilogue tensors must share one device")

    if layouts:
        for name in INPUT_NAMES:
            layout = layouts.get(name)
            if layout is not None and not _is_row_major_layout(arguments.get(name), layout):
                raise ValueError(f"{name} requires row-major ND storage, got physical layout {layout}")

    return Invocation(
        tensors,
        (OutputSpec((tokens, HIDDEN), "bfloat16", dev),),
        {},
        _INFERENCE_SPEC,
    )


def torch_declarations():
    from flashinfer.jit.torch_library import AscendCOp

    from .entry import _device, _device_out, _meta, _meta_out

    inputs = ", ".join(f"Tensor {name}" for name in INPUT_NAMES)
    schema = f"({inputs}, *, str? backend=None, str? kernel_id=None) -> Tensor"
    schema_out = f"({inputs}, Tensor(a!) out, *, str? backend=None, str? kernel_id=None) -> ()"
    return (
        AscendCOp(
            "flashinfer::glm_v5_atten_epilogue",
            schema,
            _device,
            _meta,
            (),
        ),
        AscendCOp(
            "flashinfer::glm_v5_atten_epilogue_out",
            schema_out,
            _device_out,
            _meta_out,
            ("out",),
        ),
    )


OPERATOR = OperatorDefinition(
    name="atten_epilogue",
    domain="glm_v5",
    model="glm_v5",
    op=OP,
    output_names=OUTPUT_NAMES,
    infer=infer,
    public_entry="flashinfer.operators.models.glm_v5.atten_epilogue.entry:atten_epilogue",
    torch_declarations=torch_declarations,
    description=(
        "GLM V5 fused single-kernel attention epilogue for Ascend 950 (DT/PR): "
        "computes multi-head BF16 W_UV projection ([T, 64, 512] x [64, 512, 256]), "
        "on-chip L0C->UB MXFP8 (E4M3FN + E8M0) dynamic quantization, and MXFP8 W_O "
        "projection ([T, 16384] x [16384, 6144] -> [T, 6144] BF16) with 6-regime "
        "adaptive decode/prefill scheduling (in-kernel 4096-row M-chunking caps "
        "workspace at 66 MiB up to 512K+ tokens). Dynamically adapts to arbitrary "
        "token count T >= 1 and physical hardware Cube core count without core-count "
        "arguments, launches a single kernel per call, and supports NPUGraph "
        "capture/replay. Exposed only at flashinfer.glm_v5.atten_epilogue."
    ),
)
