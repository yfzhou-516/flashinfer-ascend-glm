"""Direct-dispatch public entry for ``flashinfer.glm_v5.atten_epilogue``.

Modeled on ``glm_v5.qli_prolog`` and ``deepseek_v4_1.mla_prolog_950``:
ordinary NPU eager calls bypass ``torch.ops`` Python dispatch overhead and
route directly to the cached CATLASS DSL runner, while ``torch.compile``,
``FakeTensor``, ``meta`` tensors, and ``__torch_function__``/``torch_dispatch``
fall back cleanly to the registered ``torch.ops.flashinfer`` custom ops.
"""

from __future__ import annotations

import os

from flashinfer.operators.models.glm_v5.atten_epilogue.operator import (
    D_KV,
    D_V,
    HEADS,
    HIDDEN,
    INPUT_NAMES,
    OP,
    U_DIM,
    U_SC,
    WO_N_BLOCKS,
    infer as _infer,
)

__all__ = ["atten_epilogue"]

_ENV_KEYS = (
    "FLASHINFER_NPU_BACKEND",
    "FLASHINFER_NPU_DISPATCH_ORDER",
    "FLASHINFER_NPU_JIT_DISABLE",
    "FLASHINFER_NPU_ALLOW_CUSTOM_KERNELS",
)

_WO_NZ_SHAPE_4D = (WO_N_BLOCKS, U_DIM // 16, 16, 32)
_WO_NZ_SHAPE_2D = (WO_N_BLOCKS, U_DIM * 32)
_SWO_SHAPE_2D = (U_SC, HIDDEN)
_SWO_SHAPE_3D = (U_SC // 2, HIDDEN, 2)


def _make_env_reader():
    # Bypass torch_npu's patched os.environ.get overhead (same technique as fastpath.py).
    data = getattr(os.environ, "_data", None)
    encode = getattr(os.environ, "encodekey", None)
    if isinstance(data, dict) and callable(encode):
        try:
            keys = tuple(encode(k) for k in _ENV_KEYS)
        except Exception:
            keys = None
        if keys is not None:
            get = data.get
            return lambda: (get(keys[0]), get(keys[1]), get(keys[2]), get(keys[3]))
    get = os.environ.get
    return lambda: (get(_ENV_KEYS[0]), get(_ENV_KEYS[1]), get(_ENV_KEYS[2]), get(_ENV_KEYS[3]))


_env_sig = _make_env_reader()

# Steady-state dispatch cache keyed by (registry_id, revision, env_sig, backend, kernel_id, dev_idx, dtype_sig)
_RUNNER_CACHE = {}
_REGISTERED = False
_TORCH = None
_TENSOR = None
_BF16 = None
_GET_REGISTRY = None
_IS_COMPILING = None
_IN_DISPATCH_MODE = None
_HAS_TORCH_FN = None
_FP8_TORCH = None
_E8M0_TORCH = None


def _init_runtime():
    global _REGISTERED, _TORCH, _TENSOR, _BF16, _GET_REGISTRY, _IS_COMPILING, _IN_DISPATCH_MODE, _HAS_TORCH_FN, _FP8_TORCH, _E8M0_TORCH  # pylint: disable=global-statement
    import torch
    from flashinfer.aclnn._ops import ensure_registered
    from flashinfer.runtime.registry import get_global_registry

    ensure_registered()
    _TORCH = torch
    _TENSOR = torch.Tensor
    _BF16 = torch.bfloat16
    _GET_REGISTRY = get_global_registry
    _IS_COMPILING = getattr(torch.compiler, "is_compiling", lambda: False)
    _IN_DISPATCH_MODE = torch.utils._python_dispatch.is_in_torch_dispatch_mode
    _HAS_TORCH_FN = torch.overrides.has_torch_function
    _FP8_TORCH = (torch.float8_e4m3fn, torch.uint8)
    _E8M0_TORCH = (torch.float8_e8m0fnu, torch.uint8)
    _REGISTERED = True


def _alloc_output_fast(torch, tokens: int, dev):
    return torch.empty((tokens, HIDDEN), dtype=_BF16, device=dev)


def _validate_out_fast(out, tokens: int, dev):
    if type(out) is not _TENSOR:
        raise ValueError("out must be a Tensor")
    if out.shape != (tokens, HIDDEN) or out.dtype is not _BF16:
        raise ValueError("out shape/dtype differs from operator output metadata")
    if out.device != dev:
        raise ValueError("out tensor must share the input device")
    return out


def _resolve_runner_slow(tensors, output, backend, kernel_id):
    from flashinfer.operators.catalog import definition
    from flashinfer.operators.runtime import _invocation_signature, metadata
    from flashinfer.runtime import GraphCapability, SchemaError, current_hardware, dispatch, get_global_registry
    from flashinfer.runtime.runner import resolve_operator_runner, selected_runner, selection_options

    arguments = dict(zip(INPUT_NAMES, tensors))
    arguments["out"] = output
    arguments["backend"] = backend
    arguments["kernel_id"] = kernel_id

    all_tensors, invocation = metadata(OP, arguments, check_layouts=True)
    options = selection_options(
        {**dict(invocation.specializations), **{f"attribute.{k}": v for k, v in invocation.attributes.items()}}.items()
    )
    facts = (invocation.outputs, invocation.inference, options) if options is not None else None
    operator = definition(OP)
    kid, _ = resolve_operator_runner(
        OP,
        (),
        arguments,
        lambda: _invocation_signature(operator, all_tensors, invocation),
        hardware=current_hardware(),
        facts=facts,
        backend=backend,
        kernel_id=kernel_id,
        select=dispatch,
    )
    import torch_npu

    registry = get_global_registry()
    if (
        torch_npu.npu.is_current_stream_capturing()
        and registry.get(kid).graph_capability == GraphCapability.NOT_CAPTURABLE
    ):
        raise SchemaError(operator.name + " graph_capability=NOT_CAPTURABLE")
    # Unwrap to the concrete runner callable instead of caching _first_runner's
    # one-shot wrapper, avoiding repeated registry lookups on every hot call.
    return selected_runner(kid, registry, prepare=True)


def _fast_shapes_and_dtypes_ok(attn_out, w_uv, w_o_nz, s_wo, dev) -> int:
    """Return T >= 1 if all structural checks pass on the fast path, else 0."""
    a_shape = attn_out.shape
    if len(a_shape) != 3 or a_shape[1] != HEADS or a_shape[2] != D_KV:
        return 0
    tokens = a_shape[0]
    if tokens < 1 or attn_out.dtype is not _BF16:
        return 0
    if w_uv.shape != (HEADS, D_KV, D_V) or w_uv.dtype is not _BF16:
        return 0
    wo_shape = w_o_nz.shape
    swo_shape = s_wo.shape
    if (
        (wo_shape != _WO_NZ_SHAPE_4D and wo_shape != _WO_NZ_SHAPE_2D)
        or (swo_shape != _SWO_SHAPE_2D and swo_shape != _SWO_SHAPE_3D)
        or w_o_nz.dtype not in _FP8_TORCH
        or s_wo.dtype not in _E8M0_TORCH
    ):
        return 0
    if w_uv.device != dev or w_o_nz.device != dev or s_wo.device != dev:
        return 0
    return tokens


def launch(
    attn_out,
    w_uv,
    w_o_nz,
    s_wo,
    *,
    out=None,
    backend=None,
    kernel_id=None,
):
    """Direct NPU launch bypassing ``torch.ops`` Python dispatcher."""
    if not _REGISTERED:
        _init_runtime()
    torch = _TORCH

    dev = attn_out.device
    tokens = _fast_shapes_and_dtypes_ok(attn_out, w_uv, w_o_nz, s_wo, dev)
    if tokens == 0:
        # Delegate to full contract validator to preserve exact error messages/types.
        tensors = (attn_out, w_uv, w_o_nz, s_wo)
        runner = _resolve_runner_slow(tensors, out, backend, kernel_id)
        output = _alloc_output_fast(torch, int(attn_out.shape[0]), dev) if out is None else out
        runner(attn_out, w_uv, w_o_nz, s_wo, output)
        return output

    registry = _GET_REGISTRY()
    cache_key = (
        id(registry),
        registry.revision,
        _env_sig(),
        backend,
        kernel_id,
        dev.index,
        w_o_nz.dtype,
        s_wo.dtype,
    )
    runner = _RUNNER_CACHE.get(cache_key)
    output = _alloc_output_fast(torch, tokens, dev) if out is None else _validate_out_fast(out, tokens, dev)

    if runner is None:
        runner = _resolve_runner_slow(
            (attn_out, w_uv, w_o_nz, s_wo),
            output if out is not None else None,
            backend,
            kernel_id,
        )
        if len(_RUNNER_CACHE) >= 64:
            _RUNNER_CACHE.clear()
        _RUNNER_CACHE[cache_key] = runner

    runner(attn_out, w_uv, w_o_nz, s_wo, output)
    return output


def _device(
    attn_out,
    w_uv,
    w_o_nz,
    s_wo,
    backend=None,
    kernel_id=None,
):
    return launch(
        attn_out,
        w_uv,
        w_o_nz,
        s_wo,
        out=None,
        backend=backend,
        kernel_id=kernel_id,
    )


def _device_out(
    attn_out,
    w_uv,
    w_o_nz,
    s_wo,
    out,
    backend=None,
    kernel_id=None,
):
    launch(
        attn_out,
        w_uv,
        w_o_nz,
        s_wo,
        out=out,
        backend=backend,
        kernel_id=kernel_id,
    )


def _meta(
    attn_out,
    w_uv,
    w_o_nz,
    s_wo,
    backend=None,
    kernel_id=None,
):
    import torch

    del backend, kernel_id
    arguments = dict(zip(INPUT_NAMES, (attn_out, w_uv, w_o_nz, s_wo)))
    invocation = _infer(arguments, None)
    spec = invocation.outputs[0]
    return torch.empty(tuple(spec.shape), dtype=getattr(torch, spec.dtype), device=attn_out.device)


def _meta_out(
    attn_out,
    w_uv,
    w_o_nz,
    s_wo,
    out,
    backend=None,
    kernel_id=None,
):
    del backend, kernel_id
    arguments = dict(zip(INPUT_NAMES, (attn_out, w_uv, w_o_nz, s_wo)))
    invocation = _infer(arguments, None)
    spec = invocation.outputs[0]
    if tuple(out.shape) != tuple(spec.shape) or str(out.dtype).removeprefix("torch.") != spec.dtype:
        raise ValueError("out shape/dtype differs from operator output metadata")


def atten_epilogue(
    attn_out,
    w_uv,
    w_o_nz,
    s_wo,
    *,
    out=None,
    backend=None,
    kernel_id=None,
):
    """GLM V5 fused single-kernel attention epilogue on Ascend 950 (DT/PR).

    Computes multi-head BF16 ``W_UV`` projection (``[T, 64, 512] x [64, 512, 256]``),
    on-chip L0C->UB MXFP8 (E4M3FN + E8M0) dynamic quantization, and MXFP8 ``W_O``
    projection (``[T, 16384] x [16384, 6144] -> [T, 6144]`` BF16) in a single kernel
    launch across Decode (``T=1..2047``) and Prefill (``T >= 2048``, chunked in-kernel
    with workspace capped at 66 MiB).

    Returns ``out`` of shape ``[T, 6144]`` (``bfloat16``). Exposed only at
    ``flashinfer.glm_v5.atten_epilogue``.
    """
    if not _REGISTERED:
        _init_runtime()
    torch = _TORCH

    backend_name = backend if (backend is None or type(backend) is str) else getattr(backend, "value", backend)
    if (
        type(attn_out) is _TENSOR
        and attn_out.device.type in ("npu", "privateuseone")
        and not _IS_COMPILING()
        and not _IN_DISPATCH_MODE()
    ):
        if not _HAS_TORCH_FN((attn_out, w_uv, w_o_nz, s_wo)) and (out is None or not _HAS_TORCH_FN((out,))):
            return launch(
                attn_out,
                w_uv,
                w_o_nz,
                s_wo,
                out=out,
                backend=backend_name,
                kernel_id=kernel_id,
            )

    if out is None:
        return torch.ops.flashinfer.glm_v5_atten_epilogue(
            attn_out,
            w_uv,
            w_o_nz,
            s_wo,
            backend=backend_name,
            kernel_id=kernel_id,
        )
    if not isinstance(out, torch.Tensor):
        raise ValueError("out must be a Tensor")
    torch.ops.flashinfer.glm_v5_atten_epilogue_out(
        attn_out,
        w_uv,
        w_o_nz,
        s_wo,
        out,
        backend=backend_name,
        kernel_id=kernel_id,
    )
    return out
