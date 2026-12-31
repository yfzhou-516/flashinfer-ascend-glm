"""Direct-dispatch public entry for ``flashinfer.glm_v5.qli_prolog``.

Modeled on ``deepseek_v4_1.mla_prolog_950`` and ``attention.mla_prolog_opt``:
ordinary NPU eager calls bypass ``torch.ops`` Python dispatch overhead and
route directly to the cached CATLASS DSL runner, while ``torch.compile``,
``FakeTensor``, ``meta`` tensors, and ``__torch_function__``/``torch_dispatch``
fall back cleanly to the registered ``torch.ops.flashinfer`` custom ops.
"""

from __future__ import annotations

import math
import os

from flashinfer.operators.models.glm_v5.qli_prolog.operator import (
    DEFAULT_LN_EPS,
    HEAD_DIM,
    HIDDEN,
    INPUT_NAMES,
    MX_GROUP,
    OP,
    OUTPUT_NAMES,
    Q_HEADS,
    Q_LORA,
    Q_OUT_DIM,
    ROPE_DIM,
    WEIGHT_DIM,
    _validate_ln_eps,
    infer as _infer,
)

__all__ = ["qli_prolog"]

_ENV_KEYS = (
    "FLASHINFER_NPU_BACKEND",
    "FLASHINFER_NPU_DISPATCH_ORDER",
    "FLASHINFER_NPU_JIT_DISABLE",
    "FLASHINFER_NPU_ALLOW_CUSTOM_KERNELS",
)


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

# Steady-state dispatch cache keyed by (registry_id, revision, env_sig, backend, kernel_id, dtype_sig, dev_idx)
_RUNNER_CACHE = {}
_REGISTERED = False
_TORCH = None
_GET_REGISTRY = None
_IS_COMPILING = None
_IN_DISPATCH_MODE = None
_HAS_TORCH_FN = None
_FP8_TORCH = None
_E8M0_TORCH = None


def _init_runtime():
    global _REGISTERED, _TORCH, _GET_REGISTRY, _IS_COMPILING, _IN_DISPATCH_MODE, _HAS_TORCH_FN, _FP8_TORCH, _E8M0_TORCH  # pylint: disable=global-statement
    import torch
    from flashinfer.aclnn._ops import ensure_registered
    from flashinfer.runtime.registry import get_global_registry

    ensure_registered()
    _TORCH = torch
    _GET_REGISTRY = get_global_registry
    _IS_COMPILING = getattr(torch.compiler, "is_compiling", lambda: False)
    _IN_DISPATCH_MODE = torch.utils._python_dispatch.is_in_torch_dispatch_mode
    _HAS_TORCH_FN = torch.overrides.has_torch_function
    _FP8_TORCH = (torch.float8_e4m3fn, torch.uint8)
    _E8M0_TORCH = (torch.float8_e8m0fnu, torch.uint8)
    _REGISTERED = True


def _alloc_outputs_fast(torch, tokens: int, dev):
    # 3D FP8 and 2D FP32 allocate natively as ACL_FORMAT_ND (format=2).
    # 4D E8M0 allocated as 1D flat + .view() also keeps ACL_FORMAT_ND (format=2)
    # without invoking npu_format_cast.
    q_idx_out = torch.empty((tokens, Q_HEADS, HEAD_DIM), dtype=torch.float8_e4m3fn, device=dev)
    q_sc_out = torch.empty(tokens * Q_HEADS * 4, dtype=torch.float8_e8m0fnu, device=dev).view(tokens, Q_HEADS, 2, 2)
    weights_out = torch.empty((tokens, Q_HEADS), dtype=torch.float32, device=dev)
    return q_idx_out, q_sc_out, weights_out


def _validate_out_fast(torch, out, tokens: int, dev, k_cache, k_sc_cache):
    if not isinstance(out, (tuple, list)) or len(out) != 3:
        raise ValueError("out must supply a 3-tuple of (q_idx_out, q_sc_out, weights_out)")
    q_idx_out, q_sc_out, weights_out = out
    if (
        type(q_idx_out) is not torch.Tensor
        or type(q_sc_out) is not torch.Tensor
        or type(weights_out) is not torch.Tensor
    ):
        raise ValueError("out must supply three Tensor objects")
    if (
        q_idx_out.shape != (tokens, Q_HEADS, HEAD_DIM)
        or q_idx_out.dtype is not torch.float8_e4m3fn
        or q_sc_out.shape != (tokens, Q_HEADS, 2, 2)
        or q_sc_out.dtype is not torch.float8_e8m0fnu
        or weights_out.shape != (tokens, Q_HEADS)
        or weights_out.dtype is not torch.float32
    ):
        raise ValueError("out shape/dtype differs from operator output metadata")
    if q_idx_out.device != dev or q_sc_out.device != dev or weights_out.device != dev:
        raise ValueError("out tensors must share the input device")
    return q_idx_out, q_sc_out, weights_out


def _resolve_runner_slow(tensors, outputs, ln_eps: float, backend, kernel_id):
    from flashinfer.operators.catalog import definition
    from flashinfer.operators.runtime import _invocation_signature, metadata
    from flashinfer.runtime import GraphCapability, SchemaError, current_hardware, dispatch, get_global_registry
    from flashinfer.runtime.runner import resolve_operator_runner, selected_runner, selection_options

    arguments = dict(zip(INPUT_NAMES, tensors))
    arguments["ln_eps"] = ln_eps
    arguments["out"] = outputs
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
    return selected_runner(kid, registry)


def _fast_shapes_and_dtypes_ok(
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
    dev,
    torch,
) -> int:
    """Return T >= 1 if all structural checks pass on the fast path, else 0."""
    if hidden.ndim != 2 or hidden.shape[1] != HIDDEN or hidden.dtype is not torch.bfloat16:
        return 0
    tokens = hidden.shape[0]
    if tokens < 1:
        return 0
    hsc_shape = hidden_scale.shape
    qsc_shape = q_norm_scale.shape
    swk_shape = s_wk.shape
    swq_shape = s_wq.shape
    if (
        hidden_fp8.shape != (tokens, HIDDEN)
        or (hsc_shape != (tokens, HIDDEN // MX_GROUP) and hsc_shape != (tokens, HIDDEN // (2 * MX_GROUP), 2))
        or q_norm.shape != (tokens, Q_LORA)
        or (qsc_shape != (tokens, Q_LORA // MX_GROUP) and qsc_shape != (tokens, Q_LORA // (2 * MX_GROUP), 2))
        or w_k.shape != (HIDDEN, HEAD_DIM)
        or (swk_shape != (HIDDEN // MX_GROUP, HEAD_DIM) and swk_shape != (HIDDEN // (2 * MX_GROUP), HEAD_DIM, 2))
        or weight_proj.shape != (HIDDEN, WEIGHT_DIM)
        or w_q_nz.shape != (Q_OUT_DIM // 32, Q_LORA // 16, 16, 32)
        or (swq_shape != (Q_LORA // MX_GROUP, Q_OUT_DIM) and swq_shape != (Q_LORA // (2 * MX_GROUP), Q_OUT_DIM, 2))
        or ln_gamma.shape != (HEAD_DIM,)
        or ln_beta.shape != (HEAD_DIM,)
        or rope_sin.shape != (tokens, ROPE_DIM)
        or rope_cos.shape != (tokens, ROPE_DIM)
        or hadamard.shape != (HEAD_DIM, HEAD_DIM)
        or slot_map.shape != (tokens,)
    ):
        return 0
    kc_shape = k_cache.shape
    if k_cache.ndim < 2 or kc_shape[-1] != HEAD_DIM:
        return 0
    prefix = kc_shape[:-1]
    ksc_shape = k_sc_cache.shape
    if ksc_shape != (*prefix, HEAD_DIM // MX_GROUP) and ksc_shape != (*prefix, 2, 2):
        return 0
    if not k_cache.is_contiguous() or not k_sc_cache.is_contiguous():
        return 0
    if (
        weight_proj.dtype is not torch.bfloat16
        or rope_sin.dtype is not torch.bfloat16
        or rope_cos.dtype is not torch.bfloat16
        or hadamard.dtype is not torch.bfloat16
        or ln_gamma.dtype is not torch.float32
        or ln_beta.dtype is not torch.float32
        or slot_map.dtype is not torch.int32
        or hidden_fp8.dtype not in _FP8_TORCH
        or q_norm.dtype not in _FP8_TORCH
        or w_k.dtype not in _FP8_TORCH
        or w_q_nz.dtype not in _FP8_TORCH
        or k_cache.dtype not in _FP8_TORCH
        or hidden_scale.dtype not in _E8M0_TORCH
        or q_norm_scale.dtype not in _E8M0_TORCH
        or s_wk.dtype not in _E8M0_TORCH
        or s_wq.dtype not in _E8M0_TORCH
        or k_sc_cache.dtype not in _E8M0_TORCH
    ):
        return 0
    if (
        hidden_fp8.device != dev
        or hidden_scale.device != dev
        or q_norm.device != dev
        or q_norm_scale.device != dev
        or w_k.device != dev
        or s_wk.device != dev
        or weight_proj.device != dev
        or w_q_nz.device != dev
        or s_wq.device != dev
        or ln_gamma.device != dev
        or ln_beta.device != dev
        or rope_sin.device != dev
        or rope_cos.device != dev
        or hadamard.device != dev
        or slot_map.device != dev
        or k_cache.device != dev
        or k_sc_cache.device != dev
    ):
        return 0
    return tokens


def launch(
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
    *,
    ln_eps=DEFAULT_LN_EPS,
    out=None,
    backend=None,
    kernel_id=None,
):
    """Direct NPU launch bypassing ``torch.ops`` Python dispatcher."""
    if not _REGISTERED:
        _init_runtime()
    torch = _TORCH
    if type(ln_eps) not in (int, float) or not math.isfinite(ln_eps) or ln_eps <= 0:
        raise ValueError("ln_eps must be a finite positive number")
    eps = float(ln_eps)

    dev = hidden.device
    tokens = _fast_shapes_and_dtypes_ok(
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
        dev,
        torch,
    )
    tensors = (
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
    if tokens == 0:
        # Delegate to full contract validator to preserve exact error messages/types.
        outputs = out if out is not None else None
        runner = _resolve_runner_slow(tensors, outputs, eps, backend, kernel_id)
        if outputs is None:
            outputs = _alloc_outputs_fast(torch, int(hidden.shape[0]), dev)
        runner(*tensors, *outputs, ln_eps=eps)
        return outputs

    registry = _GET_REGISTRY()
    cache_key = (
        id(registry),
        registry.revision,
        _env_sig(),
        backend,
        kernel_id,
        dev.index,
        hidden_fp8.dtype,
        hidden_scale.dtype,
        q_norm.dtype,
        q_norm_scale.dtype,
        w_k.dtype,
        s_wk.dtype,
        w_q_nz.dtype,
        s_wq.dtype,
        k_cache.dtype,
        k_sc_cache.dtype,
    )
    runner = _RUNNER_CACHE.get(cache_key)
    if out is None:
        q_idx_out, q_sc_out, weights_out = _alloc_outputs_fast(torch, tokens, dev)
        outputs = (q_idx_out, q_sc_out, weights_out)
    else:
        outputs = _validate_out_fast(torch, out, tokens, dev, k_cache, k_sc_cache)

    if runner is None:
        runner = _resolve_runner_slow(tensors, outputs if out is not None else None, eps, backend, kernel_id)
        if len(_RUNNER_CACHE) >= 64:
            _RUNNER_CACHE.clear()
        _RUNNER_CACHE[cache_key] = runner

    runner(*tensors, *outputs, ln_eps=eps)
    return outputs


def _device(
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
    ln_eps=DEFAULT_LN_EPS,
    backend=None,
    kernel_id=None,
):
    return launch(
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
        ln_eps=ln_eps,
        out=None,
        backend=backend,
        kernel_id=kernel_id,
    )


def _device_out(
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
    q_idx_out,
    q_sc_out,
    weights_out,
    ln_eps=DEFAULT_LN_EPS,
    backend=None,
    kernel_id=None,
):
    launch(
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
        ln_eps=ln_eps,
        out=(q_idx_out, q_sc_out, weights_out),
        backend=backend,
        kernel_id=kernel_id,
    )


def _meta(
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
    ln_eps=DEFAULT_LN_EPS,
    backend=None,
    kernel_id=None,
):
    import torch

    del backend, kernel_id
    arguments = dict(
        zip(
            INPUT_NAMES,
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
            ),
        )
    )
    arguments["ln_eps"] = ln_eps
    invocation = _infer(arguments, None)
    return tuple(
        torch.empty(tuple(spec.shape), dtype=getattr(torch, spec.dtype), device=hidden.device)
        for spec in invocation.outputs
    )


def _meta_out(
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
    q_idx_out,
    q_sc_out,
    weights_out,
    ln_eps=DEFAULT_LN_EPS,
    backend=None,
    kernel_id=None,
):
    del backend, kernel_id
    arguments = dict(
        zip(
            INPUT_NAMES,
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
            ),
        )
    )
    arguments["ln_eps"] = ln_eps
    invocation = _infer(arguments, None)
    for buf, spec in zip((q_idx_out, q_sc_out, weights_out), invocation.outputs):
        if tuple(buf.shape) != tuple(spec.shape) or str(buf.dtype).removeprefix("torch.") != spec.dtype:
            raise ValueError("out shape/dtype differs from operator output metadata")


def qli_prolog(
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
    *,
    ln_eps=DEFAULT_LN_EPS,
    out=None,
    backend=None,
    kernel_id=None,
):
    """GLM V5 fused single-kernel QLI prolog on Ascend 950 (DT/PR).

    Computes native MXFP8 K projection (ND ``w_k`` / ``s_wk`` with upstream
    ``hidden_fp8`` / ``hidden_scale``), separate BF16 head weight projection
    (``weight_proj``), FP32 LayerNorm, 64-dim interleaved RoPE, 128x128 Hadamard
    transform, MXFP8 dynamic quantization, in-place K-cache scatter (negative
    slots skip write), and on-chip fused MXFP8 Q projection / RoPE / Hadamard /
    MXFP8 quantization in a single kernel launch.

    Returns ``(q_idx_out, q_sc_out, weights_out)`` and updates ``k_cache`` and
    ``k_sc_cache`` in place. Exposed only at ``flashinfer.glm_v5.qli_prolog``.
    """
    if not _REGISTERED:
        _init_runtime()
    torch = _TORCH

    backend_name = backend if (backend is None or type(backend) is str) else getattr(backend, "value", backend)
    if (
        type(hidden) is torch.Tensor
        and hidden.device.type in ("npu", "privateuseone")
        and not _IS_COMPILING()
        and not _IN_DISPATCH_MODE()
    ):
        tensors = (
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
        if not _HAS_TORCH_FN(tensors):
            return launch(
                *tensors,
                ln_eps=ln_eps,
                out=out,
                backend=backend_name,
                kernel_id=kernel_id,
            )

    _validate_ln_eps(ln_eps)
    if out is None:
        return torch.ops.flashinfer.glm_v5_qli_prolog(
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
            ln_eps=float(ln_eps),
            backend=backend_name,
            kernel_id=kernel_id,
        )
    if not isinstance(out, (tuple, list)) or len(out) != len(OUTPUT_NAMES):
        raise ValueError("out must supply every declared output Tensor")
    q_idx_out, q_sc_out, weights_out = out
    torch.ops.flashinfer.glm_v5_qli_prolog_out(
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
        q_idx_out,
        q_sc_out,
        weights_out,
        ln_eps=float(ln_eps),
        backend=backend_name,
        kernel_id=kernel_id,
    )
    return (q_idx_out, q_sc_out, weights_out)
