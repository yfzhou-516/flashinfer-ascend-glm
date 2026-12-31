"""Exact eager profiles for model entries that must retain a custom runner.

The original runner handles cold calls and Python fallbacks. A decorated
public entry can specialize one verified submission after successful dispatch.
The profile only retains a selection and immutable allocation metadata.
"""

from functools import lru_cache

from flashinfer import config
from flashinfer.aclnn.model import _capture
from flashinfer.operators import fastpath
from flashinfer.runtime import Backend, current_hardware, dispatch, get_global_registry
from flashinfer.runtime.dispatch import (
    admit_operator_profile,
    operator_runner_profiles,
    remember_operator_runner,
)
from flashinfer.runtime.runner import selected_runner
from flashinfer.runtime.targets import GENERAL_ASCEND_SOCS


@lru_cache(maxsize=1)
def _native_metadata():
    """Resolve the optional, ABI-checked CPython helper once per loaded adapter."""
    import ctypes
    from flashinfer.aclnn._native import verified_eager_library

    path = verified_eager_library()
    if path is None:
        return None
    query = getattr(ctypes.PyDLL(str(path)), "fi_model_metadata", None)
    if query is not None:
        query.argtypes, query.restype = [ctypes.py_object, ctypes.c_int], ctypes.py_object
    return query


def _profile(op, inputs, attrs, backend, kernel_id):
    import torch

    compiling = getattr(getattr(torch, "compiler", None), "is_compiling", None)
    if (
        config.fastpath_disabled()
        or config.dispatch_cache_disabled()
        or kernel_id is not None
        or (backend is not None and (type(backend) is not str or backend != "auto"))
        or (backend == "auto" and config.default_backend() != "auto")
        or type(inputs[0]) is not torch.Tensor
        or inputs[0].device.type != "npu"
        or compiling is None
        or compiling()
        or torch.jit.is_tracing()
        or torch.utils._python_dispatch.is_in_torch_dispatch_mode()
        or torch.overrides.has_torch_function(inputs)
        or torch.npu.current_device() != inputs[0].device.index
        or torch.npu.is_current_stream_capturing()
    ):
        return None
    import torch_npu

    scalars = []
    for name, value in attrs.items():
        if type(value) not in (str, bool, int, float):
            return None
        scalars.append((name, type(value), value.hex() if type(value) is float else value))
    hardware = current_hardware()
    if hardware.soc_model not in GENERAL_ASCEND_SOCS:
        return None
    device = inputs[0].device
    query = None
    if fastpath._format_query() is not None and not config.generated_eager_disabled() and not config.stable_disabled():
        query = _native_metadata()
    if query is not None:
        metadata = query(inputs, device.index)
    else:
        metadata = fastpath._catlass_metadata(torch, torch_npu, inputs, device)
        if metadata and any(item is not None and item[-1] is None for item in metadata):
            return None
    if metadata is None:
        return None
    registry = get_global_registry()
    selector = (op, backend, kernel_id)
    profiles = operator_runner_profiles(registry, selector, hardware)
    key = ("model_eager", device, metadata, tuple(scalars))
    entry = profiles.get(key) if profiles is not None else None
    if entry is None:
        identity, _ = fastpath._sole_implementation(registry, op, hardware)
        if identity is None or identity[0] != Backend.ASCENDC.value:
            return None
    return registry, hardware, selector, key, entry


def record_submission(op, kernel_id, inputs, outputs=(), *, input_names=None, concat_last=None):
    """Expose one already dispatched submission to a decorated public entry.

    Runners with a non-positional ABI can name the public sources in native
    input order, including repeated sources. concat_last names two sources
    joined along the last dimension in the first slot. Admission verifies the actual
    live operands recorded by the package adapter.
    """
    trace = _capture.get()
    if trace is None or len(trace.calls) != 1 or trace.calls[0][1].kernel_id != kernel_id:
        return
    profile = _profile(op, inputs, {}, None, None)
    if profile is None:
        return
    registry, hardware = profile[:2]
    identity, _ = fastpath._sole_implementation(registry, op, hardware)
    if identity == (Backend.ASCENDC.value, kernel_id):
        trace.entry = (op, registry, inputs, outputs)
        trace.input_names = input_names
        trace.concat_last = concat_last


def try_run(op, inputs, attrs, backend, kernel_id, prepare, *, pack=None, check=None):
    """Call an admitted runner with current inputs and newly allocated outputs.

    prepare receives the current physical format codes. It returns the dispatch
    signature, output specifications and scalar launch options, or declines.
    The optional pack function binds writable aliases from the current inputs.
    """
    profile = _profile(op, inputs, attrs, backend, kernel_id)
    if profile is None:
        return None
    registry, hardware, selector, key, entry = profile
    if entry is None:
        import torch
        import torch_npu

        formats = {id(t): slot[-1] for t, slot in zip(inputs, key[2]) if slot is not None}
        prepared = prepare(formats)
        if prepared is None:
            return None
        request, specs, options = prepared
        decision = dispatch(request, hardware, backend=backend, kernel_id=kernel_id, registry=registry)
        if decision.backend != Backend.ASCENDC:
            return None
        profiles = admit_operator_profile(registry, selector, hardware, request, decision)
        runner = selected_runner(decision.kernel_id, registry, prepare=True)
        buffers = []
        allocation = fastpath._output_specs(torch, torch_npu, specs, buffers)
        outputs = tuple(buffers)
    else:
        runner, allocate, options = entry
        if check is not None:
            check()
        outputs = tuple(allocate())
    operands = inputs + outputs if pack is None else pack(inputs, outputs)
    trace = _capture.get()
    if trace is not None:
        trace.entry = (op, registry, inputs, outputs)
    runner(*operands, **options)
    if entry is None:
        if profiles is not None:
            allocate = fastpath._catlass_allocator(torch, torch_npu, allocation)
            remember_operator_runner(profiles, key, (runner, allocate, options))
        fastpath._counters[1] += 1
    else:
        fastpath._counters[0] += 1
    return outputs[0] if len(outputs) == 1 else outputs


def try_functional(op, arguments, names, *, check=None):
    """Reuse an infer-based model's direct positional input mapping."""
    inputs = tuple(arguments[name] for name in names)
    attrs = {k: v for k, v in arguments.items() if k not in names and k not in ("out", "backend", "kernel_id")}

    def prepare(formats):
        from flashinfer.operators.runtime import signature

        request, _, invocation = signature(op, arguments, formats=formats)
        if len(inputs) != len(invocation.inputs) or any(a is not b for a, b in zip(inputs, invocation.inputs)):
            return None
        return request, invocation.outputs, invocation.attributes

    if arguments.get("out") is not None:
        return None
    return try_run(
        op,
        inputs,
        attrs,
        arguments.get("backend"),
        arguments.get("kernel_id"),
        prepare,
        check=check,
    )


def run_with_aliases(op, invocation, pack, backend, kernel_id, *, specializations=None, ascendc_socs=None):
    """Submit a prevalidated model call exposing mutable inputs as native outputs."""
    from flashinfer.operators.runtime import allocate_output
    from flashinfer.runtime import build_signature
    from flashinfer.runtime.runner import run_selected
    from flashinfer.runtime.signature import _physical_layouts

    inputs, specs, attrs = invocation.inputs, invocation.outputs, invocation.attributes

    def signature(tensors, physical=None):
        return build_signature(
            op,
            tensors,
            inference=invocation.inference,
            specializations=specializations or attrs,
            physical_layouts=physical,
            absent_dtype="none",
        )

    def prepare(formats):
        layouts = pack(_physical_layouts(inputs, formats), ("ND",) * len(specs))
        return signature(pack(inputs, specs), layouts), specs, attrs

    # Only probe the native profile on targets with a built-in AscendC kernel.
    # Other targets still go through dispatch, including any custom registrations.
    if ascendc_socs is None or current_hardware().soc_model in ascendc_socs:
        result = try_run(op, inputs, attrs, backend, kernel_id, prepare, pack=pack)
        if result is not None:
            return result
    outputs = tuple(allocate_output(spec) for spec in specs)
    tensors = pack(inputs, outputs)
    decision = dispatch(signature(tensors), current_hardware(), backend=backend, kernel_id=kernel_id)
    run_selected(decision.kernel_id, *tensors, **attrs)
    return outputs
