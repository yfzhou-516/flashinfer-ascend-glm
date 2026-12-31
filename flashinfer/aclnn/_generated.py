"""Cold admission and eager facade shared by generated Stable ABI operators."""

import ctypes as C
import math
from dataclasses import replace
from functools import partial

from .codegen import _MODEL_DTYPES, wire_id

_DTYPES = _MODEL_DTYPES | {"float4_e2m1fn_x2", "float8_e8m0fnu"}
_SCALARS = {"int": int, "float": float, "str": str, "bool": bool}


class _Spec(C.Structure):
    _fields_ = [
        ("dtype", C.c_char_p),
        ("sizes", C.POINTER(C.c_int64)),
        ("rank", C.c_size_t),
        ("clear", C.c_bool),
        ("placeholder", C.c_bool),
        ("strides", C.POINTER(C.c_int64)),
    ]


class _Attribute(C.Structure):
    _fields_ = [("integer", C.c_int64), ("real", C.c_double), ("text", C.c_char_p)]


def _workspace_limit(recipe, bound):
    # An unbounded dynamic query has the signed byte-size range of the
    # original Torch allocation. A fixed zero explicitly forbids workspace.
    if recipe.workspace_bytes == "dynamic":
        return bound or (1 << 63) - 1
    return recipe.workspace_bytes


def _specialize(
    library, name, recipe, request, invocation, limit, zero_outputs=(), mapping=None, private=(), *, repeatable=False
):
    """Copy a metadata-only specialization into C++. Never retain a user tensor."""
    tensors = recipe.tensor_parameters
    placeholders = set()
    attributes = invocation.attributes
    if private:
        shapes = list(request.shapes)
        for index in private:
            if type(index) is not int or not 0 <= index < len(invocation.outputs):
                raise ValueError("Invalid private output index")
            slot = len(invocation.inputs) + index
            if shapes[slot] != (0,) or tensors[slot].role != "output":
                raise ValueError("A private output must replace an empty public result")
            shapes[slot] = (1,)
            placeholders.add(tensors[slot].name)
        request = replace(request, shapes=tuple(shapes))
    if mapping:
        names = mapping.public_names(recipe)
        # Only logical empties/absent writable outputs are private slots.
        # A real one-element output must still be passed to the caller.
        for key in mapping.placeholders:
            i = names.index(key)
            if mapping.private_output(key, request.shapes[i], request.dtypes[i]):
                placeholders.add(key)
        attributes = mapping.attributes(recipe, invocation)
        request = mapping.project(recipe, request)
    if not (len(tensors) == len(request.shapes) == len(request.dtypes) == len(request.physical_layouts)):
        return None
    if any(d not in _DTYPES | {"none"} for d in request.dtypes):
        return None
    if any(layout != "ND" and dtype != "none" for layout, dtype in zip(request.physical_layouts, request.dtypes)):
        return None
    if invocation.host_input_indices or invocation.attributes.get("is_b_nz", False):
        return None
    specs = (_Spec * len(tensors))()
    shapes, dtypes = {}, {}
    for i, (param, shape, dtype) in enumerate(zip(tensors, request.shapes, request.dtypes, strict=True)):
        if dtype == "none":
            shapes[param.name] = dtypes[param.name] = None
        else:
            shapes[param.name], dtypes[param.name] = shape, dtype
            native = param.native_type(dtype)
            view = dtype if native == dtype else f"{dtype}:{native}"
            specs[i] = _Spec(
                view.encode(), (C.c_int64 * len(shape))(*shape), len(shape), False, param.name in placeholders
            )
    for index, value in enumerate(invocation.inputs):
        if value is None or value.is_contiguous():
            continue
        # Only paged MXFP4 KV inputs (and their scale slots) declare both
        # pitched storage and a 4-bit or scale descriptor conversion.
        param = tensors[index]
        if not param.allow_strided or not any(
            c.native_dtype in ("float4_e2m1", "float8_e8m0") for c in param.native_conversions
        ):
            return None
        specs[index].strides = (C.c_int64 * value.ndim)(*value.stride())
    for index in zero_outputs:
        if type(index) is not int or not 0 <= index < len(invocation.outputs):
            raise ValueError("Invalid native output initialization index")
        specs[len(invocation.inputs) + index].clear = True
    recipe.validate_tensor_metadata(shapes=shapes, dtypes=dtypes)
    values = recipe.validate_attributes(attributes)
    return _admit(
        library, name, recipe, specs, values, invocation.outputs[0].device.index, limit, mapping, repeatable=repeatable
    )


def _admit(library, name, recipe, specs, values, device, limit, mapping=None, *, repeatable=False):
    """Share the wire check and typed scalar conversion across both public bindings."""
    tensors = recipe.tensor_parameters
    attrs = (_Attribute * len(values))()
    for i, (attr, value) in enumerate(zip(recipe.attributes, values, strict=True)):
        if attr.dtype == "int_array":
            # Only an explicitly declared live array can bypass the runner.
            if not mapping or not mapping.segments or value != (0,):
                raise ValueError("Unbound live array attribute")
        elif attr.dtype == "string":
            attrs[i].text = value.encode()
        elif attr.dtype in ("float32", "float64"):
            attrs[i].real = value
        else:
            attrs[i].integer = int(value)
    admit = getattr(library, "fi_plan_v4_" + name)
    admit.argtypes = [
        C.c_char_p,
        C.POINTER(_Spec),
        C.c_size_t,
        C.POINTER(_Attribute),
        C.c_size_t,
        C.c_int32,
        C.c_uint64,
    ]
    admit.restype = C.c_int64
    wire = wire_id(recipe.host_entry, tensors, recipe.attributes, mapping, repeatable=repeatable)
    token = admit(wire.encode(), specs, len(specs), attrs, len(attrs), device, _workspace_limit(recipe, limit))
    if token <= 0:
        raise RuntimeError("Generated Stable ABI binding differs from the verified recipe for " + name)
    return token


def _positions(values, flags, inputs):
    """Only pure reorderings and explicit optional slots can bypass the runner."""
    by_id = {}
    for i, (value, tensor) in enumerate(zip(values, flags)):
        if tensor and value is not None:
            if id(value) in by_id:
                return None
            by_id[id(value)] = i
    if set(by_id) != {id(t) for t in inputs if t is not None}:
        return None
    return tuple(None if t is None else by_id[id(t)] for t in inputs)


def generated_factory(
    library, name, recipe, limit, admission, zero_outputs=(), mapping=None, private=(), live=None, *, repeatable=False
):
    """Build the public facade for a verified tensor/attribute mapping."""
    from flashinfer.operators.catalog import definition

    plan, values, invocation = admission.plan, admission.values, admission.invocation
    if mapping or live:
        if any(t is not None and not t.is_contiguous() for t in invocation.inputs):
            return None
        # Use declared names even when a writable slot aliases a read-only
        # argument. C++ must observe and reject that overlap on every call.
        positions = tuple(
            plan.index[key] if t is not None else None
            for key, t in zip(
                live.input_names if live else mapping.public_names(recipe)[: len(invocation.inputs)],
                invocation.inputs,
                strict=True,
            )
        )
        if any(pos is not None and values[pos] is not t for pos, t in zip(positions, invocation.inputs)):
            return None
    else:
        positions = _positions(values, plan.tensor_flags, invocation.inputs)
        if positions is None:
            # Repeated read-only tensors are ambiguous by identity. Only
            # admit a one-to-one, name-preserving recipe in that case.
            inputs = tuple(p.name for p in recipe.tensor_parameters if p.role == "input")
            public = {name for name, flag in zip(plan.names, plan.tensor_flags) if flag}
            if len(inputs) != len(invocation.inputs) or set(inputs) != public:
                return None
            if any(values[plan.index[key]] is not t for key, t in zip(inputs, invocation.inputs)):
                return None
            positions = tuple(plan.index[key] if values[plan.index[key]] is not None else None for key in inputs)
    scalar_checks, tensor_checks = [], []
    for i, ((kind, *_), value) in enumerate(zip(definition(plan.op).arguments, values, strict=True)):
        if kind.startswith("Tensor") and value is not None:
            tensor_checks.append(i)
            continue
        if value is None and kind.endswith("?"):
            scalar_checks.append((i, type(None), None))
            continue
        if type(value) is not _SCALARS.get(kind.rstrip("?")):
            return None
        if type(value) is float and not math.isfinite(value):
            return None
        scalar_checks.append((i, type(value), value))
    if not tensor_checks:
        return None
    # Keep non-base storage on the package runner for format conversion.
    if live and any(
        layout != "ND" and dtype != "none"
        for layout, dtype in zip(admission.request.physical_layouts, admission.request.dtypes)
    ):
        return None
    request = live.project(admission.request) if live else admission.request
    token = _specialize(
        library, name, recipe, request, invocation, limit, zero_outputs, mapping, private, repeatable=repeatable
    )
    if token is None:
        return None
    prepare = _live_adapter(live, invocation) if live else None
    return partial(
        _make_facade,
        library,
        name,
        plan,
        token,
        positions,
        scalar_checks,
        tensor_checks,
        len(invocation.outputs),
        prepare,
    )


def _live_adapter(runner, invocation):
    """Keep only metadata. Recreate views and side outputs from the current call."""
    import torch
    import torch_npu
    from flashinfer.operators.fastpath import _adopt_outputs, _allocate, _output_specs

    expected = tuple(None if t is None else (t.shape, t.dtype, t.device) for t in invocation.inputs)
    specs = _output_specs(torch, torch_npu, invocation.outputs, None)
    attrs = invocation.attributes

    def submit(operation, token, inputs, supplied):
        for t, meta in zip(inputs, expected, strict=True):
            if t is not None and (not t.is_contiguous() or (t.shape, t.dtype, t.device) != meta):
                return None
        if supplied[0] is None:
            outputs = tuple(_allocate(torch, torch_npu, specs))
        else:
            outputs = _adopt_outputs(supplied, specs, torch.Tensor)
            if outputs is None:
                return None
        native, attributes = runner.native_arguments(*inputs, *outputs, **attrs)
        if attributes != attrs:
            return None
        result = operation(token, *native)
        if (result if len(outputs) == 1 else result[0]) is None:
            return None
        return outputs[0] if len(outputs) == 1 else outputs

    return submit


def _bind_public(library, name, call, guard, hits, plan, token, positions, scalar_checks, outputs):
    """Specialize the CPython argument parser from the admitted public schema."""
    from flashinfer import config
    from ._native import verified_eager_library

    if config.generated_eager_disabled():
        return call
    submit = getattr(library, "fi_eager_" + name, None)
    policy = guard.native_policy()
    if submit is None or policy is None:
        return call
    path = verified_eager_library()
    if path is None:
        return call
    factory = getattr(C.PyDLL(str(path)), "fi_public_generated", None)
    if factory is None:
        return call
    # Ellipsis represents a live tensor. All other entries are immutable
    # built-in scalars or None, including missing optional tensor slots.
    expected = [Ellipsis] * len(plan.names)
    for index, _, value in scalar_checks:
        expected[index] = value
    context = (
        call,
        policy,
        hits,
        token,
        plan.positional_count,
        plan.index.copy(),
        plan.defaults,
        tuple(expected),
        positions,
        outputs,
    )
    factory.argtypes, factory.restype = [C.c_void_p, C.py_object], C.py_object
    direct = factory(submit, context)
    return partial(direct) if direct is not None else call


def _make_facade(
    library,
    name,
    plan,
    token,
    positions,
    scalar_checks,
    tensor_checks,
    outputs,
    prepare,
    operation,
    torch,
    guard,
    fallback,
    hits,
):
    from flashinfer.operators.fastpath import MISS, _SLOW, _Ineligible
    from flashinfer.operators.runtime import eager_function

    Tensor = torch.Tensor
    types = (Tensor, torch.nn.Parameter)
    has_override = torch.overrides.has_torch_function_unary
    empty = (None,) * outputs
    bind = plan.bind
    positional = plan.positional_count
    names = plan.names
    original = eager_function(plan.op)
    default_backend = original.__signature__.parameters["backend"].default

    def call(*args, **kwargs):
        backend, kernel_id = kwargs.get("backend", default_backend), kwargs.get("kernel_id")
        reason = guard(backend, kernel_id)
        if reason is MISS:
            return original._generic(args, kwargs)
        if not kwargs and len(args) == positional == len(names):
            current, out = args, None
        else:
            try:
                current, out = bind(args, kwargs)
            except _Ineligible:
                return original._generic(args, kwargs)
        if reason is None:
            for i, expected, value in scalar_checks:
                actual = current[i]
                if (
                    type(actual) is not expected
                    or actual != value
                    or (expected is float and actual == 0 and math.copysign(1, actual) != math.copysign(1, value))
                ):
                    if guard.alternate and type(actual) is expected and expected in (bool, float, int, str):
                        return guard.alternate(args, kwargs, current)
                    reason = _SLOW
                    break
        if reason is None:
            for i in tensor_checks:
                if current[i] is None:
                    reason = _SLOW
                    break
                if type(current[i]) not in types:
                    return original._generic(args, kwargs)
        if reason is None:
            first = current[tensor_checks[0]]
            if has_override(first) or first.device.type not in ("npu", "privateuseone"):
                return original._generic(args, kwargs)
            if out is None:
                supplied = empty
            elif outputs == 1 and type(out) is Tensor:
                supplied = (out,)
            elif type(out) in (list, tuple) and len(out) == outputs and all(type(t) is Tensor for t in out):
                supplied = tuple(out)
            else:
                return original._generic(args, kwargs)
            inputs = tuple(None if i is None else current[i] for i in positions)
            if prepare:
                if torch.npu.is_current_stream_capturing():
                    return original._generic(args, kwargs)
                result = prepare(operation, token, inputs, supplied)
            else:
                result = operation(token, *inputs, *supplied)
            if result is not None and (result if outputs == 1 else result[0]) is not None:
                hits[0] += 1
                if out is None:
                    return result
                # The boxed entry bypassed the public custom_op out registration.
                torch.autograd.graph.increment_version(supplied)
                return supplied[0] if outputs == 1 else supplied
        # The native miss sentinel is returned strictly before workspace query
        # and launch. Re-run infer, admission and selection for the new inputs.
        return fallback(_SLOW, dict(zip(names, current), out=out, backend=backend, kernel_id=kernel_id))

    if prepare:
        return call
    return _bind_public(library, name, call, guard, hits, plan, token, positions, scalar_checks, outputs)
