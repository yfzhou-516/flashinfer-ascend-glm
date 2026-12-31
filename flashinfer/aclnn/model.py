"""Cold admission for a single verified model submission.

A decorator on the existing public function describes only the operations
which are not present in the package ABI. Never trace arbitrary Torch code.
The ordinary runner must opt in and perform exactly one verified submission.
"""

from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache, wraps
import inspect
import re
from types import SimpleNamespace

_capture = ContextVar("flashinfer_model_admission", default=None)


@dataclass(frozen=True)
class Validator:
    """Operator-local C++ predicate over named public tensors, gated by a bool or tensor presence."""

    name: str
    inputs: tuple[str, ...]
    when: str | None = None
    when_present: str | None = None

    def key(self, op):
        # A stale extension must not silently accept a reordered tensor list.
        gate = f"present:{self.when_present}" if self.when_present else self.when or ""
        return f"{op}.{self.name}({','.join(self.inputs)})?{gate}"


def _bind_validators(op, validators, values, slots):
    """Resolve optional inputs against the compact tensor slots of this specialization."""
    checks = []
    for validator in validators:
        if validator.when_present is not None and values[validator.when_present] is None:
            continue
        if validator.when is not None:
            enabled = values[validator.when]
            if type(enabled) is not bool:
                return None
            if not enabled:
                continue
        if not all(name in slots for name in validator.inputs):
            return None
        checks.append((validator.key(op), [slots[name] for name in validator.inputs]))
    return checks


@lru_cache(maxsize=1)
def _extension():
    import ctypes
    from ._native import verified_eager_library

    path = verified_eager_library()
    if path is None:
        return None
    library = ctypes.PyDLL(str(path))
    factory = getattr(library, "fi_public_model", None)
    if factory is None:
        return None
    factory.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.py_object, ctypes.py_object]
    factory.restype = ctypes.py_object
    library.fi_model_hits.argtypes = []
    library.fi_model_hits.restype = ctypes.c_uint64
    return library


def _bind_package(op, module, recipe, native, attributes):
    """Copy the verified ABI and a metadata-only specialization into Stable."""
    import ctypes
    from flashinfer.operators.catalog import definition
    from ._generated import _admit, _Spec, _DTYPES
    from .stable import _load, _register

    loaded = _load()
    if loaded is None or module.recipe.kernel_id != recipe.kernel_id:
        return None
    library, bridge = loaded
    name = definition(op).torch_name.split("::")[1]
    submit = getattr(library, "fi_model_" + name, None)
    if submit is None or not hasattr(library, "fi_plan_v4_" + name):
        return None
    specs = (_Spec * len(native))()
    kinds = []
    for i, (param, tensor) in enumerate(zip(recipe.tensor_parameters, native, strict=True)):
        if tensor is None:
            kinds.append(0)
            continue
        dtype = str(tensor.dtype).removeprefix("torch.")
        if dtype not in _DTYPES or param.native_type(dtype) != dtype:
            return None
        shape = tuple(tensor.shape)
        specs[i] = _Spec(dtype.encode(), (ctypes.c_int64 * len(shape))(*shape), len(shape))
        kinds.append(2 if param.paged_span else 1)
    if not _register(library, bridge, name, module):
        return None
    token = _admit(library, name, recipe, specs, attributes, native[0].device.index, None)
    return bridge, submit, token, kinds


def model_entry(
    *,
    writes=(),
    socs=(),
    flat_spans=(),
    aligned=(),
    nd_aliases=(),
    validators=(),
    offsets=(),
    placeholders=(),
    squeeze=(),
    float_inputs=(),
    contiguous=(),
):
    """Describe live checks, input views and optional outputs for a single submit.

    Inputs follow the public tensor order unless the runner supplies an explicit
    binding. Flat spans must be unit-stride views at the original input offset.
    Native alias outputs come from the recipe. Only additional in-place writes
    need to be named here. A mutation-only entry returns None.
    """
    transforms = {name: action for action, names in enumerate((squeeze, float_inputs, contiguous), 1) for name in names}
    validators = tuple(validators)

    def decorate(function):
        signature = inspect.signature(function)
        registered = set()
        for check in validators:
            if not isinstance(check, Validator) or not re.fullmatch(r"[a-z][a-z0-9_]*", check.name):
                raise ValueError("Invalid model validator")
            if check.name in registered or not isinstance(check.inputs, tuple) or not check.inputs:
                raise ValueError(f"Duplicate validator or missing tensor inputs: {check.name}")
            if check.when_present is not None and (check.when_present not in check.inputs or check.when is not None):
                raise ValueError(f"Invalid optional validator input: {check.when_present}")
            registered.add(check.name)
            for key in check.inputs + (() if check.when is None else (check.when,)):
                if key not in signature.parameters:
                    raise ValueError(f"Unknown public parameter {key} for validator {check.name}")
            if check.when in check.inputs:
                raise ValueError(f"Validator flag cannot also be a tensor: {check.when}")
        params = tuple(signature.parameters.values())
        defaults = tuple(p.default for p in params)
        positional = sum(p.kind == p.POSITIONAL_OR_KEYWORD for p in params)
        names = {p.name: i for i, p in enumerate(params)}

        def admit(trace, result, args, kwargs, torch):
            from flashinfer.operators import fastpath

            if trace.entry is None or len(trace.calls) != 1:
                return None
            op, registry, operands, outputs = trace.entry
            module, recipe, native, attributes = trace.calls[0]
            if socs and recipe.target_soc not in socs:
                return None
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            values = bound.arguments
            if values.get("out") is not None or values.get("kernel_id") is not None:
                return None
            if any(p.tensor_list for p in recipe.tensor_parameters) or len(native) != len(recipe.tensor_parameters):
                return None
            actual = () if result is None else result if type(result) is tuple else (result,)
            if len(actual) != len(outputs) or any(a is not b for a, b in zip(actual, outputs)):
                return None
            slots = {}
            expected = []
            tensors = []
            for name, value in values.items():
                if type(value) is torch.Tensor:
                    slots[name] = len(tensors)
                    tensors.append(value)
                    expected.append(Ellipsis)
                elif value is None or type(value) in (bool, str, float, int):
                    expected.append(value)
                else:
                    return None
            if not tensors or any(t.device != tensors[0].device or t.requires_grad for t in tensors):
                return None
            checks = _bind_validators(op, validators, values, slots)
            if checks is None:
                return None
            if any(type(v) not in (bool, str, float, int) for v in attributes):
                return None
            if len(operands) != sum(p.role == "input" for p in recipe.tensor_parameters):
                return None
            if any(type(t) is not torch.Tensor or not t.is_contiguous() for t in outputs):
                return None

            def indices(keys):
                return [slots[key] for key in keys]

            mapped, returned, aliases = [], [], {}
            mutable = set(indices(key for key in writes if values[key] is not None))
            omitted = set()
            order = getattr(trace, "input_names", None)
            if order is not None and set(order) != slots.keys():
                return None
            concat = getattr(trace, "concat_last", None)
            if concat is not None:
                left, right = concat
                if order is not None or left not in slots or right not in slots or left == right:
                    return None
                a, b = values[left], values[right]
                packed = operands[0]
                if (
                    packed is not native[0]
                    or packed is None
                    or packed.dtype != a.dtype
                    or a.dtype != b.dtype
                    or not a.ndim
                    or a.shape[:-1] != b.shape[:-1]
                    or packed.shape != (*a.shape[:-1], a.size(-1) + b.size(-1))
                    or not packed.is_contiguous()
                ):
                    return None
                order = [key for key in slots if key != right]
            remaining = iter(slots if order is None else order)
            for i, (param, tensor) in enumerate(zip(recipe.tensor_parameters, native)):
                if param.role == "input":
                    if operands[i] is None:
                        if tensor is None:
                            continue
                        if not offsets or values[offsets[0]] is not None or i != len(operands) - 1:
                            return None
                        batch = values[offsets[2]].shape[0]
                        mapped.append((slots[offsets[1]], 4, batch))
                        continue
                    key = next(remaining, None)
                    if key is None or tensor is None:
                        return None
                    if i == 0 and concat is not None:
                        if key != left:
                            return None
                        mapped.append((slots[left], 6, slots[right]))
                        continue
                    if key in flat_spans:
                        source = values[key]
                        if (
                            tensor is not operands[i]
                            or tensor.ndim != 1
                            or tensor.stride(0) != 1
                            or tensor.dtype != source.dtype
                            or tensor.storage_offset() != source.storage_offset()
                            or not torch._C._is_alias_of(tensor, source)
                            or tensor.numel() > 1 + sum((n - 1) * s for n, s in zip(source.shape, source.stride()))
                        ):
                            return None
                        mapped.append((slots[key], 5, tensor.numel()))
                        continue
                    if operands[i] is not values[key]:
                        return None
                    action = transforms.get(key, 0)
                    if not action and tensor is not operands[i]:
                        return None
                    aliases[param.name] = slots[key]
                    mapped.append((slots[key], action, 0))
                elif param.optional and tensor is None:
                    # Omitted ACLNN outputs keep their ABI slot in kinds, but
                    # need no entry in the compact output map. A full public
                    # tuple can retain an empty tensor in that same position.
                    index = i - len(operands)
                    if len(outputs) == len(native) - len(operands) and not outputs[index].numel():
                        omitted.add(index)
                    continue
                elif param.alias_of is not None:
                    source = aliases.get(param.alias_of)
                    if source is None or tensor is not tensors[source]:
                        return None
                    returned.append(-1 - source)
                    mutable.add(source)
                else:
                    slot = next((j for j, out in enumerate(outputs) if tensor is out), None)
                    if slot is None:
                        # Some packages require a scalar placeholder for an
                        # empty public result, even when its computation is off.
                        slot = next((j for j in placeholders if not outputs[j].numel()), None)
                        if (
                            slot is None
                            or tensor is None
                            or tensor.shape != (1,)
                            or tensor.dtype != outputs[slot].dtype
                        ):
                            return None
                        slot += len(outputs)
                    returned.append(slot)
            if next(remaining, None) is not None or (not outputs and (result is not None or not mutable)):
                return None
            required = [i for i in range(len(outputs)) if i not in omitted]
            if sorted(i % len(outputs) for i in returned if i >= 0) != required:
                return None
            fastpath._init_runtime(torch)
            generation = fastpath._model_generation
            policy = fastpath._native_policy(torch, generation, generation.hot, fastpath._context_token(registry))
            library = _extension()
            if policy is None or library is None:
                return None
            binding = _bind_package(op, module, recipe, native, attributes)
            if binding is None:
                return None
            bridge, submit, token, kinds = binding
            context = (
                fallback,
                policy,
                fastpath._stable_hits,
                token,
                positional,
                names,
                defaults,
                tuple(expected),
                tuple(names[key] for key in slots),
                len(outputs),
            )
            return library.fi_public_model(
                bridge,
                submit,
                context,
                {
                    "token": token,
                    "device": tensors[0].device.index,
                    "inputs": tuple(tensors),
                    "outputs": outputs,
                    "writes": sorted(mutable),
                    "aligned": indices(aligned),
                    "nd_aliases": indices(nd_aliases),
                    "validators": checks,
                    "kinds": kinds,
                    "input_map": mapped,
                    "output_map": returned,
                },
            )

        def fallback(*args, **kwargs):
            nonlocal direct
            import torch
            from flashinfer import config

            if (
                not torch.is_inference_mode_enabled()
                or config.fastpath_disabled()
                or config.stable_disabled()
                or config.generated_eager_disabled()
                or config.dispatch_cache_disabled()
                or config.value_validation_enabled()
                or _capture.get() is not None
            ):
                return function(*args, **kwargs)
            trace = SimpleNamespace(calls=[], entry=None)
            reset = _capture.set(trace)
            try:
                result = function(*args, **kwargs)
            finally:
                _capture.reset(reset)
            # No retries after submission. A declined plan only affects the
            # next invocation. Neither the trace nor its tensors are retained.
            bound = admit(trace, result, args, kwargs, torch)
            if bound is not None:
                direct = bound
            return result

        direct = fallback

        @wraps(function)
        def public(*args, **kwargs):
            import torch

            if torch.compiler.is_compiling():
                return function(*args, **kwargs)
            return direct(*args, **kwargs)

        public.__flashinfer_model_entry__ = True
        public.__flashinfer_validators__ = validators
        public.__flashinfer_model_socs__ = tuple(socs)
        public.__flashinfer_model_writes__ = tuple(writes)
        return public

    return decorate
