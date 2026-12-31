"""Derive typed Stable ABI registrations from the existing Ascend C declarations.

No CANN, Torch, or device discovery. The same wire signature is checked against
the selected, verified recipe before a function pointer can be called.
"""

from dataclasses import asdict
import hashlib
import importlib
import json
import re

_ATTRIBUTE_TYPES = {
    "int64": "int64_t",
    "int32": "int32_t",
    "bool": "bool",
    "float32": "float",
    "float64": "double",
    "string": "const char*",
}

# Dtypes understood by TensorSpec for unconverted model storage.
_MODEL_DTYPES = {
    "float16",
    "bfloat16",
    "float32",
    "float8_e4m3fn",
    "int16",
    "uint16",
    "uint32",
    "int32",
    "int64",
    "int8",
    "uint8",
    "bool",
}

# The Stable bridge implements these descriptor-only views for dense ND
# inputs. A packed dimension is counted in native elements by ACLNN.
_STORAGE_VIEWS = {
    ("int64", "uint64", 1),
    ("int32", "int4", 8),
    ("float4_e2m1fn_x2", "float4_e2m1", 2),
    ("float8_e8m0fnu", "float8_e8m0", 1),
}


def _supported_tensor(tensor):
    # Cold admission and the C++ submission guard enforce contiguity or
    # the exact strides of an explicitly admitted paged KV view.
    if (
        tensor.tensor_list
        or tensor.device != "npu"
        or tensor.paged_span
        or tensor.alias_of
        or tensor.host_int_array
        or "ND" not in tensor.physical_layouts
    ):
        return False
    if tensor.role == "output":
        return not tensor.optional and not tensor.native_conversions
    return all(
        (c.storage_dtype, c.native_dtype, c.element_multiplier) in _STORAGE_VIEWS for c in tensor.native_conversions
    )


def binding_kind(declaration):
    """Classify the native interface. Runtime also checks the resolved runner."""
    native = getattr(declaration, "native", None)
    if native is None or declaration.backend.value != "ascendc":
        return None
    op = declaration.operator
    if not (op.schema or op.eager_schema) or op.fastpath_guard or not op.infer:
        return None
    if not all(map(_supported_tensor, native.tensors)):
        return None
    mapping = getattr(declaration, "mapping", None)
    segments = mapping.segments if mapping else None
    for a in native.attributes:
        if a.optional or (
            a.dtype not in _ATTRIBUTE_TYPES and not (segments and a.dtype == "int_array" and a.default == (0,))
        ):
            return None
    outputs = tuple(t.name for t in native.tensors if t.role == "output")
    inputs = len(native.tensors) - len(outputs)
    writable = mapping.writable_outputs if mapping else ()
    if not inputs or not op.output_names or len(outputs) > 26 or len(outputs) != len(op.output_names) + len(writable):
        return None
    if mapping:
        mapping.validate(native, op)
        if outputs != op.output_names + writable:
            return None
    elif outputs != op.output_names:
        # Only an explicit positional adapter may use different native names.
        factory = getattr(declaration, "runner_factory", None)
        runner = getattr(factory, "__annotations__", {}).get("return")
        if not callable(getattr(runner, "native_plan", None)):
            return None
    if any(t.role != "input" for t in native.tensors[:inputs]):
        return None
    return "generated"


def _public_entry(op):
    module, attribute = op.public_entry.split(":", 1)
    return getattr(importlib.import_module(module), attribute)


def model_binding(declaration):
    """Select decorated model facades directly from the source declarations."""
    from flashinfer.runtime.targets import GENERAL_ASCEND_SOCS

    native = getattr(declaration, "native", None)
    if native is None or declaration.backend.value != "ascendc" or native.target_soc not in GENERAL_ASCEND_SOCS:
        return False
    op = declaration.operator
    if not op.model or not op.public_entry or binding_kind(declaration) is not None:
        return False
    if any(a.dtype not in _ATTRIBUTE_TYPES or a.optional for a in native.attributes):
        return False
    if any(
        t.tensor_list or t.device != "npu" or t.host_int_array or t.native_conversions or t.dtype not in _MODEL_DTYPES
        for t in native.tensors
    ):
        return False
    if any(not set(signature) <= _MODEL_DTYPES for signature in native.dtype_signatures):
        return False
    inputs = sum(t.role == "input" for t in native.tensors)
    if not inputs or len(native.tensors) - inputs > 26:
        return False
    if any(t.role != ("input" if i < inputs else "output") for i, t in enumerate(native.tensors)):
        return False
    # Authoring must also work before the generated operator catalog exists.
    entry = _public_entry(op)
    if not getattr(entry, "__flashinfer_model_entry__", False):
        return False
    if inputs == len(native.tensors) and not entry.__flashinfer_model_writes__:
        return False
    return not entry.__flashinfer_model_socs__ or native.target_soc in entry.__flashinfer_model_socs__


def render_validators(declarations):
    """Generate the eager-only registry from the public decorators, once per operator."""
    headers, entries = set(), {}
    for declaration in declarations:
        if not model_binding(declaration):
            continue
        op = declaration.operator
        for check in _public_entry(op).__flashinfer_validators__:
            headers.add(f'#include "{declaration.native.source_dir}/op_host/validators.h"')
            key = check.key(op.op)
            function = f"validators::{op.model}::{op.name}::{check.name}"
            args = ", ".join(f"t[s[{i}]]" for i in range(len(check.inputs)))
            entries[key] = (
                f"    if (key == {json.dumps(key)} && count == {len(check.inputs)})\n"
                f"        return [](const at::Tensor* t, const int64_t* s) {{ return {function}({args}); }};"
            )
    lines = [
        *sorted(headers),
        "namespace fi_model {",
        "using ValidatorFn = bool (*)(const at::Tensor*, const int64_t*);",
        "inline ValidatorFn find_validator(const std::string& key, size_t count) {",
        *(entries[key] for key in sorted(entries)),
        "    return nullptr;",
        "}",
        "}  // namespace fi_model",
    ]
    return "\n".join(lines) + "\n"


def wire_id(entry, tensors, attributes, mapping=None, *, repeatable=False):
    """Bind the ordered C call and its execution policy, even for an externally supplied bridge."""
    parts = (
        entry,
        [(t.role, t.name, t.optional) for t in tensors],
        [(a.name, a.dtype) for a in attributes],
        repeatable,
    )
    if mapping:
        parts += (asdict(mapping),)
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


def _registration(declaration, *, model=False, wires=()):
    native = declaration.native
    name = declaration.operator.torch_name.split("::")[1]
    entry = native.build.host_entry or "aclnn" + native.build.op_type
    if not all(re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", value) for value in (name, entry)):
        raise ValueError("Invalid generated Stable ABI symbol")
    inputs = [t for t in native.tensors if t.role == "input"]
    outputs = [t for t in native.tensors if t.role == "output"]
    macro = "FI_STABLE_MODEL" if model else "FI_STABLE_GENERATED"
    schema = None
    mapping = getattr(declaration, "mapping", None)
    writable = len(mapping.writable_outputs) if mapping else 0
    metadata = ""
    if mapping:
        metadata = f"    static constexpr size_t writable = {writable};\n"
        segments = mapping.segments
        if segments:
            names = [t.name for t in inputs]
            tensor, axis = segments.extent
            boundary = names.index(segments.boundaries)
            offset = names.index(segments.offsets) if segments.offsets else -1
            metadata += (
                "    static constexpr SegmentLayout segments{"
                f"{boundary}, {names.index(tensor)}, {axis}, {offset}, {segments.alignment}, "
                f"{json.dumps(segments.boundaries)}, {json.dumps(segments.offsets or '')}"
                "};\n"
            )
    if not model:
        args = ["int plan"] + ["Tensor? input" + str(i) for i in range(len(inputs))]
        for i in range(writable):
            alias = chr(97 + len(outputs) - writable + i)
            args.append(f"Tensor({alias}!)? write{i}")
        returns = []
        for i in range(len(outputs) - writable):
            alias = f"Tensor({chr(97 + i)}!)?"
            args.append(f"{alias} out{i}")
            returns.append(alias)
        result = returns[0] if len(returns) == 1 else "(" + ", ".join(returns) + ")"
        schema = f"{name}({', '.join(args)}) -> {result}"
    attrs = "".join(
        ", " + ("const aclIntArray*" if a.dtype == "int_array" else _ATTRIBUTE_TYPES[a.dtype])
        for a in native.attributes
    )
    accepted = ", ".join(json.dumps(w) for w in sorted(wires))
    repeatable = "true" if getattr(declaration, "repeatable_executor", False) else "false"
    return (
        name,
        (
            f'struct Op_{name} : Generated<Op_{name}, {len(inputs)}, {len(outputs)}{attrs}> {{\n'
            f'    static constexpr const char* entry = "{entry}";\n'
            f'    static constexpr const char* wires[] = {{{accepted}}};\n'
            f"    static constexpr bool repeatable = {repeatable};\n{metadata}"
            f'}};\n{macro}({name})\n'
        ),
        schema,
    )


def render(declarations):
    """Emit one native binding per wire-compatible set of target variants."""
    # Targets may differ in optionality while exposing identical C parameters.
    # Keep every verified recipe fingerprint, and still reject any change to
    # the positional ABI, mapping, repeatability or registration rules.
    variants = {}
    for declaration in declarations:
        kind = binding_kind(declaration)
        model = kind is None and model_binding(declaration)
        if kind != "generated" and not model:
            continue
        # The model launcher always queries workspace with the current views.
        repeatable = getattr(declaration, "repeatable_executor", False)
        if model and repeatable:
            raise ValueError("Model bindings cannot reuse ACLNN executors: " + declaration.op)
        native = declaration.native
        mapping = getattr(declaration, "mapping", None)
        entry = native.build.host_entry or "aclnn" + native.build.op_type
        name, body, schema = _registration(declaration, model=model)
        signature = (
            declaration.op,
            body,
            schema,
            mapping,
            tuple((t.role, t.name) for t in native.tensors),
            tuple((a.name, a.dtype) for a in native.attributes),
        )
        previous, wires, _, _ = variants.setdefault(name, (signature, set(), declaration, model))
        if previous != signature:
            raise ValueError("Conflicting Stable ABI variants for " + name)
        wires.add(wire_id(entry, native.tensors, native.attributes, mapping, repeatable=repeatable))
    registrations = {
        name: _registration(declaration, model=model, wires=wires)
        for name, (_, wires, declaration, model) in variants.items()
    }
    names = sorted(registrations)
    boxed = [name for name in names if registrations[name][2] is not None]
    lines = [
        "// Generated from Ascend C declarations by flashinfer.aclnn.build. Do not edit.",
        "// clang-format off",
        "namespace {",
        "using namespace fi_stable;",
        *(registrations[name][1] for name in names),
        "}  // namespace",
        "STABLE_TORCH_LIBRARY_FRAGMENT(flashinfer_stable, m) {",
        *(f'    m.def("{registrations[name][2]}");' for name in boxed),
        "}",
        "STABLE_TORCH_LIBRARY_IMPL(flashinfer_stable, PrivateUse1, m) {",
        *(f'    m.impl("{name}", &Op_{name}::run);' for name in boxed),
        "}",
        "// clang-format on",
    ]
    return "\n".join(lines) + "\n"
