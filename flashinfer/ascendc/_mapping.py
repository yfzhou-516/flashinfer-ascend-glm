"""Project public tensor slots and live segment metadata onto a native ACLNN ABI."""

from dataclasses import dataclass, replace

from flashinfer.runtime import SchemaError
from flashinfer.operators.definition import SegmentBinding


def _validate_segments(segments, inputs, attributes):
    source, axis = segments.extent
    if source not in inputs or type(axis) is not int or not 0 <= axis < len(inputs[source].shape):
        raise SchemaError("segment extent must name a native input axis")
    if inputs[source].optional or type(segments.alignment) is not int or segments.alignment < 1:
        raise SchemaError("segment extent must be present and alignment must be positive")
    if segments.boundaries not in inputs or segments.boundaries == segments.offsets:
        raise SchemaError("segment metadata requires distinct boundaries and offsets")
    for name in (segments.boundaries, segments.offsets):
        if name is not None and (
            name not in inputs
            or inputs[name].dtype != "int64"
            or len(inputs[name].shape) != 1
            or inputs[name].tensor_list
            or inputs[name].shape_alternatives
        ):
            raise SchemaError("segment metadata requires rank-one int64 inputs")
    arrays = [a for a in attributes.values() if a.dtype == "int_array"]
    if len(arrays) != 1 or arrays[0].default != (0,) or arrays[0].optional:
        raise SchemaError("segment host array requires exactly one int_array with a (0,) default")


@dataclass(frozen=True)
class NativeMapping:
    """Describe the differences between public arguments and the native tensor order.

    Writable arguments follow the ordinary inputs in the public schema and follow
    the returned outputs in the native ABI. A placeholder replaces an absent
    writable argument or an empty public output with a private one-element slot.
    """

    segments: SegmentBinding | None = None
    placeholders: tuple[str, ...] = ()
    writable_outputs: tuple[str, ...] = ()
    presence: tuple[tuple[str, str], ...] = ()

    def validate(self, binding, operator):
        inputs = {t.name: t for t in binding.tensors if t.role == "input"}
        outputs = {t.name: t for t in binding.tensors if t.role == "output"}
        public = {name: kind for kind, name, *_ in operator.arguments if kind.startswith("Tensor")}
        if tuple(public) != (*inputs, *self.writable_outputs) or tuple(outputs) != (
            *operator.output_names,
            *self.writable_outputs,
        ):
            raise SchemaError("mapped public and native tensor names or order differ")
        if tuple(t.name for t in binding.tensors) != (*inputs, *outputs):
            raise SchemaError("mapped native inputs must precede outputs")
        if len(set(self.placeholders)) != len(self.placeholders):
            raise SchemaError("duplicate placeholder output")
        for name in self.placeholders:
            if name not in outputs or (1,) not in (outputs[name].shape, *outputs[name].shape_alternatives):
                raise SchemaError("placeholder must name a native output accepting shape (1,)")
        for name in self.writable_outputs:
            if public[name].endswith("?") and name not in self.placeholders:
                raise SchemaError("optional writable arguments require a private placeholder")
        attrs = {a.name: a for a in binding.attributes}
        if len(dict(self.presence)) != len(self.presence):
            raise SchemaError("duplicate presence attribute")
        for name, tensor in self.presence:
            if name not in attrs or attrs[name].dtype != "bool" or tensor not in public:
                raise SchemaError("presence requires a boolean attribute and a public tensor argument")
        if self.segments is not None:
            if not isinstance(self.segments, SegmentBinding):
                raise SchemaError("invalid segment metadata declaration")
            _validate_segments(self.segments, inputs, attrs)
        elif any(a.dtype == "int_array" for a in binding.attributes):
            raise SchemaError("unmapped native int_array attribute")

    def private_output(self, name, shape, dtype):
        if name not in self.placeholders:
            return False
        return dtype == "none" if name in self.writable_outputs else shape == (0,)

    def public_names(self, recipe):
        names = recipe.tensor_parameter_names
        inputs = sum(p.role == "input" for p in recipe.tensor_parameters)
        return names[:inputs] + self.writable_outputs + names[inputs : len(names) - len(self.writable_outputs)]

    def project(self, recipe, request):
        """Reorder metadata, including physical formats and contiguity, without reading device memory."""
        names = self.public_names(recipe)
        count = len(names)
        if len(request.shapes) != count or len(request.dtypes) != count:
            raise SchemaError("incomplete public tensor signature for native mapping")
        # Signatures built without NPU operands may only have output layouts.
        physical = ("",) * (count - len(request.physical_layouts)) + request.physical_layouts
        facts = dict(request.specializations)
        contiguous = facts.get("tensor_contiguity", "1" * count)
        if len(contiguous) != count:
            raise SchemaError("invalid public tensor contiguity signature")
        projected = []
        for param in recipe.tensor_parameters:
            i = names.index(param.name)
            shape, dtype = request.shapes[i], request.dtypes[i]
            if self.private_output(param.name, shape, dtype):
                projected.append(((1,), param.dtype if dtype == "none" else dtype, "ND", "1"))
            else:
                projected.append((shape, dtype, physical[i], contiguous[i]))
        shapes, dtypes, layouts, flags = zip(*projected)
        if "tensor_contiguity" in facts:
            facts["tensor_contiguity"] = "".join(flags)
        return replace(
            request, shapes=shapes, dtypes=dtypes, physical_layouts=layouts, specializations=tuple(facts.items())
        )

    def _attributes(self, recipe, attributes, present, boundaries=(0,)):
        derived = {name: present(source) for name, source in self.presence}
        if self.segments is not None:
            # The native declaration has exactly one Host array. Its name
            # need not leak into the backend-independent public contract.
            key = next(a.name for a in recipe.attributes if a.dtype == "int_array")
            derived[key] = boundaries
        return {p.name: derived[p.name] if p.name in derived else attributes[p.name] for p in recipe.attributes}

    def attributes(self, recipe, invocation):
        names = self.public_names(recipe)
        return self._attributes(
            recipe, invocation.attributes, lambda name: invocation.inputs[names.index(name)] is not None
        )

    def admission(self, recipe, request):
        from ._runtime import native_admission

        try:
            projected = self.project(recipe, request)
            reasons = native_admission(recipe, projected)
            if reasons:
                return reasons
            names = self.public_names(recipe)
            attrs = {
                key.removeprefix("attribute."): value
                for key, value in request.specializations
                if key.startswith("attribute.")
            }
            values = self._attributes(recipe, attrs, lambda name: request.dtypes[names.index(name)] != "none")
            for p in recipe.attributes:
                value = values[p.name]
                if p.dtype == "bool" and value in ("True", "False"):
                    values[p.name] = value == "True"
                elif p.dtype in ("float32", "float64"):
                    values[p.name] = float(value)
                elif p.dtype.startswith(("int", "uint")) and p.dtype != "int_array":
                    values[p.name] = int(value)
            recipe.validate_attributes(values)
        except (KeyError, ValueError, TypeError) as error:
            return (str(error),)
        return ()

    def make_runner(self, module, spec, recipe):
        from flashinfer.jit.tensor_adapter import package_tensor_runner

        return MappedRunner(package_tensor_runner(module, recipe, spec=spec), self)


@dataclass(frozen=True)
class MappedRunner:
    """Apply the same declared slot mapping on the ordinary backend path."""

    native: object
    mapping: NativeMapping

    def __call__(self, *args, **attributes):
        recipe = self.native.recipe
        mapping = self.mapping
        tensors = dict(zip(mapping.public_names(recipe), args, strict=True))
        if any(tensors[name] is not None for name in mapping.writable_outputs):
            # The public signature treats these as inputs. Apply native output
            # disjointness to them on every call, including warm package hits.
            from flashinfer.jit.tensor_adapter import _reject_output_overlap

            _reject_output_overlap(
                recipe.tensor_parameters, tuple(tensors[name] for name in recipe.tensor_parameter_names)
            )
        boundaries = mapping.segments(tensors) if mapping.segments else (0,)
        attrs = mapping._attributes(recipe, attributes, lambda name: tensors[name] is not None, boundaries)
        for name in mapping.placeholders:
            target = tensors[name]
            if target is None or (name not in mapping.writable_outputs and target.shape == (0,)):
                import torch

                param = recipe.tensor_parameters[recipe.tensor_parameter_names.index(name)]
                tensors[name] = args[0].new_empty((1,), dtype=getattr(torch, param.dtype))
        return self.native(*(tensors[name] for name in recipe.tensor_parameter_names), **attrs)
