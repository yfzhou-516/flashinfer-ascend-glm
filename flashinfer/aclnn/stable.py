"""Bind typed Stable ABI launchers to the verified AOT package, once per process."""

import ctypes
from dataclasses import dataclass, replace
from functools import lru_cache
from threading import RLock

from ._native import adapter_directory, load_adapter, verified_stable_library

_lock = RLock()


@lru_cache(maxsize=1)
def _load():
    import torch

    # A source checkout may provide only a shape-JIT implementation.
    # Always verify a present manifest, including invalid symlinks.
    manifest = adapter_directory() / "manifest.json"
    if not manifest.exists() and not manifest.is_symlink():
        return None
    library = verified_stable_library()
    if library is None:
        return None
    adapter = load_adapter()
    bridge = getattr(adapter, "fi_stable_bridge_v4", None)
    if bridge is None:
        return None
    bridge.argtypes, bridge.restype = [], ctypes.c_void_p
    torch.ops.load_library(str(library))
    return ctypes.CDLL(str(library)), bridge()


@dataclass(frozen=True)
class Admission:
    """Transient results of normal infer/dispatch. Never captured by a hot call."""

    plan: object
    values: list
    request: object
    invocation: object


def generated_stats():
    """Successful generated direct entries and executor replays on this host thread."""
    loaded = _load()
    read = getattr(loaded[0], "fi_generated_stats", None) if loaded else None
    if read is None:
        return 0, 0
    read.argtypes, read.restype = [ctypes.POINTER(ctypes.c_uint64)] * 2, None
    direct, reused = ctypes.c_uint64(), ctypes.c_uint64()
    read(ctypes.byref(direct), ctypes.byref(reused))
    return direct.value, reused.value


def _register(library, bridge, name, module):
    """Bind the verified vendor functions once for this ABI and operator."""
    entry = module.recipe.host_entry
    register = getattr(library, "fi_bind_" + name, None)
    if register is None:
        return False
    register.argtypes, register.restype = [ctypes.c_void_p] * 3, ctypes.c_int
    if register(bridge, getattr(module.api, entry + "GetWorkspaceSize"), getattr(module.api, entry)):
        raise RuntimeError("Cannot replace the verified Stable ABI binding for " + name)
    return True


def bind(descriptor, torch, guard, fallback, hits, admission):
    """Admit one declaration-generated binding against the verified package."""
    from flashinfer.jit.runtime import AotKernelRunner
    from flashinfer.operators.catalog import definition

    runner = descriptor.runner
    if not isinstance(runner, AotKernelRunner) or not runner.stable_generated:
        return None
    with _lock:
        loaded = _load()
        if loaded is None:
            return None
        # resolve() verifies the frozen spec, package, vendor identity and ABI.
        # The runner and the process-scoped vendor registry retain the CDLL.
        module = runner.resolve_aot_module()
        if module is None or module.recipe.kernel_id != descriptor.kernel_id:
            return None
        from flashinfer.ascendc._mapping import MappedRunner
        from flashinfer.jit.tensor_adapter import TorchOpPackageRunner
        from ._generated import generated_factory

        resolved = runner.resolve()
        zero_outputs = placeholders = ()
        live = None
        mapping = runner.mapping
        if mapping:
            if type(resolved) is not MappedRunner or resolved.mapping != mapping:
                return None
            resolved = resolved.native
        elif type(resolved) is not TorchOpPackageRunner:
            # Only an explicit metadata-only plan may bypass a custom runner.
            adapter = resolved
            adapt = getattr(adapter, "native_plan", None)
            resolved = getattr(resolved, "native", None)
            if not callable(adapt) or type(resolved) is not TorchOpPackageRunner or resolved.module is not module:
                return None
            plan = adapt(admission.invocation)
            if plan is None:
                # Some runners need per-call views or caller-owned side outputs.
                # Keep their preparation before the boxed Stable submission.
                if (
                    not callable(getattr(adapter, "native_arguments", None))
                    or not callable(getattr(adapter, "project", None))
                    or not isinstance(getattr(adapter, "input_names", None), tuple)
                ):
                    return None
                live = adapter
            else:
                if len(plan) == 3:
                    attributes, zero_outputs, placeholders = plan
                else:
                    attributes, zero_outputs = plan
                admission = replace(admission, invocation=replace(admission.invocation, attributes=attributes))
        if type(resolved) is not TorchOpPackageRunner or resolved.module is not module:
            return None
        name = definition(descriptor.op).torch_name.split("::")[1]
        library, bridge = loaded
        if not hasattr(library, "fi_plan_v4_" + name) or not _register(library, bridge, name, module):
            return None
        operation = getattr(torch.ops.flashinfer_stable, name).default
        operation = getattr(operation, "_op", operation)
        factory = generated_factory(
            library,
            name,
            module.recipe,
            descriptor.workspace.constant_bytes,
            admission,
            zero_outputs,
            mapping,
            placeholders,
            live,
            repeatable=runner.repeatable_executor,
        )
        return factory(operation, torch, guard, fallback, hits) if factory else None


def model_hits():
    """Number of specialized public model submissions on this host thread."""
    from .model import _extension

    library = _extension()
    return library.fi_model_hits() if library is not None else 0
