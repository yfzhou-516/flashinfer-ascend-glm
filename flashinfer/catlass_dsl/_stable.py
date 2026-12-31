"""Replay the compiler's packet through the verified Torch Stable ABI bridge.

Selection and all operator-specific checks stay in the original runners. Only
the producer of a known layout can request replay, with live storage owners.
"""

from __future__ import annotations

import ctypes
from functools import lru_cache
import struct

from .. import config


@lru_cache(maxsize=1)
def _entries():
    from ..aclnn._native import load_adapter, verified_eager_library
    from ..aclnn.stable import _load
    from ..operators.fastpath import _stable_hits

    loaded = _load()
    if loaded is None:
        return None
    path = verified_eager_library()
    if path is None:
        return None
    bridge = getattr(load_adapter(), "fi_catlass_bridge_v1", None)
    submit = getattr(loaded[0], "fi_catlass_submit", None)
    factory = getattr(ctypes.PyDLL(str(path)), "fi_public_catlass", None)
    if bridge is None or submit is None or factory is None:
        return None
    bridge.argtypes, bridge.restype = [], ctypes.c_void_p
    factory.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.py_object]
    factory.restype = ctypes.py_object
    return factory(bridge(), submit, _stable_hits)


@lru_cache(maxsize=1)
def _runtime():
    # Importing a catalog or the launcher builder must not initialize Torch.
    import torch
    from ..operators.fastpath import _env_values, _make_env_matcher, _sole_implementation
    from ..runtime import current_hardware, get_global_registry

    profiles = {}

    def enabled(op):
        if not torch.is_inference_mode_enabled() or torch.compiler.is_compiling():
            return False
        registry = get_global_registry()
        hardware = current_hardware()
        if hardware.soc_model != "Ascend950":
            return False
        record = profiles.get(op)
        if record is not None:
            owner, revision, matches, admitted = record
            if owner is registry and revision == registry.revision and matches():
                return admitted and not torch.npu.is_current_stream_capturing()
        env = _env_values()
        revision = registry.revision
        admitted = False
        if not (config.fastpath_disabled() or config.stable_disabled() or config.generated_eager_disabled()):
            identity, _ = _sole_implementation(registry, op, hardware)
            admitted = identity is not None and identity[0] == "catlass_dsl" and _entries() is not None
        if len(profiles) >= 64:
            profiles.clear()
        profiles[op] = registry, revision, _make_env_matcher(env), admitted
        return admitted and not torch.npu.is_current_stream_capturing()

    return enabled


def stable_enabled(op):
    return bool(op) and _runtime()(op)


def stable_submitter(op):
    """Provide native multi-stage runners the same single-packet submission."""
    return _entries()[0] if stable_enabled(op) else None


def bind_packet(name, function, payload, tensors, offsets):
    """Bind a verified flat pointer ABI. The caller guards any scalar bytes."""
    return _entries()[1](name, function, payload, tensors, offsets)


def bind_profile(policy, inputs):
    """Build a live guard for a framework-admitted profile, if supported."""
    entries = _entries()
    return entries[4](policy, inputs) if entries is not None and len(entries) > 4 else None


def stable_native(op):
    """Return a checked PyCapsule for same-ABI native extensions."""
    return _entries()[2] if stable_enabled(op) else None


def versioned_buffers_match(op, snapshot, buffers):
    """Return None when the caller must use its original version check."""
    return _entries()[3](snapshot, buffers) if stable_enabled(op) else None


def stable_launch(op, name, function, blocks, payload, tensors):
    submit = stable_submitter(op)
    return submit is not None and submit(name, function, blocks, payload, tuple(tensors))


# Only scalar fields with an unambiguous host encoding may be cached. Other
# ABI layouts still use the verified submitter with a fresh compiler payload.
_FORMAT = {"i1": "?", "i8": "b", "i16": "h", "i32": "i", "i64": "q", "f16": "e", "f32": "f", "f64": "d"}


class Replay:
    def __init__(self, key, pack, values, launch):
        self.key = key
        self.pack = pack
        self.values = values
        self.launch = launch

    def matches(self, key, scalars):
        if self.key != key:
            return False
        if not scalars:
            return not self.values
        try:
            return self.pack(*scalars) == self.values
        except (TypeError, OverflowError, struct.error):
            return False


def bind_replay(launch, payload, tensors, key):
    """Accept only a complete one-to-one mapping from ABI fields to owners.

    Runtime arguments are memrefs or pointers followed by scalar slots. Decline
    unknown packet layouts and custom packers. The native binder checks and
    erases both addresses of every memref before retaining the immutable bytes.
    """
    abi = getattr(getattr(launch._pack, "__self__", None), "abi_packer", None)
    if abi is None:
        abi = getattr(launch._pack, "abi_packer", None)
    if abi is None or len(payload) != abi.host_size or not tensors:
        return None
    offsets = []
    for i, run in enumerate(abi.memref_runs):
        if (
            run.logical_index != i
            or run.packer.size < 16
            or (run.value_indices is not None and run.value_indices[:2] != (0, 1))
        ):
            return None
        offsets.append((run.start, 2))
    formats = []
    values = []
    for i, slot in enumerate(abi.slots, len(abi.memref_runs)):
        if i < len(tensors):
            if slot.logical_index != i or slot.argument.kind.value != "pointer" or slot.end - slot.start != 8:
                return None
            offsets.append((slot.start, 1))
            continue
        fmt = _FORMAT.get(slot.argument.mlir_type)
        if (
            slot.logical_index != i
            or slot.argument.kind.value != "scalar"
            or not fmt
            or struct.calcsize("<" + fmt) != slot.end - slot.start
        ):
            return None
        formats.append(fmt)
        values.append(payload[slot.start : slot.end])
    if len(offsets) != len(tensors) or len(offsets) + len(formats) != abi.logical_count:
        return None
    bind = _entries()[1]
    run = bind(launch._name, launch._executor.function_handle, payload, tuple(tensors), offsets)
    if run is None:
        return None
    return Replay(key, struct.Struct("<" + "".join(formats)).pack, b"".join(values), run)
