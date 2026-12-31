"""Ascend C backend entry; operator implementations are grouped by interface domain."""

from ._catalog import _contracts
from ._runtime import (  # noqa: F401  # Compatibility re-exports.
    _dependency_roots,
    _jit_backend,
    tensor_contract_specialization,
)


def load_contract(kernel_id):
    from ._catalog import load_contract as read

    return read(kernel_id)


def ascendc_descriptors():
    from flashinfer.operators.implementation import implementations
    from ._runtime import bind_kernel
    from . import _catalog
    from flashinfer._resources import source_root, data_root  # noqa: F401  # Compatibility re-exports.

    declared = {d.kernel_id: d for d in implementations(backend="ascendc")}
    if _catalog._DATA == data_root() / "kernels":
        return tuple(d.bind() for d in declared.values())
    # Explicit recipe/manifest clients remain supported alongside directory authoring.
    return tuple(
        declared[kernel_id].bind() if kernel_id in declared else bind_kernel(kernel_id) for kernel_id in _contracts()
    )


__all__ = ["load_contract", "ascendc_descriptors"]

from flashinfer._layout import install_backend as _install_backend

_install_backend(globals())
