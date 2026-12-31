"""GLM operators for Ascend NPU."""
from .version import __version__
from .jit import build_cache_key, toolchain_fingerprint
from .runtime import (
    Backend,
    CapabilitySpec,
    CompileMode,
    DispatchDecision,
    DispatchError,
    HardwareSignature,
    InputSignature,
    KernelDescriptor,
    KernelRegistry,
    Plan,
    build_signature,
    clear_dispatch_cache,
    current_hardware,
    dispatch,
    explain_dispatch,
    get_global_registry,
    register_custom_kernel,
    register_external_kernel,
)

__all__ = [
    "__version__",
    # runtime 契约
    "Backend",
    "CapabilitySpec",
    "CompileMode",
    "DispatchDecision",
    "DispatchError",
    "HardwareSignature",
    "InputSignature",
    "KernelDescriptor",
    "KernelRegistry",
    "Plan",
    # 调度与注册
    "build_signature",
    "clear_dispatch_cache",
    "current_hardware",
    "dispatch",
    "explain_dispatch",
    "get_global_registry",
    "register_custom_kernel",
    "register_external_kernel",
    # JIT
    "build_cache_key",
    "toolchain_fingerprint",
]


from .operators.catalog import install_exports as _install_operator_exports
from .models import install as _install_model_namespaces
from .jit.vendors import publish_bundled_vendors as _publish_bundled_vendors

_install_operator_exports(globals())
# Model-owned operators land in flashinfer.<model>, not in the flat namespace.
__all__ += list(_install_model_namespaces(globals()))

# Importing this package does not initialise the NPU device, so the bundled
# vendors are still in place when ASCEND_CUSTOM_OPP_PATH is read.
_publish_bundled_vendors()

from ._layout import install_scenarios as _install_scenarios

__all__ += list(_install_scenarios(globals()))
