"""Explicit build of the Torch/ACLNN host adapter; no build runs on import.

Building reads Torch's version strings and link paths; it never runs an
operator. torch_npu is therefore resolved, not imported, and callers that drive
these functions themselves should set ``TORCH_DEVICE_BACKEND_AUTOLOAD=0``
before importing torch, so a build host needs no driver and no card.

Build and runtime checks share the same version and source identity helpers.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile

EAGER_LIBRARY = "libflashinfer_eager.so"


def python_soabi():
    """Only CPython has the Tensor bindings used by the optional eager module."""
    return sysconfig.get_config_var("SOABI") if sys.implementation.name == "cpython" else None


def _can_build_eager():
    include = sysconfig.get_path("include")
    if not python_soabi() or not include or not (Path(include) / "Python.h").is_file():
        return False
    root = Path(importlib.metadata.distribution("torch").locate_file("torch"))
    return (root / "lib/libtorch_python.so").is_file() and (
        root / "include/torch/csrc/autograd/python_variable.h"
    ).is_file()


def _declaration_root(root):
    from .._resources import PACKAGE_ROOT, data_root, source_root

    # An AOT wheel also carries a partial flashinfer/ tree of recipe inputs
    # under data/build. Discover declarations from the complete Python package.
    if source_root() is None and root == data_root() / "build":
        return PACKAGE_ROOT.parent
    return root


def eager_source_sha256(root, validators_sha256):
    """Fingerprint the optional CPython shim, its model plans and the shared bridge ABI."""
    digest = hashlib.sha256()
    digest.update(b"model_validators.inc\0" + bytes.fromhex(validators_sha256))
    from flashinfer._layout import SCENARIOS

    headers = []
    for owner in SCENARIOS:
        headers.extend(root.glob(owner + "/ascendc/*/op_host/validators.h"))
    for path in sorted(headers):
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
            raise RuntimeError(f"Invalid model validator source: {path}")
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    for name in (
        "csrc/aclnn_torch_adapter/eager.cpp",
        "csrc/aclnn_torch_adapter/model_plan.h",
        "csrc/stable/bridge.h",
    ):
        source = root / name
        if source.is_symlink() or not source.is_file():
            raise RuntimeError(f"Missing or invalid CPython eager source: {name}")
        digest.update(hashlib.sha256(source.read_bytes()).digest())
    return digest.hexdigest()


def torch_npu_root():
    """Locate the installed torch_npu without importing it.

    Importing the package runs its native extension, which loads the whole ACL
    stack and ends at a driver library. Building reads headers and link paths
    off disk, so resolving the module is enough and keeps a build host free of
    the driver. ``find_spec`` stops after the search phase, before any module
    body executes.
    """
    import importlib.util

    spec = importlib.util.find_spec("torch_npu")
    if spec is None or not spec.origin:
        raise RuntimeError("torch_npu is not installed")
    return Path(spec.origin).resolve().parent


def torch_npu_version():
    """Read the installed version from package metadata rather than the module.

    Every comparison against a recorded version has to come from here too, or a
    build and the run that checks it could read the string from two sources.
    """
    return importlib.metadata.version("torch_npu")


def torch_abi():
    if (abi := os.getenv("FLASHINFER_CPU_BUILD_CXX11_ABI")) is not None:
        return dict(torch=importlib.metadata.version("torch"), torch_npu=torch_npu_version(), cxx11_abi=abi == "1")
    return runtime_torch_abi()


def runtime_torch_abi():
    """The CPython shim must match the imported Torch even on a build host."""
    import torch

    return dict(torch=torch.__version__, torch_npu=torch_npu_version(), cxx11_abi=torch.compiled_with_cxx11_abi())


def version_release(version):
    """Leading numeric release of a version string: 1.2.3.post4+local -> (1, 2, 3)."""
    head = re.match(r"\d+(?:\.\d+)*", str(version))
    return tuple(int(part) for part in head.group().split(".")) if head else (str(version),)


def torch_abi_compatible(recorded, current=None):
    """Whether a recorded build identity still describes the running Torch stack.

    Post, dev and local segments name rebuilds and vendor drops of one upstream
    release and leave the linked C++ layout alone, so the release numbers and
    the C++ string ABI flag decide. Another release line stays refused: the host
    ELFs inline Torch accessors, so its object layout is built into them.
    """
    current = torch_abi() if current is None else current
    if not isinstance(recorded, dict) or set(recorded) != set(current):
        return False
    return (
        version_release(recorded["torch"]) == version_release(current["torch"])
        and version_release(recorded["torch_npu"]) == version_release(current["torch_npu"])
        and recorded["cxx11_abi"] == current["cxx11_abi"]
    )


def bundle_adapter(output_dir, *, directory=None):
    """Copy the verified bridge and optional launchers without compiling."""
    from ._native import _verified_eager_payload, verified_adapter, verified_stable_library

    library, manifest = verified_adapter(directory)
    stable = verified_stable_library(manifest.parent)
    record = json.loads(manifest.read_text())
    # A prebuilt wheel can be assembled on a different Python minor version.
    # Preserve verified bytes and the original SOABI for the runtime check.
    eager = _verified_eager_payload(manifest, record, for_runtime=False)
    root = Path(__file__).resolve().parents[2]
    if stable is not None or eager is not None:
        bindings, validators = _bindings(root)
        if stable is not None and record["stable"]["bindings_sha256"] != hashlib.sha256(bindings).hexdigest():
            raise RuntimeError("Prebuilt Stable ABI bindings differ from the current declarations; rebuild the adapter")
        if eager is not None and record["eager"]["validators_sha256"] != hashlib.sha256(validators).hexdigest():
            raise RuntimeError("Prebuilt model validators differ from the current declarations; rebuild the adapter")
    source = root / "csrc/aclnn_torch_adapter/adapter.cpp"
    if not source.is_file():
        source = Path(__file__).resolve().parents[1] / "data/build/csrc/aclnn_torch_adapter/adapter.cpp"
    if record.get("source_sha256") != hashlib.sha256(source.read_bytes()).hexdigest():
        raise RuntimeError("Prebuilt ACLNN Torch adapter source identity mismatch; rebuild the adapter")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for path in (library, stable, eager, manifest):
        if path is None:
            continue
        shutil.copyfile(path, destination / path.name)
    return tuple(destination / path.name for path in (library, manifest))


def _compile(source, library, includes, extra_sources=(), *, cann_root=None, compiler=None, python_extension=False):
    from .._cxx import cxx_standard

    if "FLASHINFER_CPU_BUILD_CXX11_ABI" in os.environ:
        root = Path(importlib.metadata.distribution("torch").locate_file("torch"))
        torch_includes = [root / "include", root / "include/torch/csrc/api/include"]
        torch_libs = [root / "lib"]
    else:
        from torch.utils.cpp_extension import include_paths, library_paths

        torch_includes, torch_libs = include_paths(), library_paths()

    cann = Path(cann_root or os.environ["ASCEND_HOME_PATH"]).resolve(strict=True)
    npu = torch_npu_root()
    compiler = compiler or shutil.which("c++")
    if compiler is None:
        raise RuntimeError("Building the ACLNN Torch adapter requires c++")
    command = [
        compiler,
        "-std=" + cxx_standard(compiler),
        "-O2",
        "-g0",
        "-fPIC",
        "-fvisibility=hidden",
        "-shared",
        "-D_GLIBCXX_USE_CXX11_ABI=" + str(int(torch_abi()["cxx11_abi"])),
        str(source),
        *map(str, extra_sources),
        "-o",
        str(library),
    ]
    for include in [*includes, *torch_includes, npu / "include", cann / "include", sysconfig.get_path("include")]:
        command += ["-I", str(include)]
    for directory in [*torch_libs, npu / "lib", cann / "lib64"]:
        command += ["-L", str(directory)]
    if python_extension:
        command.append("-ltorch_python")
    command += [
        "-ltorch",
        "-ltorch_cpu",
        "-lc10",
        "-ltorch_npu",
        "-lascendcl",
        "-ldl",
        "-Wl,-rpath,$ORIGIN/../../../torch/lib:$ORIGIN/../../../torch_npu/lib",
    ]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    if result.returncode:
        raise RuntimeError("ACLNN adapter compilation failed:\n" + result.stdout)


def build_package_call(source, destination, source_root, *, cann_root=None, compiler=None):
    headers = Path(source_root) / "csrc/aclnn_torch_adapter"
    _compile(source, destination, [headers], [headers / "NPUBridge.cpp"], cann_root=cann_root, compiler=compiler)


def _bindings(root):
    """Discover all targets directly, independent of generated or chip-filtered catalogs."""
    from ..operators.authoring import discover_implementations
    from ..runtime import Backend
    from .codegen import render, render_validators

    discovered = discover_implementations(_declaration_root(root), backends=(Backend.ASCENDC,))
    declarations = tuple(d for _, _, d in discovered)
    return render(declarations).encode("utf-8"), render_validators(declarations).encode("utf-8")


def stable_source_sha256(root, bindings_sha256):
    """Fingerprint the launcher sources and the exact registration table compiled into it."""
    root = root.resolve()
    stable = root / "csrc/stable"
    sources = {
        path for path in stable.rglob("*") if path.suffix in {".cpp", ".h", ".inc"} or path.name == "MANIFEST.sha256"
    }
    sources.discard(stable / "generated.inc")
    # Launcher sources use quoted relative includes for shared operator
    # contracts. Follow these on both the build host and a compiler-free wheel.
    pending = [path for path in sources if path.parent == stable]
    while pending:
        path = pending.pop()
        for name in re.findall(r'^\s*#\s*include\s+"([^"]+)"', path.read_text(), re.MULTILINE):
            header = (path.parent / name).resolve(strict=True)
            if not header.is_relative_to(root / "csrc"):
                raise RuntimeError("Stable ABI include outside csrc: " + name)
            if header not in sources:
                sources.add(header)
                pending.append(header)
    digest = hashlib.sha256()
    digest.update(b"generated.inc\0" + bytes.fromhex(bindings_sha256))
    for path in sorted(sources):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _compile_stable(source, library):
    # Keep the launcher independent of the regular bridge's ATen and torch_npu
    # C++ APIs. Only the vendored Stable ABI headers are on its Torch include path.
    compiler = shutil.which("c++")
    if compiler is None:
        raise RuntimeError("Building the Stable ABI launcher requires c++")
    torch_lib = importlib.metadata.distribution("torch").locate_file("torch/lib")
    cann = Path(os.environ["ASCEND_HOME_PATH"]).resolve(strict=True)
    command = [
        compiler,
        "-std=c++17",
        "-O2",
        "-fPIC",
        "-shared",
        "-fvisibility=hidden",
        "-fno-gnu-unique",
        "-I",
        str(library.parent),
        "-I",
        str(source.parent / "torch_stable_abi"),
        "-I",
        str(cann / "include"),
        str(source),
        "-L",
        str(torch_lib),
        "-L",
        str(cann / "lib64"),
        "-ltorch_cpu",
        "-lnnopbase",
        "-lascendcl",
        "-ldl",
        "-Wl,-rpath,$ORIGIN/../../../torch/lib",
        "-o",
        str(library),
    ]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    if result.returncode:
        raise RuntimeError("Stable ABI launcher compilation failed:\n" + result.stdout)


def build_adapter(output_dir, *, source_root=None):
    abi = torch_abi()
    root = Path(source_root) if source_root else Path(__file__).resolve().parents[2]
    source = root / "csrc/aclnn_torch_adapter/adapter.cpp"
    if not source.is_file():
        root = Path(__file__).resolve().parents[1] / "data/build"
        source = root / "csrc/aclnn_torch_adapter/adapter.cpp"
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".aclnn-build-", dir=destination) as temporary:
        bindings, validators = _bindings(root)
        (Path(temporary) / "generated.inc").write_bytes(bindings)
        bindings_sha256 = hashlib.sha256(bindings).hexdigest()
        library = Path(temporary) / "libflashinfer_aclnn.so"
        _compile(source, library, [source.parent])
        stable = Path(temporary) / "libflashinfer_stable.so"
        _compile_stable(root / "csrc/stable/stable_ops.cpp", stable)
        metadata = dict(
            schema_version=1,
            library=library.name,
            submission="torch_npu_task_queue",
            sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
            torch_version=abi["torch"],
            torch_npu_version=abi["torch_npu"],
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            call_header_sha256=hashlib.sha256((source.parent / "call.h").read_bytes()).hexdigest(),
            stable=dict(
                library=stable.name,
                sha256=hashlib.sha256(stable.read_bytes()).hexdigest(),
                bindings_sha256=bindings_sha256,
                source_sha256=stable_source_sha256(root, bindings_sha256),
            ),
        )
        eager_source = source.with_name("eager.cpp")
        eager = Path(temporary) / EAGER_LIBRARY
        if eager_source.is_file() and _can_build_eager():
            (eager.parent / "model_validators.inc").write_bytes(validators)
            validators_sha256 = hashlib.sha256(validators).hexdigest()
            source_digest = eager_source_sha256(root, validators_sha256)
            _compile(eager_source, eager, [eager.parent, root, source.parent], python_extension=True)
            metadata["eager"] = dict(
                library=eager.name,
                soabi=python_soabi(),
                torch_abi=abi,
                sha256=hashlib.sha256(eager.read_bytes()).hexdigest(),
                validators_sha256=validators_sha256,
                source_sha256=source_digest,
            )
        manifest = Path(temporary) / "manifest.json"
        manifest.write_text(json.dumps(metadata, indent=2) + "\n")
        # Rebuilding must not overwrite an inode mapped by an existing process.
        os.replace(library, destination / library.name)
        os.replace(stable, destination / stable.name)
        if "eager" in metadata:
            os.replace(eager, destination / eager.name)
        os.replace(manifest, destination / manifest.name)
    return tuple(destination / name for name in ("libflashinfer_aclnn.so", "manifest.json"))


if __name__ == "__main__":
    # Set before torch is imported anywhere below; see the module docstring.
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    options = parser.parse_args()
    for path in build_adapter(options.output_dir):
        print(path)
    print(Path(options.output_dir) / "libflashinfer_stable.so")
    if "eager" in json.loads((Path(options.output_dir) / "manifest.json").read_text()):
        print(Path(options.output_dir) / EAGER_LIBRARY)
