"""Physical GLM operator trees, independent of public Python and dispatcher names."""
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

from ._resources import PACKAGE_ROOT, source_root

SCENARIOS = ("common", "v5_4")
PYTHON_PACKAGES = {
    "glm_a5": "common/bindings",
    "common": "common/python",
    "v5_3_flash": "v5_3_flash/python",
    "v5_4": "v5_4/python",
}
SHARED = frozenset()


def scenario(name):
    return "common" if name in SHARED else "v5_4"


def build_root():
    return source_root() or PACKAGE_ROOT / "data/build"


def install_scenarios(namespace):
    """Load each scenario once under its public flashinfer name, including relative imports."""
    for name, folder in PYTHON_PACKAGES.items():
        fullname = f"flashinfer.{name}"
        if fullname not in sys.modules:
            spec = spec_from_file_location(fullname, build_root() / folder / "__init__.py")
            module = module_from_spec(spec)
            sys.modules[fullname] = module
            try:
                spec.loader.exec_module(module)
            except BaseException:
                sys.modules.pop(fullname, None)
                raise
        namespace[name] = sys.modules[fullname]
    return tuple(PYTHON_PACKAGES)


def install_backend(namespace):
    """Expose the catalog's stable backend import paths without duplicate source trees."""
    parent = namespace["__name__"]
    backend = parent.rsplit(".", 1)[-1]
    for name, paths in (
        ("models", []),
        ("glm_v5", [str(build_root() / owner / backend) for owner in SCENARIOS]),
    ):
        fullname = parent + "." + name
        spec = ModuleSpec(fullname, loader=None, is_package=True)
        spec.submodule_search_locations = paths
        module = sys.modules.setdefault(fullname, module_from_spec(spec))
        namespace[name] = module
        namespace, parent = vars(module), fullname


def directory(root, backend, op):
    if op.model == "glm_v5":
        return root / scenario(op.name) / backend / op.name
    return root / "flashinfer" / backend / op.relative_directory


def native_dir(op):
    if op.model == "glm_v5":
        return f"{scenario(op.name)}/ascendc/{op.name}"
    raise ValueError(f"unmapped Ascend C operator {op.op}")


def resource_id(path, package):
    """Keep the same package-relative resource IDs in a checkout and a wheel."""
    if path.is_relative_to(package):
        return path.relative_to(package).as_posix()
    relative = path.relative_to(package.parent)
    if relative.parts[0] not in SCENARIOS:
        raise ValueError(f"unexpected operator resource {path}")
    return "data/build/" + relative.as_posix()


def runtime_file(package, relative):
    """Return the file and its allowed base for catalog digest verification."""
    parts = Path(relative).parts
    if parts[:2] == ("data", "build") and len(parts) >= 4 and parts[2] in SCENARIOS:
        base = build_root() / parts[2]
        return base.joinpath(*parts[3:]), base
    return package / relative, package
