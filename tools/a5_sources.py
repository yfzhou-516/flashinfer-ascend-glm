"""Verify per-scenario sources and prepare a new build tree at the upstream revision."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ("common", "v5_3_flash", "v5_4")
NATIVE_TREES = {"ascendc", "catlass_dsl", "operators", "tests", "python", "bindings"}


def source_path(base, relative):
    """Accept canonical repository-relative file names only."""
    path = Path(relative)
    if (path.anchor or ".." in path.parts or path.as_posix() != relative
            or "\\" in relative or ":" in relative or ".git" in relative.lower().split("/")):
        raise ValueError(f"unsafe source path {relative}")
    target = base / path
    if target.is_symlink() or not target.resolve().is_relative_to(base.resolve()):
        raise ValueError(f"unsafe source path {target}")
    return target


def verify(root=ROOT):
    """Check every copy, then merge matching upstream paths for --prepare."""
    providers = {}
    for scenario in SCENARIOS:
        for base in sorted((root / scenario).iterdir()):
            if not base.is_dir() or base.name in NATIVE_TREES or base.name.startswith((".", "__")):
                continue
            if base.is_symlink() or not base.resolve().is_relative_to(root.resolve()):
                raise ValueError(f"unsafe operator directory {base}")
            manifest = source_path(base, "sources.json")
            spec = json.loads(manifest.read_text(encoding="utf-8"))
            if "LICENSE" not in spec["files"] or not re.fullmatch("[0-9a-f]{40}", spec["commit"]):
                raise ValueError(f"missing license or invalid commit in {manifest}")
            provider = providers.setdefault(base.name, dict(url=spec["url"], commit=spec["commit"], files={}))
            if (spec["url"], spec["commit"]) != (provider["url"], provider["commit"]):
                raise ValueError(f"inconsistent upstream revision in {manifest}")
            for relative, expected in spec["files"].items():
                path = source_path(base, relative)
                digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                if digest != expected:
                    raise ValueError(f"source changed: {path}")
                previous = provider["files"].setdefault(relative, (path, digest))
                if previous[1] != digest:
                    raise ValueError(f"conflicting upstream files: {previous[0]} and {path}")
            print(base.relative_to(root), spec["commit"], len(spec["files"]), "files verified")
    if not providers:
        raise ValueError("no source manifests found")
    return providers


def materialize(name, spec, destination, local=None):
    """Keep upstream build infrastructure, apply only the reviewed source subset."""
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    subprocess.run(["git", "init", "--quiet", str(destination)], check=True)

    def git(*args):
        subprocess.run(["git", "-C", str(destination), *args], check=True)

    git("fetch", "--depth=1", "--no-tags", str(local.resolve()) if local else spec["url"], spec["commit"])
    git("checkout", "--detach", spec["commit"])
    for relative, (source, _) in spec["files"].items():
        out = source_path(destination, relative)
        if not out.is_file():
            raise ValueError(f"unexpected upstream path {out}")
        shutil.copyfile(source, out)
    print("Prepared", destination, "for the", name, "Ascend950 build.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", choices=["fla", "cann", "nn", "vllm", "math"])
    parser.add_argument("--dest", type=Path, help="new directory for a provider build")
    parser.add_argument("--local", type=Path, help="optional existing provider Git repository")
    args = parser.parse_args()
    if bool(args.dest) != bool(args.prepare) or (args.local and not args.prepare):
        parser.error("specify --prepare and --dest together")
    manifest = verify()
    if args.prepare:
        materialize(args.prepare, manifest[args.prepare], args.dest, args.local)
