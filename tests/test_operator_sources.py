"""Exercise merging and validation of operator-local upstream manifests."""
import hashlib
import json

import pytest

from tools.a5_sources import SCENARIOS, source_path, verify


def _write(base, file, *, license_text="same", commit="a" * 40):
    base.mkdir(parents=True, exist_ok=True)
    files = {"LICENSE": license_text, file: "int kernel();\n"}
    for name, content in files.items():
        (base / name).write_text(content, encoding="utf-8")
    spec = {
        "url": "https://example.org/ops.git",
        "commit": commit,
        "files": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in files.items()},
    }
    (base / "sources.json").write_text(json.dumps(spec), encoding="utf-8")


@pytest.fixture
def sources(tmp_path):
    for scenario in SCENARIOS:
        (tmp_path / scenario).mkdir()
    _write(tmp_path / "common/cann", "common.cpp")
    _write(tmp_path / "v5_3_flash/cann", "flash.cpp")
    return tmp_path


def test_merge_and_check_duplicate_licenses(sources):
    files = verify(sources)["cann"]["files"]
    assert set(files) == {"LICENSE", "common.cpp", "flash.cpp"}
    assert files["flash.cpp"][0] == sources / "v5_3_flash/cann/flash.cpp"
    (sources / "v5_3_flash/cann/LICENSE").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="source changed"):
        verify(sources)


def test_inconsistent_manifests(sources):
    base = sources / "v5_3_flash/cann"
    _write(base, "flash.cpp", commit="b" * 40)
    with pytest.raises(ValueError, match="inconsistent upstream"):
        verify(sources)
    _write(base, "flash.cpp", license_text="different")
    with pytest.raises(ValueError, match="conflicting upstream"):
        verify(sources)
    (base / "sources.json").unlink()
    with pytest.raises(FileNotFoundError):
        verify(sources)


@pytest.mark.parametrize("name", ["../outside", "/absolute", "C:/outside", ".git/config", "a\\b"])
def test_reject_unsafe_names(tmp_path, name):
    with pytest.raises(ValueError, match="unsafe source path"):
        source_path(tmp_path, name)
