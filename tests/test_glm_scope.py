"""Keep the public surface, providers and documentation aligned."""
from pathlib import Path

import flashinfer
from flashinfer.operators.catalog import entries, models
from flashinfer.operators.implementation import implementation_entries


def test_only_glm_operators_are_installed():
    assert set(models()) == {"glm_v5"}
    declared = {record["op"] for record in entries()}
    documented = {
        f"{path.parent.name}.{path.stem}"
        for path in (Path(__file__).parents[1] / "docs/operators/models").glob("*/*.md")
    }
    assert len(declared) == 12
    assert {record["op"] for record in implementation_entries()} == declared == documented
    assert not hasattr(flashinfer, "glm")
    assert len(implementation_entries()) == 12
    assert all(r["kernel_id"].endswith("/Ascend950") for r in implementation_entries())
    for record in entries():
        namespace = getattr(flashinfer, record["model"])
        assert callable(getattr(namespace, record["name"]))
        assert not hasattr(flashinfer, record["name"])


def test_scenario_sources_and_compatibility_exports():
    from importlib import import_module

    from flashinfer._layout import SHARED, scenario

    root = Path(__file__).resolve().parents[1]
    operators = {r["name"]: r for r in entries() if r["model"] == "glm_v5"}
    assert len(operators) == 12
    assert "mixed_qsfa_gather" in operators
    for namespace in (flashinfer.glm_v5, flashinfer.common, flashinfer.v5_4):
        assert not any(name.startswith("hisparse_") for name in namespace.__all__)
    assert not SHARED
    for name, record in operators.items():
        owner = scenario(name)
        expected = root / owner / "operators" / name / "operator.py"
        assert Path(import_module(record["module"]).__file__).resolve() == expected
        assert getattr(getattr(flashinfer, owner), name) is getattr(flashinfer.glm_v5, name)
    for record in implementation_entries():
        model, name = record["op"].split(".", 1)
        if model != "glm_v5":
            continue
        expected = root / scenario(name) / record["backend"] / name / "implementation.py"
        assert Path(import_module(record["module"]).__file__).resolve() == expected


def test_v5_4_compatibility_exports_and_jit_sources():
    import hashlib
    from importlib import import_module

    from flashinfer._layout import build_root, scenario

    root = build_root()
    for name, kernel in (
        ("lightning_indexer", "kernels.py"),
        ("quant_lightning_indexer", "kernels/fused_score_topk.py"),
        ("sparse_flash_attention", "kernels.py"),
        ("sparse_flash_attention_grad", "kernels/sfag.py"),
    ):
        assert scenario(name) == "v5_4"
        original = getattr(flashinfer.glm_v5, name)
        for namespace in (flashinfer.v5_4, flashinfer.common, flashinfer.glm_v5):
            assert name in namespace.__all__
            assert getattr(namespace, name) is original
        for tree in ("operators", "catlass_dsl"):
            assert not (root / "common" / tree / name).exists()
        module = import_module(f"flashinfer.catlass_dsl.models.glm_v5.{name}.implementation")
        source = module.IMPLEMENTATION.bind().source
        path = f"v5_4/catlass_dsl/{name}/{kernel}"
        assert source.locator == f"data/build/{path}"
        assert source.digest == hashlib.sha256((root / path).read_bytes()).hexdigest()


def test_dsl_only_catalog():
    from flashinfer.operators.implementation import implementations

    assert not tuple(implementations(backend="ascendc"))
    assert all(record["backend"] == "catlass_dsl" for record in implementation_entries())


def test_removed_moe_exports():
    removed = {
        "mixed_quant_group_matmul_activation_quant_down", "mega_moe", "get_symm_buffer_for_mega_moe",
        "megamoe_train_forward_no_moonep_dsl", "mega_moe_backward", "prepare_grouped",
    }
    for package in (flashinfer.common, flashinfer.glm_a5, flashinfer.glm_v5, flashinfer.v5_4):
        assert removed.isdisjoint(package.__all__)
        assert all(not hasattr(package, name) for name in removed)
    for name in ("npu_moe_distribute_dispatch_v2", "npu_moe_distribute_combine_v2"):
        assert flashinfer.glm_a5._VENDOR[name] == "torch_npu"


def test_a5_packages_and_targets():
    from importlib import import_module
    import pytest

    from flashinfer._layout import PYTHON_PACKAGES, build_root
    from flashinfer._wheel import canonical_target

    for name, relative in PYTHON_PACKAGES.items():
        package = import_module("flashinfer." + name)
        assert Path(package.__file__).resolve() == build_root() / relative / "__init__.py"
    assert not hasattr(flashinfer, "attention")
    assert canonical_target("Ascend950") == "a5"
    for target in ("a2", "a3", "Ascend910B", "Ascend910C"):
        with pytest.raises(ValueError):
            canonical_target(target)
    assert flashinfer.glm_a5.training.kda is flashinfer.v5_3_flash.training.kda
    assert flashinfer.glm_a5.training.gemm is flashinfer.common.training.gemm
    fn = flashinfer.v5_3_flash.mxfp4_grouped_swiglu
    assert fn.__module__ == "flashinfer.v5_3_flash.moe"
    assert fn is flashinfer.glm_a5.mxfp4_grouped_swiglu is flashinfer.common.mxfp4_grouped_swiglu


def test_removed_expert_wrappers_are_not_exported():
    from importlib.util import find_spec

    assert not hasattr(flashinfer, "v5_3")
    assert find_spec("flashinfer.v5_4.moe") is None
    for package in (flashinfer.common, flashinfer.glm_a5, flashinfer.v5_4):
        for name in ("block_fp8_experts", "mxfp8_experts"):
            assert name not in package.__all__
            assert not hasattr(package, name)


def test_ascendc_toolchain_fingerprint(tmp_path):
    from flashinfer.jit.ascendc import _cann_identity

    config = tmp_path / "lib64/cmake/asc-config.cmake"
    config.parent.mkdir(parents=True)
    config.write_text("config")
    compiler = tmp_path / "share/info/bisheng-compiler/version.info"
    compiler.parent.mkdir(parents=True)
    compiler.write_text("1")
    first = _cann_identity(tmp_path)
    optional = tmp_path / "share/info/test-ops/version.info"
    optional.parent.mkdir()
    optional.write_text("optional")
    assert first == _cann_identity(tmp_path)
    compiler.write_text("2")
    assert first != _cann_identity(tmp_path)
