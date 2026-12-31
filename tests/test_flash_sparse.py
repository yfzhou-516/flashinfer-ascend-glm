"""GLM 5.3 Flash NoPE operator tests, independent of model and request state."""
import torch

from flashinfer import common, glm_a5, v5_3_flash, v5_4


def test_scenario_exports():
    for namespace in (v5_3_flash, glm_a5, v5_3_flash.training, glm_a5.training):
        assert not hasattr(namespace, "sparse_attention")
        assert not hasattr(namespace, "packed_sparse_attention")
    for name in ("sparse_flash_mla_csa", "sparse_flash_mla_grad", "mixed_quant_sparse_flash_mla"):
        assert callable(getattr(v5_4, name))
    assert common.gemm is glm_a5.gemm
    assert common.grouped_matmul is glm_a5.grouped_matmul
    assert v5_4.qli_prolog is glm_a5.qli_prolog


def test_flash_c8_native_binding(monkeypatch):
    name = "npu_kv_quant_sparse_flash_attention_vllm"
    assert name in v5_3_flash.__all__
    assert glm_a5._VENDOR[name] == "_C_ascend"
    # Isolate the lazy binding cache from the temporary extension.
    monkeypatch.setattr(glm_a5, name, None, raising=False)
    monkeypatch.delattr(glm_a5, name)
    native = object()
    monkeypatch.setattr(torch.ops._C_ascend, name, native, raising=False)
    assert getattr(v5_3_flash, name) is native
    assert getattr(glm_a5, name) is native
