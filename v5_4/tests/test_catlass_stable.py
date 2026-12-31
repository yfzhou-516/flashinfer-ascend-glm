"""Check every A5 GLM frontend with fresh storage and a live Stable policy."""

import pytest

import flashinfer
from flashinfer.operators import fastpath
from flashinfer.operators.catalog import cases_module
from tests.operator_fixtures import check_public_case

from .test_sparse_flash_mla_csa import check_variable_tnd

pytestmark = [pytest.mark.real_compile, pytest.mark.requires_soc("Ascend950")]


@pytest.mark.parametrize(
    "name,index,launches",
    [
        ("quant_sparse_flash_attention", 0, 1),
        ("mixed_quant_sparse_flash_mla", 0, 1),
        ("sparse_flash_attention", 0, 3),
        ("lightning_indexer", 6, 2),
        ("mixed_qsfa_gather", 0, 1),
        ("sparse_flash_attention_grad", 0, 14),
        ("sparse_flash_mla_grad", 0, 1),
    ],
)
def test_public_stable_launches(catlass_stable, monkeypatch, catlass_replays, name, index, launches):
    torch, torch_npu = catlass_stable
    op = "glm_v5." + name
    cases = cases_module(op)
    case = cases.CASE_PARAMETERS[index]
    sample = cases.sample(*catlass_stable, **case)
    args, kwargs, _ = sample
    warm = [torch_npu.npu_format_cast(-args[0], torch_npu.get_npu_format(args[0])), *args[1:]]
    if name == "mixed_qsfa_gather":
        warm[3] = args[3].clone()  # Keep the untouched hot cache for the second call.
    with torch.inference_mode():
        before = fastpath.stable_hits()
        getattr(flashinfer.glm_v5, name)(*warm, **kwargs)
        assert fastpath.stable_hits() == before + launches
        catlass_replays.clear()
        check_public_case(catlass_stable, op, case, sample=sample)
        assert fastpath.stable_hits() == before + 2 * launches
        if name == "mixed_qsfa_gather":
            # This runner submits its own packed packet with a mapped host pointer.
            rows = args[3].view(-1, args[3].shape[-1]).cpu()
            assert torch.equal(rows[args[5].cpu().long()], kwargs["host_kv"][args[4].cpu().long()])
        else:
            assert catlass_replays == [op] * launches
        monkeypatch.setenv("FLASHINFER_NPU_DISABLE_STABLE", "1")
        check_public_case(catlass_stable, op, case, sample=sample)
        assert fastpath.stable_hits() == before + 2 * launches


def test_csa_variable_tnd_replay(catlass_stable, catlass_replays):
    torch, _ = catlass_stable

    def call(*args, **kwargs):
        csa = flashinfer.glm_v5.sparse_flash_mla_csa
        before = fastpath.stable_hits()
        csa(-args[0], *args[1:], **kwargs)
        catlass_replays.clear()
        result = csa(*args, **kwargs)
        assert fastpath.stable_hits() == before + 2
        assert catlass_replays == ["glm_v5.sparse_flash_mla_csa"]
        return result

    with torch.inference_mode():
        check_variable_tnd(call, with_sinks=False, short_cmp=False)


def test_gather_keeps_live_alias_on_cached_launch(catlass_stable, monkeypatch):
    from flashinfer.catlass_dsl import _stable

    torch, _ = catlass_stable
    op = "glm_v5.mixed_qsfa_gather"
    cases = cases_module(op)
    case = cases.CASE_PARAMETERS[0]
    args, options, expected = cases.sample(*catlass_stable, **case)
    with torch.inference_mode():
        flashinfer.glm_v5.mixed_qsfa_gather(*args, **options)
        torch.npu.synchronize()
        hot = args[3].detach()
        args[3].set_(torch.empty_like(hot))
        current = (*args[:3], hot, *args[4:])
        submit = _stable.stable_submitter(op)
        owners = []

        def record(name, function, blocks, payload, tensors):
            owners.extend(tensors)
            return submit(name, function, blocks, payload, tensors)

        monkeypatch.setattr(_stable, "stable_submitter", lambda _: record)
        check_public_case(catlass_stable, op, case, sample=(current, options, expected))
        assert any(t.data_ptr() == hot.data_ptr() for t in owners)
        assert all(t.data_ptr() != args[3].data_ptr() for t in owners)
