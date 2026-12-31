"""GLM 5.3 Flash A5 FLA KDA contracts and device checks."""
import sys
from types import SimpleNamespace

import pytest
import torch

from flashinfer import glm_a5, v5_3_flash as flash


def inputs(length=64, heads=1):
    shape = (1, length, heads, 128)
    return [*(torch.randn(shape, dtype=torch.bfloat16) for _ in range(4)),
            torch.randn(shape[:-1]), torch.zeros(heads), torch.zeros(heads, 128)]


def test_fla_exports_and_state_slots():
    for name in ("flash_kda", "flash_kda_fwd", "flash_kda_grad", "flash_kda_metadata",
                 "flash_kda_grad_metadata", "kda_input_proj"):
        assert name not in flash.__all__ and name not in glm_a5.__all__
    state = torch.arange(12).view(3, 2, 2)
    rows = flash.gather_initial_states(state, torch.tensor([2, -1]), torch.tensor([True, False]))
    torch.testing.assert_close(rows, torch.stack((state[2], torch.zeros_like(state[0]))))


def test_c32_contract(monkeypatch):
    q, k, v, g, beta, a, bias = inputs(33)
    state = torch.zeros(1, 1, 128, 128)

    def chunk(*args, **kw):
        assert args[6] == 32 and args[4] is beta
        assert kw["use_qk_l2norm_in_kernel"] and kw["use_beta_sigmoid_in_kernel"]
        assert kw["state_v_first"] and kw["safe_gate"] and kw["use_gate_in_kernel"]
        assert not kw["disable_recompute"] and kw["chunk_indices"] is None
        assert kw["dt_bias"].shape == (128,)
        return q, state

    monkeypatch.setitem(sys.modules, "fla_npu.ops.ascendc", SimpleNamespace(chunk_kda_fwd=chunk))
    args = (q, k, v, g, beta, state, [0, 33], None, a, bias)
    assert flash.run_chunk_kda_c32 is glm_a5.run_chunk_kda_c32
    out, final = flash.run_chunk_kda_c32(*args)
    assert out is q and final is state
    with pytest.raises(ValueError, match="lower_bound"):
        flash.run_chunk_kda_c32(*args, lower_bound=None)
    with pytest.raises(ValueError, match="BF16"):
        flash.run_chunk_kda_c32(q.float(), *args[1:])


def test_training_fla_saved_inputs(monkeypatch):
    args = [x.requires_grad_() for x in inputs()]
    saved = [torch.tensor(i) for i in range(9)]
    state = torch.randn(1, 1, 128, 128)

    def forward(q, k, v, g, beta, scale, size, **kw):
        assert size == 64 and kw["disable_recompute"] and not kw["state_v_first"]
        assert not kw["use_beta_sigmoid_in_kernel"] and not kw["use_qk_l2norm_in_kernel"]
        torch.testing.assert_close(beta, args[4].sigmoid())
        return q.clone(), state, *saved, None

    def backward(q, k, v, beta, *rest, **kw):
        assert list(rest[:-2]) == saved[:4] + saved[5:]
        assert kw["layout"] == "BSND" and kw["disable_recompute"]
        return (q, k, v, torch.ones_like(beta), torch.ones_like(kw["raw_g"]), None,
                torch.ones_like(kw["A_log"]), torch.ones_like(kw["dt_bias"]))

    monkeypatch.setitem(sys.modules, "fla_npu.ops.ascendc",
                        SimpleNamespace(chunk_kda_fwd=forward, chunk_kda_bwd=backward))
    y, final = flash.training.kda(*args, fused=True)
    torch.testing.assert_close(final, state.transpose(-1, -2))
    y.float().sum().backward()
    assert all(x.grad is not None for x in args)
    rate = args[4].sigmoid()
    torch.testing.assert_close(args[4].grad, rate * (1 - rate))
    with pytest.raises(ValueError, match="initial_state"):
        flash.training.kda(*args, initial_state=state, fused=True)
    with pytest.raises(RuntimeError, match="final-state"):
        flash.training.kda(*args, fused=True)[1].sum().backward()


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("size", [32, 64])
def test_fla_device(size):
    import torch_npu  # noqa: F401

    torch.manual_seed(29)
    ref = [x.float().requires_grad_() for x in inputs(65, 2)]
    args = [x.detach().npu().requires_grad_(size == 64) for x in
            [*(x.bfloat16() for x in ref[:4]), *ref[4:]]]
    q, k, v, gate, beta, a, bias = args
    if size == 32:
        initial = torch.randn(1, 2, 128, 128) * 0.05
        out, final = flash.run_chunk_kda_c32(q, k, v, gate, beta, initial.npu(), [0, 65], None, a, bias)
        wanted, state = flash.training.kda(*ref, initial_state=initial)
    else:
        out, final = flash.training.kda(*args, fused=True)
        wanted, state = flash.training.kda(*ref)

    def check(actual, expected):
        expected = expected.detach().float()
        error = (actual.detach().float().cpu() - expected).norm() / expected.norm().clamp_min(1e-6)
        assert error.item() < 0.035, error.item()

    check(out, wanted)
    check(final, state)
    if size == 64:
        grad = torch.randn_like(wanted).bfloat16()
        wanted.backward(grad.float())
        out.backward(grad.npu())
        for actual, expected in zip(args, ref):
            check(actual.grad, expected.grad)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("size", [32, 64])
def test_prefill_state_pool(size):
    import torch_npu  # noqa: F401

    torch.manual_seed(41)
    q, k, v, g, beta, a, bias = [x.npu() for x in inputs(65, 2)]
    pool = torch.randn(3, 2, 128, 128) * 0.05
    slots = pool.npu()
    out = flash.chunk_kda(q, k, v, g, beta, slots, torch.tensor([1], dtype=torch.int32).npu(),
                          torch.tensor([True]).npu(), [0, 65], None, a, bias.flatten(), -5.0, chunk_size=size)
    wanted, final = flash.training.kda(*(x.float().cpu() for x in (q, k, v, g, beta, a, bias)),
                                       initial_state=pool[1:2])
    result = slots.cpu()
    torch.testing.assert_close(result[[0, 2]], pool[[0, 2]], rtol=0, atol=0)
    for actual, expected in ((out.float().cpu(), wanted), (result[1:2], final)):
        assert (actual - expected).norm() / expected.norm().clamp_min(1e-6) < 0.035
