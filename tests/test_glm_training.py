"""CPU double-precision checks for GLM training paths. No vendor kernels are emulated."""
import pytest
import torch

from flashinfer.glm_a5 import training as tr


@pytest.fixture(autouse=True)
def deterministic_inputs():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(214)
        try:
            yield
        finally:
            torch.set_num_threads(threads)


def var(*shape):
    return torch.randn(*shape, dtype=torch.double, requires_grad=True)


def check(fn, *xs):
    assert torch.autograd.gradcheck(fn, xs, fast_mode=True, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("rotary", [0, 2])
def test_mla(rotary):
    def run(x, dq, uq, uk, dkv, gamma, gkv, uv, wo):
        sin = torch.ones(3, rotary) if rotary else None
        cos = torch.zeros(3, rotary) if rotary else None
        q, k, v, norm = tr.mla_prolog(x, dq, uq, uk, dkv, gamma, gkv, sin, cos)
        latent = torch.einsum("ths,sl->thl", (q @ k.T).softmax(-1), v)
        return tr.attention_epilogue(latent, uv, wo), norm

    check(run, var(3, 4), var(4, 3), var(3, 2*(2+rotary)), var(2, 2, 3), var(4, 3+rotary),
          var(3), var(3), var(2, 3, 2), var(4, 4))


def test_qli_and_pool():
    check(tr.qli_prolog, var(4, 3), var(4, 2), var(3, 4), var(2, 8), var(3, 2), var(4),
          var(4), var(4, 2), var(4, 2), var(4, 4))

    def score(hidden, wk, wg, ape, gamma, bias, query, weights):
        pooled, tail = tr.key_pool(hidden, wk, wg, ape, gamma, bias)
        logits, ids = tr.pool_key_indexer(query, pooled, weights, topk=4)
        assert not ids.requires_grad
        assert ids[2].tolist() == [0, 1, 2, -1, -1, -1, -1]
        assert ids[6].tolist() == [0, 1, 2, 3, 4, 5, 6]
        return logits[3:], tail

    check(score, var(7, 4), var(3, 4), var(3, 4), var(4, 3), var(3), var(3), var(7, 2, 3), var(7, 2))


def test_kda_and_history():
    args = (var(1, 3, 2, 3), var(1, 3, 2, 3), var(1, 3, 2, 4), var(1, 3, 2, 3),
            var(1, 3, 2), var(2), var(2, 3), var(1, 2, 4, 3))
    check(tr.kda, *args)
    full, final = tr.kda(*args)
    a, h = tr.kda(*(x[:, :1] for x in args[:5]), *args[5:])
    b, h = tr.kda(*(x[:, 1:] for x in args[:5]), *args[5:7], h)
    torch.testing.assert_close(full, torch.cat((a, b), 1))
    torch.testing.assert_close(final, h)
    check(tr.causal_conv1d, var(2, 5, 3), var(3, 4), var(3))
    check(tr.gated_rmsnorm, var(2, 3, 4), var(2, 3, 4), var(4))


def test_mhc():
    def run(x, phi, alpha, bias):
        post, mix, y = tr.hc_pre(x, phi, alpha, bias)
        return tr.hc_post(y, x, post, mix)
    check(run, var(2, 4, 3), var(24, 12), var(3), var(24))


def test_moe():
    def run(x, logits, w13, w2, shared_up, shared_down):
        return tr.moe(x, logits, None, w13, w2, shared=(shared_up, shared_down), topk=2, limit=10.0)
    check(run, var(4, 3), var(4, 4), var(4, 6, 3), var(4, 3, 3), var(6, 3), var(3, 3))
    logits = torch.tensor([[1., 2., 0.]], requires_grad=True)
    correction = torch.tensor([0., 0., 5.], requires_grad=True)
    weights, ids = tr.moe_topk(logits, correction, topk=2)
    assert ids.tolist() == [[2, 1]]
    assert weights.sum().item() == pytest.approx(2.5)
    weights[0, 0].backward()
    assert logits.grad[0, 0] == 0 and correction.grad is None



@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_a5_native_backward():
    import torch_npu  # noqa: F401

    def npu(*shape, dtype=torch.bfloat16):
        return (torch.randn(*shape, device="npu", dtype=dtype) * 0.1).requires_grad_()

    args = [npu(1, 64, 1, 128) for _ in range(4)]
    args += [npu(1, 64, 1), npu(1, dtype=torch.float32), npu(1, 128, dtype=torch.float32)]
    out, state = tr.kda(*args, fused=True)
    assert state.shape == (1, 1, 128, 128)
    out.float().sum().backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in args)
    hc = [npu(1, 64, 4, 4096), npu(24, 16384, dtype=torch.float32),
          npu(3, dtype=torch.float32), npu(24, dtype=torch.float32)]
    post, mix, y = tr.hc_pre(*hc, fused=True)
    tr.hc_post(y, hc[0], post, mix, fused=True).float().sum().backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in hc)
