"""GLM 5.4 / Flash matrix, selection, vocabulary and Indexer training regressions."""
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from flashinfer import glm_a5 as a5
from flashinfer.glm_a5 import training as tr


@pytest.fixture(autouse=True)
def deterministic():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(541)
        try:
            yield
        finally:
            torch.set_num_threads(threads)


@pytest.mark.parametrize("batched", [False, True])
def test_gemm_topk(batched):
    prefix = (2,) if batched else ()
    x = torch.randn(*prefix, 6, 4, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(*prefix, 8, 4, dtype=x.dtype, requires_grad=True)
    y = a5.gemm(x, w, transpose_weight=True)
    torch.testing.assert_close(y, x @ w.transpose(-2, -1))
    v, i = tr.topk(y, 3, largest=False)
    torch.testing.assert_close(v, y.sort().values[..., :3])
    torch.testing.assert_close(v, y.gather(-1, i))
    assert (torch.autograd.grad(v.sum(), y, retain_graph=True)[0] != 0).sum() == i.numel()
    v.float().sum().backward()
    assert x.grad is not None and w.grad is not None


@pytest.mark.parametrize("mode", [0, 1])
def test_grouped_matmul_grad(mode):
    x = torch.randn(5, 4, dtype=torch.double, requires_grad=True)
    w = torch.randn(3, 4, 3, dtype=torch.double, requires_grad=True)
    groups = torch.tensor([2, 0, 3] if mode else [2, 2, 5])
    def run(x, w):
        return tr.grouped_matmul(x, w, groups, group_list_type=mode)
    torch.testing.assert_close(run(x, w), torch.cat([x[:2] @ w[0], x[2:] @ w[2]]))
    assert torch.autograd.gradcheck(run, (x, w), fast_mode=True)
    with pytest.raises(ValueError):
        run(x[:-1], w)


def test_quant_abis(monkeypatch):
    calls = []
    def record(*args, **kw):
        calls.append((args, kw))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(
        npu_grouped_matmul_swiglu_quant=record, npu_grouped_matmul_swiglu_quant_v2=record))
    a5.grouped_matmul_swiglu_quant(1, 2, 3, 4, 5)
    a5.grouped_matmul_swiglu_quant_v2(1, [2], [4], 5, 3, group_list_type=1)
    assert calls == [((1, 2, 3, 4, 5), {}), ((1, [2], [4], 5, 3), {"group_list_type": 1})]


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_ce(reduction):
    x = torch.randn(2, 3, 17, requires_grad=True)
    y = torch.tensor([[0, -100, 16], [7, 4, 5]])
    ref = F.cross_entropy(x.transpose(1, 2), y, reduction=reduction)
    for fn in (tr.cross_entropy, tr.vocab_parallel_cross_entropy):
        got = fn(x, y, reduction=reduction)
        torch.testing.assert_close(got, ref)
        assert torch.autograd.grad(got.sum(), x)[0][0, 1].count_nonzero() == 0


def test_sparse_indexer_exports():
    from flashinfer import common, v5_4

    assert common.lightning_indexer is v5_4.lightning_indexer
    assert common.training.indexer_kl_loss is tr.indexer_kl_loss is a5.indexer_kl_loss
    for namespace in (common.training, tr, a5):
        assert not hasattr(namespace, "lightning_indexer")
    assert {"lightning_indexer_metadata", "npu_lightning_indexer"}.isdisjoint(a5.__all__)
    assert {"sparse_lightning_indexer_kl_loss_grad", "sparse_lightning_indexer_kl_loss_grad_metadata"} <= set(a5.__all__)


def test_indexer_training():
    q, k, w = [torch.randn(s, dtype=torch.double, requires_grad=True)
               for s in [(4, 3, 8), (5, 8), (4, 3)]]
    logits = torch.einsum("ths,th->ts", torch.einsum("thd,sd->ths", q, k).relu(), w)
    ids = torch.tensor([[1, 0, -1], [2, 0, 1], [3, 1, 0], [1, 4, 2]], dtype=torch.int32)
    target = torch.rand(4, 2, 3, dtype=q.dtype, requires_grad=True)
    def run(q, k, w):
        return tr.indexer_kl_loss(q, k, w, target, indices=ids)
    expected = []
    for row in range(4):
        count = min(3, row + 2)
        columns = ids[row, :count]
        p = target[row, :, :count].sum(0)
        expected.append(F.kl_div(logits[row, columns].log_softmax(-1), p / p.sum(), reduction="sum"))
    torch.testing.assert_close(run(q, k, w), torch.stack(expected).mean())
    assert torch.autograd.gradcheck(run, (q, k, w), fast_mode=True)
    run(q, k, w).backward()
    assert target.grad is None
    with pytest.raises(ValueError):
        tr.indexer_kl_loss(q, k, w, torch.zeros(4, 3), indices=ids)
    with pytest.raises(TypeError, match="indices"):
        tr.indexer_kl_loss(q, k, w, target)
    for fused in (False, True):
        with pytest.raises(ValueError, match="indices"):
            tr.indexer_kl_loss(q, k, w, target, indices=None, fused=fused)
    assert not any(name.startswith("dense_lightning_indexer_") for name in a5.__all__)


def test_qli_chain():
    args = [torch.randn(s, requires_grad=True) for s in
            [(6, 32), (6, 16), (32, 8), (16, 16), (32, 2), (8,), (8,)]]
    q, k, w = tr.qli_prolog(*args, torch.zeros(6, 4), torch.ones(6, 4), torch.eye(8))
    ids = torch.arange(6)[:, None] - torch.arange(4)
    ids = ids.clamp_min(-1)
    tr.indexer_kl_loss(q, k, w, torch.rand(6, 4), indices=ids).backward()
    assert all(a.grad is not None and torch.isfinite(a.grad).all() for a in args)


def _compare(run, inputs, tol):
    def evaluate(device):
        args = [x.to(device).detach().requires_grad_() for x in inputs]
        out = run(*args, device == "npu")
        grads = torch.autograd.grad(out.float().sum(), args)
        return [z.detach().float().cpu() for z in (out, *grads)]
    cpu, npu = evaluate("cpu"), evaluate("npu")
    for actual, expected in zip(npu, cpu):
        assert actual.shape == expected.shape
        error = (actual - expected).norm() / expected.norm().clamp_min(1e-8)
        print("relative L2", tuple(actual.shape), error.item())
        assert error < tol


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("op", ["gemm", "gmm", "gmm_offsets", "topk", "ce", "ce_none", "sparse", "padded"])
def test_a5_native(op):
    import torch_npu  # noqa: F401
    def bf(*shape):
        return torch.randn(shape, dtype=torch.bfloat16) * .1
    if op == "gemm":
        _compare(lambda x, w, _: a5.gemm(x, w), [bf(32, 128), bf(128, 64)], .02)
    elif op.startswith("gmm"):
        mode = int(op == "gmm")
        def grouped(x, w, _):
            g = torch.tensor([12, 20] if mode else [12, 32], device=x.device)
            return a5.grouped_matmul(x, w, g, group_list_type=mode)
        _compare(grouped, [bf(32, 128), bf(2, 128, 64)], .02)
    elif op == "topk":
        x = torch.arange(4096).float()[torch.randperm(4096)].repeat(4, 1)
        values, ids = a5.topk(x.npu(), 2048)
        ref = x.topk(2048)
        assert torch.equal(ids.cpu(), ref.indices)
        assert torch.equal(values.cpu(), ref.values)
    elif op.startswith("ce"):
        labels = torch.arange(32)
        labels[2] = -100
        def ce(x, fused):
            return tr.cross_entropy(x, labels.to(x.device), fused=fused,
                                    reduction="none" if op == "ce_none" else "mean")
        _compare(ce, [bf(32, 4096)], .025)
    else:
        q, k, w = bf(32, 32, 128), bf(128, 128), torch.randn(32, 32) * .1
        if op == "padded":
            k = k[:32]
        from flashinfer import v5_4

        selected, _ = v5_4.lightning_indexer(
            q.npu(), k[:, None].npu(), w.to(q.dtype).npu(), layout="TND", topk_length=min(64, k.size(0))
        )
        # LI returns unordered indices. SLIG requires trailing -1 padding.
        ids = selected[:, 0].cpu().sort(descending=True).values
        assert (ids == -1).any().item() == (op == "padded")
        teacher = torch.rand(32, ids.size(1))
        def loss(q, k, w, fused):
            return tr.indexer_kl_loss(q, k, w, teacher.to(q.device), fused=fused,
                                      indices=ids.to(q.device))
        _compare(loss, [q, k, w], .035)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_mxfp4_grouped_swiglu():
    import torch_npu as npu
    fp4, e8 = npu.float4_e2m1fn_x2, npu.float8_e8m0fnu

    def quant(x):
        return npu.npu_dynamic_mx_quant(x, dst_type=fp4, round_mode="round")

    def dequant(x, scales):
        raw = x.view(torch.uint8).cpu().long()
        codes = torch.stack([raw % 16, raw // 16], dim=-1).flatten(-2)
        magnitudes = torch.tensor([0., .5, 1, 1.5, 2, 3, 4, 6])
        shifts = scales.view(torch.uint8).cpu().float().flatten(1).repeat_interleave(32, 1) - 127
        return magnitudes[codes % 8] * (1 - 2 * (codes // 8)) * torch.exp2(shifts)

    x, s = quant(torch.randn(64, 1024, device="npu", dtype=torch.bfloat16) * .1)
    w, t = quant(torch.randn(2, 1024, 1024, device="npu", dtype=torch.bfloat16) * .1)
    w = w.transpose(1, 2)
    t = t.reshape(2, 1024, 16, 2).transpose(1, 2)
    s = s.reshape(64, 16, 2)
    g = torch.tensor([32, 64], dtype=torch.long, device="npu")
    out, scale = a5.mxfp4_grouped_swiglu(x, w, t, s, g)
    # The unfused path rounds its intermediate to BF16 before FP4 requantization.
    mid = a5.npu_grouped_matmul(
        x=[x], weight=[w], scale=[t], per_token_scale=[s], split_item=2, group_type=0,
        group_list=g, group_list_type=0, output_dtype=torch.bfloat16, scale_dtype=e8,
        per_token_scale_dtype=e8, x_dtype=fp4, weight_dtype=fp4,
    )[0]
    ref = dequant(*quant(npu.npu_swiglu(mid)))
    err = (dequant(out, scale) - ref).norm() / ref.norm()
    print("MXFP4 relative L2", err.item())
    assert err < .08


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_a5_batch_and_mxfp8():
    import torch_npu as npu
    x = torch.randn(2, 32, 128, dtype=torch.bfloat16) * .1
    w = torch.randn(2, 64, 128, dtype=torch.bfloat16) * .1
    _compare(lambda x, w, _: a5.gemm(x, w, transpose_weight=True), [x, w], .02)
    # Logical ND projection. The recorded Flash deployment uses NZ-packed weights.
    x, sx = npu.npu_dynamic_mx_quant(x[0].npu(), dst_type=torch.float8_e4m3fn)
    w, sw = npu.npu_dynamic_mx_quant(w[0].npu(), dst_type=torch.float8_e4m3fn)
    sx = sx.reshape(32, 2, 2)
    sw = sw.reshape(64, 2, 2)
    y = a5.npu_quant_matmul(
        x, w.T, sw.transpose(0, 1), scale_dtype=npu.float8_e8m0fnu,
        pertoken_scale=sx, pertoken_scale_dtype=npu.float8_e8m0fnu,
        output_dtype=torch.bfloat16, group_sizes=[1, 1, 32],
    )

    def unpack(t, scale):
        shifts = scale.view(torch.uint8).cpu().float().flatten(1).repeat_interleave(32, 1) - 127
        return t.cpu().float() * torch.exp2(shifts)

    ref = unpack(x, sx) @ unpack(w, sw).T
    torch.testing.assert_close(y.cpu().float(), ref, atol=.001, rtol=.01)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_a5_vocab_loss():
    import torch_npu  # noqa: F401
    logits = torch.randn(128, 4096)
    mx = logits.amax(-1)
    norm = (logits - mx[:, None]).exp().sum(-1)
    chosen = logits[:, 42] - mx
    loss, prob = a5.npu_fused_cross_entropy_loss_with_max_sum(
        mx.npu(), norm.npu(), chosen.npu(), vocab_parallel_logits=logits.npu()
    )
    torch.testing.assert_close(loss.cpu().reshape(-1), norm.log() - chosen)
    torch.testing.assert_close(prob.cpu(), logits.softmax(-1))
