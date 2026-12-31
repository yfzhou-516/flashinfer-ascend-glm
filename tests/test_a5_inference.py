"""A5 operator outputs and gradients checked against small PyTorch references."""
import pytest
import torch

from flashinfer import common, glm_a5, v5_3_flash as flash


pytestmark = [pytest.mark.real_compile, pytest.mark.requires_soc("Ascend950")]


@pytest.fixture(autouse=True)
def seed():
    import torch_npu  # noqa: F401

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(300)
        yield


def _bf(*shape):
    return (torch.randn(shape) * 0.1).bfloat16()


def _idx(*values):
    return torch.tensor(values, dtype=torch.int32, device="npu")


def _check(actual, expected, rtol=0.02):
    actual = actual.detach().cpu().float()
    expected = expected.detach().float()
    assert actual.shape == expected.shape
    error = (actual - expected).norm() / expected.norm().clamp_min(1e-6)
    assert error.item() < rtol, error.item()


def test_moe_route_and_experts():
    logits, bias = torch.randn(64, 288) * 0.1, torch.randn(288) * 0.1
    weights, ids = common.moe_topk(logits.npu(), bias.npu())
    ref, selected = common.training.moe_topk(logits, bias)
    assert torch.equal(ids.cpu().long(), selected)
    _check(weights, ref, 1e-5)
    x, up, down = _bf(16, 256), _bf(4, 256, 256), _bf(4, 128, 256)
    out = common.grouped_experts(x.npu(), up.npu(), down.npu(), _idx(4, 4, 4, 4).long(), limit=10.0)
    wanted = torch.cat([common.shared_expert(block, a.T, b.T, limit=10.0)
                        for block, a, b in zip(x.chunk(4), up, down)])
    _check(out, wanted)


def test_nope_projections():
    x, weight, proj = _bf(4, 4096), _bf(2048, 4096), _bf(512, 1536)
    uk, uv, out_weight = _bf(2, 256, 512), _bf(2, 512, 256), _bf(4096, 512)
    cache = torch.zeros(1, 128, 1, 512, device="npu", dtype=x.dtype)
    q, _ = flash.mla_prolog_nope(x.npu(), lambda h: h @ weight.npu().T, lambda h: h, lambda h: h,
                                 lambda h: h @ proj.npu().T, uk.npu(), cache, _idx(2, 3, 4, 5))
    pre = x @ weight.T
    _check(cache[0, 2:6, 0], pre[:, 1536:])
    _check(q, torch.einsum("thd,hdl->thl", (pre[:, :1536] @ proj.T).reshape(4, 2, 256), uk))
    got = flash.attention_epilogue_nope(q, uv.npu(), lambda h: h @ out_weight.npu().T)
    _check(got, common.training.attention_epilogue(q.cpu(), uv, out_weight.T))


def test_pooled_keys_and_indexer():
    x, key, gate = _bf(32, 4096), _bf(128, 4096), _bf(128, 4096)
    ape, gamma, bias = [torch.randn(shape) * 0.1 for shape in ((4, 128), (128,), (128,))]
    state = torch.zeros((3, 4, 256), device="npu")
    actual = flash.key_pool(x.npu(), key.npu(), gate.npu(), ape.npu(), state, _idx([1, 2]), _idx(0),
                            norm_weight=gamma.npu(), norm_bias=bias.npu(), cu_seqlens=_idx(0, 32),
                            cmp_ratio=4, norm_eps=1e-6)
    expected, _ = flash.training.key_pool(x.float(), key.float(), gate.float(), ape, gamma, bias)
    _check(actual[:8], expected, 0.04)
    ids, _ = flash.pool_key_indexer(
        _bf(1, 32, 128).npu(), _bf(1, 128, 1, 128).npu(), _bf(1, 32).npu(), _idx(0),
        actual_seq_q=_idx(1), actual_seq_k=_idx(128), block_table=_idx([0]),
        topk=2048, pool_size=4, layout_q="TND", layout_k="PA_BBND", mask_mode=3,
    )
    assert torch.equal(ids.cpu().flatten()[:128].long().sort().values, torch.arange(128))


def test_kda_recurrent():
    q, k, v, gate = [_bf(1, 1, 4, 128) for _ in range(4)]
    beta, a, bias = _bf(1, 1, 4), torch.zeros(4), torch.zeros(512)
    state = torch.zeros(1, 4, 128, 128, device="npu")
    y = flash.recurrent_kda(q.npu(), k.npu(), v.npu(), gate.npu(), beta.npu(), state,
                            _idx(0, 1), _idx(0), a.npu(), bias.npu(), -5.0)
    out, final = flash.training.kda(q.float(), k.float(), v.float(), gate.float(), beta.float(), a, bias)
    _check(y, out)
    _check(state, final)


def test_causal_conv():
    x, weight = torch.randn(64, 4096).bfloat16(), torch.randn(4096, 4).bfloat16()
    state = torch.zeros(2, 3, 4096, device="npu", dtype=x.dtype)
    out = glm_a5.causal_conv1d_fn(x.npu(), weight.T.contiguous().npu(), None, conv_states=state,
                                 query_start_loc=_idx(0, 64), cache_indices=_idx(1),
                                 has_initial_state=_idx(0), activation="silu")
    _check(out, flash.training.causal_conv1d(x[None].float(), weight.float())[0])


def test_grouped_matmul_swiglu_v1():
    import torch_npu

    x = torch.randint(-8, 9, (64, 1024), dtype=torch.int8)
    weight = torch.randint(-8, 9, (2, 1024, 1024), dtype=torch.int8)
    ws = torch.rand(2, 1024) * 0.02 + 0.01
    xs = torch.rand(64) * 0.02 + 0.01
    nz = torch_npu.npu_format_cast(weight.npu(), 29)
    quant, scale, _ = glm_a5.grouped_matmul_swiglu_quant(
        x.npu(), nz, _idx(32, 64).long(), ws.npu(), xs.npu(),
    )
    accum = torch.cat([u.float() @ v.float() * s for u, v, s in zip(x.chunk(2), weight, ws)])
    a, b = (accum * xs[:, None]).chunk(2, -1)
    _check(quant.cpu().float() * scale.cpu().view(-1, 1), torch.nn.functional.silu(a) * b)


def test_moe_permute_and_routing():
    x = _bf(32, 256)
    ids = torch.randint(0, 8, (32, 2), dtype=torch.int32)
    order = ids.flatten().argsort(stable=True)
    ref = x[order // 2]
    permuted, rows = glm_a5.npu_moe_token_permute(x.npu(), ids.npu())
    torch.testing.assert_close(permuted.cpu(), ref)
    weights = torch.randn(32, 2).softmax(-1)
    y = glm_a5.npu_moe_token_unpermute(permuted, rows, probs=weights.npu())
    _check(y, x)
    routed, _, counts, _ = glm_a5.npu_moe_init_routing_v2(
        x.npu(), ids.npu(), expert_num=8, expert_tokens_num_type=1, expert_tokens_num_flag=True,
        active_expert_range=[0, 8], quant_mode=-1,
    )
    torch.testing.assert_close(routed.cpu(), ref)
    assert torch.equal(counts.cpu().long(), ids.flatten().bincount(minlength=8))


def test_mx_swiglu():
    x = _bf(32, 1024)
    quant, scale = glm_a5.npu_swiglu_mx_quant(x.npu(), activate_left=True, dst_type=torch.float8_e4m3fn)
    shifts = scale.cpu().view(torch.uint8).float().flatten(1).repeat_interleave(32, 1) - 127
    a, b = x.float().chunk(2, dim=-1)
    _check(quant.cpu().float() * torch.exp2(shifts), torch.nn.functional.silu(a) * b, 0.04)


def test_kpool_query_and_output_norm():
    hidden, q = _bf(8, 4096), _bf(8, 1536)
    w, heads = _bf(4096, 1536), torch.randn(32, 4096) * 0.01
    query, weights = flash.kpool_query(hidden.npu(), q.npu(), lambda h: h @ w.npu().T, heads.npu())
    _check(query, (q @ w.T).view(8, 32, 128))
    _check(weights, hidden.float() @ heads.T / 64)
    gate, gamma = _bf(8, 32, 128), _bf(128)
    ref = torch.nn.functional.rms_norm(query.cpu().float(), (128,), gamma.float(), 1e-6)
    _check(flash.kda_output_norm(query, gate.npu(), gamma.npu()), ref * gate.float().sigmoid())


def test_linear_cross_entropy_backward():
    x, weight = _bf(128, 512), _bf(4096, 512)
    target, grad = torch.randint(0, 4096, (128,)), torch.randn(128)
    mask = torch.arange(128) % 5 == 0
    probs = (x.float() @ weight.float().T).softmax(-1)
    dx, dw = glm_a5.npu_fused_linear_cross_entropy_loss_with_max_sum_backward(
        grad.npu(), x.npu(), weight.npu(), mask.npu(), target.npu(), softmax=probs.npu(),
    )
    probs[~mask, target[~mask]] -= 1
    dy = grad[:, None] * probs
    _check(dx, dy @ weight.float())
    _check(dw, dy.T @ x.float())


def test_mhc_training_gradients():
    args = [_bf(1, 64, 4, 4096), torch.randn(24, 16384) * 0.01,
            torch.randn(3) * 0.1, torch.randn(24) * 0.1]
    grad = _bf(*args[0].shape)

    def evaluate(inputs, fused):
        for t in inputs:
            t.requires_grad_()
        post, mix, layer = flash.training.hc_pre(*inputs, fused=fused)
        y = flash.training.hc_post(layer, inputs[0], post, mix, fused=fused)
        y.backward(grad.to(y.device))
        return [y] + [t.grad for t in inputs]

    actual = evaluate([x.npu() for x in args], True)
    expected = evaluate([x.float() for x in args], False)
    for y, ref in zip(actual, expected):
        _check(y, ref, 0.035)


def test_mla_v3():
    import torch_npu

    def nz(w):
        return torch_npu.npu_format_cast(w.npu(), 29)

    x, dq, uq = _bf(4, 6144), _bf(6144, 1536), _bf(1536, 4 * 256)
    uk, dkv = _bf(4, 192, 512), _bf(6144, 576)
    gamma, beta = torch.ones(1536).bfloat16(), torch.ones(512).bfloat16()
    sin, cos = torch.zeros(4, 64).bfloat16(), torch.ones(4, 64).bfloat16()
    kv, kr = [torch.zeros(1, 128, 1, d, device="npu", dtype=x.dtype) for d in (512, 64)]
    q, rope, _, norm, _ = glm_a5.npu_mla_prolog_v3(
        x.npu(), nz(dq), nz(uq), uk.npu(), nz(dkv), gamma.npu(), beta.npu(), sin.npu(), cos.npu(),
        kv, kr, cache_index=_idx(3, 4, 5, 6).long(), query_norm_flag=True,
    )
    q_ref, k_ref, _, norm_ref = common.training.mla_prolog(
        *[t.float() for t in (x, dq, uq, uk, dkv, gamma, beta, sin, cos)]
    )
    _check(q, q_ref[..., :512])
    _check(rope, q_ref[..., 512:])
    _check(kv[0, 3:7, 0], k_ref[:, :512])
    _check(kr[0, 3:7, 0], k_ref[:, 512:])
    _check(norm, norm_ref)


def test_causal_conv_backward():
    x, weight, dy = _bf(1, 64, 4096), _bf(4, 4096), _bf(1, 64, 4096)
    x_ref = x.float().requires_grad_()
    w_ref = weight.float().requires_grad_()
    y = torch.nn.functional.conv1d(x_ref.transpose(1, 2), w_ref.T[:, None], padding=3,
                                   groups=4096)[:, :, :64].transpose(1, 2)
    y.backward(dy.float())
    dx, dw, *_ = glm_a5.causal_conv1d_bwd(x.npu(), y.detach().bfloat16().contiguous().npu(),
                                          weight.npu(), dy.npu(), activation=0)
    _check(dx, x_ref.grad)
    _check(dw, w_ref.grad)


def test_moe_routing_gradients():
    grad, expanded = _bf(32, 256), _bf(64, 256)
    scales = torch.randn(32, 2)
    rows = torch.arange(64, dtype=torch.int32).npu()
    dx = glm_a5.moe_init_routing_grad(expanded.npu(), rows, 2, active_num=64)
    _check(dx, expanded.float().reshape(32, 2, 256).sum(1))
    de, ds = glm_a5.moe_finalize_routing_grad(
        grad.npu(), rows, expanded.npu(), scales.npu(), active_num=64,
    )
    _check(de, (grad.float()[:, None] * scales[:, :, None]).reshape(64, 256))
    _check(ds, (grad.float()[:, None] * expanded.float().view(32, 2, 256)).sum(-1))
