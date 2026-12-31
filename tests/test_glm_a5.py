"""Host checks for the GLM A5 inference contracts, without an NPU or a vLLM worker."""
import ast
from importlib.util import find_spec
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from flashinfer import glm_a5 as a5, glm_v5


def test_a5_exports():
    assert a5.mla_prolog is glm_v5.mla_prolog_opt
    assert a5.attention_epilogue is glm_v5.atten_epilogue
    assert a5.qli_prolog is glm_v5.qli_prolog
    for name, module in a5._LOCAL.items():
        code = Path(find_spec("flashinfer." + module).origin).read_text(encoding="utf-8")
        tree = ast.parse(code)
        declared = {x.name for x in tree.body if isinstance(x, (ast.ClassDef, ast.FunctionDef))}
        declared.update(alias.name for x in tree.body if isinstance(x, ast.ImportFrom) for alias in x.names)
        assert name in declared


@pytest.mark.parametrize("t", [1, 6, 512])
def test_glm_attention_chain(t):
    def bf(*shape, dtype=torch.bfloat16):
        return torch.empty(shape, device="meta", dtype=dtype)

    def fp(*shape):
        return bf(*shape, dtype=torch.float8_e4m3fn)

    def sc(*shape):
        return bf(*shape, dtype=torch.float8_e8m0fnu)

    def i(*shape):
        return bf(*shape, dtype=torch.int32)

    x, sx, sin, cos, slot = fp(t, 6144), sc(t, 192), bf(t, 64), bf(t, 64), i(t)
    kv = fp(32, 128, 1, 656)
    q, _, cache, _, _, norm, norm_sc = a5.mla_prolog(
        x, fp(6144, 2048), fp(2048, 16384), bf(64, 192, 512), fp(6144, 576),
        bf(2048), bf(512), sin, cos, kv, bf(0), slot,
        sx, sc(2048, 192), sc(16384, 64), sc(576, 192), query_layout=1,
    )
    assert cache is kv and q.shape == (t, 64, 576)
    keys, scales = fp(32, 128, 1, 128), sc(32, 128, 1, 2, 2)
    iq, isc, weights = a5.qli_prolog(
        bf(t, 6144), x, sx, norm, norm_sc, fp(6144, 128), sc(192, 128), bf(6144, 32),
        fp(128, 128, 16, 32), sc(64, 4096), bf(128, dtype=torch.float32),
        bf(128, dtype=torch.float32), sin, cos, bf(128, 128), slot,
        keys.view(torch.uint8).view(-1, 128), scales.view(torch.uint8).view(-1, 4),
    )
    table, lengths = i(1, 32), i(1)
    indices, _ = glm_v5.quant_lightning_indexer(iq, keys, weights, isc, scales, i(2), lengths, table)
    latent, _ = glm_v5.quant_sparse_flash_attention(
        q, kv.view(torch.uint8), indices, table, lengths, softmax_scale=0.0625
    )
    out = a5.attention_epilogue(latent, bf(64, 512, 256), fp(192, 1024, 16, 32), sc(512, 6144))
    assert out.shape == (t, 6144) and out.dtype == torch.bfloat16


def test_kpool_tail():
    lengths = [1, 3, 4, 5, 2047, 2048, 2049, 2050, 2051, 2052]
    indices = torch.full((len(lengths), 2051), -1, dtype=torch.int32)
    for row, length in enumerate(lengths):
        n = min(2048, length // 4 * 4)
        indices[row, :n] = torch.arange(n)
    a5.append_causal_tail(indices, torch.tensor(lengths) - 1, 2048, 4)
    for row, length in zip(indices, lengths):
        complete = length // 4 * 4
        expected = list(range(min(complete, 2048))) + list(range(complete, length))
        assert row.tolist() == expected + [-1] * (2051 - len(expected))


def test_mhc_glm_layout(monkeypatch):
    from flashinfer.glm_a5 import mhc
    x = torch.randn(3, 10)
    residual = a5.hc_expand(x, 4)
    assert torch.equal(a5.hc_contract(residual, 4), x)

    def pre(r, fn, scale, base, n, iters, rms_eps, hc_eps):
        assert (n, iters, rms_eps, hc_eps) == (4, 20, 1e-5, 1e-6)
        return r.mean(1), torch.ones(3, 4), torch.eye(4).expand(3, 4, 4)

    def post(y, r, p, c):
        assert y.shape == (1, 3, 10) and p.shape == (1, 3, 4) and c.shape == (1, 3, 4, 4)
        return r + y.unsqueeze(2)

    monkeypatch.setattr(mhc, "_hc_ops", lambda: SimpleNamespace(npu_hc_pre_v2=pre, npu_hc_post=post))
    p, c, y = a5.hc_pre(residual, None, None, None)
    assert p.shape == (3, 4, 1)
    r, _, _, h = a5.hc_post_pre(y, residual, p, c, None, None, None)
    assert torch.equal(h, x * 2) and r.shape == residual.shape


def test_fla_contract(monkeypatch):
    q = torch.randn(1, 2, 1, 128)
    state = torch.zeros(1, 1, 128, 128)

    def chunk(*args, **kw):
        assert args[6] == 64 and kw["output_final_state"] and kw["state_v_first"]
        assert kw["use_qk_l2norm_in_kernel"] and kw["safe_gate"] and kw["lower_bound"] == -5.0
        return q, state

    def recurrent(*args, **kw):
        assert kw["inplace_final_state"] and kw["use_beta_sigmoid_in_kernel"]
        assert kw["state_v_first"] and kw["use_gate_in_kernel"]
        return q, state

    monkeypatch.setitem(sys.modules, "fla_npu.ops.ascendc",
                        SimpleNamespace(chunk_kda_fwd=chunk, recurrent_kda=recurrent))
    common = (q, q, q, q, torch.zeros(1, 2, 1), state)
    out, final = a5.run_chunk_kda(*common, [0, 2], [0, 0], q, q, lower_bound=-5.0,
                                  use_qk_l2norm_in_kernel=True)
    assert out is q and final is state
    assert a5.run_recurrent_kda(*common, torch.tensor([0, 2]), torch.tensor([0]), q, q,
                                lower_bound=-5.0, beta_is_preprocessed=False) is q


def test_flash_moe(monkeypatch):
    def router(logits, **kw):
        assert kw["norm_type"] == kw["renorm"] == 1 and kw["routed_scaling_factor"] == 2.5
        assert kw["k"] == 8 and kw["group_count"] == 1
        return logits[:, :8], torch.arange(8), None

    def gmm(**kw):
        assert kw["group_list_type"] == 1 and kw["split_item"] == 2
        return [torch.cat([x @ w for x, w in zip(kw["x"][0].split(kw["group_list"].tolist()),
                                                 kw["weight"][0])])]

    monkeypatch.setitem(sys.modules, "torch_npu",
                        SimpleNamespace(npu_moe_gating_top_k=router, npu_grouped_matmul=gmm))
    assert a5.moe_topk(torch.zeros(2, 288), torch.zeros(288))[0].shape == (2, 8)
    tokens = torch.tensor([[11., -20.], [-12., 15.]])
    w13, w2 = torch.eye(2).repeat(2, 1, 1), torch.ones(2, 1, 1)
    out = a5.grouped_experts(tokens, w13, w2, torch.tensor([1, 1]), limit=10)
    expected = torch.nn.functional.silu(torch.tensor([[10.], [-12.]])) * torch.tensor([[-10.], [10.]])
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(a5.shared_expert(tokens, w13[0].T, w2[0].T, limit=10), expected)



def test_flash_nope_projections():
    hidden = torch.randn(3, 4096)
    cache = torch.zeros(1, 8, 1, 512)
    slots = torch.tensor([1, 4, 6], dtype=torch.int32)
    uk, uv = torch.randn(2, 256, 512), torch.randn(2, 512, 256)
    q, low = a5.mla_prolog_nope(
        hidden, lambda x: (x[:, :2048], None), lambda x: x, lambda x: x,
        lambda x: x[:, :512], uk, cache, slots
    )
    torch.testing.assert_close(cache[0, slots.long(), 0], hidden[:, 1536:2048])
    assert cache[0, 5].count_nonzero() == 0
    torch.testing.assert_close(q, torch.einsum("thd,hdl->thl", hidden[:, :512].reshape(3, 2, 256), uk))
    iq, scores = a5.kpool_query(hidden, low, lambda x: hidden, torch.ones(32, 4096))
    assert iq.shape == (3, 32, 128)
    torch.testing.assert_close(scores[:, 0], hidden.sum(1) / 64, atol=1e-5, rtol=1e-5)
    out = a5.attention_epilogue_nope(q, uv, lambda x: (x, None))
    torch.testing.assert_close(out, torch.einsum("thl,hlv->thv", q, uv).flatten(1))
