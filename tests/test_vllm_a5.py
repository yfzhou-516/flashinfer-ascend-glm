"""Numerical integration tests for the vLLM-Ascend custom operator library on A5."""
import os

import pytest
import torch

from flashinfer import glm_a5 as a5, v5_3_flash as flash


pytestmark = [pytest.mark.real_compile, pytest.mark.requires_soc("Ascend950")]


@pytest.fixture(scope="module", autouse=True)
def load_extension():
    import torch_npu  # noqa: F401

    library = os.environ.get("FLASHINFER_VLLM_LIBRARY")
    if library:
        torch.ops.load_library(library)
    elif not hasattr(torch.ops._C_ascend, "npu_kv_quant_sparse_flash_attention_vllm"):
        pytest.skip("set FLASHINFER_VLLM_LIBRARY to the built vllm_ascend_C extension")


def _i(values):
    return torch.tensor(values, dtype=torch.int32, device="npu")


def test_flash_c8_nope_paged():
    """Compare a remapped FP8 KV cache and nonuniform attention with a CPU reference."""
    rng = torch.Generator().manual_seed(54)
    page, rows, heads, width = 128, 4, 32, 512
    k = torch.randint(-8, 9, (6, page, 1, width), generator=rng).to(torch.float8_e4m3fn)
    scales = 0.01 + 0.05 * torch.rand(6, page, 1, 4, generator=rng)
    cache = torch.cat([k.view(torch.uint8), scales.view(torch.uint8)], -1).view(k.dtype).npu()
    q = torch.randn(rows, heads, width, generator=rng).bfloat16()
    table = torch.tensor([3, 1, 4, 0, 5, 2], dtype=torch.int32)
    ids = torch.randperm(6 * page - rows, generator=rng)[:257].sort().values
    indices = torch.full((rows, 1, 2048), -1, dtype=torch.int32)
    indices[:, 0, :ids.numel()] = ids
    out, _, _ = flash.npu_kv_quant_sparse_flash_attention_vllm(
        q.npu(), cache, cache, indices.npu(), width ** -0.5, key_quant_mode=2, value_quant_mode=2,
        block_table=table[None].npu(), actual_seq_lengths_query=_i([rows]),
        actual_seq_lengths_kv=_i([6 * page]), sparse_block_size=1,
        layout_query="TND", layout_kv="PA_BSND", sparse_mode=3, attention_mode=2,
        quant_scale_repo_mode=1, tile_size=128, rope_head_dim=0,
    )
    values = (k.float() * scales.repeat_interleave(128, -1)).bfloat16().float()
    selected = values[table[ids // page].long(), ids % page, 0]
    probs = (q.float() @ selected.T * width ** -0.5).softmax(-1)
    reference = probs.bfloat16().float() @ selected
    torch.testing.assert_close(out.cpu().float(), reference, atol=0.002, rtol=0.01)


def test_flash_mhc_inference():
    rng = torch.Generator().manual_seed(53)
    x = (torch.randn(64, 4, 4096, generator=rng) * 0.1).bfloat16()
    phi = torch.randn(24, 16384, generator=rng) * 0.01
    scale, base = torch.randn(3, generator=rng) * 0.1, torch.randn(24, generator=rng) * 0.1
    post, mix, y = flash.training.hc_pre(x, phi, scale, base)
    expected = flash.training.hc_post(y, x, post, mix)
    inputs = [z.npu() for z in (x, phi, scale, base)]
    p, m, layer = flash.hc_pre(*inputs)
    output = flash.hc_post(layer, inputs[0], p, m)
    for actual, ref in zip((p, m, layer, output), (post, mix, y, expected)):
        torch.testing.assert_close(actual.cpu().float(), ref.float(), rtol=0.02, atol=0.004)
    residual, *next_layer = flash.hc_post_pre(layer, inputs[0], p, m, *inputs[1:])
    torch.testing.assert_close(residual.cpu(), output.cpu())
    references = flash.training.hc_pre(expected, phi, scale, base)
    for actual, ref in zip(next_layer, references):
        torch.testing.assert_close(actual.cpu().float(), ref.float(), rtol=0.02, atol=0.004)
    torch.testing.assert_close(flash.hc_contract(flash.hc_expand(layer, 4), 4).cpu(), layer.cpu())


def test_moe_gating_hash():
    rng = torch.Generator().manual_seed(242)
    logits = torch.randn(64, 288, generator=rng)
    bias = torch.randn(288, generator=rng) * 0.1
    y, ids, _ = a5.moe_gating_top_k_hash(
        logits.npu(), 8, bias=bias.npu(), group_select_mode=1, renorm=1,
        norm_type=1, routed_scaling_factor=2.5,
    )
    probs = logits.sigmoid()
    top = (probs + bias).topk(8).indices
    weights = probs.gather(1, top)
    torch.testing.assert_close(ids.cpu().long(), top)
    torch.testing.assert_close(y.cpu(), weights * 2.5 / weights.sum(1, keepdim=True), rtol=1e-4, atol=1e-5)


def test_swiglu_group_quant():
    x = torch.randn(32, 4096, generator=torch.Generator().manual_seed(245)).bfloat16()
    quant, scale, _ = a5.npu_swiglu_group_quant(
        x.npu(), None, None, dst_type=torch.float8_e4m3fn, quant_mode=1, group_size=128,
    )
    a, b = x.float().chunk(2, dim=-1)
    wanted = torch.nn.functional.silu(a) * b
    got = quant.cpu().float() * scale.cpu().float().repeat_interleave(128, -1)
    error = (got - wanted).norm() / wanted.norm()
    assert error.item() < 0.04, error.item()
