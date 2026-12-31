"""GLM 5.3 Flash Triton Ascend kernels compared to CPU results."""
import pytest
import torch

from flashinfer import v5_3_flash as flash


pytestmark = [pytest.mark.real_compile, pytest.mark.requires_soc("Ascend950")]


@pytest.fixture(autouse=True)
def rng():
    import torch_npu  # noqa: F401

    pytest.importorskip("triton", reason="install triton-ascend for the 950 kernels")
    return torch.Generator().manual_seed(53)


def _idx(*values):
    return torch.tensor(values, device="npu", dtype=torch.int32)


def test_pack_indices():
    ids = torch.arange(8, dtype=torch.int32).repeat(4, 1)
    pos = torch.tensor([1, 5, 10, 0])
    expected = torch.full((4, 11), -1, dtype=torch.int32)
    for row, n in enumerate([2, 6, 11]):
        expected[row, :n] = torch.arange(n)
    result = flash.pack_keypool_indices(ids.npu(), pos.npu(), _idx(2, 3), 8, 4)
    torch.testing.assert_close(result.cpu()[:, 0], expected)
    ref = torch.full_like(expected, -1)
    ref[1, :4], ref[2, :8] = ids[1, :4], ids[2]
    ref = ref.npu()
    flash.append_causal_tail(ref[:3], pos[:3].npu(), 8, 4)
    torch.testing.assert_close(ref.cpu(), expected)


def test_cache_rows(rng):
    k, gate, pooled = [torch.randn(2, 128, generator=rng).bfloat16() for _ in range(3)]
    tail = torch.zeros(2, 4, 256, device="npu", dtype=k.dtype)
    cache = torch.zeros(2, 128, 1, 128, device="npu", dtype=k.dtype)
    flash.write_keypool_caches(tail, cache, k.npu(), gate.npu(), pooled.npu(), _idx(128, 3),
                               _idx([5, 4]), None, 4, None)
    torch.testing.assert_close(cache.cpu().view(-1, 128)[[128, 3]], pooled)
    rows = torch.cat([k, gate], dim=1)
    torch.testing.assert_close(tail.cpu()[1, [1, 0]], rows)
    buf = flash.prepare_keypool_state(tail, _idx(0), _idx([5, 4, 6, 7]), 4, 4)
    torch.testing.assert_close(buf.cpu()[1, :2], rows)
    torch.testing.assert_close(flash.gather_retained_hidden(k.npu(), _idx(1, 0)).cpu(), k.flip(0))


def test_pool_compress(rng):
    k, g, ape = [torch.randn(4, 128, generator=rng).bfloat16() for _ in range(3)]
    tail = torch.zeros(1, 2, 4, 128, dtype=k.dtype, device="npu")
    cache = torch.zeros(1, 128, 1, 128, dtype=k.dtype, device="npu")
    pos = torch.arange(4).npu()
    flash.glm5_next_kpool_tail_compress_and_write_cache_triton(
        tail, cache, k.npu(), g.npu(), ape.npu(), pos, _idx(4), _idx(4),
        pos, _idx([0]), _idx(-1, -1, -1, 2).long(), 4,
    )
    ref = ((g.float() + ape.float()).softmax(0) * k.float()).sum(0)
    torch.testing.assert_close(cache.cpu()[0, 2, 0].float(), ref, rtol=0.01, atol=0.001)
    torch.testing.assert_close(tail.cpu()[0], torch.stack([k, g]))


def test_pool_indexer(rng):
    cache = torch.zeros(1, 128, 1, 128, dtype=torch.bfloat16)
    cache[0, :3, 0, 0] = torch.tensor([1, 3, 2])
    q = torch.ones(1, 32, 128, dtype=cache.dtype)
    w = torch.ones(1, 32, dtype=cache.dtype)
    ids = flash.glm5_next_lightning_indexer_triton(
        q.npu(), cache.npu(), w.npu(), _idx(1), _idx(3), _idx([0]), _idx(13).long(),
        index_topk=8, index_kpool=4, max_pool_seq_len=128, pack_tail=True,
    )
    assert ids.cpu().flatten().tolist() == list(range(4, 14)) + [-1]
    native, _ = flash.pool_key_indexer_nonempty(
        flash.pool_key_indexer, q.npu(), cache.npu(), w.npu(), _idx(0),
        actual_seq_q=_idx(1), actual_seq_k=_idx(128), block_table=_idx([0]),
        topk=2048, pool_size=4,
    )
    assert torch.equal(native.cpu().flatten()[:128].long().sort().values, torch.arange(128))


def test_conv_state_and_decode(rng):
    x = torch.randn(64, 4096, generator=rng).bfloat16()
    weight = torch.randn(4096, 4, generator=rng).bfloat16()
    cache = torch.zeros((2, 3, 8192), dtype=x.dtype, device="npu")[:, :, ::2]
    for start, end, mode in ((0, 63, 0), (63, 64, 1)):
        y = flash.causal_conv1d(x[start:end].npu(), weight.T.contiguous().npu(), cache,
                                _idx(0, end - start), _idx(1), run_mode=mode, initial_state_mode=_idx(0))
        ref = flash.training.causal_conv1d(x[None, :end].float(), weight.float())[0, start:end]
        torch.testing.assert_close(y.cpu().float(), ref, atol=0.01, rtol=0.01)
        torch.testing.assert_close(cache.cpu()[1], x[end-3:end])


def test_recurrent_io(rng):
    src = torch.randn(1, 4, 4, 128, generator=rng).bfloat16()
    dst = torch.empty_like(src, device="npu")
    flash.write_recurrent_output(src.npu(), dst, _idx(1, 3))
    src[:, 3] = 0
    torch.testing.assert_close(dst.cpu(), src)
    states = torch.randn(3, 4, 128, 128, generator=rng)
    picked = flash.gather_initial_states(states.npu(), _idx(2, 0), _idx(1, 0))
    torch.testing.assert_close(picked.cpu()[0], states[2])
    assert picked.cpu()[1].count_nonzero() == 0


def test_recoverssm(rng):
    q, k, v, g = [(torch.randn(1, 3, 4, 128, generator=rng) * 0.1).bfloat16() for _ in range(4)]
    beta = torch.randn(1, 3, 4, generator=rng).bfloat16()
    a, bias = torch.zeros(4), torch.zeros(512)
    state = torch.zeros(2, 4, 128, 128, device="npu")
    correction = torch.empty(1, 4, 3, 128, device="npu")
    kg = torch.empty(1, 4, 3, 256, dtype=k.dtype, device="npu")
    decay, keys = flash.allocate_kda_verify_caches(kg)
    y = flash.kda_recoverssm_verify(
        q.npu(), k.npu(), v.npu(), g.npu(), beta.npu(), a.npu(), bias.npu(), -5.0, state,
        correction, kg, _idx(0, 3), _idx(1), 3, decay_cache=decay, normalized_key_cache=keys,
    )
    ref, _ = flash.training.kda(q.float(), k.float(), v.float(), g.float(), beta.float(), a, bias)
    torch.testing.assert_close(y.cpu().float(), ref, atol=1e-5, rtol=0.02)
    assert state.cpu().count_nonzero() == 0
