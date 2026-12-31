"""Numerical acceptance, contract, bit-exact 3-op, dynamic-core, and NPUGraph tests for glm_v5.atten_epilogue."""

from types import SimpleNamespace

import pytest

from tests.operator_fixtures import check_public_case, public_cases

OP = "glm_v5.atten_epilogue"
BACKEND = "catlass_dsl"


def _fake_tensor(shape, dtype, *, contiguous=True, device="cpu"):
    return SimpleNamespace(
        shape=tuple(shape),
        dtype=f"torch.{dtype}",
        device=SimpleNamespace(type=device),
        is_contiguous=lambda: contiguous,
    )


def _valid_fake_args(tokens=16):
    return {
        "attn_out": _fake_tensor((tokens, 64, 512), "bfloat16"),
        "w_uv": _fake_tensor((64, 512, 256), "bfloat16"),
        "w_o_nz": _fake_tensor((192, 1024, 16, 32), "float8_e4m3fn"),
        "s_wo": _fake_tensor((512, 6144), "float8_e8m0fnu"),
    }


def _make_npu_weights(torch, torch_npu, dev, *, seed=777):
    from flashinfer.operators.models.glm_v5.atten_epilogue.operator import pack_wo_nz

    gen = torch.Generator(device="cpu").manual_seed(seed)
    w_uv = (torch.randn((64, 512, 256), dtype=torch.float32, generator=gen) * 0.05).to(torch.bfloat16).to(dev)
    wo_bf = (torch.randn((6144, 16384), dtype=torch.float32, generator=gen) * 0.05).to(torch.bfloat16).to(dev)
    wo_nk, swo_nk = torch_npu.npu_dynamic_mx_quant(
        wo_bf, axis=-1, round_mode="rint", dst_type=torch_npu.float8_e4m3fn, block_size=32
    )
    w_o_nz, s_wo = pack_wo_nz(wo_nk, swo_nk)
    wo_kn = wo_nk.t()
    swo_kn = swo_nk.transpose(0, 1)
    return w_uv, w_o_nz, s_wo, wo_kn, swo_kn


def _ref_3op_cann(torch, torch_npu, attn_out, w_uv, wo_kn, swo_kn):
    """3-op CANN reference: BMM(W_UV) -> DynamicMxQuant -> QuantMatmul(W_O)."""
    tokens = int(attn_out.shape[0])
    uv = torch.bmm(attn_out.transpose(0, 1), w_uv).transpose(0, 1).contiguous().view(tokens, 16384)
    aq, asc = torch_npu.npu_dynamic_mx_quant(
        uv, axis=-1, round_mode="rint", dst_type=torch_npu.float8_e4m3fn, block_size=32
    )
    return torch_npu.npu_quant_matmul(
        aq,
        wo_kn,
        swo_kn,
        pertoken_scale=asc,
        output_dtype=torch.bfloat16,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        group_sizes=[1, 1, 32],
    )


# Do not take aot_runtime: it sets FLASHINFER_NPU_JIT_DISABLE=1, disabling
# call-time JIT backends such as catlass_dsl.
@pytest.mark.parametrize("configuration", public_cases(OP, backend=BACKEND))
def test_numerical_acceptance(npu_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration, backend=BACKEND)


def test_atten_epilogue_public_namespace():
    import torch
    import flashinfer
    import flashinfer.npu
    from flashinfer.aclnn._ops import ensure_registered
    from flashinfer.catlass_dsl.models.glm_v5.atten_epilogue import runner as ae_runner
    from flashinfer.glm_v5 import atten_epilogue
    from flashinfer.runtime import GraphCapability, get_global_registry

    assert not hasattr(flashinfer, "atten_epilogue")
    assert "atten_epilogue" not in flashinfer.__all__
    assert flashinfer.v5_4.atten_epilogue is flashinfer.glm_v5.atten_epilogue
    assert "glm_v5" in flashinfer.__all__
    assert "atten_epilogue" in flashinfer.glm_v5.__all__
    assert atten_epilogue is flashinfer.glm_v5.atten_epilogue

    ensure_registered()
    assert not hasattr(torch.ops.flashinfer, "atten_epilogue")
    assert hasattr(torch.ops.flashinfer, "glm_v5_atten_epilogue")
    assert hasattr(torch.ops.flashinfer, "glm_v5_atten_epilogue_out")

    # Meta tensor routing exercises the registered torch.ops custom op + _meta kernel.
    t = 12
    meta_inputs = (
        torch.empty((t, 64, 512), dtype=torch.bfloat16, device="meta"),
        torch.empty((64, 512, 256), dtype=torch.bfloat16, device="meta"),
        torch.empty((192, 1024, 16, 32), dtype=torch.float8_e4m3fn, device="meta"),
        torch.empty((512, 6144), dtype=torch.float8_e8m0fnu, device="meta"),
    )
    mout = atten_epilogue(*meta_inputs)
    assert mout.shape == (t, 6144) and mout.dtype == torch.bfloat16 and mout.device.type == "meta"
    supplied = atten_epilogue(*meta_inputs, out=mout)
    assert supplied is mout

    kernel_id = "catlass_dsl/glm_v5/atten_epilogue/Ascend950"
    descriptor = get_global_registry().get(kernel_id)
    assert descriptor.op == OP
    assert descriptor.target_soc == "Ascend950"
    assert descriptor.graph_capability == GraphCapability.CAPTURE_SAFE
    assert descriptor.graph_replay is not None
    assert descriptor.graph_replay.validated_kernel_id == kernel_id
    assert descriptor.graph_replay.strategy == "none"
    assert (
        "v5_4/tests/test_atten_epilogue.py::test_atten_epilogue_npu_graph_replay"
        in descriptor.graph_replay.validation_tests
    )
    assert flashinfer.npu.graph_requirements(kernel_id) == (GraphCapability.CAPTURE_SAFE, ())
    assert not hasattr(ae_runner, "_WS")


def test_atten_epilogue_contract_validation():
    import torch
    from flashinfer.operators.models.glm_v5.atten_epilogue.cases import unpack_wo_cpu
    from flashinfer.operators.models.glm_v5.atten_epilogue.operator import infer, pack_wo_nz

    inv = infer(_valid_fake_args(tokens=36), None)
    assert tuple(o.shape for o in inv.outputs) == ((36, 6144),)
    assert tuple(o.dtype for o in inv.outputs) == ("bfloat16",)

    # 2D flattened w_o_nz and 3D pair-interleaved s_wo are also accepted.
    args_alt = _valid_fake_args(tokens=16)
    args_alt["w_o_nz"] = _fake_tensor((192, 524288), "uint8")
    args_alt["s_wo"] = _fake_tensor((256, 6144, 2), "uint8")
    assert infer(args_alt, None).outputs[0].shape == (16, 6144)

    # pack_wo_nz round-trip verification.
    wo_raw = torch.randint(0, 127, (6144, 16384), dtype=torch.uint8)
    swo_raw = torch.randint(100, 140, (6144, 512), dtype=torch.uint8)
    wo_nz, s_wo = pack_wo_nz(wo_raw.view(torch.float8_e4m3fn), swo_raw.view(torch.float8_e8m0fnu))
    assert wo_nz.shape == (192, 1024, 16, 32) and wo_nz.dtype == torch.float8_e4m3fn
    assert s_wo.shape == (512, 6144) and s_wo.dtype == torch.float8_e8m0fnu
    wo_unp, swo_unp = unpack_wo_cpu(wo_nz, s_wo)
    assert torch.equal(wo_unp, wo_raw)
    assert torch.equal(swo_unp, swo_raw)

    with pytest.raises(ValueError, match="attn_out"):
        infer(_valid_fake_args(tokens=0), None)

    bad_wo = _valid_fake_args()
    bad_wo["w_o_nz"] = _fake_tensor((6144, 16384), "float8_e4m3fn")
    with pytest.raises(ValueError, match="w_o_nz"):
        infer(bad_wo, None)

    bad_dtype = _valid_fake_args()
    bad_dtype["attn_out"] = _fake_tensor((16, 64, 512), "float16")
    with pytest.raises(TypeError, match="attn_out"):
        infer(bad_dtype, None)

    bad_layout = _valid_fake_args()
    with pytest.raises(ValueError, match="physical layout"):
        infer(bad_layout, {"w_o_nz": "NZ"})


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_atten_epilogue_bit_exact_decode_and_prefill(npu_runtime):
    """Verify bit-exact match (max_abs == 0.0) vs 3-op CANN across all 6 Decode & Prefill regimes."""
    import flashinfer

    torch, torch_npu = npu_runtime
    dev = torch.device("npu", torch.npu.current_device())
    w_uv, w_o_nz, s_wo, wo_kn, swo_kn = _make_npu_weights(torch, torch_npu, dev, seed=801)

    test_tokens = (1, 6, 48, 64, 96, 160, 288, 320, 640, 1024, 2048, 2049, 4096, 4097, 8192)
    max_t = max(test_tokens)
    gen = torch.Generator(device="cpu").manual_seed(802)
    attn_pool = (torch.randn((max_t, 64, 512), dtype=torch.float32, generator=gen) * 0.25).to(torch.bfloat16).to(dev)

    for tokens in test_tokens:
        attn_out = attn_pool[:tokens].contiguous()
        ref = _ref_3op_cann(torch, torch_npu, attn_out, w_uv, wo_kn, swo_kn)
        got = flashinfer.glm_v5.atten_epilogue(attn_out, w_uv, w_o_nz, s_wo, backend=BACKEND)
        torch.npu.synchronize()
        max_abs = float((got.float() - ref.float()).abs().max().item())
        assert max_abs == 0.0, f"T={tokens} mismatch: max_abs={max_abs}"


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_atten_epilogue_out_noncontiguous_and_no_host_sync(npu_runtime, monkeypatch):
    import flashinfer

    torch, torch_npu = npu_runtime
    dev = torch.device("npu", torch.npu.current_device())
    tokens = 24
    w_uv, w_o_nz, s_wo, _, _ = _make_npu_weights(torch, torch_npu, dev, seed=811)
    attn_out = (torch.randn((tokens, 64, 512), dtype=torch.float32) * 0.25).to(torch.bfloat16).to(dev)

    # Warm up first so one-time JIT compilation is excluded from the no-sync check.
    base = flashinfer.glm_v5.atten_epilogue(attn_out, w_uv, w_o_nz, s_wo, backend=BACKEND)
    torch.npu.synchronize()

    # Contiguous preallocated out= must write directly with zero host sync.
    supplied = torch.empty_like(base)

    def unexpected_host_wait(*args, **kwargs):
        pytest.fail("atten_epilogue attempted a host readback or device synchronization")

    with monkeypatch.context() as m:
        m.setattr(torch.Tensor, "cpu", unexpected_host_wait)
        m.setattr(torch.npu, "synchronize", unexpected_host_wait)
        ret = flashinfer.glm_v5.atten_epilogue(attn_out, w_uv, w_o_nz, s_wo, out=supplied, backend=BACKEND)

    assert ret is supplied
    torch.npu.synchronize()
    assert torch.equal(supplied.cpu(), base.cpu())

    # Non-contiguous input slice + non-contiguous out= buffer.
    attn_padded = torch.zeros((tokens * 2, 64, 512), dtype=torch.bfloat16, device=dev)
    attn_padded[::2].copy_(attn_out)
    nc_in = attn_padded[::2]
    assert not nc_in.is_contiguous()
    out_padded = torch.empty((tokens * 2, 6144), dtype=torch.bfloat16, device=dev)
    nc_out = out_padded[::2]
    assert not nc_out.is_contiguous()
    ret_nc = flashinfer.glm_v5.atten_epilogue(nc_in, w_uv, w_o_nz, s_wo, out=nc_out, backend=BACKEND)
    torch.npu.synchronize()
    assert ret_nc is nc_out
    assert torch.equal(nc_out.cpu(), base.cpu())


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("simulated_cubes", [1, 7, 24, 28, 32])
def test_atten_epilogue_dynamic_core_sharding(npu_runtime, monkeypatch, simulated_cubes):
    """Single compiled regime adapts dynamically to arbitrary hardware/stream Cube core budgets."""
    import flashinfer
    from flashinfer.catlass_dsl.models.glm_v5.atten_epilogue import runner as ae_runner

    torch, torch_npu = npu_runtime
    dev = torch.device("npu", torch.npu.current_device())
    hw_cubes = int(torch.npu.get_device_properties(dev).cube_core_num)
    if simulated_cubes > hw_cubes:
        pytest.skip(f"device has {hw_cubes} Cube cores < {simulated_cubes}")

    w_uv, w_o_nz, s_wo, wo_kn, swo_kn = _make_npu_weights(torch, torch_npu, dev, seed=820 + simulated_cubes)
    monkeypatch.setattr(ae_runner, "attention_cores", lambda _npu, _dev: (simulated_cubes, simulated_cubes * 2))

    # Exercise both Decode (T=64) and Prefill (T=2048) under simulated core budget.
    for tokens in (64, 2048):
        attn_out = (torch.randn((tokens, 64, 512), dtype=torch.float32) * 0.25).to(torch.bfloat16).to(dev)
        ref = _ref_3op_cann(torch, torch_npu, attn_out, w_uv, wo_kn, swo_kn)
        got = flashinfer.glm_v5.atten_epilogue(attn_out, w_uv, w_o_nz, s_wo, backend=BACKEND)
        torch.npu.synchronize()
        assert torch.equal(got.cpu(), ref.cpu()), f"cores={simulated_cubes}, T={tokens} mismatch"


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("tokens", [64, 320, 4096])
def test_atten_epilogue_npu_graph_replay(npu_runtime, tokens):
    """Capture glm_v5.atten_epilogue in torch.npu.graph and verify 5 replays match eager bit-for-bit."""
    import flashinfer

    torch, torch_npu = npu_runtime
    dev = torch.device("npu", torch.npu.current_device())
    w_uv, w_o_nz, s_wo, _, _ = _make_npu_weights(torch, torch_npu, dev, seed=850 + tokens)
    g_in = (torch.randn((tokens, 64, 512), dtype=torch.float32) * 0.25).to(torch.bfloat16).to(dev)
    g_out = torch.empty((tokens, 6144), dtype=torch.bfloat16, device=dev)

    stream = torch.npu.Stream(device=dev)
    with torch.npu.stream(stream):
        flashinfer.glm_v5.atten_epilogue(g_in, w_uv, w_o_nz, s_wo, out=g_out, backend=BACKEND)
    stream.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        flashinfer.glm_v5.atten_epilogue(g_in, w_uv, w_o_nz, s_wo, out=g_out, backend=BACKEND)
    stream.synchronize()

    for step in range(5):
        gen = torch.Generator(device="cpu").manual_seed(900 + tokens + step)
        step_in = (torch.randn((tokens, 64, 512), dtype=torch.float32, generator=gen) * 0.25).to(torch.bfloat16).to(dev)
        g_in.copy_(step_in)

        graph.replay()
        torch.npu.synchronize()

        eager = flashinfer.glm_v5.atten_epilogue(step_in, w_uv, w_o_nz, s_wo, backend=BACKEND)
        torch.npu.synchronize()
        assert torch.equal(g_out.cpu(), eager.cpu()), f"T={tokens} step={step} NPUGraph replay mismatch"


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_atten_epilogue_fastpath_cache_and_dynamic_guards(npu_runtime, monkeypatch):
    """Verify unwrapped runner cache, live stream quota tracking, and JIT-disable guard on hot path."""
    import flashinfer
    from flashinfer.catlass_dsl.models.glm_v5.atten_epilogue import runner as ae_runner
    from flashinfer.operators.models.glm_v5.atten_epilogue import entry as ae_entry

    torch, torch_npu = npu_runtime
    dev = torch.device("npu", torch.npu.current_device())
    w_uv, w_o_nz, s_wo, wo_kn, swo_kn = _make_npu_weights(torch, torch_npu, dev, seed=877)
    x = (torch.randn((6, 64, 512), dtype=torch.float32) * 0.25).to(torch.bfloat16).to(dev)
    out = torch.empty((6, 6144), dtype=torch.bfloat16, device=dev)

    ae_entry._RUNNER_CACHE.clear()
    flashinfer.glm_v5.atten_epilogue(x, w_uv, w_o_nz, s_wo, out=out, backend=BACKEND)
    torch.npu.synchronize()

    # _RUNNER_CACHE must store the concrete unwrapped runner, not _first_runner.<locals>.first_launch.
    assert ae_entry._RUNNER_CACHE
    for cached in ae_entry._RUNNER_CACHE.values():
        assert cached is ae_runner.run

    # Live per-stream resource limits must be honored dynamically without stale caching.
    if hasattr(torch.npu, "set_stream_limit") and hasattr(torch.npu, "reset_stream_limit"):
        stream = torch.npu.Stream(device=dev)
        try:
            torch.npu.set_stream_limit(stream, cube_num=8, vector_num=16)
            with torch.npu.stream(stream):
                assert ae_runner._query_cube_cores(dev, dev.index) == 8
                got = flashinfer.glm_v5.atten_epilogue(x, w_uv, w_o_nz, s_wo, backend=BACKEND)
            stream.synchronize()
            ref = _ref_3op_cann(torch, torch_npu, x, w_uv, wo_kn, swo_kn)
            torch.npu.synchronize()
            assert torch.equal(got.cpu(), ref.cpu())
        finally:
            torch.npu.reset_stream_limit(stream)

    # FLASHINFER_NPU_JIT_DISABLE=1 must immediately block the fast runner path.
    with monkeypatch.context() as m:
        m.setenv("FLASHINFER_NPU_JIT_DISABLE", "1")
        with pytest.raises(RuntimeError, match="JIT"):
            ae_runner.run(x, w_uv, w_o_nz, s_wo, out)
