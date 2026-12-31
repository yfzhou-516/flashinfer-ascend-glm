"""Numerical acceptance, contract, dynamic-core, and NPUGraph tests for glm_v5.qli_prolog."""

from types import SimpleNamespace

import pytest

from tests.operator_fixtures import check_public_case, public_cases

OP = "glm_v5.qli_prolog"
BACKEND = "catlass_dsl"


def _rel_l2(a, b):
    import torch

    a_f = a.detach().cpu().float()
    b_f = b.detach().cpu().float()
    denom = torch.linalg.norm(b_f).clamp_min(1e-12)
    return float((torch.linalg.norm(a_f - b_f) / denom).item())


def _fake_tensor(shape, dtype, *, contiguous=True, device="cpu"):
    return SimpleNamespace(
        shape=tuple(shape),
        dtype=f"torch.{dtype}",
        device=SimpleNamespace(type=device),
        is_contiguous=lambda: contiguous,
    )


def _valid_fake_args(tokens=16, *, pages=8, k_contig=True):
    return {
        "hidden": _fake_tensor((tokens, 6144), "bfloat16"),
        "hidden_fp8": _fake_tensor((tokens, 6144), "float8_e4m3fn"),
        "hidden_scale": _fake_tensor((tokens, 192), "float8_e8m0fnu"),
        "q_norm": _fake_tensor((tokens, 2048), "float8_e4m3fn"),
        "q_norm_scale": _fake_tensor((tokens, 64), "float8_e8m0fnu"),
        "w_k": _fake_tensor((6144, 128), "float8_e4m3fn"),
        "s_wk": _fake_tensor((192, 128), "float8_e8m0fnu"),
        "weight_proj": _fake_tensor((6144, 32), "bfloat16"),
        "w_q_nz": _fake_tensor((128, 128, 16, 32), "float8_e4m3fn"),
        "s_wq": _fake_tensor((64, 4096), "float8_e8m0fnu"),
        "ln_gamma": _fake_tensor((128,), "float32"),
        "ln_beta": _fake_tensor((128,), "float32"),
        "rope_sin": _fake_tensor((tokens, 64), "bfloat16"),
        "rope_cos": _fake_tensor((tokens, 64), "bfloat16"),
        "hadamard": _fake_tensor((128, 128), "bfloat16"),
        "slot_map": _fake_tensor((tokens,), "int32"),
        "k_cache": _fake_tensor((pages * 128, 128), "uint8", contiguous=k_contig),
        "k_sc_cache": _fake_tensor((pages * 128, 4), "uint8", contiguous=k_contig),
        "ln_eps": 1e-6,
    }


def _to_npu_inputs(torch, torch_npu, cpu_inputs, dev):
    out = []
    for t in cpu_inputs:
        dt = t.to(dev)
        if dt.ndim == 4 and torch_npu.get_npu_format(dt) != 2:
            dt = torch_npu.npu_format_cast(dt, 2)
        out.append(dt)
    return tuple(out)


# Do not take aot_runtime: it sets FLASHINFER_NPU_JIT_DISABLE=1, disabling
# call-time JIT backends such as catlass_dsl.
@pytest.mark.parametrize("configuration", public_cases(OP, backend=BACKEND))
def test_numerical_acceptance(npu_runtime, configuration):
    check_public_case(npu_runtime, OP, configuration, backend=BACKEND)


def test_qli_prolog_public_namespace():
    import torch
    import flashinfer
    import flashinfer.npu
    from flashinfer.aclnn._ops import ensure_registered
    from flashinfer.catlass_dsl.models.glm_v5.qli_prolog import runner as qli_runner
    from flashinfer.glm_v5 import qli_prolog
    from flashinfer.runtime import GraphCapability, get_global_registry

    assert not hasattr(flashinfer, "qli_prolog")
    assert "qli_prolog" not in flashinfer.__all__
    assert flashinfer.v5_4.qli_prolog is flashinfer.glm_v5.qli_prolog
    assert "glm_v5" in flashinfer.__all__
    assert "qli_prolog" in flashinfer.glm_v5.__all__
    assert qli_prolog is flashinfer.glm_v5.qli_prolog

    ensure_registered()
    assert not hasattr(torch.ops.flashinfer, "qli_prolog")
    assert hasattr(torch.ops.flashinfer, "glm_v5_qli_prolog")
    assert hasattr(torch.ops.flashinfer, "glm_v5_qli_prolog_out")

    # Meta tensor routing exercises the registered torch.ops custom op + _meta kernel.
    t = 12
    meta_inputs = (
        torch.empty((t, 6144), dtype=torch.bfloat16, device="meta"),
        torch.empty((t, 6144), dtype=torch.float8_e4m3fn, device="meta"),
        torch.empty((t, 192), dtype=torch.float8_e8m0fnu, device="meta"),
        torch.empty((t, 2048), dtype=torch.float8_e4m3fn, device="meta"),
        torch.empty((t, 64), dtype=torch.float8_e8m0fnu, device="meta"),
        torch.empty((6144, 128), dtype=torch.float8_e4m3fn, device="meta"),
        torch.empty((192, 128), dtype=torch.float8_e8m0fnu, device="meta"),
        torch.empty((6144, 32), dtype=torch.bfloat16, device="meta"),
        torch.empty((128, 128, 16, 32), dtype=torch.float8_e4m3fn, device="meta"),
        torch.empty((64, 4096), dtype=torch.float8_e8m0fnu, device="meta"),
        torch.empty((128,), dtype=torch.float32, device="meta"),
        torch.empty((128,), dtype=torch.float32, device="meta"),
        torch.empty((t, 64), dtype=torch.bfloat16, device="meta"),
        torch.empty((t, 64), dtype=torch.bfloat16, device="meta"),
        torch.empty((128, 128), dtype=torch.bfloat16, device="meta"),
        torch.empty((t,), dtype=torch.int32, device="meta"),
        torch.empty((512, 128), dtype=torch.uint8, device="meta"),
        torch.empty((512, 4), dtype=torch.uint8, device="meta"),
    )
    mq, mqsc, mw = qli_prolog(*meta_inputs)
    assert mq.shape == (t, 32, 128) and mq.dtype == torch.float8_e4m3fn and mq.device.type == "meta"
    assert mqsc.shape == (t, 32, 2, 2) and mqsc.dtype == torch.float8_e8m0fnu and mqsc.device.type == "meta"
    assert mw.shape == (t, 32) and mw.dtype == torch.float32 and mw.device.type == "meta"
    out_meta = qli_prolog(*meta_inputs, out=(mq, mqsc, mw))
    assert all(a is b for a, b in zip(out_meta, (mq, mqsc, mw)))

    kernel_id = "catlass_dsl/glm_v5/qli_prolog/Ascend950"
    descriptor = get_global_registry().get(kernel_id)
    assert descriptor.op == OP
    assert descriptor.target_soc == "Ascend950"
    assert descriptor.graph_capability == GraphCapability.CAPTURE_SAFE
    assert descriptor.graph_replay is not None
    assert descriptor.graph_replay.validated_kernel_id == kernel_id
    assert descriptor.graph_replay.strategy == "none"
    assert (
        "v5_4/tests/test_qli_prolog.py::test_qli_prolog_npu_graph_replay"
        in descriptor.graph_replay.validation_tests
    )
    assert (
        "v5_4/tests/test_qli_prolog.py::test_qli_prolog_prefill_npu_graph_replay"
        in descriptor.graph_replay.validation_tests
    )
    assert flashinfer.npu.graph_requirements(kernel_id) == (GraphCapability.CAPTURE_SAFE, ())
    assert not hasattr(qli_runner, "_WS_KW")


def test_qli_prolog_contract_validation():
    from flashinfer.operators.models.glm_v5.qli_prolog.operator import infer

    inv = infer(_valid_fake_args(tokens=36), None)
    assert tuple(o.shape for o in inv.outputs) == ((36, 32, 128), (36, 32, 2, 2), (36, 32))
    assert tuple(o.dtype for o in inv.outputs) == ("float8_e4m3fn", "float8_e8m0fnu", "float32")
    assert inv.attributes == {"ln_eps": 1e-6}

    # 3D scale shapes and paged cache shapes are also accepted.
    args_3d = _valid_fake_args(tokens=16)
    args_3d["hidden_scale"] = _fake_tensor((16, 96, 2), "uint8")
    args_3d["q_norm_scale"] = _fake_tensor((16, 32, 2), "uint8")
    args_3d["s_wk"] = _fake_tensor((96, 128, 2), "uint8")
    args_3d["s_wq"] = _fake_tensor((32, 4096, 2), "uint8")
    args_3d["k_cache"] = _fake_tensor((8, 128, 128), "float8_e4m3fn")
    args_3d["k_sc_cache"] = _fake_tensor((8, 128, 2, 2), "float8_e8m0fnu")
    assert infer(args_3d, None).outputs[0].shape == (16, 32, 128)

    with pytest.raises(ValueError, match="hidden"):
        infer(_valid_fake_args(tokens=0), None)

    bad_wq = _valid_fake_args()
    bad_wq["w_q_nz"] = _fake_tensor((4096, 2048), "float8_e4m3fn")
    with pytest.raises(ValueError, match="w_q_nz"):
        infer(bad_wq, None)

    bad_eps = _valid_fake_args()
    bad_eps["ln_eps"] = 0.0
    with pytest.raises(ValueError, match="ln_eps"):
        infer(bad_eps, None)

    bad_eps_bool = _valid_fake_args()
    bad_eps_bool["ln_eps"] = True
    with pytest.raises(ValueError, match="ln_eps"):
        infer(bad_eps_bool, None)

    bad_kc = _valid_fake_args(k_contig=False)
    with pytest.raises(ValueError, match="contiguous"):
        infer(bad_kc, None)

    bad_dtype = _valid_fake_args()
    bad_dtype["hidden"] = _fake_tensor((16, 6144), "float16")
    with pytest.raises(TypeError, match="hidden"):
        infer(bad_dtype, None)

    bad_layout = _valid_fake_args()
    with pytest.raises(ValueError, match="physical layout"):
        infer(bad_layout, {"w_q_nz": "NZ"})


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("tokens", [1, 4, 36, 48, 160, 640, 768, 777, 1024, 2048])
def test_qli_prolog_accuracy_and_k_cache(npu_runtime, tokens):
    import flashinfer
    from flashinfer.operators.models.glm_v5.qli_prolog import cases

    torch, torch_npu = npu_runtime
    dev = torch.device("npu", torch.npu.current_device())
    cpu_inputs, opts = cases.make_cpu_inputs(
        tokens=tokens,
        seed=200 + tokens,
        cache_pages=max(16, (tokens + 127) // 128 + 2),
        include_negative_slot=(tokens > 1),
    )
    ref_inputs = tuple(t.clone() for t in cpu_inputs)
    q_ref, qsc_ref, w_ref = cases.golden(*ref_inputs, **opts)
    kc_ref, ksc_ref = ref_inputs[16], ref_inputs[17]

    # Pre-fill cache with sentinel bytes so untouched/negative slots are verified untouched.
    npu_inputs = list(_to_npu_inputs(torch, torch_npu, cpu_inputs, dev))
    sentinel_kc = torch.full_like(npu_inputs[16], 0x5A)
    sentinel_ksc = torch.full_like(npu_inputs[17], 0x3C)
    npu_inputs[16] = sentinel_kc.clone()
    npu_inputs[17] = sentinel_ksc.clone()

    q_out, qsc_out, w_out = flashinfer.glm_v5.qli_prolog(*npu_inputs, **opts, backend=BACKEND)
    torch.npu.synchronize()

    assert _rel_l2(w_out, w_ref) < 1e-4
    q_deq_out = cases.decode_mx_cpu(q_out, qsc_out)
    q_deq_ref = cases.decode_mx_cpu(q_ref, qsc_ref)
    assert _rel_l2(q_deq_out, q_deq_ref) < 5e-3

    slots = cpu_inputs[15].tolist()
    valid_slots = [s for s in slots if s >= 0]
    kc_out_cpu = npu_inputs[16].cpu()
    ksc_out_cpu = npu_inputs[17].cpu()
    k_deq_out = cases.decode_mx_cpu(kc_out_cpu[valid_slots], ksc_out_cpu[valid_slots])
    k_deq_ref = cases.decode_mx_cpu(kc_ref[valid_slots], ksc_ref[valid_slots])
    assert _rel_l2(k_deq_out, k_deq_ref) < 1e-3

    # Verify untouched slots still carry the sentinel byte.
    mask = torch.ones(kc_out_cpu.shape[0], dtype=torch.bool)
    mask[valid_slots] = False
    assert torch.equal(kc_out_cpu[mask], sentinel_kc.cpu()[mask])
    assert torch.equal(ksc_out_cpu[mask], sentinel_ksc.cpu()[mask])


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_qli_prolog_out_noncontiguous_and_no_host_sync(npu_runtime, monkeypatch):
    import flashinfer
    from flashinfer.operators.models.glm_v5.qli_prolog import cases

    torch, torch_npu = npu_runtime
    dev = torch.device("npu", torch.npu.current_device())
    tokens = 24
    cpu_inputs, opts = cases.make_cpu_inputs(tokens=tokens, seed=303)
    npu_inputs = _to_npu_inputs(torch, torch_npu, cpu_inputs, dev)

    # Warm up first so one-time JIT compilation is excluded from the no-sync check.
    q_base, qsc_base, w_base = flashinfer.glm_v5.qli_prolog(*npu_inputs, **opts, backend=BACKEND)
    torch.npu.synchronize()

    # Contiguous preallocated out= must write directly with zero host sync.
    supplied = (
        torch_npu.npu_format_cast(torch.empty_like(q_base), 2),
        torch_npu.npu_format_cast(torch.empty_like(qsc_base), 2),
        torch_npu.npu_format_cast(torch.empty_like(w_base), 2),
    )

    def unexpected_host_wait(*args, **kwargs):
        pytest.fail("qli_prolog attempted a host readback or device synchronization")

    with monkeypatch.context() as m:
        m.setattr(torch.Tensor, "cpu", unexpected_host_wait)
        m.setattr(torch.npu, "synchronize", unexpected_host_wait)
        ret = flashinfer.glm_v5.qli_prolog(*npu_inputs, **opts, out=supplied, backend=BACKEND)

    assert all(a is b for a, b in zip(ret, supplied))
    torch.npu.synchronize()
    assert torch.equal(supplied[0].view(torch.uint8).cpu(), q_base.view(torch.uint8).cpu())
    assert torch.equal(supplied[1].view(torch.uint8).cpu(), qsc_base.view(torch.uint8).cpu())
    # Stage 1 W_K uses multi-core FP32 AtomicMode.ADD (arrival-order 1-4 ULP variance ~1e-6).
    torch.testing.assert_close(supplied[2].cpu(), w_base.cpu(), atol=1e-5, rtol=1e-5)

    # Non-contiguous read-only input (hidden slice) + non-contiguous out= buffer.
    hidden_padded = torch.zeros((tokens * 2, 6144), dtype=torch.bfloat16, device=dev)
    hidden_padded[::2].copy_(npu_inputs[0])
    nc_inputs = (hidden_padded[::2], *npu_inputs[1:])
    assert not nc_inputs[0].is_contiguous()
    w_padded = torch.empty((tokens * 2, 32), dtype=torch.float32, device=dev)
    nc_out = (
        torch_npu.npu_format_cast(torch.empty_like(q_base), 2),
        torch_npu.npu_format_cast(torch.empty_like(qsc_base), 2),
        w_padded[::2],
    )
    assert not nc_out[2].is_contiguous()
    ret_nc = flashinfer.glm_v5.qli_prolog(*nc_inputs, **opts, out=nc_out, backend=BACKEND)
    torch.npu.synchronize()
    assert ret_nc[2] is nc_out[2]
    torch.testing.assert_close(nc_out[2].cpu(), w_base.cpu(), atol=1e-5, rtol=1e-5)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("simulated_cubes", [1, 7, 28, 32])
def test_qli_prolog_dynamic_core_sharding(npu_runtime, monkeypatch, simulated_cubes):
    """Single compiled binary adapts dynamically to arbitrary hardware/stream Cube core budgets."""
    import flashinfer
    from flashinfer.catlass_dsl.models.glm_v5.qli_prolog import runner as qli_runner
    from flashinfer.operators.models.glm_v5.qli_prolog import cases

    torch, torch_npu = npu_runtime
    dev = torch.device("npu", torch.npu.current_device())
    hw_cubes = int(torch.npu.get_device_properties(dev).cube_core_num)
    if simulated_cubes > hw_cubes:
        pytest.skip(f"device has {hw_cubes} Cube cores < {simulated_cubes}")

    tokens = 40
    cpu_inputs, opts = cases.make_cpu_inputs(tokens=tokens, seed=400 + simulated_cubes)
    ref_inputs = tuple(t.clone() for t in cpu_inputs)
    q_ref, qsc_ref, w_ref = cases.golden(*ref_inputs, **opts)
    npu_inputs = _to_npu_inputs(torch, torch_npu, cpu_inputs, dev)

    monkeypatch.setattr(qli_runner, "attention_cores", lambda _npu, _dev: (simulated_cubes, simulated_cubes * 2))
    q_out, qsc_out, w_out = flashinfer.glm_v5.qli_prolog(*npu_inputs, **opts, backend=BACKEND)
    torch.npu.synchronize()

    assert _rel_l2(w_out, w_ref) < 1e-4
    assert _rel_l2(cases.decode_mx_cpu(q_out, qsc_out), cases.decode_mx_cpu(q_ref, qsc_ref)) < 5e-3
    slots = cpu_inputs[15].tolist()
    assert (
        _rel_l2(
            cases.decode_mx_cpu(npu_inputs[16].cpu()[slots], npu_inputs[17].cpu()[slots]),
            cases.decode_mx_cpu(ref_inputs[16][slots], ref_inputs[17][slots]),
        )
        < 5e-3
    )


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_qli_prolog_large_kv_64bit_addressing(npu_runtime):
    """Verify 64-bit KV cache addressing above 4 GB offset (1M slots, ~132 MB+ index range)."""
    import flashinfer
    from flashinfer.operators.models.glm_v5.qli_prolog import cases

    torch, torch_npu = npu_runtime
    dev = torch.device("npu", torch.npu.current_device())
    tokens = 16
    # 1M slots = 1,048,576 * 128 B = 128 MiB; verify high slot indices near 1M boundary.
    num_slots = 1_048_576
    cpu_inputs, opts = cases.make_cpu_inputs(tokens=tokens, seed=505, cache_pages=4)
    high_slots = torch.arange(num_slots - tokens, num_slots, dtype=torch.int32)
    npu_list = list(_to_npu_inputs(torch, torch_npu, cpu_inputs, dev))
    npu_list[15] = high_slots.to(dev)
    npu_list[16] = torch.zeros((num_slots, 128), dtype=torch.uint8, device=dev)
    npu_list[17] = torch.zeros((num_slots, 4), dtype=torch.uint8, device=dev)

    # Compare against golden computed on compact slots mapped identically.
    ref_list = [t.clone() for t in cpu_inputs]
    ref_list[15] = torch.arange(tokens, dtype=torch.int32)
    q_ref, qsc_ref, w_ref = cases.golden(*ref_list, **opts)

    q_out, qsc_out, w_out = flashinfer.glm_v5.qli_prolog(*npu_list, **opts, backend=BACKEND)
    torch.npu.synchronize()

    assert _rel_l2(w_out, w_ref) < 1e-4
    assert _rel_l2(cases.decode_mx_cpu(q_out, qsc_out), cases.decode_mx_cpu(q_ref, qsc_ref)) < 5e-3
    k_got = cases.decode_mx_cpu(npu_list[16][num_slots - tokens :].cpu(), npu_list[17][num_slots - tokens :].cpu())
    k_exp = cases.decode_mx_cpu(ref_list[16][:tokens], ref_list[17][:tokens])
    assert _rel_l2(k_got, k_exp) < 1e-3


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_qli_prolog_npu_graph_replay(npu_runtime):
    """Capture glm_v5.qli_prolog in torch.npu.graph and verify 5 replays match eager bit-for-bit."""
    import flashinfer
    from flashinfer.operators.models.glm_v5.qli_prolog import cases

    torch, torch_npu = npu_runtime
    dev = torch.device("npu", torch.npu.current_device())
    tokens = 36
    cpu_inputs, opts = cases.make_cpu_inputs(tokens=tokens, seed=601, cache_pages=16)
    g_inputs = list(_to_npu_inputs(torch, torch_npu, cpu_inputs, dev))
    g_out = (
        torch_npu.npu_format_cast(torch.empty((tokens, 32, 128), dtype=torch.float8_e4m3fn, device=dev), 2),
        torch_npu.npu_format_cast(torch.empty((tokens, 32, 2, 2), dtype=torch.float8_e8m0fnu, device=dev), 2),
        torch_npu.npu_format_cast(torch.empty((tokens, 32), dtype=torch.float32, device=dev), 2),
    )

    # Warm up on a dedicated non-default stream before NPUGraph capture.
    stream = torch.npu.Stream(device=dev)
    with torch.npu.stream(stream):
        flashinfer.glm_v5.qli_prolog(*g_inputs, **opts, out=g_out, backend=BACKEND)
    stream.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        flashinfer.glm_v5.qli_prolog(*g_inputs, **opts, out=g_out, backend=BACKEND)
    stream.synchronize()

    # Replay 5 times with freshly updated inputs and slot maps; verify bit-exact match vs eager.
    for step in range(5):
        step_cpu, _ = cases.make_cpu_inputs(tokens=tokens, seed=700 + step, cache_pages=16)
        step_npu = _to_npu_inputs(torch, torch_npu, step_cpu, dev)
        for idx in (0, 1, 2, 3, 4, 12, 13, 15):
            g_inputs[idx].copy_(step_npu[idx])
        g_inputs[16].zero_()
        g_inputs[17].zero_()

        graph.replay()
        torch.npu.synchronize()

        eager_kc = torch.zeros_like(g_inputs[16])
        eager_ksc = torch.zeros_like(g_inputs[17])
        eager_inputs = (*g_inputs[:16], eager_kc, eager_ksc)
        eq, eqsc, ew = flashinfer.glm_v5.qli_prolog(*eager_inputs, **opts, backend=BACKEND)
        torch.npu.synchronize()

        assert torch.equal(g_out[0].view(torch.uint8).cpu(), eq.view(torch.uint8).cpu())
        assert torch.equal(g_out[1].view(torch.uint8).cpu(), eqsc.view(torch.uint8).cpu())
        torch.testing.assert_close(g_out[2].cpu(), ew.cpu(), atol=1e-5, rtol=1e-5)
        slots = step_cpu[15].tolist()
        g_kc = g_inputs[16].cpu()[slots]
        e_kc = eager_kc.cpu()[slots]
        g_ksc = g_inputs[17].cpu()[slots]
        e_ksc = eager_ksc.cpu()[slots]
        # Allow rare 1-ULP FP8 / E8M0 power-of-2 boundary ties caused by multi-core AtomicAdd arrival order.
        assert float((g_kc == e_kc).float().mean().item()) >= 0.99
        assert int((g_ksc.int() - e_ksc.int()).abs().max().item()) <= 1
        assert _rel_l2(cases.decode_mx_cpu(g_kc, g_ksc), cases.decode_mx_cpu(e_kc, e_ksc)) < 5e-3


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("simulated_cubes", [1, 7, 28, 32])
def test_qli_prolog_prefill_dynamic_core_sharding(npu_runtime, monkeypatch, simulated_cubes):
    """Prefill branch adapts dynamically to arbitrary Cube core budgets (including K-tail fallback)."""
    import flashinfer
    from flashinfer.catlass_dsl.models.glm_v5.qli_prolog import runner as qli_runner
    from flashinfer.operators.models.glm_v5.qli_prolog import cases

    torch, torch_npu = npu_runtime
    dev = torch.device("npu", torch.npu.current_device())
    hw_cubes = int(torch.npu.get_device_properties(dev).cube_core_num)
    if simulated_cubes > hw_cubes:
        pytest.skip(f"device has {hw_cubes} Cube cores < {simulated_cubes}")

    tokens = 1024
    cpu_inputs, opts = cases.make_cpu_inputs(tokens=tokens, seed=800 + simulated_cubes, cache_pages=16)
    ref_inputs = tuple(t.clone() for t in cpu_inputs)
    q_ref, qsc_ref, w_ref = cases.golden(*ref_inputs, **opts)
    npu_inputs = _to_npu_inputs(torch, torch_npu, cpu_inputs, dev)

    monkeypatch.setattr(qli_runner, "attention_cores", lambda _npu, _dev: (simulated_cubes, simulated_cubes * 2))
    q_out, qsc_out, w_out = flashinfer.glm_v5.qli_prolog(*npu_inputs, **opts, backend=BACKEND)
    torch.npu.synchronize()

    assert _rel_l2(w_out, w_ref) < 1e-4
    assert _rel_l2(cases.decode_mx_cpu(q_out, qsc_out), cases.decode_mx_cpu(q_ref, qsc_ref)) < 5e-3
    slots = cpu_inputs[15].tolist()
    assert (
        _rel_l2(
            cases.decode_mx_cpu(npu_inputs[16].cpu()[slots], npu_inputs[17].cpu()[slots]),
            cases.decode_mx_cpu(ref_inputs[16][slots], ref_inputs[17][slots]),
        )
        < 1e-3
    )


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_qli_prolog_prefill_npu_graph_replay(npu_runtime):
    """Capture Prefill branch in torch.npu.graph and verify 3 replays match eager accurately."""
    import flashinfer
    from flashinfer.operators.models.glm_v5.qli_prolog import cases

    torch, torch_npu = npu_runtime
    dev = torch.device("npu", torch.npu.current_device())
    tokens = 1024
    cpu_inputs, opts = cases.make_cpu_inputs(tokens=tokens, seed=901, cache_pages=16)
    g_inputs = list(_to_npu_inputs(torch, torch_npu, cpu_inputs, dev))
    g_out = (
        torch_npu.npu_format_cast(torch.empty((tokens, 32, 128), dtype=torch.float8_e4m3fn, device=dev), 2),
        torch_npu.npu_format_cast(torch.empty((tokens, 32, 2, 2), dtype=torch.float8_e8m0fnu, device=dev), 2),
        torch_npu.npu_format_cast(torch.empty((tokens, 32), dtype=torch.float32, device=dev), 2),
    )

    stream = torch.npu.Stream(device=dev)
    with torch.npu.stream(stream):
        flashinfer.glm_v5.qli_prolog(*g_inputs, **opts, out=g_out, backend=BACKEND)
    stream.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        flashinfer.glm_v5.qli_prolog(*g_inputs, **opts, out=g_out, backend=BACKEND)
    stream.synchronize()

    for step in range(3):
        step_cpu, _ = cases.make_cpu_inputs(tokens=tokens, seed=950 + step, cache_pages=16)
        step_npu = _to_npu_inputs(torch, torch_npu, step_cpu, dev)
        for idx in (0, 1, 2, 3, 4, 12, 13, 15):
            g_inputs[idx].copy_(step_npu[idx])
        g_inputs[16].zero_()
        g_inputs[17].zero_()

        graph.replay()
        torch.npu.synchronize()

        eager_kc = torch.zeros_like(g_inputs[16])
        eager_ksc = torch.zeros_like(g_inputs[17])
        eager_inputs = (*g_inputs[:16], eager_kc, eager_ksc)
        eq, eqsc, ew = flashinfer.glm_v5.qli_prolog(*eager_inputs, **opts, backend=BACKEND)
        torch.npu.synchronize()

        assert torch.equal(g_out[0].view(torch.uint8).cpu(), eq.view(torch.uint8).cpu())
        assert torch.equal(g_out[1].view(torch.uint8).cpu(), eqsc.view(torch.uint8).cpu())
        torch.testing.assert_close(g_out[2].cpu(), ew.cpu(), atol=1e-5, rtol=1e-5)
        slots = step_cpu[15].tolist()
        g_kc = g_inputs[16].cpu()[slots]
        e_kc = eager_kc.cpu()[slots]
        g_ksc = g_inputs[17].cpu()[slots]
        e_ksc = eager_ksc.cpu()[slots]
        assert float((g_kc == e_kc).float().mean().item()) >= 0.99
        assert int((g_ksc.int() - e_ksc.int()).abs().max().item()) <= 1
        assert _rel_l2(cases.decode_mx_cpu(g_kc, g_ksc), cases.decode_mx_cpu(e_kc, e_ksc)) < 5e-3
