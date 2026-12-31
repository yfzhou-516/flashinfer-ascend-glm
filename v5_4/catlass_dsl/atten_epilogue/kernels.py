"""CATLASS DSL kernels for GLM V5 fused attention epilogue (Ascend 950 DT & PR).

Universal Ascend 950DT / 950PR single-kernel fused attention epilogue (no residual add):
  1. Exact-Head 2-Half Streaming Stage A -> Stage B (zero exposed q_done stall):
     Dynamically chooses Half-0 head count aligned to both Cube core count and
     4-head (1024-col) K-tiles so Half 0 Vector quant + MTE3 overlaps Cube Stage A
     Half 1 and Half 1 overlaps Stage B K=0..split_k_step.
  2. Pipelined Stage A: double-buffered UB_UV (zero-balanced 2-credit uv_rdy),
     attn_out prefetch, cross-half W_UV prefetch, pipelined BF16 mmad, paired-256
     SIMD MXFP8 dynamic quantization, and double-buffered UB output.
  3. Adaptive 6-Regime Stage B:
     - Decode / Medium-T (``atten_epilogue_decode_kernel``, T < 2048): 5 regimes
       covering Sym K=1024, Asym KB=1024/KA=512, Sym K=512, Asym KB=512/KA=256/IK=64,
       and 2D L2-swizzled multi-pass K=512.
     - Prefill (``atten_epilogue_prefill_kernel``, T >= 2048): in-kernel CHUNK_M=4096
       loop capping workspace at 66 MiB (100% L2-resident up to 512K+ tokens),
       M_UV_MAX=128, full-L0C M=256xN=256 (24 N-strips), Asym KB=512/KA=256/IK=128,
       and 2D tile-group L2 swizzle (SWIZ_GM=8).
  4. Direct L0C->GM Fixpipe, bit-exact with CANN 3-op reference, and NPUGraph safe.
"""
# CATLASS-DSL scalar clamping uses explicit branches rather than Python min/max builtins.
# pylint: disable=consider-using-min-builtin,consider-using-max-builtin

from catlass import tla

from flashinfer.operators.models.glm_v5.atten_epilogue.operator import (
    D_KV,
    D_V,
    HEADS,
    HIDDEN as H_OUT,
    MX_GROUP as MX_G,
    U_DIM,
    U_SC,
    WO_N_BLOCKS,
)

BF16 = tla.BFloat16
F32 = tla.Float32
FP8 = tla.Float8E4M3FN
E8 = tla.Float8E8M0
U8 = tla.UInt8
U16 = tla.UInt16

RNE = tla.params.RoundMode.CAST_RINT
QUANT_FP8 = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO, round_mode=RNE, sat_mode=tla.params.SatMode.SAT)
QUANT_FP8_ODD = tla.params.CastParams(reg_slot=tla.params.RegSlot.ONE, round_mode=RNE, sat_mode=tla.params.SatMode.SAT)
LOAD_INTLV_BF16 = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B16)
PACK_FP8 = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B16)
STORE_SCALE = tla.params.UnalignStoreParams()


@tla.jit
def _row(ptr, m, n, stride):
    return tla.make_tensor(
        ptr, tla.make_layout(tla.make_shape(m, n), tla.make_stride(stride, 1), layoutTag=tla.arch.RowMajor)
    )


@tla.jit
def _sub(tensor, r, c, m, n):
    return tla.get_tile(tensor, tla.make_coord(r, c), tla.make_shape(m, n))


@tla.jit
def _quant256_rows_ub(src_bf16_ptr, dst_fp8_u8_ptr, dst_sc_u8_ptr, m_cnt):
    """Quantize [m_cnt, 128] BF16 in UB -> [m_cnt, 128] FP8 + [m_cnt, 4] E8M0 (32B-strided per row).

    Processes 2 rows (256 BF16 = 8 MX groups) per SIMD iteration via interleaved load + dual FP8 cast.
    """
    n_pairs = m_cnt // 2
    has_odd = m_cnt % 2
    max_elems = m_cnt * 128
    src_1d = _row(src_bf16_ptr, 1, max_elems, max_elems)
    q_1d = _row(dst_fp8_u8_ptr, 1, max_elems, max_elems)
    src_2d = _row(src_bf16_ptr, m_cnt, 128, 128)
    q_2d = _row(dst_fp8_u8_ptr, m_cnt, 128, 128)
    sc_t = _row(dst_sc_u8_ptr, m_cnt, 32, 32)
    with tla.vec.func(mode="simd"):
        lanes = tla.arange(dtype=tla.Int16).bitcast(U16)
        groups256 = tla.shift_right(lanes, 4)
        idx_r1 = tla.bitwise_and(tla.add(lanes, tla.full(4, dtype=U16)), tla.full(7, dtype=U16))
        abs_mask = tla.full(0x7FFF, dtype=U16)
        mask16 = tla.create_mask(pattern=tla.mask.ALL, dtype=U16)
        emax = tla.full(8, dtype=U16)
        c254 = tla.full(254, dtype=U16)
        c7f80 = tla.full(0x7F80, dtype=U16)
        c255 = tla.full(255, dtype=U16)
        c_pos448 = tla.full(448.0, dtype=BF16)
        c_neg448 = tla.full(-448.0, dtype=BF16)

        for p in tla.range(0, n_pairs):
            j = p * 256
            r0 = p * 2
            pair = _sub(src_1d, 0, j, 1, 256).load(params=LOAD_INTLV_BF16)
            even, odd = pair[0], pair[1]
            abs_ev = tla.bitwise_and(even.bitcast(U16), abs_mask)
            abs_od = tla.bitwise_and(odd.bitcast(U16), abs_mask)
            maximum = tla.max(abs_ev, abs_od).reduce(tla.ReductionOp.MAX, mode=tla.ReduceMode.INTRA_BLOCK, mask=mask16)
            exponent = tla.shift_right(maximum, 7)
            scale = tla.sub(tla.max(exponent, emax), emax)
            inverse = tla.shift_left(tla.sub(c254, scale), 7)
            gain = tla.gather(inverse, groups256).bitcast(BF16)
            s_ev = tla.min(tla.max(tla.mul(even, gain), c_neg448), c_pos448)
            s_od = tla.min(tla.max(tla.mul(odd, gain), c_neg448), c_pos448)
            q_ev = s_ev.to(FP8, QUANT_FP8).bitcast(U8)
            q_od = s_od.to(FP8, QUANT_FP8_ODD).bitcast(U8)
            _sub(q_1d, 0, j, 1, 256).store(tla.bitwise_or(q_ev, q_od))
            nan = tla.cmp(maximum, c7f80, "gt")
            scale = tla.where(nan, c255, scale)
            sc_r0, _ = tla.deinterleave(scale.bitcast(U8), scale.bitcast(U8))
            _sub(sc_t, r0, 0, 1, 4).store(sc_r0, params=STORE_SCALE)
            scale_hi = tla.gather(scale, idx_r1)
            sc_r1, _ = tla.deinterleave(scale_hi.bitcast(U8), scale_hi.bitcast(U8))
            _sub(sc_t, r0 + 1, 0, 1, 4).store(sc_r1, params=STORE_SCALE)

        if has_odd == 1:
            r_last = m_cnt - 1
            group_idx128 = tla.shift_right(lanes, 5)
            x = _sub(src_2d, r_last, 0, 1, 128).load()
            ax = tla.bitwise_and(x.bitcast(U16), abs_mask)
            ev, od = tla.deinterleave(ax, ax)
            maximum_o = tla.max(ev, od).reduce(tla.ReductionOp.MAX, mode=tla.ReduceMode.INTRA_BLOCK, mask=mask16)
            exponent_o = tla.shift_right(maximum_o, 7)
            scale_o = tla.sub(tla.max(exponent_o, emax), emax)
            inverse_o = tla.shift_left(tla.gather(tla.sub(c254, scale_o), group_idx128), 7)
            scaled_o = tla.min(tla.max(tla.mul(x, inverse_o.bitcast(BF16)), c_neg448), c_pos448)
            packed_o = scaled_o.to(FP8, QUANT_FP8).bitcast(U8)
            _sub(q_2d, r_last, 0, 1, 128).store(packed_o, params=PACK_FP8)
            nan_o = tla.cmp(maximum_o, c7f80, "gt")
            scale_o = tla.where(nan_o, c255, scale_o)
            sc_bytes_o, _ = tla.deinterleave(scale_o.bitcast(U8), scale_o.bitcast(U8))
            _sub(sc_t, r_last, 0, 1, 4).store(sc_bytes_o, params=STORE_SCALE)

        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _run_wo_strip_sym(
    gm_aq,
    gm_asc,
    gm_wo,
    gm_swo,
    gm_out,
    l1,
    l0a,
    l0b,
    l0c,
    flags,
    c0_free,
    c1_free,
    m_start,
    m_cnt,
    col_start,
    strip_n,
    q_for_cube,
    need_wait_q,
    split_k_step,
    bypass_wo: tla.Constexpr[bool],
    bypass_swo: tla.Constexpr[bool],
    K_TILE: tla.Constexpr[int],
    INNER_K: tla.Constexpr[int],
    A_SZ: tla.Constexpr[int],
    SA_SZ: tla.Constexpr[int],
    B_SZ: tla.Constexpr[int],
    SB_SZ: tla.Constexpr[int],
):
    """Symmetric K_TILE Stage B strip (K_TILE_B == K_TILE_A) -> direct L0C->GM Fixpipe."""
    ab0, ab1, l0_r0, l0_r1, l1_0, l1_1, l0_f0, l0_f1 = flags
    K_STEPS = U_DIM // K_TILE
    SK = K_TILE // MX_G
    ISK = INNER_K // MX_G
    N_PAIRS = (K_TILE // INNER_K) // 2
    m_cube = ((m_cnt + 15) // 16) * 16
    wo_cp = tla.params.CachePolicy.DISABLE if bypass_wo else None
    swo_cp = tla.params.CachePolicy.DISABLE if bypass_swo else None

    HALF = A_SZ + SA_SZ + B_SZ + SB_SZ
    l1a0 = tla.make_tensor(tla.recast_ptr(l1, dtype=FP8), tla.make_layout_with_tag((m_cnt, K_TILE), FP8, tla.arch.zN))
    l1sa0 = tla.make_tensor(
        tla.recast_ptr(l1 + A_SZ, dtype=E8), tla.make_layout_with_tag((m_cnt, SK), E8, tla.arch.zZMxScale)
    )
    l1b0 = tla.make_tensor(
        tla.recast_ptr(l1 + A_SZ + SA_SZ, dtype=FP8), tla.make_layout_with_tag((K_TILE, strip_n), FP8, tla.arch.zN)
    )
    l1sb0 = tla.make_tensor(
        tla.recast_ptr(l1 + A_SZ + SA_SZ + B_SZ, dtype=E8),
        tla.make_layout_with_tag((SK, strip_n), E8, tla.arch.nNMxScale),
    )

    l1a1 = tla.make_tensor(
        tla.recast_ptr(l1 + HALF, dtype=FP8), tla.make_layout_with_tag((m_cnt, K_TILE), FP8, tla.arch.zN)
    )
    l1sa1 = tla.make_tensor(
        tla.recast_ptr(l1 + HALF + A_SZ, dtype=E8), tla.make_layout_with_tag((m_cnt, SK), E8, tla.arch.zZMxScale)
    )
    l1b1 = tla.make_tensor(
        tla.recast_ptr(l1 + HALF + A_SZ + SA_SZ, dtype=FP8),
        tla.make_layout_with_tag((K_TILE, strip_n), FP8, tla.arch.zN),
    )
    l1sb1 = tla.make_tensor(
        tla.recast_ptr(l1 + HALF + A_SZ + SA_SZ + B_SZ, dtype=E8),
        tla.make_layout_with_tag((SK, strip_n), E8, tla.arch.nNMxScale),
    )

    t_l0a0 = tla.make_tensor(
        tla.recast_ptr(l0a, dtype=FP8), tla.make_layout_with_tag((m_cnt, INNER_K), FP8, tla.arch.zN)
    )
    t_l0a1 = tla.make_tensor(
        tla.recast_ptr(l0a + 32768, dtype=FP8), tla.make_layout_with_tag((m_cnt, INNER_K), FP8, tla.arch.zN)
    )
    t_l0b0 = tla.make_tensor(
        tla.recast_ptr(l0b, dtype=FP8), tla.make_layout_with_tag((INNER_K, strip_n), FP8, tla.arch.nZ)
    )
    t_l0b1 = tla.make_tensor(
        tla.recast_ptr(l0b + 32768, dtype=FP8), tla.make_layout_with_tag((INNER_K, strip_n), FP8, tla.arch.nZ)
    )

    acc = tla.make_tensor(l0c, tla.make_layout_with_tag((m_cube, strip_n), F32, tla.arch.L0Clayout))

    # Issue W_O + S_WO HBM prefetch immediately
    tla.copy(l1b0, _sub(gm_wo, 0, col_start, K_TILE, strip_n), cache_policy=wo_cp)
    tla.copy(l1sb0, _sub(gm_swo, 0, col_start, SK, strip_n), cache_policy=swo_cp)
    tla.copy(l1b1, _sub(gm_wo, K_TILE, col_start, K_TILE, strip_n), cache_policy=wo_cp)
    tla.copy(l1sb1, _sub(gm_swo, SK, col_start, SK, strip_n), cache_policy=swo_cp)

    if need_wait_q == 1:
        tla.wait_flag(l0_f0)
        tla.wait_flag(l0_f1)
        tla.wait_flag(c0_free)
        tla.wait_flag(c1_free)
        tla.cross_core_wait_flag(q_for_cube, tla.pipes.MTE2, aiv_id=0)

    tla.copy(l1a0, _sub(gm_aq, m_start, 0, m_cnt, K_TILE))
    tla.copy(l1sa0, _sub(gm_asc, m_start, 0, m_cnt, SK))
    tla.set_flag(ab0)
    tla.copy(l1a1, _sub(gm_aq, m_start, K_TILE, m_cnt, K_TILE))
    tla.copy(l1sa1, _sub(gm_asc, m_start, SK, m_cnt, SK))
    tla.set_flag(ab1)

    tla.set_flag(l0_f0)
    tla.set_flag(l0_f1)
    for kk in tla.range(0, K_STEPS, 1):
        nxt2 = kk + 2
        if kk % 2 == 0:
            tla.wait_flag(ab0)
            for pair in tla.range_constexpr(N_PAIRS):
                ik0 = pair * 2
                ik1 = ik0 + 1
                tla.wait_flag(l0_f0)
                tla.copy(
                    t_l0a0,
                    _sub(l1a0, 0, ik0 * INNER_K, m_cnt, INNER_K),
                    scale=_sub(l1sa0, 0, ik0 * ISK, m_cnt, ISK),
                )
                tla.copy(
                    t_l0b0,
                    _sub(l1b0, ik0 * INNER_K, 0, INNER_K, strip_n),
                    scale=_sub(l1sb0, ik0 * ISK, 0, ISK, strip_n),
                )
                tla.set_flag(l0_r0)
                tla.wait_flag(l0_f1)
                tla.copy(
                    t_l0a1,
                    _sub(l1a0, 0, ik1 * INNER_K, m_cnt, INNER_K),
                    scale=_sub(l1sa0, 0, ik1 * ISK, m_cnt, ISK),
                )
                tla.copy(
                    t_l0b1,
                    _sub(l1b0, ik1 * INNER_K, 0, INNER_K, strip_n),
                    scale=_sub(l1sb0, ik1 * ISK, 0, ISK, strip_n),
                )
                tla.set_flag(l0_r1)
                if tla.const_expr(pair == N_PAIRS - 1):
                    tla.set_flag(l1_0)
                    if nxt2 < K_STEPS:
                        tla.wait_flag(l1_0)
                        tla.copy(l1b0, _sub(gm_wo, nxt2 * K_TILE, col_start, K_TILE, strip_n), cache_policy=wo_cp)
                        tla.copy(l1sb0, _sub(gm_swo, nxt2 * SK, col_start, SK, strip_n), cache_policy=swo_cp)
                        if need_wait_q == 1 and nxt2 == split_k_step:
                            tla.cross_core_wait_flag(q_for_cube, tla.pipes.MTE2, aiv_id=0)
                        tla.copy(l1a0, _sub(gm_aq, m_start, nxt2 * K_TILE, m_cnt, K_TILE))
                        tla.copy(l1sa0, _sub(gm_asc, m_start, nxt2 * SK, m_cnt, SK))
                        tla.set_flag(ab0)
                tla.wait_flag(l0_r0)
                tla.mmad_mx(acc, t_l0a0, t_l0b0, init_c=(kk == 0 and pair == 0), unit_flag=0b10)
                tla.set_flag(l0_f0)
                tla.wait_flag(l0_r1)
                tla.mmad_mx(acc, t_l0a1, t_l0b1, init_c=False, unit_flag=0b10)
                tla.set_flag(l0_f1)
        else:
            tla.wait_flag(ab1)
            for pair in tla.range_constexpr(N_PAIRS):
                ik0 = pair * 2
                ik1 = ik0 + 1
                tla.wait_flag(l0_f0)
                tla.copy(
                    t_l0a0,
                    _sub(l1a1, 0, ik0 * INNER_K, m_cnt, INNER_K),
                    scale=_sub(l1sa1, 0, ik0 * ISK, m_cnt, ISK),
                )
                tla.copy(
                    t_l0b0,
                    _sub(l1b1, ik0 * INNER_K, 0, INNER_K, strip_n),
                    scale=_sub(l1sb1, ik0 * ISK, 0, ISK, strip_n),
                )
                tla.set_flag(l0_r0)
                tla.wait_flag(l0_f1)
                tla.copy(
                    t_l0a1,
                    _sub(l1a1, 0, ik1 * INNER_K, m_cnt, INNER_K),
                    scale=_sub(l1sa1, 0, ik1 * ISK, m_cnt, ISK),
                )
                tla.copy(
                    t_l0b1,
                    _sub(l1b1, ik1 * INNER_K, 0, INNER_K, strip_n),
                    scale=_sub(l1sb1, ik1 * ISK, 0, ISK, strip_n),
                )
                tla.set_flag(l0_r1)
                if tla.const_expr(pair == N_PAIRS - 1):
                    tla.set_flag(l1_1)
                    if nxt2 < K_STEPS:
                        tla.wait_flag(l1_1)
                        tla.copy(l1b1, _sub(gm_wo, nxt2 * K_TILE, col_start, K_TILE, strip_n), cache_policy=wo_cp)
                        tla.copy(l1sb1, _sub(gm_swo, nxt2 * SK, col_start, SK, strip_n), cache_policy=swo_cp)
                        if need_wait_q == 1 and nxt2 == split_k_step:
                            tla.cross_core_wait_flag(q_for_cube, tla.pipes.MTE2, aiv_id=0)
                        tla.copy(l1a1, _sub(gm_aq, m_start, nxt2 * K_TILE, m_cnt, K_TILE))
                        tla.copy(l1sa1, _sub(gm_asc, m_start, nxt2 * SK, m_cnt, SK))
                        tla.set_flag(ab1)
                tla.wait_flag(l0_r0)
                tla.mmad_mx(acc, t_l0a0, t_l0b0, init_c=False, unit_flag=0b10)
                tla.set_flag(l0_f0)
                tla.wait_flag(l0_r1)
                is_end = kk == K_STEPS - 1 and pair == N_PAIRS - 1
                tla.mmad_mx(acc, t_l0a1, t_l0b1, init_c=False, unit_flag=0b11 if is_end else 0b10)
                tla.set_flag(l0_f1)
    tla.wait_flag(l1_0)
    tla.wait_flag(l1_1)
    tla.wait_flag(l0_f0)
    tla.wait_flag(l0_f1)

    gm_c_t = _sub(gm_out, m_start, col_start, m_cnt, strip_n)
    tla.copy(gm_c_t, acc, tla.params.CopyL0C2DstParams(unit_flag=0b11))


@tla.jit
def _run_wo_strip_asym(
    gm_aq,
    gm_asc,
    gm_wo,
    gm_swo,
    gm_out,
    l1,
    l0a,
    l0b,
    l0c,
    flags,
    c0_free,
    c1_free,
    m_start,
    m_start_out,
    m_cnt,
    col_start,
    strip_n,
    q_for_cube,
    need_wait_q,
    split_k_step_a,
    bypass_wo: tla.Constexpr[bool],
    bypass_swo: tla.Constexpr[bool],
    K_TILE_B: tla.Constexpr[int],
    K_TILE_A: tla.Constexpr[int],
    INNER_K: tla.Constexpr[int],
    A_SZ: tla.Constexpr[int],
    SA_SZ: tla.Constexpr[int],
    B_SZ: tla.Constexpr[int],
    SB_SZ: tla.Constexpr[int],
):
    """Asymmetric K_TILE_B = 2 * K_TILE_A Stage B strip (e.g. 1024/512 or 512/256).

    Issues A prefetch before B prefetch on MTE2 so A never stalls behind B.
    """
    ab0, ab1, l0_r0, l0_r1, l1_0, l1_1, l0_f0, l0_f1, f_b0, f_b1, f_lb0, f_lb1 = flags
    KA_STEPS = U_DIM // K_TILE_A
    KB_STEPS = U_DIM // K_TILE_B
    SKA = K_TILE_A // MX_G
    SKB = K_TILE_B // MX_G
    ISK = INNER_K // MX_G
    N_PAIRS = (K_TILE_A // INNER_K) // 2
    m_cube = ((m_cnt + 15) // 16) * 16
    wo_cp = tla.params.CachePolicy.DISABLE if bypass_wo else None
    swo_cp = tla.params.CachePolicy.DISABLE if bypass_swo else None

    A_TOT = A_SZ + SA_SZ
    B_TOT = B_SZ + SB_SZ
    l1a0 = tla.make_tensor(tla.recast_ptr(l1, dtype=FP8), tla.make_layout_with_tag((m_cnt, K_TILE_A), FP8, tla.arch.zN))
    l1sa0 = tla.make_tensor(
        tla.recast_ptr(l1 + A_SZ, dtype=E8), tla.make_layout_with_tag((m_cnt, SKA), E8, tla.arch.zZMxScale)
    )
    l1a1 = tla.make_tensor(
        tla.recast_ptr(l1 + A_TOT, dtype=FP8), tla.make_layout_with_tag((m_cnt, K_TILE_A), FP8, tla.arch.zN)
    )
    l1sa1 = tla.make_tensor(
        tla.recast_ptr(l1 + A_TOT + A_SZ, dtype=E8), tla.make_layout_with_tag((m_cnt, SKA), E8, tla.arch.zZMxScale)
    )

    B_BASE = 2 * A_TOT
    l1b0 = tla.make_tensor(
        tla.recast_ptr(l1 + B_BASE, dtype=FP8), tla.make_layout_with_tag((K_TILE_B, strip_n), FP8, tla.arch.zN)
    )
    l1sb0 = tla.make_tensor(
        tla.recast_ptr(l1 + B_BASE + B_SZ, dtype=E8),
        tla.make_layout_with_tag((SKB, strip_n), E8, tla.arch.nNMxScale),
    )
    l1b1 = tla.make_tensor(
        tla.recast_ptr(l1 + B_BASE + B_TOT, dtype=FP8),
        tla.make_layout_with_tag((K_TILE_B, strip_n), FP8, tla.arch.zN),
    )
    l1sb1 = tla.make_tensor(
        tla.recast_ptr(l1 + B_BASE + B_TOT + B_SZ, dtype=E8),
        tla.make_layout_with_tag((SKB, strip_n), E8, tla.arch.nNMxScale),
    )

    t_l0a0 = tla.make_tensor(
        tla.recast_ptr(l0a, dtype=FP8), tla.make_layout_with_tag((m_cnt, INNER_K), FP8, tla.arch.zN)
    )
    t_l0a1 = tla.make_tensor(
        tla.recast_ptr(l0a + 32768, dtype=FP8), tla.make_layout_with_tag((m_cnt, INNER_K), FP8, tla.arch.zN)
    )
    t_l0b0 = tla.make_tensor(
        tla.recast_ptr(l0b, dtype=FP8), tla.make_layout_with_tag((INNER_K, strip_n), FP8, tla.arch.nZ)
    )
    t_l0b1 = tla.make_tensor(
        tla.recast_ptr(l0b + 32768, dtype=FP8), tla.make_layout_with_tag((INNER_K, strip_n), FP8, tla.arch.nZ)
    )
    acc = tla.make_tensor(l0c, tla.make_layout_with_tag((m_cube, strip_n), F32, tla.arch.L0Clayout))

    # Issue B0 immediately, drain Stage A & Half-0 barrier, then A0/A1, then B1
    tla.copy(l1b0, _sub(gm_wo, 0, col_start, K_TILE_B, strip_n), cache_policy=wo_cp)
    tla.copy(l1sb0, _sub(gm_swo, 0, col_start, SKB, strip_n), cache_policy=swo_cp)
    tla.set_flag(f_b0)
    if need_wait_q == 1:
        tla.wait_flag(l0_f0)
        tla.wait_flag(l0_f1)
        tla.wait_flag(c0_free)
        tla.wait_flag(c1_free)
        tla.cross_core_wait_flag(q_for_cube, tla.pipes.MTE2, aiv_id=0)
    tla.copy(l1a0, _sub(gm_aq, m_start, 0, m_cnt, K_TILE_A))
    tla.copy(l1sa0, _sub(gm_asc, m_start, 0, m_cnt, SKA))
    tla.set_flag(ab0)
    tla.copy(l1a1, _sub(gm_aq, m_start, K_TILE_A, m_cnt, K_TILE_A))
    tla.copy(l1sa1, _sub(gm_asc, m_start, SKA, m_cnt, SKA))
    tla.set_flag(ab1)
    tla.copy(l1b1, _sub(gm_wo, K_TILE_B, col_start, K_TILE_B, strip_n), cache_policy=wo_cp)
    tla.copy(l1sb1, _sub(gm_swo, SKB, col_start, SKB, strip_n), cache_policy=swo_cp)
    tla.set_flag(f_b1)

    tla.set_flag(l0_f0)
    tla.set_flag(l0_f1)
    for kb in tla.range(0, KB_STEPS, 1):
        nxt_b = kb + 2
        if kb % 2 == 0:
            tla.wait_flag(f_b0)
            ka0 = kb * 2
            nxt_a0 = ka0 + 2
            tla.wait_flag(ab0)
            for pair in tla.range_constexpr(N_PAIRS):
                ik0 = pair * 2
                ik1 = ik0 + 1
                tla.wait_flag(l0_f0)
                tla.copy(
                    t_l0a0,
                    _sub(l1a0, 0, ik0 * INNER_K, m_cnt, INNER_K),
                    scale=_sub(l1sa0, 0, ik0 * ISK, m_cnt, ISK),
                )
                tla.copy(
                    t_l0b0,
                    _sub(l1b0, ik0 * INNER_K, 0, INNER_K, strip_n),
                    scale=_sub(l1sb0, ik0 * ISK, 0, ISK, strip_n),
                )
                tla.set_flag(l0_r0)
                tla.wait_flag(l0_f1)
                tla.copy(
                    t_l0a1,
                    _sub(l1a0, 0, ik1 * INNER_K, m_cnt, INNER_K),
                    scale=_sub(l1sa0, 0, ik1 * ISK, m_cnt, ISK),
                )
                tla.copy(
                    t_l0b1,
                    _sub(l1b0, ik1 * INNER_K, 0, INNER_K, strip_n),
                    scale=_sub(l1sb0, ik1 * ISK, 0, ISK, strip_n),
                )
                tla.set_flag(l0_r1)
                if tla.const_expr(pair == N_PAIRS - 1):
                    tla.set_flag(l1_0)
                    if nxt_a0 < KA_STEPS:
                        tla.wait_flag(l1_0)
                        if need_wait_q == 1 and nxt_a0 == split_k_step_a:
                            tla.cross_core_wait_flag(q_for_cube, tla.pipes.MTE2, aiv_id=0)
                        tla.copy(l1a0, _sub(gm_aq, m_start, nxt_a0 * K_TILE_A, m_cnt, K_TILE_A))
                        tla.copy(l1sa0, _sub(gm_asc, m_start, nxt_a0 * SKA, m_cnt, SKA))
                        tla.set_flag(ab0)
                tla.wait_flag(l0_r0)
                tla.mmad_mx(acc, t_l0a0, t_l0b0, init_c=(kb == 0 and pair == 0), unit_flag=0b10)
                tla.set_flag(l0_f0)
                tla.wait_flag(l0_r1)
                tla.mmad_mx(acc, t_l0a1, t_l0b1, init_c=False, unit_flag=0b10)
                tla.set_flag(l0_f1)
            ka1 = kb * 2 + 1
            nxt_a1 = ka1 + 2
            tla.wait_flag(ab1)
            for pair in tla.range_constexpr(N_PAIRS):
                ik0 = pair * 2
                ik1 = ik0 + 1
                tla.wait_flag(l0_f0)
                tla.copy(
                    t_l0a0,
                    _sub(l1a1, 0, ik0 * INNER_K, m_cnt, INNER_K),
                    scale=_sub(l1sa1, 0, ik0 * ISK, m_cnt, ISK),
                )
                tla.copy(
                    t_l0b0,
                    _sub(l1b0, K_TILE_A + ik0 * INNER_K, 0, INNER_K, strip_n),
                    scale=_sub(l1sb0, SKA + ik0 * ISK, 0, ISK, strip_n),
                )
                tla.set_flag(l0_r0)
                tla.wait_flag(l0_f1)
                tla.copy(
                    t_l0a1,
                    _sub(l1a1, 0, ik1 * INNER_K, m_cnt, INNER_K),
                    scale=_sub(l1sa1, 0, ik1 * ISK, m_cnt, ISK),
                )
                tla.copy(
                    t_l0b1,
                    _sub(l1b0, K_TILE_A + ik1 * INNER_K, 0, INNER_K, strip_n),
                    scale=_sub(l1sb0, SKA + ik1 * ISK, 0, ISK, strip_n),
                )
                tla.set_flag(l0_r1)
                if tla.const_expr(pair == N_PAIRS - 1):
                    tla.set_flag(l1_1)
                    tla.set_flag(f_lb0)
                    if nxt_a1 < KA_STEPS:
                        tla.wait_flag(l1_1)
                        if need_wait_q == 1 and nxt_a1 == split_k_step_a:
                            tla.cross_core_wait_flag(q_for_cube, tla.pipes.MTE2, aiv_id=0)
                        tla.copy(l1a1, _sub(gm_aq, m_start, nxt_a1 * K_TILE_A, m_cnt, K_TILE_A))
                        tla.copy(l1sa1, _sub(gm_asc, m_start, nxt_a1 * SKA, m_cnt, SKA))
                        tla.set_flag(ab1)
                    if nxt_b < KB_STEPS:
                        tla.wait_flag(f_lb0)
                        tla.copy(l1b0, _sub(gm_wo, nxt_b * K_TILE_B, col_start, K_TILE_B, strip_n), cache_policy=wo_cp)
                        tla.copy(l1sb0, _sub(gm_swo, nxt_b * SKB, col_start, SKB, strip_n), cache_policy=swo_cp)
                        tla.set_flag(f_b0)
                tla.wait_flag(l0_r0)
                tla.mmad_mx(acc, t_l0a0, t_l0b0, init_c=False, unit_flag=0b10)
                tla.set_flag(l0_f0)
                tla.wait_flag(l0_r1)
                tla.mmad_mx(acc, t_l0a1, t_l0b1, init_c=False, unit_flag=0b10)
                tla.set_flag(l0_f1)
        else:
            tla.wait_flag(f_b1)
            ka0 = kb * 2
            nxt_a0 = ka0 + 2
            tla.wait_flag(ab0)
            for pair in tla.range_constexpr(N_PAIRS):
                ik0 = pair * 2
                ik1 = ik0 + 1
                tla.wait_flag(l0_f0)
                tla.copy(
                    t_l0a0,
                    _sub(l1a0, 0, ik0 * INNER_K, m_cnt, INNER_K),
                    scale=_sub(l1sa0, 0, ik0 * ISK, m_cnt, ISK),
                )
                tla.copy(
                    t_l0b0,
                    _sub(l1b1, ik0 * INNER_K, 0, INNER_K, strip_n),
                    scale=_sub(l1sb1, ik0 * ISK, 0, ISK, strip_n),
                )
                tla.set_flag(l0_r0)
                tla.wait_flag(l0_f1)
                tla.copy(
                    t_l0a1,
                    _sub(l1a0, 0, ik1 * INNER_K, m_cnt, INNER_K),
                    scale=_sub(l1sa0, 0, ik1 * ISK, m_cnt, ISK),
                )
                tla.copy(
                    t_l0b1,
                    _sub(l1b1, ik1 * INNER_K, 0, INNER_K, strip_n),
                    scale=_sub(l1sb1, ik1 * ISK, 0, ISK, strip_n),
                )
                tla.set_flag(l0_r1)
                if tla.const_expr(pair == N_PAIRS - 1):
                    tla.set_flag(l1_0)
                    if nxt_a0 < KA_STEPS:
                        tla.wait_flag(l1_0)
                        if need_wait_q == 1 and nxt_a0 == split_k_step_a:
                            tla.cross_core_wait_flag(q_for_cube, tla.pipes.MTE2, aiv_id=0)
                        tla.copy(l1a0, _sub(gm_aq, m_start, nxt_a0 * K_TILE_A, m_cnt, K_TILE_A))
                        tla.copy(l1sa0, _sub(gm_asc, m_start, nxt_a0 * SKA, m_cnt, SKA))
                        tla.set_flag(ab0)
                tla.wait_flag(l0_r0)
                tla.mmad_mx(acc, t_l0a0, t_l0b0, init_c=False, unit_flag=0b10)
                tla.set_flag(l0_f0)
                tla.wait_flag(l0_r1)
                tla.mmad_mx(acc, t_l0a1, t_l0b1, init_c=False, unit_flag=0b10)
                tla.set_flag(l0_f1)
            ka1 = kb * 2 + 1
            nxt_a1 = ka1 + 2
            tla.wait_flag(ab1)
            for pair in tla.range_constexpr(N_PAIRS):
                ik0 = pair * 2
                ik1 = ik0 + 1
                tla.wait_flag(l0_f0)
                tla.copy(
                    t_l0a0,
                    _sub(l1a1, 0, ik0 * INNER_K, m_cnt, INNER_K),
                    scale=_sub(l1sa1, 0, ik0 * ISK, m_cnt, ISK),
                )
                tla.copy(
                    t_l0b0,
                    _sub(l1b1, K_TILE_A + ik0 * INNER_K, 0, INNER_K, strip_n),
                    scale=_sub(l1sb1, SKA + ik0 * ISK, 0, ISK, strip_n),
                )
                tla.set_flag(l0_r0)
                tla.wait_flag(l0_f1)
                tla.copy(
                    t_l0a1,
                    _sub(l1a1, 0, ik1 * INNER_K, m_cnt, INNER_K),
                    scale=_sub(l1sa1, 0, ik1 * ISK, m_cnt, ISK),
                )
                tla.copy(
                    t_l0b1,
                    _sub(l1b1, K_TILE_A + ik1 * INNER_K, 0, INNER_K, strip_n),
                    scale=_sub(l1sb1, SKA + ik1 * ISK, 0, ISK, strip_n),
                )
                tla.set_flag(l0_r1)
                if tla.const_expr(pair == N_PAIRS - 1):
                    tla.set_flag(l1_1)
                    tla.set_flag(f_lb1)
                    if nxt_a1 < KA_STEPS:
                        tla.wait_flag(l1_1)
                        if need_wait_q == 1 and nxt_a1 == split_k_step_a:
                            tla.cross_core_wait_flag(q_for_cube, tla.pipes.MTE2, aiv_id=0)
                        tla.copy(l1a1, _sub(gm_aq, m_start, nxt_a1 * K_TILE_A, m_cnt, K_TILE_A))
                        tla.copy(l1sa1, _sub(gm_asc, m_start, nxt_a1 * SKA, m_cnt, SKA))
                        tla.set_flag(ab1)
                    if nxt_b < KB_STEPS:
                        tla.wait_flag(f_lb1)
                        tla.copy(l1b1, _sub(gm_wo, nxt_b * K_TILE_B, col_start, K_TILE_B, strip_n), cache_policy=wo_cp)
                        tla.copy(l1sb1, _sub(gm_swo, nxt_b * SKB, col_start, SKB, strip_n), cache_policy=swo_cp)
                        tla.set_flag(f_b1)
                tla.wait_flag(l0_r0)
                tla.mmad_mx(acc, t_l0a0, t_l0b0, init_c=False, unit_flag=0b10)
                tla.set_flag(l0_f0)
                tla.wait_flag(l0_r1)
                is_end = kb == KB_STEPS - 1 and pair == N_PAIRS - 1
                tla.mmad_mx(acc, t_l0a1, t_l0b1, init_c=False, unit_flag=0b11 if is_end else 0b10)
                tla.set_flag(l0_f1)
    tla.wait_flag(l1_0)
    tla.wait_flag(l1_1)
    tla.wait_flag(f_lb0)
    tla.wait_flag(f_lb1)
    tla.wait_flag(l0_f0)
    tla.wait_flag(l0_f1)

    gm_c_t = tla.make_tensor(
        gm_out.ptr + m_start_out.to(tla.Int64) * tla.Int64(H_OUT) + col_start.to(tla.Int64),
        tla.make_layout(tla.make_shape(m_cnt, strip_n), tla.make_stride(H_OUT, 1), layoutTag=tla.arch.RowMajor),
    )
    tla.copy(gm_c_t, acc, tla.params.CopyL0C2DstParams(unit_flag=0b11))


@tla.jit
def _uv_compute_half_l0c2ub(
    t_l1a,
    t_l1b,
    t_l0a0,
    t_l0a1,
    t_l0b0,
    t_l0b1,
    acc,
    ub_uv_t,
    m_c,
    l0_f0,
    l0_f1,
    l0_r0,
    l0_r1,
    uv_rdy,
    uv_done,
    c_free,
    c_done,
    release_a_flag,
    release_b_flag,
    do_release_a: tla.Constexpr[bool],
    do_release_b,
    aiv_const: tla.Constexpr[int],
):
    """Run pipelined [m_c, 512] x [512, 128] BF16 -> L0C -> UB (AIV0 or AIV1)."""
    for pair in tla.range_constexpr(2):
        p0 = pair * 2
        p1 = p0 + 1
        tla.wait_flag(l0_f0)
        tla.copy(t_l0a0, _sub(t_l1a, 0, p0 * 128, m_c, 128))
        tla.copy(t_l0b0, _sub(t_l1b, p0 * 128, 0, 128, 128))
        tla.set_flag(l0_r0)
        tla.wait_flag(l0_f1)
        tla.copy(t_l0a1, _sub(t_l1a, 0, p1 * 128, m_c, 128))
        tla.copy(t_l0b1, _sub(t_l1b, p1 * 128, 0, 128, 128))
        tla.set_flag(l0_r1)
        if tla.const_expr(pair == 1):
            if tla.const_expr(do_release_a):
                tla.set_flag(release_a_flag)
            if do_release_b == 1:
                tla.set_flag(release_b_flag)
        tla.wait_flag(l0_r0)
        tla.mmad(acc, t_l0a0, t_l0b0, init_c=(pair == 0))
        tla.set_flag(l0_f0)
        tla.wait_flag(l0_r1)
        tla.mmad(acc, t_l0a1, t_l0b1, init_c=False)
        tla.set_flag(l0_f1)

    tla.set_flag(c_done)
    tla.wait_flag(c_done)
    tla.cross_core_wait_flag(uv_rdy, tla.pipes.FIX, aiv_id=aiv_const)
    l0c_mode = tla.params.L0C2UBMode.NO_SPLIT_VEC_0 if aiv_const == 0 else tla.params.L0C2UBMode.NO_SPLIT_VEC_1
    tla.copy(ub_uv_t, acc, tla.params.CopyL0C2DstParams(l0c2ub_mode=l0c_mode))
    tla.set_flag(c_free)
    tla.cross_core_set_flag(uv_done, tla.pipes.FIX, aiv_id=aiv_const)


@tla.jit
def _make_gm_wuv(w_uv, u_idx, uv_half_contig: tla.Constexpr[bool]):
    if tla.const_expr(uv_half_contig):
        return tla.make_tensor(
            w_uv.ptr + u_idx.to(tla.Int64) * tla.Int64(D_KV * 128),
            tla.make_layout(tla.make_shape(D_KV, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor),
        )
    else:
        h = u_idx // 2
        half = u_idx % 2
        return tla.make_tensor(
            w_uv.ptr + h.to(tla.Int64) * tla.Int64(D_KV * D_V) + tla.Int64(half * 128),
            tla.make_layout(tla.make_shape(D_KV, 128), tla.make_stride(D_V, 1), layoutTag=tla.arch.RowMajor),
        )


@tla.jit
def _uv_run_single_half(
    attn_out,
    w_uv,
    l1,
    l0a,
    l0c,
    ub_uv0_ptr,
    ub_uv1_ptr,
    t_l1b0_uv,
    t_l0b0_uv,
    t_l0b1_uv,
    ab0,
    ab1,
    l1_0,
    l1_1,
    f_b0,
    f_lb0,
    l0_f0,
    l0_f1,
    l0_r0,
    l0_r1,
    c0_free,
    c1_free,
    c0_done,
    c1_done,
    uv_rdy0,
    uv_done0,
    uv_rdy1,
    uv_done1,
    u_idx,
    m_base,
    T,
    num_m_uv,
    a_slot_in,
    ub_s0_in,
    ub_s1_in,
    b0_preloaded,
    next_u_prefetch,
    uv_half_contig: tla.Constexpr[bool],
    bypass_uv: tla.Constexpr[bool],
    M_UV_MAX: tla.Constexpr[int],
):
    L1A_STRIDE = M_UV_MAX * D_KV * 2
    uv_cp = tla.params.CachePolicy.DISABLE if bypass_uv else None
    h_s = u_idx // 2
    if b0_preloaded == 0:
        tla.wait_flag(f_lb0)
        tla.copy(t_l1b0_uv, _make_gm_wuv(w_uv, u_idx, uv_half_contig), cache_policy=uv_cp)
        tla.set_flag(f_b0)
    a_slot = a_slot_in
    ub_s0 = ub_s0_in
    ub_s1 = ub_s1_in

    # Prefetch mi=0 attn_out
    m_c0 = T
    if m_c0 > M_UV_MAX:
        m_c0 = tla.Int32(M_UV_MAX)
    gm_a0 = tla.make_tensor(
        attn_out.ptr + m_base.to(tla.Int64) * tla.Int64(HEADS * D_KV) + h_s.to(tla.Int64) * tla.Int64(D_KV),
        tla.make_layout(tla.make_shape(m_c0, D_KV), tla.make_stride(HEADS * D_KV, 1), layoutTag=tla.arch.RowMajor),
    )
    if a_slot == 0:
        tla.wait_flag(l1_0)
        tla.copy(
            tla.make_tensor(tla.recast_ptr(l1, dtype=BF16), tla.make_layout_with_tag((m_c0, D_KV), BF16, tla.arch.zN)),
            gm_a0,
        )
        tla.set_flag(ab0)
    else:
        tla.wait_flag(l1_1)
        tla.copy(
            tla.make_tensor(
                tla.recast_ptr(l1 + L1A_STRIDE, dtype=BF16), tla.make_layout_with_tag((m_c0, D_KV), BF16, tla.arch.zN)
            ),
            gm_a0,
        )
        tla.set_flag(ab1)

    for mi in tla.range(0, num_m_uv):
        m_s = mi * M_UV_MAX
        m_c = T - m_s
        if m_c > M_UV_MAX:
            m_c = tla.Int32(M_UV_MAX)
        m_cb = ((m_c + 15) // 16) * 16
        if mi + 1 < num_m_uv:
            nm_s = (mi + 1) * M_UV_MAX
            nm_c = T - nm_s
            if nm_c > M_UV_MAX:
                nm_c = tla.Int32(M_UV_MAX)
            gm_an = tla.make_tensor(
                attn_out.ptr
                + (m_base + nm_s).to(tla.Int64) * tla.Int64(HEADS * D_KV)
                + h_s.to(tla.Int64) * tla.Int64(D_KV),
                tla.make_layout(
                    tla.make_shape(nm_c, D_KV), tla.make_stride(HEADS * D_KV, 1), layoutTag=tla.arch.RowMajor
                ),
            )
            if a_slot == 0:
                tla.wait_flag(l1_1)
                tla.copy(
                    tla.make_tensor(
                        tla.recast_ptr(l1 + L1A_STRIDE, dtype=BF16),
                        tla.make_layout_with_tag((nm_c, D_KV), BF16, tla.arch.zN),
                    ),
                    gm_an,
                )
                tla.set_flag(ab1)
            else:
                tla.wait_flag(l1_0)
                tla.copy(
                    tla.make_tensor(
                        tla.recast_ptr(l1, dtype=BF16), tla.make_layout_with_tag((nm_c, D_KV), BF16, tla.arch.zN)
                    ),
                    gm_an,
                )
                tla.set_flag(ab0)

        t_l0a0_uv = tla.make_tensor(
            tla.recast_ptr(l0a, dtype=BF16), tla.make_layout_with_tag((m_c, 128), BF16, tla.arch.zN)
        )
        t_l0a1_uv = tla.make_tensor(
            tla.recast_ptr(l0a + 32768, dtype=BF16), tla.make_layout_with_tag((m_c, 128), BF16, tla.arch.zN)
        )
        t_l1a0_uv = tla.make_tensor(
            tla.recast_ptr(l1, dtype=BF16), tla.make_layout_with_tag((m_c, D_KV), BF16, tla.arch.zN)
        )
        t_l1a1_uv = tla.make_tensor(
            tla.recast_ptr(l1 + L1A_STRIDE, dtype=BF16), tla.make_layout_with_tag((m_c, D_KV), BF16, tla.arch.zN)
        )
        if mi == 0:
            tla.wait_flag(f_b0)
        if a_slot == 0:
            tla.wait_flag(ab0)
        else:
            tla.wait_flag(ab1)
        acc_uv0 = tla.make_tensor(l0c, tla.make_layout_with_tag((m_cb, 128), F32, tla.arch.L0Clayout))
        acc_uv1 = tla.make_tensor(l0c + M_UV_MAX * 128, tla.make_layout_with_tag((m_cb, 128), F32, tla.arch.L0Clayout))
        ub_t0 = _row(ub_uv0_ptr, m_cb, 128, 128)
        ub_t1 = _row(ub_uv1_ptr, m_cb, 128, 128)
        rel_b = tla.Int32(1) if (mi + 1 == num_m_uv) else tla.Int32(0)
        if mi % 2 == 0:
            tla.wait_flag(c0_free)
            if ub_s0 == 0:
                if a_slot == 0:
                    _uv_compute_half_l0c2ub(
                        t_l1a0_uv,
                        t_l1b0_uv,
                        t_l0a0_uv,
                        t_l0a1_uv,
                        t_l0b0_uv,
                        t_l0b1_uv,
                        acc_uv0,
                        ub_t0,
                        m_c,
                        l0_f0,
                        l0_f1,
                        l0_r0,
                        l0_r1,
                        uv_rdy0,
                        uv_done0,
                        c0_free,
                        c0_done,
                        l1_0,
                        f_lb0,
                        True,
                        rel_b,
                        0,
                    )
                else:
                    _uv_compute_half_l0c2ub(
                        t_l1a1_uv,
                        t_l1b0_uv,
                        t_l0a0_uv,
                        t_l0a1_uv,
                        t_l0b0_uv,
                        t_l0b1_uv,
                        acc_uv0,
                        ub_t0,
                        m_c,
                        l0_f0,
                        l0_f1,
                        l0_r0,
                        l0_r1,
                        uv_rdy0,
                        uv_done0,
                        c0_free,
                        c0_done,
                        l1_1,
                        f_lb0,
                        True,
                        rel_b,
                        0,
                    )
            else:
                if a_slot == 0:
                    _uv_compute_half_l0c2ub(
                        t_l1a0_uv,
                        t_l1b0_uv,
                        t_l0a0_uv,
                        t_l0a1_uv,
                        t_l0b0_uv,
                        t_l0b1_uv,
                        acc_uv0,
                        ub_t1,
                        m_c,
                        l0_f0,
                        l0_f1,
                        l0_r0,
                        l0_r1,
                        uv_rdy0,
                        uv_done0,
                        c0_free,
                        c0_done,
                        l1_0,
                        f_lb0,
                        True,
                        rel_b,
                        0,
                    )
                else:
                    _uv_compute_half_l0c2ub(
                        t_l1a1_uv,
                        t_l1b0_uv,
                        t_l0a0_uv,
                        t_l0a1_uv,
                        t_l0b0_uv,
                        t_l0b1_uv,
                        acc_uv0,
                        ub_t1,
                        m_c,
                        l0_f0,
                        l0_f1,
                        l0_r0,
                        l0_r1,
                        uv_rdy0,
                        uv_done0,
                        c0_free,
                        c0_done,
                        l1_1,
                        f_lb0,
                        True,
                        rel_b,
                        0,
                    )
            ub_s0 = 1 - ub_s0
        else:
            tla.wait_flag(c1_free)
            if ub_s1 == 0:
                if a_slot == 0:
                    _uv_compute_half_l0c2ub(
                        t_l1a0_uv,
                        t_l1b0_uv,
                        t_l0a0_uv,
                        t_l0a1_uv,
                        t_l0b0_uv,
                        t_l0b1_uv,
                        acc_uv1,
                        ub_t0,
                        m_c,
                        l0_f0,
                        l0_f1,
                        l0_r0,
                        l0_r1,
                        uv_rdy1,
                        uv_done1,
                        c1_free,
                        c1_done,
                        l1_0,
                        f_lb0,
                        True,
                        rel_b,
                        1,
                    )
                else:
                    _uv_compute_half_l0c2ub(
                        t_l1a1_uv,
                        t_l1b0_uv,
                        t_l0a0_uv,
                        t_l0a1_uv,
                        t_l0b0_uv,
                        t_l0b1_uv,
                        acc_uv1,
                        ub_t0,
                        m_c,
                        l0_f0,
                        l0_f1,
                        l0_r0,
                        l0_r1,
                        uv_rdy1,
                        uv_done1,
                        c1_free,
                        c1_done,
                        l1_1,
                        f_lb0,
                        True,
                        rel_b,
                        1,
                    )
            else:
                if a_slot == 0:
                    _uv_compute_half_l0c2ub(
                        t_l1a0_uv,
                        t_l1b0_uv,
                        t_l0a0_uv,
                        t_l0a1_uv,
                        t_l0b0_uv,
                        t_l0b1_uv,
                        acc_uv1,
                        ub_t1,
                        m_c,
                        l0_f0,
                        l0_f1,
                        l0_r0,
                        l0_r1,
                        uv_rdy1,
                        uv_done1,
                        c1_free,
                        c1_done,
                        l1_0,
                        f_lb0,
                        True,
                        rel_b,
                        1,
                    )
                else:
                    _uv_compute_half_l0c2ub(
                        t_l1a1_uv,
                        t_l1b0_uv,
                        t_l0a0_uv,
                        t_l0a1_uv,
                        t_l0b0_uv,
                        t_l0b1_uv,
                        acc_uv1,
                        ub_t1,
                        m_c,
                        l0_f0,
                        l0_f1,
                        l0_r0,
                        l0_r1,
                        uv_rdy1,
                        uv_done1,
                        c1_free,
                        c1_done,
                        l1_1,
                        f_lb0,
                        True,
                        rel_b,
                        1,
                    )
            ub_s1 = 1 - ub_s1
        if rel_b == 1 and next_u_prefetch >= 0:
            tla.wait_flag(f_lb0)
            tla.copy(t_l1b0_uv, _make_gm_wuv(w_uv, next_u_prefetch, uv_half_contig), cache_policy=uv_cp)
            tla.set_flag(f_b0)
        a_slot = 1 - a_slot
    return a_slot, ub_s0, ub_s1


@tla.jit
def _uv_run_head_pairs(
    attn_out,
    w_uv,
    l1,
    l0a,
    l0c,
    ub_uv0_ptr,
    ub_uv1_ptr,
    t_l1b0_uv,
    t_l1b1_uv,
    t_l0b0_uv,
    t_l0b1_uv,
    ab0,
    ab1,
    l1_0,
    l1_1,
    f_b0,
    f_b1,
    f_lb0,
    f_lb1,
    l0_f0,
    l0_f1,
    l0_r0,
    l0_r1,
    c0_free,
    c1_free,
    c0_done,
    c1_done,
    uv_rdy0,
    uv_done0,
    uv_rdy1,
    uv_done1,
    p_start,
    n_pairs,
    m_base,
    T,
    num_m_uv,
    a_slot_in,
    ub_s0_in,
    ub_s1_in,
    b0_preloaded,
    next_u_prefetch,
    uv_half_contig: tla.Constexpr[bool],
    bypass_uv: tla.Constexpr[bool],
    M_UV_MAX: tla.Constexpr[int],
):
    L1A_STRIDE = M_UV_MAX * D_KV * 2
    uv_cp = tla.params.CachePolicy.DISABLE if bypass_uv else None
    if b0_preloaded == 0:
        tla.wait_flag(f_lb0)
        tla.copy(t_l1b0_uv, _make_gm_wuv(w_uv, p_start, uv_half_contig), cache_policy=uv_cp)
        tla.set_flag(f_b0)
    a_slot = a_slot_in
    ub_s0 = ub_s0_in
    ub_s1 = ub_s1_in
    for p in tla.range(0, n_pairs):
        u_p = p_start + p * 2
        h = u_p // 2
        has_nxt_p = tla.Int32(1) if (p + 1 < n_pairs) else tla.Int32(0)
        # Issue attn_out mi=0 BEFORE W_UV[u_p + 1] so half 0 starts immediately
        m_c0 = T
        if m_c0 > M_UV_MAX:
            m_c0 = tla.Int32(M_UV_MAX)
        gm_a0 = tla.make_tensor(
            attn_out.ptr + m_base.to(tla.Int64) * tla.Int64(HEADS * D_KV) + h.to(tla.Int64) * tla.Int64(D_KV),
            tla.make_layout(tla.make_shape(m_c0, D_KV), tla.make_stride(HEADS * D_KV, 1), layoutTag=tla.arch.RowMajor),
        )
        if a_slot == 0:
            tla.wait_flag(l1_0)
            tla.copy(
                tla.make_tensor(
                    tla.recast_ptr(l1, dtype=BF16), tla.make_layout_with_tag((m_c0, D_KV), BF16, tla.arch.zN)
                ),
                gm_a0,
            )
            tla.set_flag(ab0)
        else:
            tla.wait_flag(l1_1)
            tla.copy(
                tla.make_tensor(
                    tla.recast_ptr(l1 + L1A_STRIDE, dtype=BF16),
                    tla.make_layout_with_tag((m_c0, D_KV), BF16, tla.arch.zN),
                ),
                gm_a0,
            )
            tla.set_flag(ab1)

        tla.wait_flag(f_lb1)
        tla.copy(t_l1b1_uv, _make_gm_wuv(w_uv, u_p + 1, uv_half_contig), cache_policy=uv_cp)
        tla.set_flag(f_b1)

        for mi in tla.range(0, num_m_uv):
            m_s = mi * M_UV_MAX
            m_c = T - m_s
            if m_c > M_UV_MAX:
                m_c = tla.Int32(M_UV_MAX)
            m_cb = ((m_c + 15) // 16) * 16
            if mi + 1 < num_m_uv:
                nm_s = (mi + 1) * M_UV_MAX
                nm_c = T - nm_s
                if nm_c > M_UV_MAX:
                    nm_c = tla.Int32(M_UV_MAX)
                gm_an = tla.make_tensor(
                    attn_out.ptr
                    + (m_base + nm_s).to(tla.Int64) * tla.Int64(HEADS * D_KV)
                    + h.to(tla.Int64) * tla.Int64(D_KV),
                    tla.make_layout(
                        tla.make_shape(nm_c, D_KV), tla.make_stride(HEADS * D_KV, 1), layoutTag=tla.arch.RowMajor
                    ),
                )
                if a_slot == 0:
                    tla.wait_flag(l1_1)
                    tla.copy(
                        tla.make_tensor(
                            tla.recast_ptr(l1 + L1A_STRIDE, dtype=BF16),
                            tla.make_layout_with_tag((nm_c, D_KV), BF16, tla.arch.zN),
                        ),
                        gm_an,
                    )
                    tla.set_flag(ab1)
                else:
                    tla.wait_flag(l1_0)
                    tla.copy(
                        tla.make_tensor(
                            tla.recast_ptr(l1, dtype=BF16), tla.make_layout_with_tag((nm_c, D_KV), BF16, tla.arch.zN)
                        ),
                        gm_an,
                    )
                    tla.set_flag(ab0)

            t_l0a0_uv = tla.make_tensor(
                tla.recast_ptr(l0a, dtype=BF16), tla.make_layout_with_tag((m_c, 128), BF16, tla.arch.zN)
            )
            t_l0a1_uv = tla.make_tensor(
                tla.recast_ptr(l0a + 32768, dtype=BF16), tla.make_layout_with_tag((m_c, 128), BF16, tla.arch.zN)
            )
            t_l1a0_uv = tla.make_tensor(
                tla.recast_ptr(l1, dtype=BF16), tla.make_layout_with_tag((m_c, D_KV), BF16, tla.arch.zN)
            )
            t_l1a1_uv = tla.make_tensor(
                tla.recast_ptr(l1 + L1A_STRIDE, dtype=BF16), tla.make_layout_with_tag((m_c, D_KV), BF16, tla.arch.zN)
            )
            if mi == 0:
                tla.wait_flag(f_b0)
            if a_slot == 0:
                tla.wait_flag(ab0)
            else:
                tla.wait_flag(ab1)
            acc_uv0 = tla.make_tensor(l0c, tla.make_layout_with_tag((m_cb, 128), F32, tla.arch.L0Clayout))
            acc_uv1 = tla.make_tensor(
                l0c + M_UV_MAX * 128, tla.make_layout_with_tag((m_cb, 128), F32, tla.arch.L0Clayout)
            )
            ub_t0 = _row(ub_uv0_ptr, m_cb, 128, 128)
            ub_t1 = _row(ub_uv1_ptr, m_cb, 128, 128)
            is_last_m = tla.Int32(1) if (mi + 1 == num_m_uv) else tla.Int32(0)
            tla.wait_flag(c0_free)
            if ub_s0 == 0:
                if a_slot == 0:
                    _uv_compute_half_l0c2ub(
                        t_l1a0_uv,
                        t_l1b0_uv,
                        t_l0a0_uv,
                        t_l0a1_uv,
                        t_l0b0_uv,
                        t_l0b1_uv,
                        acc_uv0,
                        ub_t0,
                        m_c,
                        l0_f0,
                        l0_f1,
                        l0_r0,
                        l0_r1,
                        uv_rdy0,
                        uv_done0,
                        c0_free,
                        c0_done,
                        l1_0,
                        f_lb0,
                        False,
                        is_last_m,
                        0,
                    )
                else:
                    _uv_compute_half_l0c2ub(
                        t_l1a1_uv,
                        t_l1b0_uv,
                        t_l0a0_uv,
                        t_l0a1_uv,
                        t_l0b0_uv,
                        t_l0b1_uv,
                        acc_uv0,
                        ub_t0,
                        m_c,
                        l0_f0,
                        l0_f1,
                        l0_r0,
                        l0_r1,
                        uv_rdy0,
                        uv_done0,
                        c0_free,
                        c0_done,
                        l1_1,
                        f_lb0,
                        False,
                        is_last_m,
                        0,
                    )
            else:
                if a_slot == 0:
                    _uv_compute_half_l0c2ub(
                        t_l1a0_uv,
                        t_l1b0_uv,
                        t_l0a0_uv,
                        t_l0a1_uv,
                        t_l0b0_uv,
                        t_l0b1_uv,
                        acc_uv0,
                        ub_t1,
                        m_c,
                        l0_f0,
                        l0_f1,
                        l0_r0,
                        l0_r1,
                        uv_rdy0,
                        uv_done0,
                        c0_free,
                        c0_done,
                        l1_0,
                        f_lb0,
                        False,
                        is_last_m,
                        0,
                    )
                else:
                    _uv_compute_half_l0c2ub(
                        t_l1a1_uv,
                        t_l1b0_uv,
                        t_l0a0_uv,
                        t_l0a1_uv,
                        t_l0b0_uv,
                        t_l0b1_uv,
                        acc_uv0,
                        ub_t1,
                        m_c,
                        l0_f0,
                        l0_f1,
                        l0_r0,
                        l0_r1,
                        uv_rdy0,
                        uv_done0,
                        c0_free,
                        c0_done,
                        l1_1,
                        f_lb0,
                        False,
                        is_last_m,
                        0,
                    )
            ub_s0 = 1 - ub_s0
            if is_last_m == 1:
                if has_nxt_p == 1:
                    tla.wait_flag(f_lb0)
                    tla.copy(t_l1b0_uv, _make_gm_wuv(w_uv, u_p + 2, uv_half_contig), cache_policy=uv_cp)
                    tla.set_flag(f_b0)
                else:
                    if next_u_prefetch >= 0:
                        tla.wait_flag(f_lb0)
                        tla.copy(t_l1b0_uv, _make_gm_wuv(w_uv, next_u_prefetch, uv_half_contig), cache_policy=uv_cp)
                        tla.set_flag(f_b0)
            if mi == 0:
                tla.wait_flag(f_b1)
            tla.wait_flag(c1_free)
            if ub_s1 == 0:
                if a_slot == 0:
                    _uv_compute_half_l0c2ub(
                        t_l1a0_uv,
                        t_l1b1_uv,
                        t_l0a0_uv,
                        t_l0a1_uv,
                        t_l0b0_uv,
                        t_l0b1_uv,
                        acc_uv1,
                        ub_t0,
                        m_c,
                        l0_f0,
                        l0_f1,
                        l0_r0,
                        l0_r1,
                        uv_rdy1,
                        uv_done1,
                        c1_free,
                        c1_done,
                        l1_0,
                        f_lb1,
                        True,
                        is_last_m,
                        1,
                    )
                else:
                    _uv_compute_half_l0c2ub(
                        t_l1a1_uv,
                        t_l1b1_uv,
                        t_l0a0_uv,
                        t_l0a1_uv,
                        t_l0b0_uv,
                        t_l0b1_uv,
                        acc_uv1,
                        ub_t0,
                        m_c,
                        l0_f0,
                        l0_f1,
                        l0_r0,
                        l0_r1,
                        uv_rdy1,
                        uv_done1,
                        c1_free,
                        c1_done,
                        l1_1,
                        f_lb1,
                        True,
                        is_last_m,
                        1,
                    )
            else:
                if a_slot == 0:
                    _uv_compute_half_l0c2ub(
                        t_l1a0_uv,
                        t_l1b1_uv,
                        t_l0a0_uv,
                        t_l0a1_uv,
                        t_l0b0_uv,
                        t_l0b1_uv,
                        acc_uv1,
                        ub_t1,
                        m_c,
                        l0_f0,
                        l0_f1,
                        l0_r0,
                        l0_r1,
                        uv_rdy1,
                        uv_done1,
                        c1_free,
                        c1_done,
                        l1_0,
                        f_lb1,
                        True,
                        is_last_m,
                        1,
                    )
                else:
                    _uv_compute_half_l0c2ub(
                        t_l1a1_uv,
                        t_l1b1_uv,
                        t_l0a0_uv,
                        t_l0a1_uv,
                        t_l0b0_uv,
                        t_l0b1_uv,
                        acc_uv1,
                        ub_t1,
                        m_c,
                        l0_f0,
                        l0_f1,
                        l0_r0,
                        l0_r1,
                        uv_rdy1,
                        uv_done1,
                        c1_free,
                        c1_done,
                        l1_1,
                        f_lb1,
                        True,
                        is_last_m,
                        1,
                    )
            ub_s1 = 1 - ub_s1
            a_slot = 1 - a_slot
    return a_slot, ub_s0, ub_s1


@tla.jit
def _uv_run_range_cube(
    attn_out,
    w_uv,
    l1,
    l0a,
    l0c,
    ub_uv0_ptr,
    ub_uv1_ptr,
    t_l1b0_uv,
    t_l1b1_uv,
    t_l0b0_uv,
    t_l0b1_uv,
    ab0,
    ab1,
    l1_0,
    l1_1,
    f_b0,
    f_b1,
    f_lb0,
    f_lb1,
    l0_f0,
    l0_f1,
    l0_r0,
    l0_r1,
    c0_free,
    c1_free,
    c0_done,
    c1_done,
    uv_rdy0,
    uv_done0,
    uv_rdy1,
    uv_done1,
    u0,
    u1,
    m_base,
    T,
    num_m_uv,
    a_slot_in,
    ub_s0_in,
    ub_s1_in,
    b0_preloaded_in,
    next_u_after,
    uv_half_contig: tla.Constexpr[bool],
    bypass_uv: tla.Constexpr[bool],
    M_UV_MAX: tla.Constexpr[int],
):
    has_pre = tla.Int32(1) if (u0 < u1 and (u0 % 2) == 1) else tla.Int32(0)
    p_start = u0 + has_pre
    n_pairs = (u1 - p_start) // 2
    p_end = p_start + n_pairs * 2
    has_post = tla.Int32(1) if (p_end < u1) else tla.Int32(0)
    a_slot = a_slot_in
    ub_s0 = ub_s0_in
    ub_s1 = ub_s1_in
    b0_pre = b0_preloaded_in
    if has_pre == 1:
        nxt_pre = p_start if (n_pairs > 0) else (p_end if has_post == 1 else next_u_after)
        a_slot, ub_s0, ub_s1 = _uv_run_single_half(
            attn_out,
            w_uv,
            l1,
            l0a,
            l0c,
            ub_uv0_ptr,
            ub_uv1_ptr,
            t_l1b0_uv,
            t_l0b0_uv,
            t_l0b1_uv,
            ab0,
            ab1,
            l1_0,
            l1_1,
            f_b0,
            f_lb0,
            l0_f0,
            l0_f1,
            l0_r0,
            l0_r1,
            c0_free,
            c1_free,
            c0_done,
            c1_done,
            uv_rdy0,
            uv_done0,
            uv_rdy1,
            uv_done1,
            u0,
            m_base,
            T,
            num_m_uv,
            a_slot,
            ub_s0,
            ub_s1,
            b0_pre,
            nxt_pre,
            uv_half_contig,
            bypass_uv,
            M_UV_MAX,
        )
        b0_pre = tla.Int32(1) if nxt_pre >= 0 else tla.Int32(0)
    if n_pairs > 0:
        nxt_pairs = p_end if has_post == 1 else next_u_after
        a_slot, ub_s0, ub_s1 = _uv_run_head_pairs(
            attn_out,
            w_uv,
            l1,
            l0a,
            l0c,
            ub_uv0_ptr,
            ub_uv1_ptr,
            t_l1b0_uv,
            t_l1b1_uv,
            t_l0b0_uv,
            t_l0b1_uv,
            ab0,
            ab1,
            l1_0,
            l1_1,
            f_b0,
            f_b1,
            f_lb0,
            f_lb1,
            l0_f0,
            l0_f1,
            l0_r0,
            l0_r1,
            c0_free,
            c1_free,
            c0_done,
            c1_done,
            uv_rdy0,
            uv_done0,
            uv_rdy1,
            uv_done1,
            p_start,
            n_pairs,
            m_base,
            T,
            num_m_uv,
            a_slot,
            ub_s0,
            ub_s1,
            b0_pre,
            nxt_pairs,
            uv_half_contig,
            bypass_uv,
            M_UV_MAX,
        )
        b0_pre = tla.Int32(1) if nxt_pairs >= 0 else tla.Int32(0)
    if has_post == 1:
        a_slot, ub_s0, ub_s1 = _uv_run_single_half(
            attn_out,
            w_uv,
            l1,
            l0a,
            l0c,
            ub_uv0_ptr,
            ub_uv1_ptr,
            t_l1b0_uv,
            t_l0b0_uv,
            t_l0b1_uv,
            ab0,
            ab1,
            l1_0,
            l1_1,
            f_b0,
            f_lb0,
            l0_f0,
            l0_f1,
            l0_r0,
            l0_r1,
            c0_free,
            c1_free,
            c0_done,
            c1_done,
            uv_rdy0,
            uv_done0,
            uv_rdy1,
            uv_done1,
            p_end,
            m_base,
            T,
            num_m_uv,
            a_slot,
            ub_s0,
            ub_s1,
            b0_pre,
            next_u_after,
            uv_half_contig,
            bypass_uv,
            M_UV_MAX,
        )
        b0_pre = tla.Int32(1) if next_u_after >= 0 else tla.Int32(0)
    return a_slot, ub_s0, ub_s1, b0_pre


@tla.jit
def _count_vec_tiles(u0, u1, num_m_uv, sub):
    has_pre = tla.Int32(1) if (u0 < u1 and (u0 % 2) == 1) else tla.Int32(0)
    p_start = u0 + has_pre
    n_pairs = (u1 - p_start) // 2
    p_end = p_start + n_pairs * 2
    has_post = tla.Int32(1) if (p_end < u1) else tla.Int32(0)
    per_single = (num_m_uv + 1) // 2 if sub == 0 else num_m_uv // 2
    return (has_pre + has_post) * per_single + n_pairs * num_m_uv


@tla.jit
def _vec_quant_tile_db(
    ws_aq,
    ws_asc,
    ub_uv0_ptr,
    ub_uv1_ptr,
    ub_fp8_0,
    ub_sc_0,
    ub_fp8_1,
    ub_sc_1,
    f_v2m3_0,
    f_m32v_0,
    f_v2m3_1,
    f_m32v_1,
    uv_rdy0,
    uv_done0,
    uv_rdy1,
    uv_done1,
    va_ms,
    va_mc,
    col_q,
    col_sc,
    sub,
    buf_slot,
    ub_slot,
    tidx,
    total_tiles,
):
    if sub == 0:
        tla.cross_core_wait_flag(uv_done0, tla.pipes.VECTOR, aiv_id=0)
    else:
        tla.cross_core_wait_flag(uv_done1, tla.pipes.VECTOR, aiv_id=1)

    gm_aq_dst = tla.make_tensor(
        ws_aq.ptr + va_ms.to(tla.Int64) * tla.Int64(U_DIM) + col_q.to(tla.Int64),
        tla.make_layout(tla.make_shape(va_mc, 128), tla.make_stride(U_DIM, 1), layoutTag=tla.arch.RowMajor),
    )
    gm_asc_dst = tla.make_tensor(
        ws_asc.ptr + va_ms.to(tla.Int64) * tla.Int64(U_SC) + col_sc.to(tla.Int64),
        tla.make_layout(tla.make_shape(va_mc, 4), tla.make_stride(U_SC, 1), layoutTag=tla.arch.RowMajor),
    )
    if buf_slot == 0:
        tla.wait_flag(f_m32v_0)
        if ub_slot == 0:
            _quant256_rows_ub(ub_uv0_ptr, ub_fp8_0, ub_sc_0, va_mc)
        else:
            _quant256_rows_ub(ub_uv1_ptr, ub_fp8_0, ub_sc_0, va_mc)
        if tidx + 2 < total_tiles:
            if sub == 0:
                tla.cross_core_set_flag(uv_rdy0, tla.pipes.VECTOR, aiv_id=0)
            else:
                tla.cross_core_set_flag(uv_rdy1, tla.pipes.VECTOR, aiv_id=1)
        tla.set_flag(f_v2m3_0)
        tla.wait_flag(f_v2m3_0)
        tla.copy(gm_aq_dst, _row(ub_fp8_0, va_mc, 128, 128))
        tla.copy(gm_asc_dst, _row(ub_sc_0, va_mc, 4, 32), tla.params.CopyUbToGmParams())
        tla.set_flag(f_m32v_0)
    else:
        tla.wait_flag(f_m32v_1)
        if ub_slot == 0:
            _quant256_rows_ub(ub_uv0_ptr, ub_fp8_1, ub_sc_1, va_mc)
        else:
            _quant256_rows_ub(ub_uv1_ptr, ub_fp8_1, ub_sc_1, va_mc)
        if tidx + 2 < total_tiles:
            if sub == 0:
                tla.cross_core_set_flag(uv_rdy0, tla.pipes.VECTOR, aiv_id=0)
            else:
                tla.cross_core_set_flag(uv_rdy1, tla.pipes.VECTOR, aiv_id=1)
        tla.set_flag(f_v2m3_1)
        tla.wait_flag(f_v2m3_1)
        tla.copy(gm_aq_dst, _row(ub_fp8_1, va_mc, 128, 128))
        tla.copy(gm_asc_dst, _row(ub_sc_1, va_mc, 4, 32), tla.params.CopyUbToGmParams())
        tla.set_flag(f_m32v_1)


@tla.jit
def _vec_quant_single_half(
    ws_aq,
    ws_asc,
    ub_uv0_ptr,
    ub_uv1_ptr,
    ub_fp8_0,
    ub_sc_0,
    ub_fp8_1,
    ub_sc_1,
    f_v2m3_0,
    f_m32v_0,
    f_v2m3_1,
    f_m32v_1,
    uv_rdy0,
    uv_done0,
    uv_rdy1,
    uv_done1,
    u_idx,
    T,
    num_m_uv,
    sub,
    bs_in,
    ubs_in,
    tidx_in,
    total_tiles,
    M_UV_MAX: tla.Constexpr[int],
):
    col_q = (u_idx // 2) * D_V + (u_idx % 2) * 128
    col_sc = col_q // MX_G
    bs = bs_in
    ubs = ubs_in
    tidx = tidx_in
    for mi in tla.range(0, num_m_uv):
        if mi % 2 == sub:
            va_ms = mi * M_UV_MAX
            va_mc = T - va_ms
            if va_mc > M_UV_MAX:
                va_mc = tla.Int32(M_UV_MAX)
            _vec_quant_tile_db(
                ws_aq,
                ws_asc,
                ub_uv0_ptr,
                ub_uv1_ptr,
                ub_fp8_0,
                ub_sc_0,
                ub_fp8_1,
                ub_sc_1,
                f_v2m3_0,
                f_m32v_0,
                f_v2m3_1,
                f_m32v_1,
                uv_rdy0,
                uv_done0,
                uv_rdy1,
                uv_done1,
                va_ms,
                va_mc,
                col_q,
                col_sc,
                sub,
                bs,
                ubs,
                tidx,
                total_tiles,
            )
            bs = 1 - bs
            ubs = 1 - ubs
            tidx = tidx + 1
    return bs, ubs, tidx


@tla.jit
def _vec_quant_range(
    ws_aq,
    ws_asc,
    ub_uv0_ptr,
    ub_uv1_ptr,
    ub_fp8_0,
    ub_sc_0,
    ub_fp8_1,
    ub_sc_1,
    f_v2m3_0,
    f_m32v_0,
    f_v2m3_1,
    f_m32v_1,
    uv_rdy0,
    uv_done0,
    uv_rdy1,
    uv_done1,
    u0,
    u1,
    T,
    num_m_uv,
    sub,
    bs_in,
    ubs_in,
    tidx_in,
    total_tiles,
    M_UV_MAX: tla.Constexpr[int],
):
    has_pre = tla.Int32(1) if (u0 < u1 and (u0 % 2) == 1) else tla.Int32(0)
    p_start = u0 + has_pre
    n_pairs = (u1 - p_start) // 2
    p_end = p_start + n_pairs * 2
    has_post = tla.Int32(1) if (p_end < u1) else tla.Int32(0)
    bs = bs_in
    ubs = ubs_in
    tidx = tidx_in
    if has_pre == 1:
        bs, ubs, tidx = _vec_quant_single_half(
            ws_aq,
            ws_asc,
            ub_uv0_ptr,
            ub_uv1_ptr,
            ub_fp8_0,
            ub_sc_0,
            ub_fp8_1,
            ub_sc_1,
            f_v2m3_0,
            f_m32v_0,
            f_v2m3_1,
            f_m32v_1,
            uv_rdy0,
            uv_done0,
            uv_rdy1,
            uv_done1,
            u0,
            T,
            num_m_uv,
            sub,
            bs,
            ubs,
            tidx,
            total_tiles,
            M_UV_MAX,
        )
    for p in tla.range(0, n_pairs):
        u_p = p_start + p * 2
        h = u_p // 2
        col_q = h * D_V + sub * 128
        col_sc = col_q // MX_G
        for mi in tla.range(0, num_m_uv):
            va_ms = mi * M_UV_MAX
            va_mc = T - va_ms
            if va_mc > M_UV_MAX:
                va_mc = tla.Int32(M_UV_MAX)
            _vec_quant_tile_db(
                ws_aq,
                ws_asc,
                ub_uv0_ptr,
                ub_uv1_ptr,
                ub_fp8_0,
                ub_sc_0,
                ub_fp8_1,
                ub_sc_1,
                f_v2m3_0,
                f_m32v_0,
                f_v2m3_1,
                f_m32v_1,
                uv_rdy0,
                uv_done0,
                uv_rdy1,
                uv_done1,
                va_ms,
                va_mc,
                col_q,
                col_sc,
                sub,
                bs,
                ubs,
                tidx,
                total_tiles,
            )
            bs = 1 - bs
            ubs = 1 - ubs
            tidx = tidx + 1
    if has_post == 1:
        bs, ubs, tidx = _vec_quant_single_half(
            ws_aq,
            ws_asc,
            ub_uv0_ptr,
            ub_uv1_ptr,
            ub_fp8_0,
            ub_sc_0,
            ub_fp8_1,
            ub_sc_1,
            f_v2m3_0,
            f_m32v_0,
            f_v2m3_1,
            f_m32v_1,
            uv_rdy0,
            uv_done0,
            uv_rdy1,
            uv_done1,
            p_end,
            T,
            num_m_uv,
            sub,
            bs,
            ubs,
            tidx,
            total_tiles,
            M_UV_MAX,
        )
    return bs, ubs, tidx


@tla.kernel(core_ratio=tla.arch.C1V2)
def atten_epilogue_decode_kernel(
    attn_out: tla.Tensor,  # [T, 64, 512] BF16
    w_uv: tla.Tensor,  # [64, 512, 256] BF16 RowMajor
    w_o_nz: tla.Tensor,  # [192, 1024, 16, 32] FP8 packed NZ
    s_wo: tla.Tensor,  # [512, 6144] E8M0 pair-interleaved
    ws_aq: tla.Tensor,  # [T, 16384] FP8 u8 (L2 workspace)
    ws_asc: tla.Tensor,  # [T, 512] E8M0 u8
    out: tla.Tensor,  # [T, 6144] BF16
    T: tla.Int32,
    bypass_uv: tla.Constexpr[bool] = True,
    bypass_wo: tla.Constexpr[bool] = True,
    bypass_swo: tla.Constexpr[bool] = True,
    uv_half_contig: tla.Constexpr[bool] = False,
    WO_K_TILE_B: tla.Constexpr[int] = 512,
    WO_K_TILE_A: tla.Constexpr[int] = 512,
    WO_INNER_K: tla.Constexpr[int] = 128,
    WO_M_TILE: tla.Constexpr[int] = 256,
    WO_A_SZ: tla.Constexpr[int] = 128 * 1024,
    WO_SA_SZ: tla.Constexpr[int] = 4 * 1024,
    WO_B_SZ: tla.Constexpr[int] = 112 * 1024,
    WO_SB_SZ: tla.Constexpr[int] = 4 * 1024,
    WO_SWIZZLE_2D: tla.Constexpr[bool] = False,
):
    M_UV_MAX = 64

    core = tla.arch.block_idx()
    cores = tla.arch.block_num()
    sub = tla.arch.sub_block_idx()

    # L1 (504 KB <= 512 KB), L0A/L0B (64 KB), L0C (256 KB), UB (56 KB <= 248 KB)
    l1 = tla.allocate(504 * 1024, U8, tla.AddressSpace.l1, 512)
    l0a = tla.allocate(64 * 1024, U8, tla.AddressSpace.l0a, 1024)
    l0b = tla.allocate(64 * 1024, U8, tla.AddressSpace.l0b, 1024)
    l0c = tla.allocate(64 * 1024, F32, tla.AddressSpace.l0c, 1024)
    UB_UV_0 = 0
    UB_UV_1 = 16 * 1024
    UB_FP8_0 = 32 * 1024
    UB_SC_0 = 40 * 1024
    UB_FP8_1 = 44 * 1024
    UB_SC_1 = 52 * 1024
    ub = tla.allocate(56 * 1024, U8, tla.AddressSpace.ub, 256)

    uv_rdy0 = tla.cross_flag("ae2_uv_rdy0", mode=4)
    uv_done0 = tla.cross_flag("ae2_uv_done0", mode=4)
    uv_rdy1 = tla.cross_flag("ae2_uv_rdy1", mode=4)
    uv_done1 = tla.cross_flag("ae2_uv_done1", mode=4)
    q_done = tla.cross_flag("ae2_q_done", mode=0)
    q_for_cube = tla.cross_flag("ae2_q_cube", mode=4)

    # Exact-Head 2-Half Stage A sharding (split HEADS=64 into two halves, aligned to cores & 4-head K-tiles):
    HALF_HEADS = HEADS // 2
    h0_heads = tla.Int32(HALF_HEADS)
    if cores < HALF_HEADS:
        h0_heads = ((HALF_HEADS // cores) * cores // 4) * 4
        if h0_heads < 8:
            h0_heads = tla.Int32(HALF_HEADS)
    half0_uv = h0_heads * 2
    half1_uv = 128 - half0_uv
    split_k_step_a = (h0_heads * D_V) // WO_K_TILE_A

    h0_u0 = (half0_uv * core) // cores
    h0_u1 = (half0_uv * (core + 1)) // cores
    c1 = (core + 1) % cores
    h1_u0 = half0_uv + (half1_uv * c1) // cores
    h1_u1 = half0_uv + (half1_uv * (c1 + 1)) // cores
    num_m_uv = (T + M_UV_MAX - 1) // M_UV_MAX

    # Stage B N-strip & balanced M-tile grid (1D or 2D L2-swizzled)
    use_per_core_n = tla.Int32(1) if (cores * 7 >= WO_N_BLOCKS) else tla.Int32(0)
    n_n = cores if use_per_core_n == 1 else tla.Int32((WO_N_BLOCKS + 6) // 7)
    n_m = (T + WO_M_TILE - 1) // WO_M_TILE
    m_bal = (((T + n_m - 1) // n_m + 15) // 16) * 16
    if m_bal > WO_M_TILE:
        m_bal = tla.Int32(WO_M_TILE)
    total_wo_tiles = n_n * n_m

    with tla.cube():
        ab0 = tla.flag("ae2_ab0", tla.pipes.MTE2, tla.pipes.MTE1, id=0)
        ab1 = tla.flag("ae2_ab1", tla.pipes.MTE2, tla.pipes.MTE1, id=1)
        l0_r0 = tla.flag("ae2_l0r0", tla.pipes.MTE1, tla.pipes.CUBE, id=0)
        l0_r1 = tla.flag("ae2_l0r1", tla.pipes.MTE1, tla.pipes.CUBE, id=1)
        l1_0 = tla.flag("ae2_l10", tla.pipes.MTE1, tla.pipes.MTE2, id=0)
        l1_1 = tla.flag("ae2_l11", tla.pipes.MTE1, tla.pipes.MTE2, id=1)
        l0_f0 = tla.flag("ae2_l0f0", tla.pipes.CUBE, tla.pipes.MTE1, id=0)
        l0_f1 = tla.flag("ae2_l0f1", tla.pipes.CUBE, tla.pipes.MTE1, id=1)
        c0_free = tla.flag("ae2_c0f", tla.pipes.FIX, tla.pipes.CUBE, id=0)
        c1_free = tla.flag("ae2_c1f", tla.pipes.FIX, tla.pipes.CUBE, id=1)
        c0_done = tla.flag("ae2_c0d", tla.pipes.CUBE, tla.pipes.FIX, id=0)
        c1_done = tla.flag("ae2_c1d", tla.pipes.CUBE, tla.pipes.FIX, id=1)
        f_b0 = tla.flag("ae2_uv_b0", tla.pipes.MTE2, tla.pipes.MTE1, id=2)
        f_b1 = tla.flag("ae2_uv_b1", tla.pipes.MTE2, tla.pipes.MTE1, id=3)
        f_lb0 = tla.flag("ae2_uv_lb0", tla.pipes.MTE1, tla.pipes.MTE2, id=2)
        f_lb1 = tla.flag("ae2_uv_lb1", tla.pipes.MTE1, tla.pipes.MTE2, id=3)
        wo_flags_sym = (ab0, ab1, l0_r0, l0_r1, l1_0, l1_1, l0_f0, l0_f1)
        wo_flags_asym = (ab0, ab1, l0_r0, l0_r1, l1_0, l1_1, l0_f0, l0_f1, f_b0, f_b1, f_lb0, f_lb1)

        t_l1b0_uv = tla.make_tensor(
            tla.recast_ptr(l1 + 128 * 1024, dtype=BF16), tla.make_layout_with_tag((D_KV, 128), BF16, tla.arch.zN)
        )
        t_l1b1_uv = tla.make_tensor(
            tla.recast_ptr(l1 + 256 * 1024, dtype=BF16), tla.make_layout_with_tag((D_KV, 128), BF16, tla.arch.zN)
        )
        t_l0b0_uv = tla.make_tensor(
            tla.recast_ptr(l0b, dtype=BF16), tla.make_layout_with_tag((128, 128), BF16, tla.arch.nZ)
        )
        t_l0b1_uv = tla.make_tensor(
            tla.recast_ptr(l0b + 32768, dtype=BF16), tla.make_layout_with_tag((128, 128), BF16, tla.arch.nZ)
        )

        tla.set_flag(l1_0)
        tla.set_flag(l1_1)
        tla.set_flag(f_lb0)
        tla.set_flag(f_lb1)
        tla.set_flag(l0_f0)
        tla.set_flag(l0_f1)
        tla.set_flag(c0_free)
        tla.set_flag(c1_free)

        ub_uv0_c = tla.recast_ptr(ub + UB_UV_0, dtype=BF16)
        ub_uv1_c = tla.recast_ptr(ub + UB_UV_1, dtype=BF16)
        a_slot = tla.Int32(0)
        ub_s0 = tla.Int32(0)
        ub_s1 = tla.Int32(0)
        b0_pre = tla.Int32(0)
        nxt_h1 = h1_u0 if (h1_u0 < h1_u1) else tla.Int32(-1)

        a_slot, ub_s0, ub_s1, b0_pre = _uv_run_range_cube(
            attn_out,
            w_uv,
            l1,
            l0a,
            l0c,
            ub_uv0_c,
            ub_uv1_c,
            t_l1b0_uv,
            t_l1b1_uv,
            t_l0b0_uv,
            t_l0b1_uv,
            ab0,
            ab1,
            l1_0,
            l1_1,
            f_b0,
            f_b1,
            f_lb0,
            f_lb1,
            l0_f0,
            l0_f1,
            l0_r0,
            l0_r1,
            c0_free,
            c1_free,
            c0_done,
            c1_done,
            uv_rdy0,
            uv_done0,
            uv_rdy1,
            uv_done1,
            h0_u0,
            h0_u1,
            tla.Int32(0),
            T,
            num_m_uv,
            a_slot,
            ub_s0,
            ub_s1,
            b0_pre,
            nxt_h1,
            uv_half_contig,
            bypass_uv,
            64,
        )
        a_slot, ub_s0, ub_s1, b0_pre = _uv_run_range_cube(
            attn_out,
            w_uv,
            l1,
            l0a,
            l0c,
            ub_uv0_c,
            ub_uv1_c,
            t_l1b0_uv,
            t_l1b1_uv,
            t_l0b0_uv,
            t_l0b1_uv,
            ab0,
            ab1,
            l1_0,
            l1_1,
            f_b0,
            f_b1,
            f_lb0,
            f_lb1,
            l0_f0,
            l0_f1,
            l0_r0,
            l0_r1,
            c0_free,
            c1_free,
            c0_done,
            c1_done,
            uv_rdy0,
            uv_done0,
            uv_rdy1,
            uv_done1,
            h1_u0,
            h1_u1,
            tla.Int32(0),
            T,
            num_m_uv,
            a_slot,
            ub_s0,
            ub_s1,
            b0_pre,
            tla.Int32(-1),
            uv_half_contig,
            bypass_uv,
            64,
        )

        # Drain ONLY L1 flags so Stage B MTE2 immediately prefetches W_O
        tla.wait_flag(l1_0)
        tla.wait_flag(l1_1)
        tla.wait_flag(f_lb0)
        tla.wait_flag(f_lb1)

        zero = core - core
        gm_aq = _row(tla.recast_ptr(ws_aq.ptr, dtype=FP8), T, U_DIM, U_DIM)
        gm_asc = tla.make_tensor(
            tla.recast_ptr(ws_asc.ptr, dtype=E8),
            tla.make_layout(
                tla.make_shape((1, T), (2, U_SC // 2)),
                tla.make_stride((zero, U_SC), (1, 2)),
                origin_shape=tla.make_shape(T, U_SC),
                layoutTag=tla.arch.RowMajorMxScaleA,
            ),
        )
        gm_wo = tla.make_tensor(
            tla.recast_ptr(w_o_nz.ptr, dtype=FP8),
            tla.make_layout(
                tla.make_shape((16, U_DIM // 16), (32, H_OUT // 32)),
                tla.make_stride((32, 512), (1, U_DIM * 32)),
                origin_shape=tla.make_shape(U_DIM, H_OUT),
                layoutTag=tla.arch.zN,
            ),
        )
        gm_swo = tla.make_tensor(
            tla.recast_ptr(s_wo.ptr, dtype=E8),
            tla.make_layout(
                tla.make_shape((2, U_SC // 2), (1, H_OUT)),
                tla.make_stride((1, 2 * H_OUT), (zero, 2)),
                origin_shape=tla.make_shape(U_SC, H_OUT),
                layoutTag=tla.arch.RowMajorMxScaleB,
            ),
        )
        gm_out_t = _row(out.ptr, T, H_OUT, H_OUT)

        waited_q = tla.Int32(0)
        for tid in tla.range(core, total_wo_tiles, cores):
            if tla.const_expr(WO_SWIZZLE_2D):
                ti_n = tid // n_m
                ti_m = tid % n_m
            else:
                ti_m = tid // n_n
                ti_n = tid % n_n
            wb0 = tla.Int32(0)
            wb1 = tla.Int32(0)
            if use_per_core_n == 1:
                wb0 = (WO_N_BLOCKS * ti_n) // cores
                wb1 = (WO_N_BLOCKS * (ti_n + 1)) // cores
            else:
                wb0 = ti_n * 7
                wb1 = wb0 + 7
                if wb1 > WO_N_BLOCKS:
                    wb1 = tla.Int32(WO_N_BLOCKS)
            col_s = wb0 * 32
            sn = (wb1 - wb0) * 32
            wo_ms = ti_m * m_bal
            wo_mc = T - wo_ms
            if wo_mc > m_bal:
                wo_mc = m_bal
            if sn > 0 and wo_mc > 0:
                nwq = tla.Int32(1) if waited_q == 0 else tla.Int32(0)
                if tla.const_expr(WO_K_TILE_B == WO_K_TILE_A):
                    _run_wo_strip_sym(
                        gm_aq,
                        gm_asc,
                        gm_wo,
                        gm_swo,
                        gm_out_t,
                        l1,
                        l0a,
                        l0b,
                        l0c,
                        wo_flags_sym,
                        c0_free,
                        c1_free,
                        wo_ms,
                        wo_mc,
                        col_s,
                        sn,
                        q_for_cube,
                        nwq,
                        split_k_step_a,
                        bypass_wo,
                        bypass_swo,
                        WO_K_TILE_B,
                        WO_INNER_K,
                        WO_A_SZ,
                        WO_SA_SZ,
                        WO_B_SZ,
                        WO_SB_SZ,
                    )
                else:
                    _run_wo_strip_asym(
                        gm_aq,
                        gm_asc,
                        gm_wo,
                        gm_swo,
                        gm_out_t,
                        l1,
                        l0a,
                        l0b,
                        l0c,
                        wo_flags_asym,
                        c0_free,
                        c1_free,
                        wo_ms,
                        wo_ms,
                        wo_mc,
                        col_s,
                        sn,
                        q_for_cube,
                        nwq,
                        split_k_step_a,
                        bypass_wo,
                        bypass_swo,
                        WO_K_TILE_B,
                        WO_K_TILE_A,
                        WO_INNER_K,
                        WO_A_SZ,
                        WO_SA_SZ,
                        WO_B_SZ,
                        WO_SB_SZ,
                    )
                waited_q = tla.Int32(1)

        if waited_q == 0:
            tla.wait_flag(l0_f0)
            tla.wait_flag(l0_f1)
            tla.wait_flag(c0_free)
            tla.wait_flag(c1_free)
            tla.cross_core_wait_flag(q_for_cube, tla.pipes.MTE2, aiv_id=0)
            tla.cross_core_wait_flag(q_for_cube, tla.pipes.MTE2, aiv_id=0)
        tla.pipe_barrier(tla.pipes.ALL)

    with tla.vector():
        f_v2m3_0 = tla.flag("ae2_v2m3_0", tla.pipes.VECTOR, tla.pipes.MTE3, id=0)
        f_m32v_0 = tla.flag("ae2_m32v_0", tla.pipes.MTE3, tla.pipes.VECTOR, id=0)
        f_v2m3_1 = tla.flag("ae2_v2m3_1", tla.pipes.VECTOR, tla.pipes.MTE3, id=1)
        f_m32v_1 = tla.flag("ae2_m32v_1", tla.pipes.MTE3, tla.pipes.VECTOR, id=1)

        ub_uv0_v = tla.recast_ptr(ub + UB_UV_0, dtype=BF16)
        ub_uv1_v = tla.recast_ptr(ub + UB_UV_1, dtype=BF16)
        ub_fp8_0 = ub + UB_FP8_0
        ub_sc_0 = ub + UB_SC_0
        ub_fp8_1 = ub + UB_FP8_1
        ub_sc_1 = ub + UB_SC_1

        tla.set_flag(f_m32v_0)
        tla.set_flag(f_m32v_1)

        total_tiles = _count_vec_tiles(h0_u0, h0_u1, num_m_uv, sub) + _count_vec_tiles(h1_u0, h1_u1, num_m_uv, sub)
        if total_tiles >= 1:
            if sub == 0:
                tla.cross_core_set_flag(uv_rdy0, tla.pipes.VECTOR, aiv_id=0)
            else:
                tla.cross_core_set_flag(uv_rdy1, tla.pipes.VECTOR, aiv_id=1)
        if total_tiles >= 2:
            if sub == 0:
                tla.cross_core_set_flag(uv_rdy0, tla.pipes.VECTOR, aiv_id=0)
            else:
                tla.cross_core_set_flag(uv_rdy1, tla.pipes.VECTOR, aiv_id=1)

        bs = tla.Int32(0)
        ubs = tla.Int32(0)
        tidx = tla.Int32(0)

        bs, ubs, tidx = _vec_quant_range(
            ws_aq,
            ws_asc,
            ub_uv0_v,
            ub_uv1_v,
            ub_fp8_0,
            ub_sc_0,
            ub_fp8_1,
            ub_sc_1,
            f_v2m3_0,
            f_m32v_0,
            f_v2m3_1,
            f_m32v_1,
            uv_rdy0,
            uv_done0,
            uv_rdy1,
            uv_done1,
            h0_u0,
            h0_u1,
            T,
            num_m_uv,
            sub,
            bs,
            ubs,
            tidx,
            total_tiles,
            64,
        )
        tla.pipe_barrier(tla.pipes.MTE3)
        tla.cross_core_set_flag(q_done, tla.pipes.MTE3)
        tla.cross_core_wait_flag(q_done, tla.pipes.MTE3)
        if sub == 0:
            tla.cross_core_set_flag(q_for_cube, tla.pipes.MTE3, aiv_id=0)

        bs, ubs, tidx = _vec_quant_range(
            ws_aq,
            ws_asc,
            ub_uv0_v,
            ub_uv1_v,
            ub_fp8_0,
            ub_sc_0,
            ub_fp8_1,
            ub_sc_1,
            f_v2m3_0,
            f_m32v_0,
            f_v2m3_1,
            f_m32v_1,
            uv_rdy0,
            uv_done0,
            uv_rdy1,
            uv_done1,
            h1_u0,
            h1_u1,
            T,
            num_m_uv,
            sub,
            bs,
            ubs,
            tidx,
            total_tiles,
            64,
        )
        tla.wait_flag(f_m32v_0)
        tla.wait_flag(f_m32v_1)
        tla.pipe_barrier(tla.pipes.MTE3)
        tla.cross_core_set_flag(q_done, tla.pipes.MTE3)
        tla.cross_core_wait_flag(q_done, tla.pipes.MTE3)
        if sub == 0:
            tla.cross_core_set_flag(q_for_cube, tla.pipes.MTE3, aiv_id=0)


@tla.kernel(core_ratio=tla.arch.C1V2)
def atten_epilogue_prefill_kernel(
    attn_out: tla.Tensor,  # [T, 64, 512] BF16
    w_uv: tla.Tensor,  # [64, 512, 256] BF16 RowMajor
    w_o_nz: tla.Tensor,  # [192, 1024, 16, 32] FP8 packed NZ
    s_wo: tla.Tensor,  # [512, 6144] E8M0 pair-interleaved
    ws_aq: tla.Tensor,  # [<=4096, 16384] FP8 u8 (100% L2-resident)
    ws_asc: tla.Tensor,  # [<=4096, 512] E8M0 u8
    out: tla.Tensor,  # [T, 6144] BF16
    T: tla.Int32,
    bypass_uv: tla.Constexpr[bool] = True,
    uv_half_contig: tla.Constexpr[bool] = False,
):
    """High-MFU Prefill Kernel (T >= 2048, up to 512K+ tokens).

    - In-kernel M-chunked loop (CHUNK_M=4096) caps ws_aq at 64 MiB (100% L2-resident).
    - Stage A M_UV_MAX=128 (512 KB L1, 104 KB UB) for full 128x128 BF16 Cube tiles.
    - Stage B full-L0C M=256xN=256 (24 N-strips) + Asym KB=512/KA=256/IK=128
      + 2D tile-group L2 swizzle (SWIZ_GM=8).
    """
    CHUNK_M = 4096
    M_UV_MAX = 128
    WO_N_BLKS = 8  # N_TILE = 256 (24 strips = 6144 / 256)
    SWIZ_GM = 8  # 8 M-tiles x 24 N-strips L2 block swizzle
    WO_K_TILE_B = 512
    WO_K_TILE_A = 256
    WO_INNER_K = 128
    A_SZ = 64 * 1024  # 256 * 256
    SA_SZ = 4 * 1024
    B_SZ = 128 * 1024  # 512 * 256
    SB_SZ = 4 * 1024

    core = tla.arch.block_idx()
    cores = tla.arch.block_num()
    sub = tla.arch.sub_block_idx()

    l1 = tla.allocate(512 * 1024, U8, tla.AddressSpace.l1, 512)
    l0a = tla.allocate(64 * 1024, U8, tla.AddressSpace.l0a, 1024)
    l0b = tla.allocate(64 * 1024, U8, tla.AddressSpace.l0b, 1024)
    l0c = tla.allocate(64 * 1024, F32, tla.AddressSpace.l0c, 1024)
    UB_UV_SZ = M_UV_MAX * 128 * 2
    UB_FP8_SZ = M_UV_MAX * 128
    UB_SC_SZ = M_UV_MAX * 32
    ub = tla.allocate(2 * UB_UV_SZ + 2 * (UB_FP8_SZ + UB_SC_SZ), U8, tla.AddressSpace.ub, 256)

    uv_rdy0 = tla.cross_flag("aep_uv_rdy0", mode=4)
    uv_done0 = tla.cross_flag("aep_uv_done0", mode=4)
    uv_rdy1 = tla.cross_flag("aep_uv_rdy1", mode=4)
    uv_done1 = tla.cross_flag("aep_uv_done1", mode=4)
    q_done = tla.cross_flag("aep_q_done", mode=0)
    q_for_cube = tla.cross_flag("aep_q_cube", mode=4)
    b_done = tla.cross_flag("aep_b_done", mode=0)

    HALF_HEADS = HEADS // 2
    h0_heads = tla.Int32(HALF_HEADS)
    if cores < HALF_HEADS:
        h0_heads = ((HALF_HEADS // cores) * cores // 4) * 4
        if h0_heads < 8:
            h0_heads = tla.Int32(HALF_HEADS)
    half0_uv = h0_heads * 2
    half1_uv = 128 - half0_uv
    split_k_step_a = (h0_heads * D_V) // WO_K_TILE_A

    h0_u0 = (half0_uv * core) // cores
    h0_u1 = (half0_uv * (core + 1)) // cores
    c1 = (core + 1) % cores
    h1_u0 = half0_uv + (half1_uv * c1) // cores
    h1_u1 = half0_uv + (half1_uv * (c1 + 1)) // cores
    num_chunks = (T + CHUNK_M - 1) // CHUNK_M

    with tla.cube():
        ab0 = tla.flag("aep_ab0", tla.pipes.MTE2, tla.pipes.MTE1, id=0)
        ab1 = tla.flag("aep_ab1", tla.pipes.MTE2, tla.pipes.MTE1, id=1)
        l0_r0 = tla.flag("aep_l0r0", tla.pipes.MTE1, tla.pipes.CUBE, id=0)
        l0_r1 = tla.flag("aep_l0r1", tla.pipes.MTE1, tla.pipes.CUBE, id=1)
        l1_0 = tla.flag("aep_l10", tla.pipes.MTE1, tla.pipes.MTE2, id=0)
        l1_1 = tla.flag("aep_l11", tla.pipes.MTE1, tla.pipes.MTE2, id=1)
        l0_f0 = tla.flag("aep_l0f0", tla.pipes.CUBE, tla.pipes.MTE1, id=0)
        l0_f1 = tla.flag("aep_l0f1", tla.pipes.CUBE, tla.pipes.MTE1, id=1)
        c0_free = tla.flag("aep_c0f", tla.pipes.FIX, tla.pipes.CUBE, id=0)
        c1_free = tla.flag("aep_c1f", tla.pipes.FIX, tla.pipes.CUBE, id=1)
        c0_done = tla.flag("aep_c0d", tla.pipes.CUBE, tla.pipes.FIX, id=0)
        c1_done = tla.flag("aep_c1d", tla.pipes.CUBE, tla.pipes.FIX, id=1)
        f_b0 = tla.flag("aep_uv_b0", tla.pipes.MTE2, tla.pipes.MTE1, id=2)
        f_b1 = tla.flag("aep_uv_b1", tla.pipes.MTE2, tla.pipes.MTE1, id=3)
        f_lb0 = tla.flag("aep_uv_lb0", tla.pipes.MTE1, tla.pipes.MTE2, id=2)
        f_lb1 = tla.flag("aep_uv_lb1", tla.pipes.MTE1, tla.pipes.MTE2, id=3)
        wo_flags_asym = (ab0, ab1, l0_r0, l0_r1, l1_0, l1_1, l0_f0, l0_f1, f_b0, f_b1, f_lb0, f_lb1)

        t_l1b0_uv = tla.make_tensor(
            tla.recast_ptr(l1 + 256 * 1024, dtype=BF16), tla.make_layout_with_tag((D_KV, 128), BF16, tla.arch.zN)
        )
        t_l1b1_uv = tla.make_tensor(
            tla.recast_ptr(l1 + 384 * 1024, dtype=BF16), tla.make_layout_with_tag((D_KV, 128), BF16, tla.arch.zN)
        )
        t_l0b0_uv = tla.make_tensor(
            tla.recast_ptr(l0b, dtype=BF16), tla.make_layout_with_tag((128, 128), BF16, tla.arch.nZ)
        )
        t_l0b1_uv = tla.make_tensor(
            tla.recast_ptr(l0b + 32768, dtype=BF16), tla.make_layout_with_tag((128, 128), BF16, tla.arch.nZ)
        )
        ub_uv0_c = tla.recast_ptr(ub, dtype=BF16)
        ub_uv1_c = tla.recast_ptr(ub + UB_UV_SZ, dtype=BF16)

        zero = core - core
        gm_wo = tla.make_tensor(
            tla.recast_ptr(w_o_nz.ptr, dtype=FP8),
            tla.make_layout(
                tla.make_shape((16, U_DIM // 16), (32, H_OUT // 32)),
                tla.make_stride((32, 512), (1, U_DIM * 32)),
                origin_shape=tla.make_shape(U_DIM, H_OUT),
                layoutTag=tla.arch.zN,
            ),
        )
        gm_swo = tla.make_tensor(
            tla.recast_ptr(s_wo.ptr, dtype=E8),
            tla.make_layout(
                tla.make_shape((2, U_SC // 2), (1, H_OUT)),
                tla.make_stride((1, 2 * H_OUT), (zero, 2)),
                origin_shape=tla.make_shape(U_SC, H_OUT),
                layoutTag=tla.arch.RowMajorMxScaleB,
            ),
        )
        gm_out_t = _row(out.ptr, T, H_OUT, H_OUT)

        for ci in tla.range(0, num_chunks):
            m_base = ci * CHUNK_M
            chunk_T = T - m_base
            if chunk_T > CHUNK_M:
                chunk_T = tla.Int32(CHUNK_M)
            num_m_uv = (chunk_T + M_UV_MAX - 1) // M_UV_MAX

            tla.set_flag(l1_0)
            tla.set_flag(l1_1)
            tla.set_flag(f_lb0)
            tla.set_flag(f_lb1)
            tla.set_flag(l0_f0)
            tla.set_flag(l0_f1)
            tla.set_flag(c0_free)
            tla.set_flag(c1_free)

            a_slot = tla.Int32(0)
            ub_s0 = tla.Int32(0)
            ub_s1 = tla.Int32(0)
            b0_pre = tla.Int32(0)
            nxt_h1 = h1_u0 if (h1_u0 < h1_u1) else tla.Int32(-1)
            a_slot, ub_s0, ub_s1, b0_pre = _uv_run_range_cube(
                attn_out,
                w_uv,
                l1,
                l0a,
                l0c,
                ub_uv0_c,
                ub_uv1_c,
                t_l1b0_uv,
                t_l1b1_uv,
                t_l0b0_uv,
                t_l0b1_uv,
                ab0,
                ab1,
                l1_0,
                l1_1,
                f_b0,
                f_b1,
                f_lb0,
                f_lb1,
                l0_f0,
                l0_f1,
                l0_r0,
                l0_r1,
                c0_free,
                c1_free,
                c0_done,
                c1_done,
                uv_rdy0,
                uv_done0,
                uv_rdy1,
                uv_done1,
                h0_u0,
                h0_u1,
                m_base,
                chunk_T,
                num_m_uv,
                a_slot,
                ub_s0,
                ub_s1,
                b0_pre,
                nxt_h1,
                uv_half_contig,
                bypass_uv,
                M_UV_MAX,
            )
            a_slot, ub_s0, ub_s1, b0_pre = _uv_run_range_cube(
                attn_out,
                w_uv,
                l1,
                l0a,
                l0c,
                ub_uv0_c,
                ub_uv1_c,
                t_l1b0_uv,
                t_l1b1_uv,
                t_l0b0_uv,
                t_l0b1_uv,
                ab0,
                ab1,
                l1_0,
                l1_1,
                f_b0,
                f_b1,
                f_lb0,
                f_lb1,
                l0_f0,
                l0_f1,
                l0_r0,
                l0_r1,
                c0_free,
                c1_free,
                c0_done,
                c1_done,
                uv_rdy0,
                uv_done0,
                uv_rdy1,
                uv_done1,
                h1_u0,
                h1_u1,
                m_base,
                chunk_T,
                num_m_uv,
                a_slot,
                ub_s0,
                ub_s1,
                b0_pre,
                tla.Int32(-1),
                uv_half_contig,
                bypass_uv,
                M_UV_MAX,
            )
            tla.wait_flag(l1_0)
            tla.wait_flag(l1_1)
            tla.wait_flag(f_lb0)
            tla.wait_flag(f_lb1)

            gm_aq = _row(tla.recast_ptr(ws_aq.ptr, dtype=FP8), chunk_T, U_DIM, U_DIM)
            gm_asc = tla.make_tensor(
                tla.recast_ptr(ws_asc.ptr, dtype=E8),
                tla.make_layout(
                    tla.make_shape((1, chunk_T), (2, U_SC // 2)),
                    tla.make_stride((zero, U_SC), (1, 2)),
                    origin_shape=tla.make_shape(chunk_T, U_SC),
                    layoutTag=tla.arch.RowMajorMxScaleA,
                ),
            )
            n_n = tla.Int32(WO_N_BLOCKS // WO_N_BLKS)  # 24
            n_m = (chunk_T + 255) // 256
            total_wo_tiles = n_n * n_m

            waited_q = tla.Int32(0)
            for tid in tla.range(core, total_wo_tiles, cores):
                tiles_per_grp = SWIZ_GM * n_n
                grp_id = tid // tiles_per_grp
                rem_in_grp = tid % tiles_per_grp
                m_grp_start = grp_id * SWIZ_GM
                m_grp_h = n_m - m_grp_start
                if m_grp_h > SWIZ_GM:
                    m_grp_h = tla.Int32(SWIZ_GM)
                ti_n = rem_in_grp // m_grp_h
                ti_m = m_grp_start + (rem_in_grp % m_grp_h)
                col_s = ti_n * 256
                wo_ms = ti_m * 256
                wo_mc = chunk_T - wo_ms
                if wo_mc > 256:
                    wo_mc = tla.Int32(256)
                if wo_mc > 0:
                    nwq = tla.Int32(1) if waited_q == 0 else tla.Int32(0)
                    _run_wo_strip_asym(
                        gm_aq,
                        gm_asc,
                        gm_wo,
                        gm_swo,
                        gm_out_t,
                        l1,
                        l0a,
                        l0b,
                        l0c,
                        wo_flags_asym,
                        c0_free,
                        c1_free,
                        wo_ms,
                        m_base + wo_ms,
                        wo_mc,
                        col_s,
                        tla.Int32(256),
                        q_for_cube,
                        nwq,
                        split_k_step_a,
                        False,
                        False,
                        WO_K_TILE_B,
                        WO_K_TILE_A,
                        WO_INNER_K,
                        A_SZ,
                        SA_SZ,
                        B_SZ,
                        SB_SZ,
                    )
                    waited_q = tla.Int32(1)

            if waited_q == 0:
                tla.wait_flag(l0_f0)
                tla.wait_flag(l0_f1)
                tla.wait_flag(c0_free)
                tla.wait_flag(c1_free)
                tla.cross_core_wait_flag(q_for_cube, tla.pipes.MTE2, aiv_id=0)
                tla.cross_core_wait_flag(q_for_cube, tla.pipes.MTE2, aiv_id=0)

            if ci + 1 < num_chunks:
                tla.pipe_barrier(tla.pipes.MTE2)
                tla.cross_core_set_flag(b_done, tla.pipes.MTE2)
                tla.cross_core_wait_flag(b_done, tla.pipes.MTE2)
        tla.pipe_barrier(tla.pipes.ALL)

    with tla.vector():
        f_v2m3_0 = tla.flag("aep_v2m3_0", tla.pipes.VECTOR, tla.pipes.MTE3, id=0)
        f_m32v_0 = tla.flag("aep_m32v_0", tla.pipes.MTE3, tla.pipes.VECTOR, id=0)
        f_v2m3_1 = tla.flag("aep_v2m3_1", tla.pipes.VECTOR, tla.pipes.MTE3, id=1)
        f_m32v_1 = tla.flag("aep_m32v_1", tla.pipes.MTE3, tla.pipes.VECTOR, id=1)

        ub_uv0_v = tla.recast_ptr(ub, dtype=BF16)
        ub_uv1_v = tla.recast_ptr(ub + UB_UV_SZ, dtype=BF16)
        ub_fp8_0 = ub + 2 * UB_UV_SZ
        ub_sc_0 = ub_fp8_0 + UB_FP8_SZ
        ub_fp8_1 = ub_sc_0 + UB_SC_SZ
        ub_sc_1 = ub_fp8_1 + UB_FP8_SZ

        for ci in tla.range(0, num_chunks):
            m_base = ci * CHUNK_M
            chunk_T = T - m_base
            if chunk_T > CHUNK_M:
                chunk_T = tla.Int32(CHUNK_M)
            num_m_uv = (chunk_T + M_UV_MAX - 1) // M_UV_MAX

            tla.set_flag(f_m32v_0)
            tla.set_flag(f_m32v_1)

            total_tiles = _count_vec_tiles(h0_u0, h0_u1, num_m_uv, sub) + _count_vec_tiles(h1_u0, h1_u1, num_m_uv, sub)
            if total_tiles >= 1:
                if sub == 0:
                    tla.cross_core_set_flag(uv_rdy0, tla.pipes.VECTOR, aiv_id=0)
                else:
                    tla.cross_core_set_flag(uv_rdy1, tla.pipes.VECTOR, aiv_id=1)
            if total_tiles >= 2:
                if sub == 0:
                    tla.cross_core_set_flag(uv_rdy0, tla.pipes.VECTOR, aiv_id=0)
                else:
                    tla.cross_core_set_flag(uv_rdy1, tla.pipes.VECTOR, aiv_id=1)

            bs = tla.Int32(0)
            ubs = tla.Int32(0)
            tidx = tla.Int32(0)

            bs, ubs, tidx = _vec_quant_range(
                ws_aq,
                ws_asc,
                ub_uv0_v,
                ub_uv1_v,
                ub_fp8_0,
                ub_sc_0,
                ub_fp8_1,
                ub_sc_1,
                f_v2m3_0,
                f_m32v_0,
                f_v2m3_1,
                f_m32v_1,
                uv_rdy0,
                uv_done0,
                uv_rdy1,
                uv_done1,
                h0_u0,
                h0_u1,
                chunk_T,
                num_m_uv,
                sub,
                bs,
                ubs,
                tidx,
                total_tiles,
                M_UV_MAX,
            )
            tla.pipe_barrier(tla.pipes.MTE3)
            tla.cross_core_set_flag(q_done, tla.pipes.MTE3)
            tla.cross_core_wait_flag(q_done, tla.pipes.MTE3)
            if sub == 0:
                tla.cross_core_set_flag(q_for_cube, tla.pipes.MTE3, aiv_id=0)

            bs, ubs, tidx = _vec_quant_range(
                ws_aq,
                ws_asc,
                ub_uv0_v,
                ub_uv1_v,
                ub_fp8_0,
                ub_sc_0,
                ub_fp8_1,
                ub_sc_1,
                f_v2m3_0,
                f_m32v_0,
                f_v2m3_1,
                f_m32v_1,
                uv_rdy0,
                uv_done0,
                uv_rdy1,
                uv_done1,
                h1_u0,
                h1_u1,
                chunk_T,
                num_m_uv,
                sub,
                bs,
                ubs,
                tidx,
                total_tiles,
                M_UV_MAX,
            )
            tla.wait_flag(f_m32v_0)
            tla.wait_flag(f_m32v_1)
            tla.pipe_barrier(tla.pipes.MTE3)
            tla.cross_core_set_flag(q_done, tla.pipes.MTE3)
            tla.cross_core_wait_flag(q_done, tla.pipes.MTE3)
            if sub == 0:
                tla.cross_core_set_flag(q_for_cube, tla.pipes.MTE3, aiv_id=0)
