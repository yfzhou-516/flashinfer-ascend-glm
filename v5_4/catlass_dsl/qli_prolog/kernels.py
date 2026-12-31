"""Single-kernel dynamic-core CATLASS DSL implementation of GLM V5 QLI prolog.

Design highlights:
  1. Three-mode adaptive single-kernel architecture:
     - ``qli_prolog_tiny_decode_kernel`` (``T <= 64`` and ``ncores >= 24``):
       Zero-overlap 500 KB L1 layout issuing ``W_K + weight_proj + q_norm +
       256 KB contiguous W_Q[h0]`` back-to-back at Cycle 0, selective
       ``CachePolicy.DISABLE`` on single-read ``w_q_nz/s_wq``, flipped
       ``Q_Had(last)``-before-``K_Had`` drain, ``unit_flag=0b11``, and
       2x-unrolled RoPE with Cycle-0 AIV ``sin/cos`` preload.
     - ``qli_prolog_kernel`` (``65 <= T < 768`` and general fallback for any
       ``ncores >= 1``): minimum-``w_k``-read 2D Split-M x Split-K Stage 1
       ``W_K`` (``wk_m_tile=128``) with non-blocking ``wk_done`` barrier,
       selective ``CachePolicy.DISABLE`` on ``w_q_nz/s_wq`` and Stage-3
       ``hidden``, always double-buffered ``q_norm`` L1A, early ``K_Had`` at
       ``tile_idx==1``, and M-sharded BF16 ``weight_proj`` split across
       Stage 3A/3B around ``Q_Had(last)`` (zero WP atomics).
     - ``qli_prolog_prefill_kernel`` (``T >= 768``): ``256x256`` Q tiling with
       software-pipelined dual-AIV overlap (``RoPE(s) + UB->L1(s)`` before
       ``MXQuant(s-1) + GM(s-1)``), dynamic Split-K Stage 1 ``W_K`` with pinned
       ``hidden_scale`` and odd/even ``Q_proj(0)`` prefetch, adaptive BF16
       ``weight_proj`` (direct ``K=512`` for ``k_tot <= 64``; column-split
       zero-atomic ``L0C->UB`` AIV accumulation for ``k_tot > 64``), and
       keep-in-L0C Stage 3A/3B with ``kk=6`` and ``Drain Q_Had(last)`` prefetch.
  2. Dynamic core sharding via ``tla.arch.block_num()`` — a single compiled binary
     per mode supports any physical Cube core count (e.g. 28/32/36 on Ascend
     950PR/DT) and any token count ``T >= 1`` without recompilation.
  3. On-chip fused Q/K epilogues with in-kernel Cycle-0 ``ws_kw`` zeroing for
     zero-global-cache NPUGraph safety and 64-bit KV cache byte addressing
     supporting ultra-long contexts (1M+).
"""
# CATLASS-DSL scalar clamping uses explicit branches rather than Python min/max builtins.
# pylint: disable=consider-using-min-builtin,consider-using-max-builtin

from catlass import tla

from flashinfer.operators.models.glm_v5.qli_prolog.operator import (
    HEAD_DIM as Q_DIM,
    HIDDEN as H,
    KW_WIDTH as KW_N,
    MX_GROUP as MX_G,
    Q_HEADS,
    Q_LORA as R,
    Q_OUT_DIM as Q_N,
    WEIGHT_DIM as WP_N,
)

BF16 = tla.BFloat16
F32 = tla.Float32
FP8 = tla.Float8E4M3FN
E8 = tla.Float8E8M0
U8 = tla.UInt8
U16 = tla.UInt16
I16 = tla.Int16

RNE = tla.params.RoundMode.CAST_RINT
EVEN = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO)
ODD = tla.params.CastParams(reg_slot=tla.params.RegSlot.ONE)
TO_BF16 = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO, round_mode=RNE, sat_mode=tla.params.SatMode.NOSAT)
QUANT_FP8 = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO, round_mode=RNE, sat_mode=tla.params.SatMode.SAT)
QUANT_FP8_ODD = tla.params.CastParams(reg_slot=tla.params.RegSlot.ONE, round_mode=RNE, sat_mode=tla.params.SatMode.SAT)
LOAD_INTLV_BF16 = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B16)
STORE_SCALE = tla.params.UnalignStoreParams()
CP_DIS = tla.params.CachePolicy.DISABLE


@tla.jit
def _row(ptr, m, n, stride):
    return tla.make_tensor(
        ptr,
        tla.make_layout(tla.make_shape(m, n), tla.make_stride(stride, 1), layoutTag=tla.arch.RowMajor),
    )


@tla.jit
def _sub(tensor, r, c, m, n):
    return tla.get_tile(tensor, tla.make_coord(r, c), tla.make_shape(m, n))


@tla.jit
def _zero_f32_ub(dst_ptr, n_elems: tla.Constexpr[int]):
    """Zero n_elems FP32 elements in UB (n_elems must be a multiple of 64)."""
    n_vecs = n_elems // 64
    dst_t = _row(dst_ptr, n_vecs, 64, 64)
    with tla.vec.func(mode="simd"):
        m64 = tla.create_mask(pattern=tla.mask.ALL, dtype=F32)
        c_zero = tla.full(0.0, dtype=F32)
        for vi in tla.range(0, n_vecs):
            _sub(dst_t, vi, 0, 1, 64).store(c_zero, mask=m64)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _rope64_rows_ub(x_bf16_ptr, sin_bf16_ptr, cos_bf16_ptr, rows):
    """In-place interleaved RoPE on first 64 dims of [rows, 128] BF16 in UB."""
    x_t = _row(x_bf16_ptr, rows, 128, 128)
    sin_t = _row(sin_bf16_ptr, rows, 64, 64)
    cos_t = _row(cos_bf16_ptr, rows, 64, 64)
    with tla.vec.func(mode="simd"):
        unpack = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
        pack = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
        active, _ = tla.update_mask(32, dtype=F32)
        store_m, _ = tla.update_mask(64, dtype=BF16)
        upper_lanes = tla.arange(32, dtype=tla.Int32)
        for i in tla.range(0, rows):
            sin_low = _sub(sin_t, i, 0, 1, 64).load(unpack).to(F32, EVEN)
            cos_low = _sub(cos_t, i, 0, 1, 64).load(unpack).to(F32, EVEN)
            sin_high = tla.gather(sin_low, upper_lanes)
            cos_high = tla.gather(cos_low, upper_lanes)
            vals = _sub(x_t, i, 0, 1, 64).load()
            ev = vals.to(F32, EVEN)
            od = vals.to(F32, ODD)
            lo = tla.sub(tla.mul(ev, cos_low, mask=active), tla.mul(od, sin_low, mask=active), mask=active)
            hi = tla.add(tla.mul(ev, sin_high, mask=active), tla.mul(od, cos_high, mask=active), mask=active)
            _sub(x_t, i, 0, 1, 32).store(lo.to(BF16, TO_BF16, mask=active), pack, mask=store_m)
            _sub(x_t, i, 32, 1, 32).store(hi.to(BF16, TO_BF16, mask=active), pack, mask=store_m)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _rope64_rows_ub_2x(x_bf16_ptr, sin_bf16_ptr, cos_bf16_ptr, rows):
    """2x-unrolled in-place interleaved RoPE on first 64 dims of [rows, 128] BF16 in UB."""
    x_t = _row(x_bf16_ptr, rows, 128, 128)
    sin_t = _row(sin_bf16_ptr, rows, 64, 64)
    cos_t = _row(cos_bf16_ptr, rows, 64, 64)
    with tla.vec.func(mode="simd"):
        unpack = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
        pack = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
        active, _ = tla.update_mask(32, dtype=F32)
        store_m, _ = tla.update_mask(64, dtype=BF16)
        upper_lanes = tla.arange(32, dtype=tla.Int32)
        n_pairs = rows // 2
        for p in tla.range(0, n_pairs):
            i0 = p * 2
            i1 = i0 + 1
            s0 = _sub(sin_t, i0, 0, 1, 64).load(unpack).to(F32, EVEN)
            c0 = _sub(cos_t, i0, 0, 1, 64).load(unpack).to(F32, EVEN)
            s1 = _sub(sin_t, i1, 0, 1, 64).load(unpack).to(F32, EVEN)
            c1 = _sub(cos_t, i1, 0, 1, 64).load(unpack).to(F32, EVEN)
            sh0 = tla.gather(s0, upper_lanes)
            ch0 = tla.gather(c0, upper_lanes)
            sh1 = tla.gather(s1, upper_lanes)
            ch1 = tla.gather(c1, upper_lanes)
            v0 = _sub(x_t, i0, 0, 1, 64).load()
            v1 = _sub(x_t, i1, 0, 1, 64).load()
            ev0 = v0.to(F32, EVEN)
            od0 = v0.to(F32, ODD)
            ev1 = v1.to(F32, EVEN)
            od1 = v1.to(F32, ODD)
            lo0 = tla.sub(tla.mul(ev0, c0, mask=active), tla.mul(od0, s0, mask=active), mask=active)
            hi0 = tla.add(tla.mul(ev0, sh0, mask=active), tla.mul(od0, ch0, mask=active), mask=active)
            lo1 = tla.sub(tla.mul(ev1, c1, mask=active), tla.mul(od1, s1, mask=active), mask=active)
            hi1 = tla.add(tla.mul(ev1, sh1, mask=active), tla.mul(od1, ch1, mask=active), mask=active)
            _sub(x_t, i0, 0, 1, 32).store(lo0.to(BF16, TO_BF16, mask=active), pack, mask=store_m)
            _sub(x_t, i0, 32, 1, 32).store(hi0.to(BF16, TO_BF16, mask=active), pack, mask=store_m)
            _sub(x_t, i1, 0, 1, 32).store(lo1.to(BF16, TO_BF16, mask=active), pack, mask=store_m)
            _sub(x_t, i1, 32, 1, 32).store(hi1.to(BF16, TO_BF16, mask=active), pack, mask=store_m)
        if rows % 2 != 0:
            il = rows - 1
            sl = _sub(sin_t, il, 0, 1, 64).load(unpack).to(F32, EVEN)
            cl = _sub(cos_t, il, 0, 1, 64).load(unpack).to(F32, EVEN)
            shl = tla.gather(sl, upper_lanes)
            chl = tla.gather(cl, upper_lanes)
            vl = _sub(x_t, il, 0, 1, 64).load()
            evl = vl.to(F32, EVEN)
            odl = vl.to(F32, ODD)
            lol = tla.sub(tla.mul(evl, cl, mask=active), tla.mul(odl, sl, mask=active), mask=active)
            hil = tla.add(tla.mul(evl, shl, mask=active), tla.mul(odl, chl, mask=active), mask=active)
            _sub(x_t, il, 0, 1, 32).store(lol.to(BF16, TO_BF16, mask=active), pack, mask=store_m)
            _sub(x_t, il, 32, 1, 32).store(hil.to(BF16, TO_BF16, mask=active), pack, mask=store_m)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _mx_quant_128_rows_ub_strided_sc(src_bf16_ptr, dst_fp8_u8_ptr, dst_sc_u8_ptr, rows, max_rows: tla.Constexpr[int]):
    """Quantize [rows, 128] BF16 -> [rows, 128] FP8 + [rows, 4] E8M0 (32B row-strided in UB)."""
    max_elems = max_rows * 128
    n_pairs = (rows + 1) // 2
    q_t = _row(dst_fp8_u8_ptr, 1, max_elems, max_elems)
    sc_row_t = _row(dst_sc_u8_ptr, max_rows + 2, 32, 32)
    with tla.vec.func(mode="simd"):
        lanes = tla.arange(dtype=I16)
        abs_mask = tla.full(0x7FFF, dtype=I16)
        mask16 = tla.create_mask(pattern=tla.mask.ALL, dtype=I16)
        emax = tla.full(8, dtype=I16)
        c254 = tla.full(254, dtype=I16)
        c7f80 = tla.full(0x7F80, dtype=I16)
        c255 = tla.full(255, dtype=I16)
        c_pos448 = tla.full(448.0, dtype=BF16)
        c_neg448 = tla.full(-448.0, dtype=BF16)
        groups = tla.shift_right(lanes, 4)
        idx_r1 = tla.add(lanes, tla.full(4, dtype=I16))
        src_t = _row(src_bf16_ptr, 1, max_elems, max_elems)
        for p in tla.range(0, n_pairs):
            j = p * 256
            r0 = p * 2
            pair = _sub(src_t, 0, j, 1, 256).load(params=LOAD_INTLV_BF16)
            even, odd = pair[0], pair[1]
            abs_ev = tla.bitwise_and(even.bitcast(I16), abs_mask)
            abs_od = tla.bitwise_and(odd.bitcast(I16), abs_mask)
            maximum = tla.max(abs_ev, abs_od).reduce(tla.ReductionOp.MAX, mode=tla.ReduceMode.INTRA_BLOCK, mask=mask16)
            exponent = tla.shift_right(maximum, 7)
            scale = tla.sub(tla.max(exponent, emax), emax)
            inverse = tla.shift_left(tla.sub(c254, scale), 7)
            gain = tla.gather(inverse, groups).bitcast(BF16)
            s_ev = tla.min(tla.max(tla.mul(even, gain), c_neg448), c_pos448)
            s_od = tla.min(tla.max(tla.mul(odd, gain), c_neg448), c_pos448)
            q_ev = s_ev.to(FP8, QUANT_FP8).bitcast(U8)
            q_od = s_od.to(FP8, QUANT_FP8_ODD).bitcast(U8)
            _sub(q_t, 0, j, 1, 256).store(tla.bitwise_or(q_ev, q_od))
            nan = tla.cmp(maximum.bitcast(U16), c7f80.bitcast(U16), "gt")
            scale = tla.where(nan, c255, scale)
            sc_r0, _ = tla.deinterleave(scale.bitcast(U8), scale.bitcast(U8))
            _sub(sc_row_t, r0, 0, 1, 4).store(sc_r0, params=STORE_SCALE)
            scale_hi = tla.gather(scale, idx_r1)
            sc_r1, _ = tla.deinterleave(scale_hi.bitcast(U8), scale_hi.bitcast(U8))
            _sub(sc_row_t, r0 + 1, 0, 1, 4).store(sc_r1, params=STORE_SCALE)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _k_ln_rope_and_zero_ub(
    ub_kw_ptr,
    ub_g_ptr,
    ub_b_ptr,
    ub_wout_ptr,
    ub_kbf_ptr,
    ub_sin_ptr,
    ub_cos_ptr,
    cnt,
    ln_eps,
):
    """For cnt tokens in UB:
    - split ws_kw[:, 128:160] -> ub_wout
    - FP32 LayerNorm on ws_kw[:, :128] -> BF16 ub_kbf
    - zero ub_kw in-place (for self-zeroing ws_kw back to GM)
    - in-place RoPE64 on ub_kbf
    """
    kw_t = _row(ub_kw_ptr, cnt, KW_N, KW_N)
    g_t = _row(ub_g_ptr, 1, 128, 128)
    b_t = _row(ub_b_ptr, 1, 128, 128)
    wout_t = _row(ub_wout_ptr, cnt, 32, 32)
    kbf_t = _row(ub_kbf_ptr, cnt, 128, 128)
    with tla.vec.func(mode="simd"):
        m64 = tla.create_mask(pattern=tla.mask.ALL, dtype=F32)
        m32, _ = tla.update_mask(32, dtype=F32)
        bf_m = tla.create_mask(pattern=tla.mask.ALL, dtype=BF16)
        pack_b32 = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
        inv128 = tla.full(1.0 / 128.0, dtype=F32)
        c_one = tla.full(1.0, dtype=F32)
        c_zero = tla.full(0.0, dtype=F32)
        c_eps = tla.full(ln_eps, dtype=F32)
        g0 = _sub(g_t, 0, 0, 1, 64).load()
        g1 = _sub(g_t, 0, 64, 1, 64).load()
        b0 = _sub(b_t, 0, 0, 1, 64).load()
        b1 = _sub(b_t, 0, 64, 1, 64).load()
        for ki in tla.range(0, cnt):
            k0 = _sub(kw_t, ki, 0, 1, 64).load()
            k1 = _sub(kw_t, ki, 64, 1, 64).load()
            w0 = _sub(kw_t, ki, 128, 1, 32).load()
            _sub(wout_t, ki, 0, 1, 32).store(w0, mask=m32)
            _sub(kw_t, ki, 0, 1, 64).store(c_zero, mask=m64)
            _sub(kw_t, ki, 64, 1, 64).store(c_zero, mask=m64)
            _sub(kw_t, ki, 128, 1, 32).store(c_zero, mask=m32)

            sum_v = tla.add(k0, k1, mask=m64).reduce(tla.ReductionOp.ADD, mask=m64)
            mean = tla.mul(tla.full(sum_v, dtype=F32), inv128, mask=m64)
            d0 = tla.sub(k0, mean, mask=m64)
            d1 = tla.sub(k1, mean, mask=m64)
            var_sum = tla.add(tla.mul(d0, d0, mask=m64), tla.mul(d1, d1, mask=m64), mask=m64).reduce(
                tla.ReductionOp.ADD, mask=m64
            )
            var = tla.mul(tla.full(var_sum, dtype=F32), inv128, mask=m64)
            rstd = tla.div(c_one, tla.sqrt(tla.add(var, c_eps, mask=m64), mask=m64), mask=m64)
            y0 = tla.add(tla.mul(tla.mul(d0, rstd, mask=m64), g0, mask=m64), b0, mask=m64)
            y1 = tla.add(tla.mul(tla.mul(d1, rstd, mask=m64), g1, mask=m64), b1, mask=m64)
            _sub(kbf_t, ki, 0, 1, 64).store(y0.to(BF16, TO_BF16, mask=m64), pack_b32, mask=bf_m)
            _sub(kbf_t, ki, 64, 1, 64).store(y1.to(BF16, TO_BF16, mask=m64), pack_b32, mask=bf_m)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
    _rope64_rows_ub(ub_kbf_ptr, ub_sin_ptr, ub_cos_ptr, cnt)


@tla.jit
def _k_only_ln_rope_and_zero_ub(
    ub_k_ptr,
    ub_g_ptr,
    ub_b_ptr,
    ub_kbf_ptr,
    ub_sin_ptr,
    ub_cos_ptr,
    cnt,
    ln_eps,
):
    """Fused K-only UB epilogue for Prefill (weight_proj writes weights_out directly):
    - FP32 LayerNorm on ws_k[:, :128] -> BF16 ub_kbf
    - zero ub_k in-place (for self-zeroing ws_k back to GM)
    - in-place RoPE64 on ub_kbf
    """
    k_t = _row(ub_k_ptr, cnt, 128, 128)
    g_t = _row(ub_g_ptr, 1, 128, 128)
    b_t = _row(ub_b_ptr, 1, 128, 128)
    kbf_t = _row(ub_kbf_ptr, cnt, 128, 128)
    with tla.vec.func(mode="simd"):
        m64 = tla.create_mask(pattern=tla.mask.ALL, dtype=F32)
        bf_m = tla.create_mask(pattern=tla.mask.ALL, dtype=BF16)
        pack_b32 = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B32)
        inv128 = tla.full(1.0 / 128.0, dtype=F32)
        c_one = tla.full(1.0, dtype=F32)
        c_zero = tla.full(0.0, dtype=F32)
        c_eps = tla.full(ln_eps, dtype=F32)
        g0 = _sub(g_t, 0, 0, 1, 64).load()
        g1 = _sub(g_t, 0, 64, 1, 64).load()
        b0 = _sub(b_t, 0, 0, 1, 64).load()
        b1 = _sub(b_t, 0, 64, 1, 64).load()
        for ki in tla.range(0, cnt):
            k0 = _sub(k_t, ki, 0, 1, 64).load()
            k1 = _sub(k_t, ki, 64, 1, 64).load()
            _sub(k_t, ki, 0, 1, 64).store(c_zero, mask=m64)
            _sub(k_t, ki, 64, 1, 64).store(c_zero, mask=m64)

            sum_v = tla.add(k0, k1, mask=m64).reduce(tla.ReductionOp.ADD, mask=m64)
            mean = tla.mul(tla.full(sum_v, dtype=F32), inv128, mask=m64)
            d0 = tla.sub(k0, mean, mask=m64)
            d1 = tla.sub(k1, mean, mask=m64)
            var_sum = tla.add(tla.mul(d0, d0, mask=m64), tla.mul(d1, d1, mask=m64), mask=m64).reduce(
                tla.ReductionOp.ADD, mask=m64
            )
            var = tla.mul(tla.full(var_sum, dtype=F32), inv128, mask=m64)
            rstd = tla.div(c_one, tla.sqrt(tla.add(var, c_eps, mask=m64), mask=m64), mask=m64)
            y0 = tla.add(tla.mul(tla.mul(d0, rstd, mask=m64), g0, mask=m64), b0, mask=m64)
            y1 = tla.add(tla.mul(tla.mul(d1, rstd, mask=m64), g1, mask=m64), b1, mask=m64)
            _sub(kbf_t, ki, 0, 1, 64).store(y0.to(BF16, TO_BF16, mask=m64), pack_b32, mask=bf_m)
            _sub(kbf_t, ki, 64, 1, 64).store(y1.to(BF16, TO_BF16, mask=m64), pack_b32, mask=bf_m)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
    _rope64_rows_ub(ub_kbf_ptr, ub_sin_ptr, ub_cos_ptr, cnt)


@tla.kernel(core_ratio=tla.arch.C1V2)
def qli_prolog_tiny_decode_kernel(
    hidden: tla.Tensor,
    hidden_fp8: tla.Tensor,
    hidden_scale: tla.Tensor,
    q_norm: tla.Tensor,
    q_norm_scale: tla.Tensor,
    w_k: tla.Tensor,
    s_wk: tla.Tensor,
    weight_proj: tla.Tensor,
    w_q_nz: tla.Tensor,
    s_wq: tla.Tensor,
    ln_gamma: tla.Tensor,
    ln_beta: tla.Tensor,
    rope_sin: tla.Tensor,
    rope_cos: tla.Tensor,
    hadamard: tla.Tensor,
    slot_map: tla.Tensor,
    ws_kw: tla.Tensor,
    weights_out: tla.Tensor,
    q_idx_out: tla.Tensor,
    q_sc_out: tla.Tensor,
    k_cache: tla.Tensor,
    k_sc_cache: tla.Tensor,
    T: tla.Int32,
    ln_eps: tla.Float32,
):
    """Tiny+Small Decode Q-First kernel (1 <= T <= 128, 24 <= ncores <= 32).

    Cycle-0 streams Q_proj(0) chunk 0 first (4x64KB W_Q with CachePolicy.DISABLE,
    zero MTE2 FIFO blocking), queues disjoint 1-slice W_K + W_P + Hadamard at
    sq_kk==3, runs 32-core 1-slice W_K + W_P hidden behind Q_RoPE(0), and waits
    non-blocking wk_done after Q_Had(0).
    """
    K_TILE = 512
    INNER_K = 256
    SK = 16
    ISK = 8
    WK_K_BLOCKS = H // 64
    WP_K_BLOCKS = H // 16
    K_VEC_CHUNK = 32

    core = tla.arch.block_idx()
    ncores = tla.arch.block_num()
    sub = tla.arch.sub_block_idx()

    m_cube = ((T + 15) // 16) * 16
    qt0 = (Q_HEADS * core) // ncores
    qt1 = (Q_HEADS * (core + 1)) // ncores
    n_qt = qt1 - qt0

    kt0 = (T * core) // ncores
    kt1 = (T * (core + 1)) // ncores
    k_tot = kt1 - kt0
    k_aiv = tla.Int32(1) if (n_qt % 2) == 1 else tla.Int32(0)

    wk_kb0 = (WK_K_BLOCKS * core) // ncores
    wk_kb1 = (WK_K_BLOCKS * (core + 1)) // ncores
    wk_k_start = wk_kb0 * 64
    wk_k_len = (wk_kb1 - wk_kb0) * 64
    wk_sk_start = wk_k_start // MX_G
    wk_sk_cnt = wk_k_len // MX_G

    wp_kb0 = (WP_K_BLOCKS * core) // ncores
    wp_kb1 = (WP_K_BLOCKS * (core + 1)) // ncores
    wp_k_start = wp_kb0 * 16
    wp_k_len = (wp_kb1 - wp_kb0) * 16
    wp_c0 = tla.Int32(1) if (wp_k_len <= 192 or m_cube <= 96) else tla.Int32(0)

    # 508 KB L1 layout (100% disjoint for ALL 1 <= T <= 128, 24 <= ncores <= 32):
    #   [0..128K):   WQ0(64K) + WQ1(64K)
    #   [128..256K): QA0(<=64K) + QA1(<=64K)
    #   [256..264K): SWQ0/1 + QSA0/1 (8K)
    #   [264..376K): HADB(32K) + QR0(32K) + QR1(32K) + KR(16K)
    #   [376..444K): W_K B/SB/A/SA (68K)
    #   [444..508K): W_P B/A (64K when wp_c0==1; else uses freed [0..80K) after Q_proj(0))
    OFF_WQ0 = 0
    OFF_WQ1 = 64 * 1024
    OFF_QA0 = 128 * 1024
    OFF_QA1 = 192 * 1024
    OFF_SWQ0 = 256 * 1024
    OFF_SWQ1 = 258 * 1024
    OFF_QSA0 = 260 * 1024
    OFF_QSA1 = 262 * 1024
    OFF_HADB = 264 * 1024
    OFF_QR0 = 296 * 1024
    OFF_QR1 = 328 * 1024
    OFF_KR = 360 * 1024
    OFF_WKB = 376 * 1024
    OFF_WKSB = 408 * 1024
    OFF_WKA = 410 * 1024
    OFF_WKSA = 442 * 1024
    OFF_WPB = 444 * 1024
    OFF_WPA = 460 * 1024

    l1 = tla.allocate(508 * 1024, U8, tla.AddressSpace.l1, 512)
    l0a = tla.allocate(64 * 1024, U8, tla.AddressSpace.l0a, 1024)
    l0b = tla.allocate(64 * 1024, U8, tla.AddressSpace.l0b, 1024)
    L0C_STRIDE = 16384
    l0c = tla.allocate(2 * L0C_STRIDE, F32, tla.AddressSpace.l0c, 1024)

    UB_QP = 0
    UB_QH = 32 * 1024
    UB_SIN = 64 * 1024
    UB_COS = 80 * 1024
    UB_FP8 = 96 * 1024
    UB_SC = 112 * 1024
    UB_LNG = 116 * 1024
    UB_LNB = 116 * 1024 + 512
    UB_KBF = 120 * 1024
    UB_KW = 136 * 1024
    UB_WOUT = 156 * 1024
    UB_KSIN = 160 * 1024
    UB_KCOS = 164 * 1024
    UB_KQH = 168 * 1024
    ub = tla.allocate(184 * 1024, U8, tla.AddressSpace.ub, 256)

    wk_done = tla.cross_flag("td_wk_done", mode=0)
    wk_vec = tla.cross_flag("td_wk_vec", mode=2)
    ws_zero_all = tla.cross_flag("td_ws_zall", mode=0)
    ws_zero_cube = tla.cross_flag("td_ws_zcube", mode=4)
    qproj_rdy = tla.cross_flag("td_qp_rdy", mode=4)
    qproj_done = tla.cross_flag("td_qp_done", mode=4)
    ub2l1_rdy = tla.cross_flag("td_u2l_rdy", mode=4)
    ub2l1_done = tla.cross_flag("td_u2l_done", mode=4)
    qhad_rdy = tla.cross_flag("td_qh_rdy", mode=4)
    qhad_done = tla.cross_flag("td_qh_done", mode=4)
    ku2l_done = tla.cross_flag("td_ku2l_done", mode=4)
    khad_done = tla.cross_flag("td_kh_done", mode=4)

    with tla.cube():
        f_0_rdy = tla.flag("td_0r", tla.pipes.MTE2, tla.pipes.MTE1, id=0)
        f_1_rdy = tla.flag("td_1r", tla.pipes.MTE2, tla.pipes.MTE1, id=1)
        f_wk_rdy = tla.flag("td_wkr", tla.pipes.MTE2, tla.pipes.MTE1, id=2)
        f_wp_rdy = tla.flag("td_wpr", tla.pipes.MTE2, tla.pipes.MTE1, id=3)
        f_had_rdy = tla.flag("td_hr", tla.pipes.MTE2, tla.pipes.MTE1, id=4)

        f_0_free = tla.flag("td_0f", tla.pipes.MTE1, tla.pipes.MTE2, id=0)
        f_1_free = tla.flag("td_1f", tla.pipes.MTE1, tla.pipes.MTE2, id=1)
        f_l0r0 = tla.flag("td_l0r0", tla.pipes.MTE1, tla.pipes.CUBE, id=0)
        f_l0r1 = tla.flag("td_l0r1", tla.pipes.MTE1, tla.pipes.CUBE, id=1)
        f_l0f0 = tla.flag("td_l0f0", tla.pipes.CUBE, tla.pipes.MTE1, id=0)
        f_l0f1 = tla.flag("td_l0f1", tla.pipes.CUBE, tla.pipes.MTE1, id=1)
        f_c0_free = tla.flag("td_c0f", tla.pipes.FIX, tla.pipes.CUBE, id=0)
        f_c1_free = tla.flag("td_c1f", tla.pipes.FIX, tla.pipes.CUBE, id=1)

        tla.set_flag(f_0_free)
        tla.set_flag(f_1_free)
        tla.set_flag(f_l0f0)
        tla.set_flag(f_l0f1)
        tla.set_flag(f_c0_free)
        tla.set_flag(f_c1_free)

        zero = core - core
        gm_h = _row(hidden.ptr, T, H, H)
        gm_hfp8 = _row(tla.recast_ptr(hidden_fp8.ptr, dtype=FP8), T, H, H)
        gm_hsc = tla.make_tensor(
            tla.recast_ptr(hidden_scale.ptr, dtype=E8),
            tla.make_layout(
                tla.make_shape((1, T), (2, (H // MX_G) // 2)),
                tla.make_stride((zero, H // MX_G), (1, 2)),
                origin_shape=tla.make_shape(T, H // MX_G),
                layoutTag=tla.arch.RowMajorMxScaleA,
            ),
        )
        gm_wk = _row(tla.recast_ptr(w_k.ptr, dtype=FP8), H, Q_DIM, Q_DIM)
        gm_swk = tla.make_tensor(
            tla.recast_ptr(s_wk.ptr, dtype=E8),
            tla.make_layout(
                tla.make_shape((2, (H // MX_G) // 2), (1, Q_DIM)),
                tla.make_stride((1, 2 * Q_DIM), (zero, 2)),
                origin_shape=tla.make_shape(H // MX_G, Q_DIM),
                layoutTag=tla.arch.RowMajorMxScaleB,
            ),
        )
        gm_wp = _row(weight_proj.ptr, H, WP_N, WP_N)
        gm_wskw = _row(ws_kw.ptr, T, KW_N, KW_N)
        gm_qa = _row(tla.recast_ptr(q_norm.ptr, dtype=FP8), T, R, R)
        gm_qsa = tla.make_tensor(
            tla.recast_ptr(q_norm_scale.ptr, dtype=E8),
            tla.make_layout(
                tla.make_shape((1, T), (2, (R // MX_G) // 2)),
                tla.make_stride((zero, R // MX_G), (1, 2)),
                origin_shape=tla.make_shape(T, R // MX_G),
                layoutTag=tla.arch.RowMajorMxScaleA,
            ),
        )
        gm_wq = tla.make_tensor(
            tla.recast_ptr(w_q_nz.ptr, dtype=FP8),
            tla.make_layout(
                tla.make_shape((16, R // 16), (32, Q_N // 32)),
                tla.make_stride((32, 512), (1, R * 32)),
                origin_shape=tla.make_shape(R, Q_N),
                layoutTag=tla.arch.zN,
            ),
        )
        gm_swq = tla.make_tensor(
            tla.recast_ptr(s_wq.ptr, dtype=E8),
            tla.make_layout(
                tla.make_shape((2, (R // MX_G) // 2), (1, Q_N)),
                tla.make_stride((1, 2 * Q_N), (zero, 2)),
                origin_shape=tla.make_shape(R // MX_G, Q_N),
                layoutTag=tla.arch.RowMajorMxScaleB,
            ),
        )

        l1_wq0 = tla.make_tensor(
            tla.recast_ptr(l1 + OFF_WQ0, dtype=FP8), tla.make_layout_with_tag((K_TILE, 128), FP8, tla.arch.zN)
        )
        l1_wq1 = tla.make_tensor(
            tla.recast_ptr(l1 + OFF_WQ1, dtype=FP8), tla.make_layout_with_tag((K_TILE, 128), FP8, tla.arch.zN)
        )
        l1_swq0 = tla.make_tensor(
            tla.recast_ptr(l1 + OFF_SWQ0, dtype=E8), tla.make_layout_with_tag((SK, 128), E8, tla.arch.nNMxScale)
        )
        l1_swq1 = tla.make_tensor(
            tla.recast_ptr(l1 + OFF_SWQ1, dtype=E8), tla.make_layout_with_tag((SK, 128), E8, tla.arch.nNMxScale)
        )
        l1_qa0 = tla.make_tensor(
            tla.recast_ptr(l1 + OFF_QA0, dtype=FP8), tla.make_layout_with_tag((T, K_TILE), FP8, tla.arch.zN)
        )
        l1_qa1 = tla.make_tensor(
            tla.recast_ptr(l1 + OFF_QA1, dtype=FP8), tla.make_layout_with_tag((T, K_TILE), FP8, tla.arch.zN)
        )
        l1_qsa0 = tla.make_tensor(
            tla.recast_ptr(l1 + OFF_QSA0, dtype=E8), tla.make_layout_with_tag((T, SK), E8, tla.arch.zZMxScale)
        )
        l1_qsa1 = tla.make_tensor(
            tla.recast_ptr(l1 + OFF_QSA1, dtype=E8), tla.make_layout_with_tag((T, SK), E8, tla.arch.zZMxScale)
        )
        l1_had_b = tla.make_tensor(
            tla.recast_ptr(l1 + OFF_HADB, dtype=BF16), tla.make_layout_with_tag((128, 128), BF16, tla.arch.zN)
        )
        h_l0b1 = tla.make_tensor(
            tla.recast_ptr(l0b + 32768, dtype=BF16), tla.make_layout_with_tag((128, 128), BF16, tla.arch.nZ)
        )

        tla.cross_core_set_flag(ub2l1_rdy, tla.pipes.MTE1, aiv_id=0)
        tla.cross_core_set_flag(ub2l1_rdy, tla.pipes.MTE1, aiv_id=1)

        # Cycle 0: Issue ONLY Q_proj(0) chunk 0 so chunks 0..3 stream with ZERO MTE2 FIFO blocking!
        if n_qt > 0:
            tla.wait_flag(f_0_free)
            tla.copy(l1_qa0, _sub(gm_qa, 0, 0, T, K_TILE))
            tla.copy(l1_qsa0, _sub(gm_qsa, 0, 0, T, SK))
            tla.copy(l1_wq0, _sub(gm_wq, 0, qt0 * 128, K_TILE, 128), cache_policy=CP_DIS)
            tla.copy(l1_swq0, _sub(gm_swq, 0, qt0 * 128, SK, 128), cache_policy=CP_DIS)
            tla.set_flag(f_0_rdy)
        else:
            tla.copy(l1_had_b, _row(hadamard.ptr, 128, 128, 128))
            tla.set_flag(f_had_rdy)

        had_pending = tla.Int32(1) if n_qt == 0 else tla.Int32(0)
        wk_launched = tla.Int32(0)
        ws_zero_waited = tla.Int32(0)

        for tile_idx in tla.range(0, n_qt):
            h_idx = qt0 + tile_idx
            if tile_idx > 0:
                tla.wait_flag(f_0_free)
                tla.copy(l1_qa0, _sub(gm_qa, 0, 0, T, K_TILE))
                tla.copy(l1_qsa0, _sub(gm_qsa, 0, 0, T, SK))
                tla.copy(l1_wq0, _sub(gm_wq, 0, h_idx * 128, K_TILE, 128), cache_policy=CP_DIS)
                tla.copy(l1_swq0, _sub(gm_swq, 0, h_idx * 128, SK, 128), cache_policy=CP_DIS)
                tla.set_flag(f_0_rdy)

            sq_l0a0 = tla.make_tensor(
                tla.recast_ptr(l0a, dtype=FP8), tla.make_layout_with_tag((T, INNER_K), FP8, tla.arch.zN)
            )
            sq_l0a1 = tla.make_tensor(
                tla.recast_ptr(l0a + 32768, dtype=FP8), tla.make_layout_with_tag((T, INNER_K), FP8, tla.arch.zN)
            )
            sq_l0b0 = tla.make_tensor(
                tla.recast_ptr(l0b, dtype=FP8), tla.make_layout_with_tag((INNER_K, 128), FP8, tla.arch.nZ)
            )
            sq_l0b1 = tla.make_tensor(
                tla.recast_ptr(l0b + 32768, dtype=FP8), tla.make_layout_with_tag((INNER_K, 128), FP8, tla.arch.nZ)
            )
            acc_sq = tla.make_tensor(l0c, tla.make_layout_with_tag((m_cube, 128), F32, tla.arch.L0Clayout))
            tla.wait_flag(f_c0_free)
            for sq_kk in tla.range_constexpr(4):
                sq_nxt = sq_kk + 1
                if tla.const_expr(sq_kk % 2 == 0):
                    if tla.const_expr(sq_nxt < 4):
                        tla.wait_flag(f_1_free)
                        tla.copy(l1_qa1, _sub(gm_qa, 0, sq_nxt * K_TILE, T, K_TILE))
                        tla.copy(l1_qsa1, _sub(gm_qsa, 0, sq_nxt * SK, T, SK))
                        tla.copy(l1_wq1, _sub(gm_wq, sq_nxt * K_TILE, h_idx * 128, K_TILE, 128), cache_policy=CP_DIS)
                        tla.copy(l1_swq1, _sub(gm_swq, sq_nxt * SK, h_idx * 128, SK, 128), cache_policy=CP_DIS)
                        tla.set_flag(f_1_rdy)
                    tla.wait_flag(f_0_rdy)
                    tla.wait_flag(f_l0f0)
                    tla.copy(sq_l0a0, _sub(l1_qa0, 0, 0, T, INNER_K), scale=_sub(l1_qsa0, 0, 0, T, ISK))
                    tla.copy(sq_l0b0, _sub(l1_wq0, 0, 0, INNER_K, 128), scale=_sub(l1_swq0, 0, 0, ISK, 128))
                    tla.set_flag(f_l0r0)
                    tla.wait_flag(f_l0f1)
                    tla.copy(sq_l0a1, _sub(l1_qa0, 0, INNER_K, T, INNER_K), scale=_sub(l1_qsa0, 0, ISK, T, ISK))
                    tla.copy(sq_l0b1, _sub(l1_wq0, INNER_K, 0, INNER_K, 128), scale=_sub(l1_swq0, ISK, 0, ISK, 128))
                    tla.set_flag(f_0_free)
                    tla.set_flag(f_l0r1)
                    tla.wait_flag(f_l0r0)
                    tla.mmad_mx(acc_sq, sq_l0a0, sq_l0b0, init_c=(sq_kk == 0))
                    tla.set_flag(f_l0f0)
                    tla.wait_flag(f_l0r1)
                    tla.mmad_mx(acc_sq, sq_l0a1, sq_l0b1, init_c=False)
                    tla.set_flag(f_l0f1)
                else:
                    if tla.const_expr(sq_nxt < 4):
                        tla.wait_flag(f_0_free)
                        tla.copy(l1_qa0, _sub(gm_qa, 0, sq_nxt * K_TILE, T, K_TILE))
                        tla.copy(l1_qsa0, _sub(gm_qsa, 0, sq_nxt * SK, T, SK))
                        tla.copy(l1_wq0, _sub(gm_wq, sq_nxt * K_TILE, h_idx * 128, K_TILE, 128), cache_policy=CP_DIS)
                        tla.copy(l1_swq0, _sub(gm_swq, sq_nxt * SK, h_idx * 128, SK, 128), cache_policy=CP_DIS)
                        tla.set_flag(f_0_rdy)
                    else:
                        if tile_idx == 0:
                            if wk_k_len > 0:
                                wk_l1b_c0 = tla.make_tensor(
                                    tla.recast_ptr(l1 + OFF_WKB, dtype=FP8),
                                    tla.make_layout_with_tag((wk_k_len, Q_DIM), FP8, tla.arch.zN),
                                )
                                wk_l1sb_c0 = tla.make_tensor(
                                    tla.recast_ptr(l1 + OFF_WKSB, dtype=E8),
                                    tla.make_layout_with_tag((wk_sk_cnt, Q_DIM), E8, tla.arch.nNMxScale),
                                )
                                wk_l1a_c0 = tla.make_tensor(
                                    tla.recast_ptr(l1 + OFF_WKA, dtype=FP8),
                                    tla.make_layout_with_tag((T, wk_k_len), FP8, tla.arch.zN),
                                )
                                wk_l1sa_c0 = tla.make_tensor(
                                    tla.recast_ptr(l1 + OFF_WKSA, dtype=E8),
                                    tla.make_layout_with_tag((T, wk_sk_cnt), E8, tla.arch.zZMxScale),
                                )
                                tla.copy(wk_l1b_c0, _sub(gm_wk, wk_k_start, 0, wk_k_len, Q_DIM))
                                tla.copy(wk_l1sb_c0, _sub(gm_swk, wk_sk_start, 0, wk_sk_cnt, Q_DIM))
                                tla.copy(wk_l1a_c0, _sub(gm_hfp8, 0, wk_k_start, T, wk_k_len))
                                tla.copy(wk_l1sa_c0, _sub(gm_hsc, 0, wk_sk_start, T, wk_sk_cnt))
                                tla.set_flag(f_wk_rdy)
                            if wp_c0 == 1 and wp_k_len > 0:
                                wp_l1b_c0 = tla.make_tensor(
                                    tla.recast_ptr(l1 + OFF_WPB, dtype=BF16),
                                    tla.make_layout_with_tag((wp_k_len, WP_N), BF16, tla.arch.zN),
                                )
                                wp_l1a_c0 = tla.make_tensor(
                                    tla.recast_ptr(l1 + OFF_WPA, dtype=BF16),
                                    tla.make_layout_with_tag((T, wp_k_len), BF16, tla.arch.zN),
                                )
                                tla.copy(wp_l1b_c0, _sub(gm_wp, wp_k_start, 0, wp_k_len, WP_N))
                                tla.copy(wp_l1a_c0, _sub(gm_h, 0, wp_k_start, T, wp_k_len))
                                tla.set_flag(f_wp_rdy)
                            tla.copy(l1_had_b, _row(hadamard.ptr, 128, 128, 128))
                            tla.set_flag(f_had_rdy)
                            had_pending = tla.Int32(1)
                    tla.wait_flag(f_1_rdy)
                    tla.wait_flag(f_l0f0)
                    tla.copy(sq_l0a0, _sub(l1_qa1, 0, 0, T, INNER_K), scale=_sub(l1_qsa1, 0, 0, T, ISK))
                    tla.copy(sq_l0b0, _sub(l1_wq1, 0, 0, INNER_K, 128), scale=_sub(l1_swq1, 0, 0, ISK, 128))
                    tla.set_flag(f_l0r0)
                    tla.wait_flag(f_l0f1)
                    tla.copy(sq_l0a1, _sub(l1_qa1, 0, INNER_K, T, INNER_K), scale=_sub(l1_qsa1, 0, ISK, T, ISK))
                    tla.copy(sq_l0b1, _sub(l1_wq1, INNER_K, 0, INNER_K, 128), scale=_sub(l1_swq1, ISK, 0, ISK, 128))
                    tla.set_flag(f_1_free)
                    tla.set_flag(f_l0r1)
                    tla.wait_flag(f_l0r0)
                    tla.mmad_mx(acc_sq, sq_l0a0, sq_l0b0, init_c=False)
                    tla.set_flag(f_l0f0)
                    tla.wait_flag(f_l0r1)
                    if tla.const_expr(sq_kk == 3):
                        tla.mmad_mx(acc_sq, sq_l0a1, sq_l0b1, init_c=False, unit_flag=0b11)
                    else:
                        tla.mmad_mx(acc_sq, sq_l0a1, sq_l0b1, init_c=False)
                    tla.set_flag(f_l0f1)

            ub_sq = _row(tla.recast_ptr(ub + UB_QP, dtype=BF16), m_cube, 128, 128)
            if tile_idx % 2 == 0:
                tla.cross_core_wait_flag(qproj_rdy, tla.pipes.FIX, aiv_id=0)
                tla.copy(
                    ub_sq,
                    acc_sq,
                    tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0, unit_flag=0b11),
                )
                tla.set_flag(f_c0_free)
                tla.cross_core_set_flag(qproj_done, tla.pipes.FIX, aiv_id=0)
            else:
                tla.cross_core_wait_flag(qproj_rdy, tla.pipes.FIX, aiv_id=1)
                tla.copy(
                    ub_sq,
                    acc_sq,
                    tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1, unit_flag=0b11),
                )
                tla.set_flag(f_c0_free)
                tla.cross_core_set_flag(qproj_done, tla.pipes.FIX, aiv_id=1)

            # Right after Q_proj(0): run 1-slice W_K + W_P hidden behind Q_RoPE(0)!
            if tile_idx == 0:
                wk_launched = tla.Int32(1)
                if wk_k_len > 0:
                    gm_wk_c = _sub(gm_wskw, 0, 0, T, Q_DIM)
                    acc_wk = tla.make_tensor_like(l0c + L0C_STRIDE, gm_wk_c)
                    wk_l1b = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_WKB, dtype=FP8),
                        tla.make_layout_with_tag((wk_k_len, Q_DIM), FP8, tla.arch.zN),
                    )
                    wk_l1sb = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_WKSB, dtype=E8),
                        tla.make_layout_with_tag((wk_sk_cnt, Q_DIM), E8, tla.arch.nNMxScale),
                    )
                    wk_l1a = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_WKA, dtype=FP8),
                        tla.make_layout_with_tag((T, wk_k_len), FP8, tla.arch.zN),
                    )
                    wk_l1sa = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_WKSA, dtype=E8),
                        tla.make_layout_with_tag((T, wk_sk_cnt), E8, tla.arch.zZMxScale),
                    )
                    wk_l0a = tla.make_tensor(
                        tla.recast_ptr(l0a, dtype=FP8), tla.make_layout_with_tag((T, wk_k_len), FP8, tla.arch.zN)
                    )
                    wk_l0b = tla.make_tensor(
                        tla.recast_ptr(l0b, dtype=FP8), tla.make_layout_with_tag((wk_k_len, Q_DIM), FP8, tla.arch.nZ)
                    )
                    tla.wait_flag(f_wk_rdy)
                    tla.wait_flag(f_l0f0)
                    tla.copy(wk_l0a, wk_l1a, scale=wk_l1sa)
                    tla.copy(wk_l0b, wk_l1b, scale=wk_l1sb)
                    tla.set_flag(f_l0r0)
                    tla.wait_flag(f_l0r0)
                    tla.wait_flag(f_c1_free)
                    tla.mmad_mx(acc_wk, wk_l0a, wk_l0b, init_c=True, unit_flag=0b11)
                    tla.set_flag(f_l0f0)
                    if ws_zero_waited == 0:
                        tla.cross_core_wait_flag(ws_zero_cube, tla.pipes.FIX, aiv_id=0)
                        ws_zero_waited = tla.Int32(1)
                    tla.copy(
                        gm_wk_c,
                        acc_wk,
                        tla.params.CopyL0C2DstParams(atomic_mode=tla.params.AtomicMode.ADD, unit_flag=0b11),
                    )
                    tla.set_flag(f_c1_free)
                if wp_k_len > 0:
                    gm_wp_c = _sub(gm_wskw, 0, Q_DIM, T, WP_N)
                    acc_wp = tla.make_tensor_like(l0c + L0C_STRIDE, gm_wp_c)
                    wp_l0a_full = tla.make_tensor(
                        tla.recast_ptr(l0a, dtype=BF16), tla.make_layout_with_tag((T, wp_k_len), BF16, tla.arch.zN)
                    )
                    wp_l0b_full = tla.make_tensor(
                        tla.recast_ptr(l0b, dtype=BF16), tla.make_layout_with_tag((wp_k_len, WP_N), BF16, tla.arch.nZ)
                    )
                    if wp_c0 == 1:
                        wp_l1b_d = tla.make_tensor(
                            tla.recast_ptr(l1 + OFF_WPB, dtype=BF16),
                            tla.make_layout_with_tag((wp_k_len, WP_N), BF16, tla.arch.zN),
                        )
                        wp_l1a_d = tla.make_tensor(
                            tla.recast_ptr(l1 + OFF_WPA, dtype=BF16),
                            tla.make_layout_with_tag((T, wp_k_len), BF16, tla.arch.zN),
                        )
                        tla.wait_flag(f_wp_rdy)
                        tla.wait_flag(f_l0f0)
                        tla.wait_flag(f_l0f1)
                        tla.copy(wp_l0a_full, wp_l1a_d)
                        tla.copy(wp_l0b_full, wp_l1b_d)
                    else:
                        tla.wait_flag(f_0_free)
                        tla.wait_flag(f_1_free)
                        tla.set_flag(f_1_free)
                        wp_l1b_f = tla.make_tensor(
                            tla.recast_ptr(l1, dtype=BF16),
                            tla.make_layout_with_tag((wp_k_len, WP_N), BF16, tla.arch.zN),
                        )
                        wp_l1a_f = tla.make_tensor(
                            tla.recast_ptr(l1 + 16 * 1024, dtype=BF16),
                            tla.make_layout_with_tag((T, wp_k_len), BF16, tla.arch.zN),
                        )
                        tla.copy(wp_l1b_f, _sub(gm_wp, wp_k_start, 0, wp_k_len, WP_N))
                        tla.copy(wp_l1a_f, _sub(gm_h, 0, wp_k_start, T, wp_k_len))
                        tla.set_flag(f_wp_rdy)
                        tla.wait_flag(f_wp_rdy)
                        tla.wait_flag(f_l0f0)
                        tla.wait_flag(f_l0f1)
                        tla.copy(wp_l0a_full, wp_l1a_f)
                        tla.copy(wp_l0b_full, wp_l1b_f)
                        tla.set_flag(f_0_free)
                    tla.set_flag(f_l0r0)
                    tla.wait_flag(f_l0r0)
                    tla.wait_flag(f_c1_free)
                    tla.mmad(acc_wp, wp_l0a_full, wp_l0b_full, init_c=True, unit_flag=0b11)
                    tla.set_flag(f_l0f0)
                    tla.set_flag(f_l0f1)
                    if ws_zero_waited == 0:
                        tla.cross_core_wait_flag(ws_zero_cube, tla.pipes.FIX, aiv_id=0)
                        ws_zero_waited = tla.Int32(1)
                    tla.copy(
                        gm_wp_c,
                        acc_wp,
                        tla.params.CopyL0C2DstParams(atomic_mode=tla.params.AtomicMode.ADD, unit_flag=0b11),
                    )
                    tla.set_flag(f_c1_free)
                if ws_zero_waited == 0:
                    tla.cross_core_wait_flag(ws_zero_cube, tla.pipes.FIX, aiv_id=0)
                    ws_zero_waited = tla.Int32(1)
                tla.cross_core_set_flag(wk_done, tla.pipes.FIX)

            if had_pending == 1:
                tla.wait_flag(f_had_rdy)
                had_pending = tla.Int32(0)
            sh_l0a = tla.make_tensor(
                tla.recast_ptr(l0a, dtype=BF16), tla.make_layout_with_tag((m_cube, 128), BF16, tla.arch.zN)
            )
            sacc_h = tla.make_tensor(l0c, tla.make_layout_with_tag((m_cube, 128), F32, tla.arch.L0Clayout))
            sub_qh = _row(tla.recast_ptr(ub + UB_QH, dtype=BF16), m_cube, 128, 128)
            tla.wait_flag(f_l0f0)
            tla.wait_flag(f_l0f1)
            if tile_idx % 2 == 0:
                sl1_qr = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_QR0, dtype=BF16), tla.make_layout_with_tag((m_cube, 128), BF16, tla.arch.zN)
                )
                tla.cross_core_wait_flag(ub2l1_done, tla.pipes.MTE1, aiv_id=0)
                tla.copy(sh_l0a, sl1_qr)
                tla.copy(h_l0b1, l1_had_b)
                tla.cross_core_set_flag(ub2l1_rdy, tla.pipes.MTE1, aiv_id=0)
                tla.set_flag(f_l0r0)
                tla.wait_flag(f_l0r0)
                tla.wait_flag(f_c0_free)
                tla.mmad(sacc_h, sh_l0a, h_l0b1, init_c=True, unit_flag=0b11)
                tla.set_flag(f_l0f0)
                tla.set_flag(f_l0f1)
                tla.cross_core_wait_flag(qhad_rdy, tla.pipes.FIX, aiv_id=0)
                tla.copy(
                    sub_qh,
                    sacc_h,
                    tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0, unit_flag=0b11),
                )
                tla.set_flag(f_c0_free)
                tla.cross_core_set_flag(qhad_done, tla.pipes.FIX, aiv_id=0)
            else:
                sl1_qr = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_QR1, dtype=BF16), tla.make_layout_with_tag((m_cube, 128), BF16, tla.arch.zN)
                )
                tla.cross_core_wait_flag(ub2l1_done, tla.pipes.MTE1, aiv_id=1)
                tla.copy(sh_l0a, sl1_qr)
                tla.copy(h_l0b1, l1_had_b)
                tla.cross_core_set_flag(ub2l1_rdy, tla.pipes.MTE1, aiv_id=1)
                tla.set_flag(f_l0r0)
                tla.wait_flag(f_l0r0)
                tla.wait_flag(f_c0_free)
                tla.mmad(sacc_h, sh_l0a, h_l0b1, init_c=True, unit_flag=0b11)
                tla.set_flag(f_l0f0)
                tla.set_flag(f_l0f1)
                tla.cross_core_wait_flag(qhad_rdy, tla.pipes.FIX, aiv_id=1)
                tla.copy(
                    sub_qh,
                    sacc_h,
                    tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1, unit_flag=0b11),
                )
                tla.set_flag(f_c0_free)
                tla.cross_core_set_flag(qhad_done, tla.pipes.FIX, aiv_id=1)

            if tile_idx == 0:
                tla.cross_core_wait_flag(wk_done, tla.pipes.FIX)
                tla.cross_core_set_flag(wk_vec, tla.pipes.FIX)

        if wk_launched == 0:
            if ws_zero_waited == 0:
                tla.cross_core_wait_flag(ws_zero_cube, tla.pipes.FIX, aiv_id=0)
                ws_zero_waited = tla.Int32(1)
            tla.cross_core_set_flag(wk_done, tla.pipes.FIX)
            tla.cross_core_wait_flag(wk_done, tla.pipes.FIX)
            tla.cross_core_set_flag(wk_vec, tla.pipes.FIX)

        if k_tot > 0:
            if had_pending == 1:
                tla.wait_flag(f_had_rdy)
                had_pending = tla.Int32(0)
            k_mc = ((k_tot + 15) // 16) * 16
            l1_kr = tla.make_tensor(
                tla.recast_ptr(l1 + OFF_KR, dtype=BF16), tla.make_layout_with_tag((k_mc, 128), BF16, tla.arch.zN)
            )
            kh_l0a = tla.make_tensor(
                tla.recast_ptr(l0a, dtype=BF16), tla.make_layout_with_tag((k_mc, 128), BF16, tla.arch.zN)
            )
            kh_acc = tla.make_tensor(l0c, tla.make_layout_with_tag((k_mc, 128), F32, tla.arch.L0Clayout))
            kh_ub = _row(tla.recast_ptr(ub + UB_KQH, dtype=BF16), k_mc, 128, 128)
            tla.wait_flag(f_l0f0)
            tla.wait_flag(f_l0f1)
            if k_aiv == 0:
                tla.cross_core_wait_flag(ku2l_done, tla.pipes.MTE1, aiv_id=0)
                tla.copy(kh_l0a, l1_kr)
                tla.copy(h_l0b1, l1_had_b)
                tla.set_flag(f_l0r0)
                tla.wait_flag(f_l0r0)
                tla.wait_flag(f_c0_free)
                tla.mmad(kh_acc, kh_l0a, h_l0b1, init_c=True, unit_flag=0b11)
                tla.set_flag(f_l0f0)
                tla.set_flag(f_l0f1)
                tla.copy(
                    kh_ub,
                    kh_acc,
                    tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0, unit_flag=0b11),
                )
                tla.set_flag(f_c0_free)
                tla.cross_core_set_flag(khad_done, tla.pipes.FIX, aiv_id=0)
            else:
                tla.cross_core_wait_flag(ku2l_done, tla.pipes.MTE1, aiv_id=1)
                tla.copy(kh_l0a, l1_kr)
                tla.copy(h_l0b1, l1_had_b)
                tla.set_flag(f_l0r0)
                tla.wait_flag(f_l0r0)
                tla.wait_flag(f_c0_free)
                tla.mmad(kh_acc, kh_l0a, h_l0b1, init_c=True, unit_flag=0b11)
                tla.set_flag(f_l0f0)
                tla.set_flag(f_l0f1)
                tla.copy(
                    kh_ub,
                    kh_acc,
                    tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1, unit_flag=0b11),
                )
                tla.set_flag(f_c0_free)
                tla.cross_core_set_flag(khad_done, tla.pipes.FIX, aiv_id=1)

        tla.cross_core_wait_flag(qproj_rdy, tla.pipes.FIX, aiv_id=0)
        tla.cross_core_wait_flag(qproj_rdy, tla.pipes.FIX, aiv_id=1)
        tla.cross_core_wait_flag(qhad_rdy, tla.pipes.FIX, aiv_id=0)
        tla.cross_core_wait_flag(qhad_rdy, tla.pipes.FIX, aiv_id=1)
        tla.wait_flag(f_0_free)
        tla.wait_flag(f_1_free)
        tla.wait_flag(f_l0f0)
        tla.wait_flag(f_l0f1)
        tla.wait_flag(f_c0_free)
        tla.wait_flag(f_c1_free)
        tla.pipe_barrier(tla.pipes.ALL)

    with tla.vector():
        f_m2v = tla.flag("td_vm2v", tla.pipes.MTE2, tla.pipes.VECTOR, id=2)
        f_v2m3 = tla.flag("td_vv2m3", tla.pipes.VECTOR, tla.pipes.MTE3, id=2)
        f_m3v = tla.flag("td_vm3v", tla.pipes.MTE3, tla.pipes.VECTOR, id=2)
        f_m3m2 = tla.flag("td_vm3m2", tla.pipes.MTE3, tla.pipes.MTE2, id=2)

        ub_qp_ptr = tla.recast_ptr(ub + UB_QP, dtype=BF16)
        ub_qh_ptr = tla.recast_ptr(ub + UB_QH, dtype=BF16)
        ub_sin_ptr = tla.recast_ptr(ub + UB_SIN, dtype=BF16)
        ub_cos_ptr = tla.recast_ptr(ub + UB_COS, dtype=BF16)
        ub_fp8_ptr = ub + UB_FP8
        ub_sc_ptr = ub + UB_SC
        ub_lng_ptr = tla.recast_ptr(ub + UB_LNG, dtype=F32)
        ub_lnb_ptr = tla.recast_ptr(ub + UB_LNB, dtype=F32)
        ub_kbf_ptr = tla.recast_ptr(ub + UB_KBF, dtype=BF16)
        ub_kw_ptr = tla.recast_ptr(ub + UB_KW, dtype=F32)
        ub_wout_ptr = tla.recast_ptr(ub + UB_WOUT, dtype=F32)
        ub_ksin_ptr = tla.recast_ptr(ub + UB_KSIN, dtype=BF16)
        ub_kcos_ptr = tla.recast_ptr(ub + UB_KCOS, dtype=BF16)
        ub_kqh_ptr = tla.recast_ptr(ub + UB_KQH, dtype=BF16)

        if sub == 0:
            tla.cross_core_set_flag(qproj_rdy, tla.pipes.SCALAR, aiv_id=0)
            tla.cross_core_set_flag(qhad_rdy, tla.pipes.SCALAR, aiv_id=0)
        else:
            tla.cross_core_set_flag(qproj_rdy, tla.pipes.SCALAR, aiv_id=1)
            tla.cross_core_set_flag(qhad_rdy, tla.pipes.SCALAR, aiv_id=1)

        if sub == 0 or n_qt > 1:
            tla.copy(_row(ub_sin_ptr, 1, T * 64, T * 64), _row(rope_sin.ptr, 1, T * 64, T * 64))
            tla.copy(_row(ub_cos_ptr, 1, T * 64, T * 64), _row(rope_cos.ptr, 1, T * 64, T * 64))
        if sub == k_aiv and k_tot > 0:
            tla.copy(_row(ub_lng_ptr, 1, 128, 128), _row(ln_gamma.ptr, 1, 128, 128))
            tla.copy(_row(ub_lnb_ptr, 1, 128, 128), _row(ln_beta.ptr, 1, 128, 128))
        tla.set_flag(f_m2v)
        # Zero per-call ws_kw on Cycle 0 (overlapped with Q_proj(0) on Cube).
        if sub == 0 and k_tot > 0:
            _zero_f32_ub(ub_kw_ptr, K_VEC_CHUNK * KW_N)
            tla.set_flag(f_v2m3)
            tla.wait_flag(f_v2m3)
            for z_off in tla.range(0, k_tot, K_VEC_CHUNK):
                z_cnt = k_tot - z_off
                if z_cnt > K_VEC_CHUNK:
                    z_cnt = tla.Int32(K_VEC_CHUNK)
                z_tb = kt0 + z_off
                tla.copy(
                    _row(ws_kw.ptr + z_tb.to(tla.Int64) * tla.Int64(KW_N), 1, z_cnt * KW_N, z_cnt * KW_N),
                    _row(ub_kw_ptr, 1, z_cnt * KW_N, z_cnt * KW_N),
                )
        tla.pipe_barrier(tla.pipes.MTE3)
        tla.cross_core_set_flag(ws_zero_all, tla.pipes.MTE3)
        tla.cross_core_wait_flag(ws_zero_all, tla.pipes.MTE3)
        if sub == 0:
            tla.cross_core_set_flag(ws_zero_cube, tla.pipes.MTE3, aiv_id=0)
        tla.wait_flag(f_m2v)
        tla.set_flag(f_m3v)

        for ti in tla.range(0, n_qt):
            if (ti % 2) == sub:
                vh = qt0 + ti
                if sub == 0:
                    tla.cross_core_wait_flag(qproj_done, tla.pipes.VECTOR, aiv_id=0)
                else:
                    tla.cross_core_wait_flag(qproj_done, tla.pipes.VECTOR, aiv_id=1)
                _rope64_rows_ub_2x(ub_qp_ptr, ub_sin_ptr, ub_cos_ptr, T)
                tla.set_flag(f_v2m3)
                tla.wait_flag(f_v2m3)
                ub_qp_m = _row(ub_qp_ptr, m_cube, 128, 128)
                if sub == 0:
                    l1_qr = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_QR0, dtype=BF16),
                        tla.make_layout_with_tag((m_cube, 128), BF16, tla.arch.zN),
                    )
                    tla.cross_core_wait_flag(ub2l1_rdy, tla.pipes.MTE3, aiv_id=0)
                    tla.copy(l1_qr, ub_qp_m)
                    tla.cross_core_set_flag(ub2l1_done, tla.pipes.MTE3, aiv_id=0)
                    tla.cross_core_set_flag(qproj_rdy, tla.pipes.MTE3, aiv_id=0)
                    tla.cross_core_wait_flag(qhad_done, tla.pipes.VECTOR, aiv_id=0)
                else:
                    l1_qr = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_QR1, dtype=BF16),
                        tla.make_layout_with_tag((m_cube, 128), BF16, tla.arch.zN),
                    )
                    tla.cross_core_wait_flag(ub2l1_rdy, tla.pipes.MTE3, aiv_id=1)
                    tla.copy(l1_qr, ub_qp_m)
                    tla.cross_core_set_flag(ub2l1_done, tla.pipes.MTE3, aiv_id=1)
                    tla.cross_core_set_flag(qproj_rdy, tla.pipes.MTE3, aiv_id=1)
                    tla.cross_core_wait_flag(qhad_done, tla.pipes.VECTOR, aiv_id=1)
                tla.wait_flag(f_m3v)
                _mx_quant_128_rows_ub_strided_sc(ub_qh_ptr, ub_fp8_ptr, ub_sc_ptr, T, 128)
                if sub == 0:
                    tla.cross_core_set_flag(qhad_rdy, tla.pipes.VECTOR, aiv_id=0)
                else:
                    tla.cross_core_set_flag(qhad_rdy, tla.pipes.VECTOR, aiv_id=1)
                tla.set_flag(f_v2m3)
                tla.wait_flag(f_v2m3)
                tla.copy(
                    _row(q_idx_out.ptr + vh.to(tla.Int64) * tla.Int64(128), T, 128, Q_N), _row(ub_fp8_ptr, T, 128, 128)
                )
                tla.copy(
                    _row(q_sc_out.ptr + vh.to(tla.Int64) * tla.Int64(4), T, 4, 128),
                    _row(ub_sc_ptr, T, 4, 32),
                    tla.params.CopyUbToGmParams(),
                )
                tla.set_flag(f_m3v)

        tla.cross_core_wait_flag(wk_vec, tla.pipes.SCALAR)
        if sub == k_aiv and k_tot > 0:
            tla.set_flag(f_m3m2)
            for ko in tla.range(0, k_tot, K_VEC_CHUNK):
                kc = k_tot - ko
                if kc > K_VEC_CHUNK:
                    kc = tla.Int32(K_VEC_CHUNK)
                tb = kt0 + ko
                tla.wait_flag(f_m3m2)
                tla.copy(
                    _row(ub_ksin_ptr, 1, kc * 64, kc * 64),
                    _row(rope_sin.ptr + tb.to(tla.Int64) * tla.Int64(64), 1, kc * 64, kc * 64),
                )
                tla.copy(
                    _row(ub_kcos_ptr, 1, kc * 64, kc * 64),
                    _row(rope_cos.ptr + tb.to(tla.Int64) * tla.Int64(64), 1, kc * 64, kc * 64),
                )
                tla.copy(
                    _row(ub_kw_ptr, 1, kc * KW_N, kc * KW_N),
                    _row(ws_kw.ptr + tb.to(tla.Int64) * tla.Int64(KW_N), 1, kc * KW_N, kc * KW_N),
                )
                tla.set_flag(f_m2v)
                tla.wait_flag(f_m2v)
                _k_ln_rope_and_zero_ub(
                    ub_kw_ptr,
                    ub_lng_ptr,
                    ub_lnb_ptr,
                    ub_wout_ptr,
                    ub_kbf_ptr + ko * 128,
                    ub_ksin_ptr,
                    ub_kcos_ptr,
                    kc,
                    ln_eps,
                )
                tla.set_flag(f_v2m3)
                tla.wait_flag(f_v2m3)
                tla.copy(
                    _row(weights_out.ptr + tb.to(tla.Int64) * tla.Int64(WP_N), 1, kc * WP_N, kc * WP_N),
                    _row(ub_wout_ptr, 1, kc * WP_N, kc * WP_N),
                )
                tla.set_flag(f_m3m2)
            tla.wait_flag(f_m3m2)
            k_mc = ((k_tot + 15) // 16) * 16
            l1_kr = tla.make_tensor(
                tla.recast_ptr(l1 + OFF_KR, dtype=BF16), tla.make_layout_with_tag((k_mc, 128), BF16, tla.arch.zN)
            )
            tla.copy(l1_kr, _row(ub_kbf_ptr, k_mc, 128, 128))
            if sub == 0:
                tla.cross_core_set_flag(ku2l_done, tla.pipes.MTE3, aiv_id=0)
                tla.cross_core_wait_flag(khad_done, tla.pipes.VECTOR, aiv_id=0)
            else:
                tla.cross_core_set_flag(ku2l_done, tla.pipes.MTE3, aiv_id=1)
                tla.cross_core_wait_flag(khad_done, tla.pipes.VECTOR, aiv_id=1)
            tla.wait_flag(f_m3v)
            _mx_quant_128_rows_ub_strided_sc(ub_kqh_ptr, ub_fp8_ptr, ub_sc_ptr, k_tot, 64)
            tla.set_flag(f_v2m3)
            tla.wait_flag(f_v2m3)
            for ki_k in tla.range(0, k_tot):
                sk_k = slot_map[kt0 + ki_k]
                if sk_k >= 0:
                    tla.copy(
                        _row(k_cache.ptr + sk_k.to(tla.Int64) * tla.Int64(128), 1, 128, 128),
                        _row(ub_fp8_ptr + ki_k * 128, 1, 128, 128),
                    )
                    tla.copy(
                        _row(k_sc_cache.ptr + sk_k.to(tla.Int64) * tla.Int64(4), 1, 4, 4),
                        _row(ub_sc_ptr + ki_k * 32, 1, 4, 4),
                        tla.params.CopyUbToGmParams(),
                    )
            tla.set_flag(f_m3v)

        tla.wait_flag(f_m3v)
        if sub == 0:
            tla.cross_core_wait_flag(ub2l1_rdy, tla.pipes.MTE3, aiv_id=0)
        else:
            tla.cross_core_wait_flag(ub2l1_rdy, tla.pipes.MTE3, aiv_id=1)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel(core_ratio=tla.arch.C1V2)
def qli_prolog_kernel(
    hidden: tla.Tensor,
    hidden_fp8: tla.Tensor,
    hidden_scale: tla.Tensor,
    q_norm: tla.Tensor,
    q_norm_scale: tla.Tensor,
    w_k: tla.Tensor,
    s_wk: tla.Tensor,
    weight_proj: tla.Tensor,
    w_q_nz: tla.Tensor,
    s_wq: tla.Tensor,
    ln_gamma: tla.Tensor,
    ln_beta: tla.Tensor,
    rope_sin: tla.Tensor,
    rope_cos: tla.Tensor,
    hadamard: tla.Tensor,
    slot_map: tla.Tensor,
    ws_kw: tla.Tensor,
    weights_out: tla.Tensor,
    q_idx_out: tla.Tensor,
    q_sc_out: tla.Tensor,
    k_cache: tla.Tensor,
    k_sc_cache: tla.Tensor,
    T: tla.Int32,
    ln_eps: tla.Float32,
):
    """Mid-Decode and general dynamic-core fallback kernel (65 <= T < 768, or any ncores >= 1).

    Key design:
      1. Minimum-w_k-read 2D Split-M x Split-K Stage 1 MXFP8 W_K (wk_m_tile=128)
         with double-buffered L1A/L1B/L0A/L0B, last-slice W_Q[h0] prefetch into
         disjoint l1[0..264K], and non-blocking wk_done waited after Q_proj(0).
      2. Selective CachePolicy.DISABLE on single-read w_q_nz/s_wq and Stage-3
         hidden (keeping Stage-1 atomic paths and reused q_norm/weight_proj/hadamard
         on NORMAL).
      3. Always double-buffered K_TILE=512 L1A0/L1A1 for q_norm across Q tiles,
         early K_Had at tile_idx==1 via dedicated OFF_KR/UB_KQH (with general
         multi-chunk fallback for small ncores), and AIV sin/cos UB cache.
      4. M-sharded BF16 weight_proj (WP_M_MAX=32, WP_K_TILE=512) split into
         Stage 3A/3B around Q_Had(last), writing weights_out directly with zero
         WP atomics and hiding ~97% of its latency behind final AIV bubbles.
    """
    M_MAX = 128
    K_TILE = 512
    INNER_K = 256
    SK = 16
    ISK = 8
    WK_K_SLICE = 256
    WK_SK = 8
    WK_K_BLOCKS = H // 64
    K_CHUNK_MAX = 64
    K_VEC_CHUNK = 32
    WP_M_MAX = 32
    WP_K_TILE = 512
    WP_K_ITERS = H // WP_K_TILE  # 12
    WP_SPLIT_A = 6

    core = tla.arch.block_idx()
    ncores = tla.arch.block_num()
    sub = tla.arch.sub_block_idx()

    m_tile_q = tla.Int32(M_MAX)
    if T <= 40:
        m_tile_q = T
    else:
        if T <= 256:
            half_t = (T + 1) // 2
            m_tile_q = ((half_t + 15) // 16) * 16
            if m_tile_q > M_MAX:
                m_tile_q = tla.Int32(M_MAX)
        else:
            nq_tmp = (T + M_MAX - 1) // M_MAX
            per_tmp = (T + nq_tmp - 1) // nq_tmp
            m_tile_q = ((per_tmp + 15) // 16) * 16
            if m_tile_q > M_MAX:
                m_tile_q = tla.Int32(M_MAX)
    num_m_q = (T + m_tile_q - 1) // m_tile_q

    # Minimum-w_k-read 2D W_K tiling (wk_m_tile=128)
    wk_m_tile = tla.Int32(M_MAX)
    num_m_wk = (T + wk_m_tile - 1) // wk_m_tile
    wk_k_splits = ncores // num_m_wk
    if wk_k_splits < 1:
        wk_k_splits = tla.Int32(1)
    if wk_k_splits > WK_K_BLOCKS:
        wk_k_splits = tla.Int32(WK_K_BLOCKS)
    wk_active = num_m_wk * wk_k_splits

    total_q_tiles = Q_HEADS * num_m_q
    qt0 = (total_q_tiles * core) // ncores
    qt1 = (total_q_tiles * (core + 1)) // ncores
    n_qt = qt1 - qt0

    kt0 = (T * core) // ncores
    kt1 = (T * (core + 1)) // ncores
    k_tot = kt1 - kt0
    k_tot0 = (k_tot + 1) // 2
    k_tot1 = k_tot - k_tot0
    kt0_sub = kt0 if sub == 0 else kt0 + k_tot0
    k_sub_tot = k_tot0 if sub == 0 else k_tot1
    k_aiv = tla.Int32(1) if n_qt > 0 else tla.Int32(0)

    # 508 KB L1 layout:
    #   [0..264K):   W_Q[h](256K) + s_wq[h](8K); reused as WP A0/A1/B0/B1 [0..192K) in Stage 3
    #   Stage 1 [264..400K): W_K double-buffered B0/B1/SB0/SB1/A0/A1/SA0/SA1
    #   Stage 2 [264..508K): L1A0(64K) + L1A1(64K) + SA0(2K) + SA1(2K) + HADB(32K) + QR0(32K) + QR1(32K) + KR(16K)
    OFF_WQ = 0
    OFF_SWQ = 256 * 1024
    OFF_WKB0 = 264 * 1024
    OFF_WKB1 = 296 * 1024
    OFF_WKSB0 = 328 * 1024
    OFF_WKSB1 = 330 * 1024
    OFF_WKA0 = 332 * 1024
    OFF_WKA1 = 364 * 1024
    OFF_WKSA0 = 396 * 1024
    OFF_WKSA1 = 398 * 1024

    OFF_L1A0 = 264 * 1024
    OFF_L1A1 = 328 * 1024
    OFF_L1SA0 = 392 * 1024
    OFF_L1SA1 = 394 * 1024
    OFF_HADB = 396 * 1024
    OFF_QR0 = 428 * 1024
    OFF_QR1 = 460 * 1024
    OFF_KR = 492 * 1024

    OFF_WPA0 = 0
    OFF_WPA1 = 64 * 1024
    OFF_WPB0 = 128 * 1024
    OFF_WPB1 = 160 * 1024

    l1 = tla.allocate(508 * 1024, U8, tla.AddressSpace.l1, 512)
    l0a = tla.allocate(64 * 1024, U8, tla.AddressSpace.l0a, 1024)
    l0b = tla.allocate(64 * 1024, U8, tla.AddressSpace.l0b, 1024)
    L0C_STRIDE = M_MAX * 128
    l0c = tla.allocate(2 * L0C_STRIDE, F32, tla.AddressSpace.l0c, 1024)

    UB_QP = 0
    UB_QH = 32 * 1024
    UB_SIN = 64 * 1024
    UB_COS = 80 * 1024
    UB_FP8 = 96 * 1024
    UB_SC = 112 * 1024
    UB_LNG = 120 * 1024
    UB_LNB = 120 * 1024 + 512
    UB_KBF = 124 * 1024
    UB_KWS = 140 * 1024
    UB_KSIN = 156 * 1024
    UB_KCOS = 160 * 1024
    UB_KQH = 164 * 1024
    ub = tla.allocate(180 * 1024, U8, tla.AddressSpace.ub, 256)

    wk_done = tla.cross_flag("m_wk_done", mode=0)
    wk_vec = tla.cross_flag("m_wk_vec", mode=2)
    ws_zero_all = tla.cross_flag("m_ws_zall", mode=0)
    ws_zero_cube = tla.cross_flag("m_ws_zcube", mode=4)
    qproj_rdy = tla.cross_flag("m_qp_rdy", mode=4)
    qproj_done = tla.cross_flag("m_qp_done", mode=4)
    ub2l1_rdy = tla.cross_flag("m_u2l_rdy", mode=4)
    ub2l1_done = tla.cross_flag("m_u2l_done", mode=4)
    qhad_rdy = tla.cross_flag("m_qh_rdy", mode=4)
    qhad_done = tla.cross_flag("m_qh_done", mode=4)
    ku2l_rdy = tla.cross_flag("m_ku2l_rdy", mode=4)
    ku2l_done = tla.cross_flag("m_ku2l_done", mode=4)
    khad_rdy = tla.cross_flag("m_kh_rdy", mode=4)
    khad_done = tla.cross_flag("m_kh_done", mode=4)

    with tla.cube():
        f_a0 = tla.flag("m_a0", tla.pipes.MTE2, tla.pipes.MTE1, id=0)
        f_a1 = tla.flag("m_a1", tla.pipes.MTE2, tla.pipes.MTE1, id=1)
        f_b0 = tla.flag("m_b0", tla.pipes.MTE2, tla.pipes.MTE1, id=2)
        f_b1 = tla.flag("m_b1", tla.pipes.MTE2, tla.pipes.MTE1, id=3)
        f_wq_rdy = tla.flag("m_wqr", tla.pipes.MTE2, tla.pipes.MTE1, id=4)
        f_had_rdy = tla.flag("m_hadr", tla.pipes.MTE2, tla.pipes.MTE1, id=5)

        f_l1_0 = tla.flag("m_l10", tla.pipes.MTE1, tla.pipes.MTE2, id=0)
        f_l1_1 = tla.flag("m_l11", tla.pipes.MTE1, tla.pipes.MTE2, id=1)
        f_l1_b0 = tla.flag("m_l1b0", tla.pipes.MTE1, tla.pipes.MTE2, id=2)
        f_l1_b1 = tla.flag("m_l1b1", tla.pipes.MTE1, tla.pipes.MTE2, id=3)
        f_wq_free = tla.flag("m_wqf", tla.pipes.MTE1, tla.pipes.MTE2, id=4)

        f_l0r0 = tla.flag("m_l0r0", tla.pipes.MTE1, tla.pipes.CUBE, id=0)
        f_l0r1 = tla.flag("m_l0r1", tla.pipes.MTE1, tla.pipes.CUBE, id=1)
        f_l0f0 = tla.flag("m_l0f0", tla.pipes.CUBE, tla.pipes.MTE1, id=0)
        f_l0f1 = tla.flag("m_l0f1", tla.pipes.CUBE, tla.pipes.MTE1, id=1)

        f_c0_free = tla.flag("m_c0f", tla.pipes.FIX, tla.pipes.CUBE, id=0)
        f_c1_free = tla.flag("m_c1f", tla.pipes.FIX, tla.pipes.CUBE, id=1)

        tla.set_flag(f_l1_0)
        tla.set_flag(f_l1_1)
        tla.set_flag(f_l1_b0)
        tla.set_flag(f_l1_b1)
        tla.set_flag(f_l0f0)
        tla.set_flag(f_l0f1)
        tla.set_flag(f_c0_free)
        tla.set_flag(f_c1_free)

        zero = core - core
        gm_h = _row(hidden.ptr, T, H, H)
        gm_hfp8 = _row(tla.recast_ptr(hidden_fp8.ptr, dtype=FP8), T, H, H)
        gm_hsc = tla.make_tensor(
            tla.recast_ptr(hidden_scale.ptr, dtype=E8),
            tla.make_layout(
                tla.make_shape((1, T), (2, (H // MX_G) // 2)),
                tla.make_stride((zero, H // MX_G), (1, 2)),
                origin_shape=tla.make_shape(T, H // MX_G),
                layoutTag=tla.arch.RowMajorMxScaleA,
            ),
        )
        gm_wk = _row(tla.recast_ptr(w_k.ptr, dtype=FP8), H, Q_DIM, Q_DIM)
        gm_swk = tla.make_tensor(
            tla.recast_ptr(s_wk.ptr, dtype=E8),
            tla.make_layout(
                tla.make_shape((2, (H // MX_G) // 2), (1, Q_DIM)),
                tla.make_stride((1, 2 * Q_DIM), (zero, 2)),
                origin_shape=tla.make_shape(H // MX_G, Q_DIM),
                layoutTag=tla.arch.RowMajorMxScaleB,
            ),
        )
        gm_wp = _row(weight_proj.ptr, H, WP_N, WP_N)
        gm_wout = _row(weights_out.ptr, T, WP_N, WP_N)
        gm_wskw = _row(ws_kw.ptr, T, KW_N, KW_N)
        gm_qa = _row(tla.recast_ptr(q_norm.ptr, dtype=FP8), T, R, R)
        gm_qsa = tla.make_tensor(
            tla.recast_ptr(q_norm_scale.ptr, dtype=E8),
            tla.make_layout(
                tla.make_shape((1, T), (2, (R // MX_G) // 2)),
                tla.make_stride((zero, R // MX_G), (1, 2)),
                origin_shape=tla.make_shape(T, R // MX_G),
                layoutTag=tla.arch.RowMajorMxScaleA,
            ),
        )
        gm_wq = tla.make_tensor(
            tla.recast_ptr(w_q_nz.ptr, dtype=FP8),
            tla.make_layout(
                tla.make_shape((16, R // 16), (32, Q_N // 32)),
                tla.make_stride((32, 512), (1, R * 32)),
                origin_shape=tla.make_shape(R, Q_N),
                layoutTag=tla.arch.zN,
            ),
        )
        gm_swq = tla.make_tensor(
            tla.recast_ptr(s_wq.ptr, dtype=E8),
            tla.make_layout(
                tla.make_shape((2, (R // MX_G) // 2), (1, Q_N)),
                tla.make_stride((1, 2 * Q_N), (zero, 2)),
                origin_shape=tla.make_shape(R // MX_G, Q_N),
                layoutTag=tla.arch.RowMajorMxScaleB,
            ),
        )

        l1_wq_all = tla.make_tensor(
            tla.recast_ptr(l1 + OFF_WQ, dtype=FP8),
            tla.make_layout_with_tag((R, 128), FP8, tla.arch.zN),
        )
        l1_swq_all = tla.make_tensor(
            tla.recast_ptr(l1 + OFF_SWQ, dtype=E8),
            tla.make_layout_with_tag((R // MX_G, 128), E8, tla.arch.nNMxScale),
        )
        l1_had_b = tla.make_tensor(
            tla.recast_ptr(l1 + OFF_HADB, dtype=BF16),
            tla.make_layout_with_tag((128, 128), BF16, tla.arch.zN),
        )

        wq0_queued = tla.Int32(0)
        qh0 = qt0 // num_m_q

        # Stage 1: Minimum-w_k-read 2D Split-M x Split-K MXFP8 W_K -> ws_kw[:, :128]
        if wk_k_splits == 1:
            for wk_mi in tla.range(core, num_m_wk, ncores):
                wm_s = wk_mi * wk_m_tile
                wm_c = T - wm_s
                if wm_c > wk_m_tile:
                    wm_c = wk_m_tile
                n_ks = H // WK_K_SLICE
                gm_wk_c = _sub(gm_wskw, wm_s, 0, wm_c, Q_DIM)
                acc_wk = tla.make_tensor_like(l0c, gm_wk_c)
                w_l0a0 = tla.make_tensor(
                    tla.recast_ptr(l0a, dtype=FP8),
                    tla.make_layout_with_tag((wm_c, WK_K_SLICE), FP8, tla.arch.zN),
                )
                w_l0a1 = tla.make_tensor(
                    tla.recast_ptr(l0a + 32768, dtype=FP8),
                    tla.make_layout_with_tag((wm_c, WK_K_SLICE), FP8, tla.arch.zN),
                )
                w_l0b0 = tla.make_tensor(
                    tla.recast_ptr(l0b, dtype=FP8),
                    tla.make_layout_with_tag((WK_K_SLICE, Q_DIM), FP8, tla.arch.nZ),
                )
                w_l0b1 = tla.make_tensor(
                    tla.recast_ptr(l0b + 32768, dtype=FP8),
                    tla.make_layout_with_tag((WK_K_SLICE, Q_DIM), FP8, tla.arch.nZ),
                )
                w_l1a0 = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_WKA0, dtype=FP8),
                    tla.make_layout_with_tag((wm_c, WK_K_SLICE), FP8, tla.arch.zN),
                )
                w_l1a1 = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_WKA1, dtype=FP8),
                    tla.make_layout_with_tag((wm_c, WK_K_SLICE), FP8, tla.arch.zN),
                )
                w_l1sa0 = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_WKSA0, dtype=E8),
                    tla.make_layout_with_tag((wm_c, WK_SK), E8, tla.arch.zZMxScale),
                )
                w_l1sa1 = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_WKSA1, dtype=E8),
                    tla.make_layout_with_tag((wm_c, WK_SK), E8, tla.arch.zZMxScale),
                )
                w_l1b0 = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_WKB0, dtype=FP8),
                    tla.make_layout_with_tag((WK_K_SLICE, Q_DIM), FP8, tla.arch.zN),
                )
                w_l1b1 = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_WKB1, dtype=FP8),
                    tla.make_layout_with_tag((WK_K_SLICE, Q_DIM), FP8, tla.arch.zN),
                )
                w_l1sb0 = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_WKSB0, dtype=E8),
                    tla.make_layout_with_tag((WK_SK, Q_DIM), E8, tla.arch.nNMxScale),
                )
                w_l1sb1 = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_WKSB1, dtype=E8),
                    tla.make_layout_with_tag((WK_SK, Q_DIM), E8, tla.arch.nNMxScale),
                )

                tla.wait_flag(f_l1_0)
                tla.wait_flag(f_l1_b0)
                tla.copy(w_l1a0, _sub(gm_hfp8, wm_s, 0, wm_c, WK_K_SLICE))
                tla.copy(w_l1sa0, _sub(gm_hsc, wm_s, 0, wm_c, WK_SK))
                tla.copy(w_l1b0, _sub(gm_wk, 0, 0, WK_K_SLICE, Q_DIM))
                tla.copy(w_l1sb0, _sub(gm_swk, 0, 0, WK_SK, Q_DIM))
                tla.set_flag(f_a0)
                tla.set_flag(f_b0)
                tla.wait_flag(f_c0_free)
                for ki in tla.range(0, n_ks):
                    nxt_k = (ki + 1) * WK_K_SLICE
                    nxt_s = (ki + 1) * WK_SK
                    if ki % 2 == 0:
                        if ki + 1 < n_ks:
                            tla.wait_flag(f_l1_1)
                            tla.wait_flag(f_l1_b1)
                            tla.copy(w_l1a1, _sub(gm_hfp8, wm_s, nxt_k, wm_c, WK_K_SLICE))
                            tla.copy(w_l1sa1, _sub(gm_hsc, wm_s, nxt_s, wm_c, WK_SK))
                            tla.copy(w_l1b1, _sub(gm_wk, nxt_k, 0, WK_K_SLICE, Q_DIM))
                            tla.copy(w_l1sb1, _sub(gm_swk, nxt_s, 0, WK_SK, Q_DIM))
                            tla.set_flag(f_a1)
                            tla.set_flag(f_b1)
                        tla.wait_flag(f_a0)
                        tla.wait_flag(f_b0)
                        tla.wait_flag(f_l0f0)
                        tla.copy(w_l0a0, w_l1a0, scale=w_l1sa0)
                        tla.copy(w_l0b0, w_l1b0, scale=w_l1sb0)
                        tla.set_flag(f_l1_0)
                        tla.set_flag(f_l1_b0)
                        tla.set_flag(f_l0r0)
                        tla.wait_flag(f_l0r0)
                        if ki + 1 == n_ks:
                            tla.mmad_mx(acc_wk, w_l0a0, w_l0b0, init_c=(ki == 0), unit_flag=0b11)
                        else:
                            tla.mmad_mx(acc_wk, w_l0a0, w_l0b0, init_c=(ki == 0))
                        tla.set_flag(f_l0f0)
                    else:
                        if ki + 1 < n_ks:
                            tla.wait_flag(f_l1_0)
                            tla.wait_flag(f_l1_b0)
                            tla.copy(w_l1a0, _sub(gm_hfp8, wm_s, nxt_k, wm_c, WK_K_SLICE))
                            tla.copy(w_l1sa0, _sub(gm_hsc, wm_s, nxt_s, wm_c, WK_SK))
                            tla.copy(w_l1b0, _sub(gm_wk, nxt_k, 0, WK_K_SLICE, Q_DIM))
                            tla.copy(w_l1sb0, _sub(gm_swk, nxt_s, 0, WK_SK, Q_DIM))
                            tla.set_flag(f_a0)
                            tla.set_flag(f_b0)
                        tla.wait_flag(f_a1)
                        tla.wait_flag(f_b1)
                        tla.wait_flag(f_l0f1)
                        tla.copy(w_l0a1, w_l1a1, scale=w_l1sa1)
                        tla.copy(w_l0b1, w_l1b1, scale=w_l1sb1)
                        tla.set_flag(f_l1_1)
                        tla.set_flag(f_l1_b1)
                        tla.set_flag(f_l0r1)
                        tla.wait_flag(f_l0r1)
                        if ki + 1 == n_ks:
                            tla.mmad_mx(acc_wk, w_l0a1, w_l0b1, init_c=False, unit_flag=0b11)
                        else:
                            tla.mmad_mx(acc_wk, w_l0a1, w_l0b1, init_c=False)
                        tla.set_flag(f_l0f1)
                tla.copy(gm_wk_c, acc_wk, tla.params.CopyL0C2DstParams(unit_flag=0b11))
                tla.set_flag(f_c0_free)
        else:
            ws_zero_waited = tla.Int32(0)
            if core < wk_active:
                wk_mi = core // wk_k_splits
                wk_ks = core % wk_k_splits
                wm_s = wk_mi * wk_m_tile
                wm_c = T - wm_s
                if wm_c > wk_m_tile:
                    wm_c = wk_m_tile
                kb0 = (WK_K_BLOCKS * wk_ks) // wk_k_splits
                kb1 = (WK_K_BLOCKS * (wk_ks + 1)) // wk_k_splits
                wk_k0 = kb0 * 64
                wk_klen = (kb1 - kb0) * 64
                if wk_klen > 0:
                    n_ks = (wk_klen + WK_K_SLICE - 1) // WK_K_SLICE
                    gm_wk_c = _sub(gm_wskw, wm_s, 0, wm_c, Q_DIM)
                    acc_wk = tla.make_tensor_like(l0c, gm_wk_c)
                    kc0 = wk_klen
                    if kc0 > WK_K_SLICE:
                        kc0 = tla.Int32(WK_K_SLICE)
                    skc0 = kc0 // MX_G
                    tla.wait_flag(f_l1_0)
                    tla.wait_flag(f_l1_b0)
                    w_l1a0_i = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_WKA0, dtype=FP8),
                        tla.make_layout_with_tag((wm_c, kc0), FP8, tla.arch.zN),
                    )
                    w_l1sa0_i = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_WKSA0, dtype=E8),
                        tla.make_layout_with_tag((wm_c, skc0), E8, tla.arch.zZMxScale),
                    )
                    w_l1b0_i = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_WKB0, dtype=FP8),
                        tla.make_layout_with_tag((kc0, Q_DIM), FP8, tla.arch.zN),
                    )
                    w_l1sb0_i = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_WKSB0, dtype=E8),
                        tla.make_layout_with_tag((skc0, Q_DIM), E8, tla.arch.nNMxScale),
                    )
                    tla.copy(w_l1a0_i, _sub(gm_hfp8, wm_s, wk_k0, wm_c, kc0))
                    tla.copy(w_l1sa0_i, _sub(gm_hsc, wm_s, wk_k0 // MX_G, wm_c, skc0))
                    tla.copy(w_l1b0_i, _sub(gm_wk, wk_k0, 0, kc0, Q_DIM))
                    tla.copy(w_l1sb0_i, _sub(gm_swk, wk_k0 // MX_G, 0, skc0, Q_DIM))
                    tla.set_flag(f_a0)
                    tla.set_flag(f_b0)
                    tla.wait_flag(f_c0_free)
                    for ki in tla.range(0, n_ks):
                        k_off = ki * WK_K_SLICE
                        kc = wk_klen - k_off
                        if kc > WK_K_SLICE:
                            kc = tla.Int32(WK_K_SLICE)
                        skc = kc // MX_G
                        if ki % 2 == 0:
                            if ki + 1 < n_ks:
                                nk_off = (ki + 1) * WK_K_SLICE
                                nkc = wk_klen - nk_off
                                if nkc > WK_K_SLICE:
                                    nkc = tla.Int32(WK_K_SLICE)
                                nskc = nkc // MX_G
                                tla.wait_flag(f_l1_1)
                                tla.wait_flag(f_l1_b1)
                                w_l1a1_p = tla.make_tensor(
                                    tla.recast_ptr(l1 + OFF_WKA1, dtype=FP8),
                                    tla.make_layout_with_tag((wm_c, nkc), FP8, tla.arch.zN),
                                )
                                w_l1sa1_p = tla.make_tensor(
                                    tla.recast_ptr(l1 + OFF_WKSA1, dtype=E8),
                                    tla.make_layout_with_tag((wm_c, nskc), E8, tla.arch.zZMxScale),
                                )
                                w_l1b1_p = tla.make_tensor(
                                    tla.recast_ptr(l1 + OFF_WKB1, dtype=FP8),
                                    tla.make_layout_with_tag((nkc, Q_DIM), FP8, tla.arch.zN),
                                )
                                w_l1sb1_p = tla.make_tensor(
                                    tla.recast_ptr(l1 + OFF_WKSB1, dtype=E8),
                                    tla.make_layout_with_tag((nskc, Q_DIM), E8, tla.arch.nNMxScale),
                                )
                                tla.copy(w_l1a1_p, _sub(gm_hfp8, wm_s, wk_k0 + nk_off, wm_c, nkc))
                                tla.copy(w_l1sa1_p, _sub(gm_hsc, wm_s, (wk_k0 + nk_off) // MX_G, wm_c, nskc))
                                tla.copy(w_l1b1_p, _sub(gm_wk, wk_k0 + nk_off, 0, nkc, Q_DIM))
                                tla.copy(w_l1sb1_p, _sub(gm_swk, (wk_k0 + nk_off) // MX_G, 0, nskc, Q_DIM))
                                tla.set_flag(f_a1)
                                tla.set_flag(f_b1)
                            else:
                                if wq0_queued == 0 and n_qt > 0:
                                    tla.copy(l1_wq_all, _sub(gm_wq, 0, qh0 * 128, R, 128), cache_policy=CP_DIS)
                                    tla.copy(
                                        l1_swq_all,
                                        _sub(gm_swq, 0, qh0 * 128, R // MX_G, 128),
                                        cache_policy=CP_DIS,
                                    )
                                    tla.set_flag(f_wq_rdy)
                                    wq0_queued = tla.Int32(1)
                            w_l1a0_c = tla.make_tensor(
                                tla.recast_ptr(l1 + OFF_WKA0, dtype=FP8),
                                tla.make_layout_with_tag((wm_c, kc), FP8, tla.arch.zN),
                            )
                            w_l1sa0_c = tla.make_tensor(
                                tla.recast_ptr(l1 + OFF_WKSA0, dtype=E8),
                                tla.make_layout_with_tag((wm_c, skc), E8, tla.arch.zZMxScale),
                            )
                            w_l1b0_c = tla.make_tensor(
                                tla.recast_ptr(l1 + OFF_WKB0, dtype=FP8),
                                tla.make_layout_with_tag((kc, Q_DIM), FP8, tla.arch.zN),
                            )
                            w_l1sb0_c = tla.make_tensor(
                                tla.recast_ptr(l1 + OFF_WKSB0, dtype=E8),
                                tla.make_layout_with_tag((skc, Q_DIM), E8, tla.arch.nNMxScale),
                            )
                            w_l0a0_c = tla.make_tensor(
                                tla.recast_ptr(l0a, dtype=FP8),
                                tla.make_layout_with_tag((wm_c, kc), FP8, tla.arch.zN),
                            )
                            w_l0b0_c = tla.make_tensor(
                                tla.recast_ptr(l0b, dtype=FP8),
                                tla.make_layout_with_tag((kc, Q_DIM), FP8, tla.arch.nZ),
                            )
                            tla.wait_flag(f_a0)
                            tla.wait_flag(f_b0)
                            tla.wait_flag(f_l0f0)
                            tla.copy(w_l0a0_c, w_l1a0_c, scale=w_l1sa0_c)
                            tla.copy(w_l0b0_c, w_l1b0_c, scale=w_l1sb0_c)
                            tla.set_flag(f_l1_0)
                            tla.set_flag(f_l1_b0)
                            tla.set_flag(f_l0r0)
                            tla.wait_flag(f_l0r0)
                            if ki + 1 == n_ks:
                                tla.mmad_mx(acc_wk, w_l0a0_c, w_l0b0_c, init_c=(ki == 0), unit_flag=0b11)
                            else:
                                tla.mmad_mx(acc_wk, w_l0a0_c, w_l0b0_c, init_c=(ki == 0))
                            tla.set_flag(f_l0f0)
                        else:
                            if ki + 1 < n_ks:
                                nk_off = (ki + 1) * WK_K_SLICE
                                nkc = wk_klen - nk_off
                                if nkc > WK_K_SLICE:
                                    nkc = tla.Int32(WK_K_SLICE)
                                nskc = nkc // MX_G
                                tla.wait_flag(f_l1_0)
                                tla.wait_flag(f_l1_b0)
                                w_l1a0_p = tla.make_tensor(
                                    tla.recast_ptr(l1 + OFF_WKA0, dtype=FP8),
                                    tla.make_layout_with_tag((wm_c, nkc), FP8, tla.arch.zN),
                                )
                                w_l1sa0_p = tla.make_tensor(
                                    tla.recast_ptr(l1 + OFF_WKSA0, dtype=E8),
                                    tla.make_layout_with_tag((wm_c, nskc), E8, tla.arch.zZMxScale),
                                )
                                w_l1b0_p = tla.make_tensor(
                                    tla.recast_ptr(l1 + OFF_WKB0, dtype=FP8),
                                    tla.make_layout_with_tag((nkc, Q_DIM), FP8, tla.arch.zN),
                                )
                                w_l1sb0_p = tla.make_tensor(
                                    tla.recast_ptr(l1 + OFF_WKSB0, dtype=E8),
                                    tla.make_layout_with_tag((nskc, Q_DIM), E8, tla.arch.nNMxScale),
                                )
                                tla.copy(w_l1a0_p, _sub(gm_hfp8, wm_s, wk_k0 + nk_off, wm_c, nkc))
                                tla.copy(w_l1sa0_p, _sub(gm_hsc, wm_s, (wk_k0 + nk_off) // MX_G, wm_c, nskc))
                                tla.copy(w_l1b0_p, _sub(gm_wk, wk_k0 + nk_off, 0, nkc, Q_DIM))
                                tla.copy(w_l1sb0_p, _sub(gm_swk, (wk_k0 + nk_off) // MX_G, 0, nskc, Q_DIM))
                                tla.set_flag(f_a0)
                                tla.set_flag(f_b0)
                            else:
                                if wq0_queued == 0 and n_qt > 0:
                                    tla.copy(l1_wq_all, _sub(gm_wq, 0, qh0 * 128, R, 128), cache_policy=CP_DIS)
                                    tla.copy(
                                        l1_swq_all,
                                        _sub(gm_swq, 0, qh0 * 128, R // MX_G, 128),
                                        cache_policy=CP_DIS,
                                    )
                                    tla.set_flag(f_wq_rdy)
                                    wq0_queued = tla.Int32(1)
                            w_l1a1_c = tla.make_tensor(
                                tla.recast_ptr(l1 + OFF_WKA1, dtype=FP8),
                                tla.make_layout_with_tag((wm_c, kc), FP8, tla.arch.zN),
                            )
                            w_l1sa1_c = tla.make_tensor(
                                tla.recast_ptr(l1 + OFF_WKSA1, dtype=E8),
                                tla.make_layout_with_tag((wm_c, skc), E8, tla.arch.zZMxScale),
                            )
                            w_l1b1_c = tla.make_tensor(
                                tla.recast_ptr(l1 + OFF_WKB1, dtype=FP8),
                                tla.make_layout_with_tag((kc, Q_DIM), FP8, tla.arch.zN),
                            )
                            w_l1sb1_c = tla.make_tensor(
                                tla.recast_ptr(l1 + OFF_WKSB1, dtype=E8),
                                tla.make_layout_with_tag((skc, Q_DIM), E8, tla.arch.nNMxScale),
                            )
                            w_l0a1_c = tla.make_tensor(
                                tla.recast_ptr(l0a + 32768, dtype=FP8),
                                tla.make_layout_with_tag((wm_c, kc), FP8, tla.arch.zN),
                            )
                            w_l0b1_c = tla.make_tensor(
                                tla.recast_ptr(l0b + 32768, dtype=FP8),
                                tla.make_layout_with_tag((kc, Q_DIM), FP8, tla.arch.nZ),
                            )
                            tla.wait_flag(f_a1)
                            tla.wait_flag(f_b1)
                            tla.wait_flag(f_l0f1)
                            tla.copy(w_l0a1_c, w_l1a1_c, scale=w_l1sa1_c)
                            tla.copy(w_l0b1_c, w_l1b1_c, scale=w_l1sb1_c)
                            tla.set_flag(f_l1_1)
                            tla.set_flag(f_l1_b1)
                            tla.set_flag(f_l0r1)
                            tla.wait_flag(f_l0r1)
                            if ki + 1 == n_ks:
                                tla.mmad_mx(acc_wk, w_l0a1_c, w_l0b1_c, init_c=False, unit_flag=0b11)
                            else:
                                tla.mmad_mx(acc_wk, w_l0a1_c, w_l0b1_c, init_c=False)
                            tla.set_flag(f_l0f1)
                    tla.cross_core_wait_flag(ws_zero_cube, tla.pipes.FIX, aiv_id=0)
                    ws_zero_waited = tla.Int32(1)
                    tla.copy(
                        gm_wk_c,
                        acc_wk,
                        tla.params.CopyL0C2DstParams(atomic_mode=tla.params.AtomicMode.ADD, unit_flag=0b11),
                    )
                    tla.set_flag(f_c0_free)
            if ws_zero_waited == 0:
                tla.cross_core_wait_flag(ws_zero_cube, tla.pipes.FIX, aiv_id=0)

        # Non-blocking wk_done signal: start Q_proj(0) immediately and wait wk_done right after it drains.
        tla.cross_core_set_flag(wk_done, tla.pipes.FIX)
        wk_sig = tla.Int32(0)

        if wq0_queued == 0 and n_qt > 0:
            tla.copy(l1_wq_all, _sub(gm_wq, 0, qh0 * 128, R, 128), cache_policy=CP_DIS)
            tla.copy(l1_swq_all, _sub(gm_swq, 0, qh0 * 128, R // MX_G, 128), cache_policy=CP_DIS)
            tla.set_flag(f_wq_rdy)

        tla.wait_flag(f_l1_0)
        tla.wait_flag(f_l1_1)
        tla.wait_flag(f_l1_b0)
        tla.wait_flag(f_l1_b1)
        tla.set_flag(f_l1_1)

        if n_qt > 0:
            q_h0 = qt0 // num_m_q
            q_mi0 = ((qt0 % num_m_q) + q_h0) % num_m_q
            q_m0_s = q_mi0 * m_tile_q
            q_m0_c = T - q_m0_s
            if q_m0_c > m_tile_q:
                q_m0_c = m_tile_q
            l1a0_i = tla.make_tensor(
                tla.recast_ptr(l1 + OFF_L1A0, dtype=FP8),
                tla.make_layout_with_tag((q_m0_c, K_TILE), FP8, tla.arch.zN),
            )
            l1sa0_i = tla.make_tensor(
                tla.recast_ptr(l1 + OFF_L1SA0, dtype=E8),
                tla.make_layout_with_tag((q_m0_c, SK), E8, tla.arch.zZMxScale),
            )
            tla.copy(l1a0_i, _sub(gm_qa, q_m0_s, 0, q_m0_c, K_TILE))
            tla.copy(l1sa0_i, _sub(gm_qsa, q_m0_s, 0, q_m0_c, SK))
            tla.set_flag(f_a0)
        else:
            tla.set_flag(f_l1_0)

        tla.copy(l1_had_b, _row(hadamard.ptr, 128, 128, 128))
        tla.set_flag(f_had_rdy)
        tla.cross_core_set_flag(ub2l1_rdy, tla.pipes.MTE1, aiv_id=0)
        tla.cross_core_set_flag(ub2l1_rdy, tla.pipes.MTE1, aiv_id=1)
        tla.cross_core_set_flag(ku2l_rdy, tla.pipes.MTE1, aiv_id=0)
        tla.cross_core_set_flag(ku2l_rdy, tla.pipes.MTE1, aiv_id=1)

        prev_m_cnt = tla.Int32(0)
        cur_loaded_h = tla.Int32(-1)
        had_waited = tla.Int32(0)
        k_had_done_flag = tla.Int32(0)

        # Stage 2: Q_proj + overlapped Q_Had(prev) + early K_Had at tile_idx==1
        for tile_idx in tla.range(0, n_qt):
            qt = qt0 + tile_idx
            h = qt // num_m_q
            mi = ((qt % num_m_q) + h) % num_m_q
            m_start = mi * m_tile_q
            m_cnt = T - m_start
            if m_cnt > m_tile_q:
                m_cnt = m_tile_q
            m_cube = ((m_cnt + 15) // 16) * 16
            need_wq = h != cur_loaded_h

            t_l0a0 = tla.make_tensor(
                tla.recast_ptr(l0a, dtype=FP8),
                tla.make_layout_with_tag((m_cnt, INNER_K), FP8, tla.arch.zN),
            )
            t_l0a1 = tla.make_tensor(
                tla.recast_ptr(l0a + 32768, dtype=FP8),
                tla.make_layout_with_tag((m_cnt, INNER_K), FP8, tla.arch.zN),
            )
            t_l0b0 = tla.make_tensor(
                tla.recast_ptr(l0b, dtype=FP8),
                tla.make_layout_with_tag((INNER_K, 128), FP8, tla.arch.nZ),
            )
            t_l0b1 = tla.make_tensor(
                tla.recast_ptr(l0b + 32768, dtype=FP8),
                tla.make_layout_with_tag((INNER_K, 128), FP8, tla.arch.nZ),
            )
            acc_q = tla.make_tensor(l0c, tla.make_layout_with_tag((m_cube, 128), F32, tla.arch.L0Clayout))
            tla.wait_flag(f_c0_free)
            if need_wq:
                tla.wait_flag(f_wq_rdy)

            l1a0 = tla.make_tensor(
                tla.recast_ptr(l1 + OFF_L1A0, dtype=FP8),
                tla.make_layout_with_tag((m_cnt, K_TILE), FP8, tla.arch.zN),
            )
            l1a1 = tla.make_tensor(
                tla.recast_ptr(l1 + OFF_L1A1, dtype=FP8),
                tla.make_layout_with_tag((m_cnt, K_TILE), FP8, tla.arch.zN),
            )
            l1sa0 = tla.make_tensor(
                tla.recast_ptr(l1 + OFF_L1SA0, dtype=E8),
                tla.make_layout_with_tag((m_cnt, SK), E8, tla.arch.zZMxScale),
            )
            l1sa1 = tla.make_tensor(
                tla.recast_ptr(l1 + OFF_L1SA1, dtype=E8),
                tla.make_layout_with_tag((m_cnt, SK), E8, tla.arch.zZMxScale),
            )
            for kk in tla.range_constexpr(4):
                nxt = kk + 1
                k0 = kk * K_TILE
                s0 = kk * SK
                if tla.const_expr(kk % 2 == 0):
                    if tla.const_expr(nxt < 4):
                        tla.wait_flag(f_l1_1)
                        tla.copy(l1a1, _sub(gm_qa, m_start, nxt * K_TILE, m_cnt, K_TILE))
                        tla.copy(l1sa1, _sub(gm_qsa, m_start, nxt * SK, m_cnt, SK))
                        tla.set_flag(f_a1)
                    tla.wait_flag(f_a0)
                    tla.wait_flag(f_l0f0)
                    tla.copy(t_l0a0, _sub(l1a0, 0, 0, m_cnt, INNER_K), scale=_sub(l1sa0, 0, 0, m_cnt, ISK))
                    tla.copy(t_l0b0, _sub(l1_wq_all, k0, 0, INNER_K, 128), scale=_sub(l1_swq_all, s0, 0, ISK, 128))
                    tla.set_flag(f_l0r0)
                    tla.wait_flag(f_l0f1)
                    tla.copy(
                        t_l0a1,
                        _sub(l1a0, 0, INNER_K, m_cnt, INNER_K),
                        scale=_sub(l1sa0, 0, ISK, m_cnt, ISK),
                    )
                    tla.copy(
                        t_l0b1,
                        _sub(l1_wq_all, k0 + INNER_K, 0, INNER_K, 128),
                        scale=_sub(l1_swq_all, s0 + ISK, 0, ISK, 128),
                    )
                    tla.set_flag(f_l0r1)
                    tla.set_flag(f_l1_0)
                    tla.wait_flag(f_l0r0)
                    tla.mmad_mx(acc_q, t_l0a0, t_l0b0, init_c=(kk == 0))
                    tla.set_flag(f_l0f0)
                    tla.wait_flag(f_l0r1)
                    tla.mmad_mx(acc_q, t_l0a1, t_l0b1, init_c=False)
                    tla.set_flag(f_l0f1)
                else:
                    if tla.const_expr(nxt < 4):
                        tla.wait_flag(f_l1_0)
                        tla.copy(l1a0, _sub(gm_qa, m_start, nxt * K_TILE, m_cnt, K_TILE))
                        tla.copy(l1sa0, _sub(gm_qsa, m_start, nxt * SK, m_cnt, SK))
                        tla.set_flag(f_a0)
                    else:
                        if tile_idx + 1 < n_qt:
                            qt_n = qt + 1
                            h_n = qt_n // num_m_q
                            mi_n = ((qt_n % num_m_q) + h_n) % num_m_q
                            mn_s = mi_n * m_tile_q
                            mn_c = T - mn_s
                            if mn_c > m_tile_q:
                                mn_c = m_tile_q
                            l1a0_n = tla.make_tensor(
                                tla.recast_ptr(l1 + OFF_L1A0, dtype=FP8),
                                tla.make_layout_with_tag((mn_c, K_TILE), FP8, tla.arch.zN),
                            )
                            l1sa0_n = tla.make_tensor(
                                tla.recast_ptr(l1 + OFF_L1SA0, dtype=E8),
                                tla.make_layout_with_tag((mn_c, SK), E8, tla.arch.zZMxScale),
                            )
                            tla.wait_flag(f_l1_0)
                            tla.copy(l1a0_n, _sub(gm_qa, mn_s, 0, mn_c, K_TILE))
                            tla.copy(l1sa0_n, _sub(gm_qsa, mn_s, 0, mn_c, SK))
                            tla.set_flag(f_a0)
                    tla.wait_flag(f_a1)
                    tla.wait_flag(f_l0f0)
                    tla.copy(t_l0a0, _sub(l1a1, 0, 0, m_cnt, INNER_K), scale=_sub(l1sa1, 0, 0, m_cnt, ISK))
                    tla.copy(t_l0b0, _sub(l1_wq_all, k0, 0, INNER_K, 128), scale=_sub(l1_swq_all, s0, 0, ISK, 128))
                    tla.set_flag(f_l0r0)
                    tla.wait_flag(f_l0f1)
                    tla.copy(
                        t_l0a1,
                        _sub(l1a1, 0, INNER_K, m_cnt, INNER_K),
                        scale=_sub(l1sa1, 0, ISK, m_cnt, ISK),
                    )
                    tla.copy(
                        t_l0b1,
                        _sub(l1_wq_all, k0 + INNER_K, 0, INNER_K, 128),
                        scale=_sub(l1_swq_all, s0 + ISK, 0, ISK, 128),
                    )
                    tla.set_flag(f_l0r1)
                    tla.set_flag(f_l1_1)
                    if tla.const_expr(kk == 3):
                        tla.set_flag(f_wq_free)
                    tla.wait_flag(f_l0r0)
                    tla.mmad_mx(acc_q, t_l0a0, t_l0b0, init_c=False)
                    tla.set_flag(f_l0f0)
                    tla.wait_flag(f_l0r1)
                    if tla.const_expr(kk == 3):
                        tla.mmad_mx(acc_q, t_l0a1, t_l0b1, init_c=False, unit_flag=0b11)
                    else:
                        tla.mmad_mx(acc_q, t_l0a1, t_l0b1, init_c=False)
                    tla.set_flag(f_l0f1)
            tla.wait_flag(f_wq_free)
            if tile_idx + 1 < n_qt:
                h_nl = (qt + 1) // num_m_q
                if h_nl != h:
                    tla.copy(l1_wq_all, _sub(gm_wq, 0, h_nl * 128, R, 128), cache_policy=CP_DIS)
                    tla.copy(l1_swq_all, _sub(gm_swq, 0, h_nl * 128, R // MX_G, 128), cache_policy=CP_DIS)
                    tla.set_flag(f_wq_rdy)

            ub_qp_t = _row(tla.recast_ptr(ub + UB_QP, dtype=BF16), m_cube, 128, 128)
            if tile_idx % 2 == 0:
                tla.cross_core_wait_flag(qproj_rdy, tla.pipes.FIX, aiv_id=0)
                tla.copy(
                    ub_qp_t,
                    acc_q,
                    tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0, unit_flag=0b11),
                )
                tla.set_flag(f_c0_free)
                tla.cross_core_set_flag(qproj_done, tla.pipes.FIX, aiv_id=0)
            else:
                tla.cross_core_wait_flag(qproj_rdy, tla.pipes.FIX, aiv_id=1)
                tla.copy(
                    ub_qp_t,
                    acc_q,
                    tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1, unit_flag=0b11),
                )
                tla.set_flag(f_c0_free)
                tla.cross_core_set_flag(qproj_done, tla.pipes.FIX, aiv_id=1)

            if tile_idx == 0:
                tla.cross_core_wait_flag(wk_done, tla.pipes.FIX)
                tla.cross_core_set_flag(wk_vec, tla.pipes.FIX)
                wk_sig = tla.Int32(1)

            if tile_idx > 0:
                if had_waited == 0:
                    tla.wait_flag(f_had_rdy)
                    had_waited = tla.Int32(1)
                prev_mc = ((prev_m_cnt + 15) // 16) * 16
                h_l0a = tla.make_tensor(
                    tla.recast_ptr(l0a, dtype=BF16),
                    tla.make_layout_with_tag((prev_mc, 128), BF16, tla.arch.zN),
                )
                h_l0b = tla.make_tensor(
                    tla.recast_ptr(l0b, dtype=BF16),
                    tla.make_layout_with_tag((128, 128), BF16, tla.arch.nZ),
                )
                acc_h = tla.make_tensor(
                    l0c + L0C_STRIDE,
                    tla.make_layout_with_tag((prev_mc, 128), F32, tla.arch.L0Clayout),
                )
                ub_qh_t = _row(tla.recast_ptr(ub + UB_QH, dtype=BF16), prev_mc, 128, 128)
                tla.wait_flag(f_l0f0)
                tla.wait_flag(f_l0f1)
                if (tile_idx - 1) % 2 == 0:
                    l1_qr = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_QR0, dtype=BF16),
                        tla.make_layout_with_tag((prev_mc, 128), BF16, tla.arch.zN),
                    )
                    tla.cross_core_wait_flag(ub2l1_done, tla.pipes.MTE1, aiv_id=0)
                    tla.copy(h_l0a, l1_qr)
                    tla.copy(h_l0b, l1_had_b)
                    tla.cross_core_set_flag(ub2l1_rdy, tla.pipes.MTE1, aiv_id=0)
                else:
                    l1_qr = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_QR1, dtype=BF16),
                        tla.make_layout_with_tag((prev_mc, 128), BF16, tla.arch.zN),
                    )
                    tla.cross_core_wait_flag(ub2l1_done, tla.pipes.MTE1, aiv_id=1)
                    tla.copy(h_l0a, l1_qr)
                    tla.copy(h_l0b, l1_had_b)
                    tla.cross_core_set_flag(ub2l1_rdy, tla.pipes.MTE1, aiv_id=1)
                tla.set_flag(f_l0r0)
                tla.wait_flag(f_l0r0)
                tla.wait_flag(f_c1_free)
                tla.mmad(acc_h, h_l0a, h_l0b, init_c=True, unit_flag=0b11)
                tla.set_flag(f_l0f0)
                tla.set_flag(f_l0f1)
                if (tile_idx - 1) % 2 == 0:
                    tla.cross_core_wait_flag(qhad_rdy, tla.pipes.FIX, aiv_id=0)
                    tla.copy(
                        ub_qh_t,
                        acc_h,
                        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0, unit_flag=0b11),
                    )
                    tla.set_flag(f_c1_free)
                    tla.cross_core_set_flag(qhad_done, tla.pipes.FIX, aiv_id=0)
                else:
                    tla.cross_core_wait_flag(qhad_rdy, tla.pipes.FIX, aiv_id=1)
                    tla.copy(
                        ub_qh_t,
                        acc_h,
                        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1, unit_flag=0b11),
                    )
                    tla.set_flag(f_c1_free)
                    tla.cross_core_set_flag(qhad_done, tla.pipes.FIX, aiv_id=1)

                if tile_idx == 1 and k_tot > 0 and k_tot <= K_CHUNK_MAX and k_had_done_flag == 0:
                    kc_c = ((k_tot + 15) // 16) * 16
                    kh_l0a = tla.make_tensor(
                        tla.recast_ptr(l0a, dtype=BF16),
                        tla.make_layout_with_tag((kc_c, 128), BF16, tla.arch.zN),
                    )
                    kh_l0b = tla.make_tensor(
                        tla.recast_ptr(l0b, dtype=BF16),
                        tla.make_layout_with_tag((128, 128), BF16, tla.arch.nZ),
                    )
                    kh_acc = tla.make_tensor(
                        l0c + L0C_STRIDE,
                        tla.make_layout_with_tag((kc_c, 128), F32, tla.arch.L0Clayout),
                    )
                    kh_ub = _row(tla.recast_ptr(ub + UB_KQH, dtype=BF16), kc_c, 128, 128)
                    kh_l1 = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_KR, dtype=BF16),
                        tla.make_layout_with_tag((kc_c, 128), BF16, tla.arch.zN),
                    )
                    tla.wait_flag(f_l0f0)
                    tla.wait_flag(f_l0f1)
                    tla.cross_core_wait_flag(ku2l_done, tla.pipes.MTE1, aiv_id=1)
                    tla.copy(kh_l0a, kh_l1)
                    tla.copy(kh_l0b, l1_had_b)
                    tla.cross_core_set_flag(ku2l_rdy, tla.pipes.MTE1, aiv_id=1)
                    tla.set_flag(f_l0r0)
                    tla.wait_flag(f_l0r0)
                    tla.wait_flag(f_c1_free)
                    tla.mmad(kh_acc, kh_l0a, kh_l0b, init_c=True, unit_flag=0b11)
                    tla.set_flag(f_l0f0)
                    tla.set_flag(f_l0f1)
                    tla.cross_core_wait_flag(khad_rdy, tla.pipes.FIX, aiv_id=1)
                    tla.copy(
                        kh_ub,
                        kh_acc,
                        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1, unit_flag=0b11),
                    )
                    tla.set_flag(f_c1_free)
                    tla.cross_core_set_flag(khad_done, tla.pipes.FIX, aiv_id=1)
                    k_had_done_flag = tla.Int32(1)

            cur_loaded_h = h
            prev_m_cnt = m_cnt

        if wk_sig == 0:
            tla.cross_core_wait_flag(wk_done, tla.pipes.FIX)
            tla.cross_core_set_flag(wk_vec, tla.pipes.FIX)
        if had_waited == 0:
            tla.wait_flag(f_had_rdy)

        # Stage 3A: M-sharded BF16 weight_proj chunk 0 (K=0..3072) inside Q_RoPE(last) bubble
        wp0_started = tla.Int32(0)
        wp0_cnt = tla.Int32(0)
        if k_tot > 0 and n_qt > 0:
            wp0_cnt = k_tot
            if wp0_cnt > WP_M_MAX:
                wp0_cnt = tla.Int32(WP_M_MAX)
            gm_w0_c = _sub(gm_wout, kt0, 0, wp0_cnt, WP_N)
            acc_wp0 = tla.make_tensor_like(l0c, gm_w0_c)
            wpa0 = tla.make_tensor(
                tla.recast_ptr(l1 + OFF_WPA0, dtype=BF16),
                tla.make_layout_with_tag((wp0_cnt, WP_K_TILE), BF16, tla.arch.zN),
            )
            wpa1 = tla.make_tensor(
                tla.recast_ptr(l1 + OFF_WPA1, dtype=BF16),
                tla.make_layout_with_tag((wp0_cnt, WP_K_TILE), BF16, tla.arch.zN),
            )
            wpb0 = tla.make_tensor(
                tla.recast_ptr(l1 + OFF_WPB0, dtype=BF16),
                tla.make_layout_with_tag((WP_K_TILE, WP_N), BF16, tla.arch.zN),
            )
            wpb1 = tla.make_tensor(
                tla.recast_ptr(l1 + OFF_WPB1, dtype=BF16),
                tla.make_layout_with_tag((WP_K_TILE, WP_N), BF16, tla.arch.zN),
            )
            w0_l0a0 = tla.make_tensor(
                tla.recast_ptr(l0a, dtype=BF16),
                tla.make_layout_with_tag((wp0_cnt, WP_K_TILE), BF16, tla.arch.zN),
            )
            w0_l0a1 = tla.make_tensor(
                tla.recast_ptr(l0a + 32768, dtype=BF16),
                tla.make_layout_with_tag((wp0_cnt, WP_K_TILE), BF16, tla.arch.zN),
            )
            w0_l0b0 = tla.make_tensor(
                tla.recast_ptr(l0b, dtype=BF16),
                tla.make_layout_with_tag((WP_K_TILE, WP_N), BF16, tla.arch.nZ),
            )
            w0_l0b1 = tla.make_tensor(
                tla.recast_ptr(l0b + 32768, dtype=BF16),
                tla.make_layout_with_tag((WP_K_TILE, WP_N), BF16, tla.arch.nZ),
            )
            tla.wait_flag(f_l1_0)
            tla.wait_flag(f_l1_1)
            tla.set_flag(f_l1_0)
            tla.set_flag(f_l1_1)
            tla.set_flag(f_l1_b0)
            tla.set_flag(f_l1_b1)
            tla.wait_flag(f_l1_0)
            tla.wait_flag(f_l1_b0)
            tla.copy(wpa0, _sub(gm_h, kt0, 0, wp0_cnt, WP_K_TILE), cache_policy=CP_DIS)
            tla.copy(wpb0, _sub(gm_wp, 0, 0, WP_K_TILE, WP_N))
            tla.set_flag(f_a0)
            tla.set_flag(f_b0)
            tla.wait_flag(f_c0_free)
            for wki_a in tla.range_constexpr(WP_SPLIT_A):
                nk_a = (wki_a + 1) * WP_K_TILE
                if tla.const_expr(wki_a % 2 == 0):
                    tla.wait_flag(f_l1_1)
                    tla.wait_flag(f_l1_b1)
                    tla.copy(wpa1, _sub(gm_h, kt0, nk_a, wp0_cnt, WP_K_TILE), cache_policy=CP_DIS)
                    tla.copy(wpb1, _sub(gm_wp, nk_a, 0, WP_K_TILE, WP_N))
                    tla.set_flag(f_a1)
                    tla.set_flag(f_b1)
                    tla.wait_flag(f_a0)
                    tla.wait_flag(f_b0)
                    tla.wait_flag(f_l0f0)
                    tla.copy(w0_l0a0, wpa0)
                    tla.copy(w0_l0b0, wpb0)
                    tla.set_flag(f_l1_0)
                    tla.set_flag(f_l1_b0)
                    tla.set_flag(f_l0r0)
                    tla.wait_flag(f_l0r0)
                    tla.mmad(acc_wp0, w0_l0a0, w0_l0b0, init_c=(wki_a == 0))
                    tla.set_flag(f_l0f0)
                else:
                    tla.wait_flag(f_l1_0)
                    tla.wait_flag(f_l1_b0)
                    tla.copy(wpa0, _sub(gm_h, kt0, nk_a, wp0_cnt, WP_K_TILE), cache_policy=CP_DIS)
                    tla.copy(wpb0, _sub(gm_wp, nk_a, 0, WP_K_TILE, WP_N))
                    tla.set_flag(f_a0)
                    tla.set_flag(f_b0)
                    tla.wait_flag(f_a1)
                    tla.wait_flag(f_b1)
                    tla.wait_flag(f_l0f1)
                    tla.copy(w0_l0a1, wpa1)
                    tla.copy(w0_l0b1, wpb1)
                    tla.set_flag(f_l1_1)
                    tla.set_flag(f_l1_b1)
                    tla.set_flag(f_l0r1)
                    tla.wait_flag(f_l0r1)
                    tla.mmad(acc_wp0, w0_l0a1, w0_l0b1, init_c=False)
                    tla.set_flag(f_l0f1)
            wp0_started = tla.Int32(1)
        else:
            tla.wait_flag(f_l1_0)
            tla.wait_flag(f_l1_1)
            tla.set_flag(f_l1_0)
            tla.set_flag(f_l1_1)
            tla.set_flag(f_l1_b0)
            tla.set_flag(f_l1_b1)

        # Drain Q_Had(last) in l0c + L0C_STRIDE
        if n_qt > 0:
            last_mc = ((prev_m_cnt + 15) // 16) * 16
            dh_l0a = tla.make_tensor(
                tla.recast_ptr(l0a, dtype=BF16),
                tla.make_layout_with_tag((last_mc, 128), BF16, tla.arch.zN),
            )
            dh_l0b = tla.make_tensor(
                tla.recast_ptr(l0b, dtype=BF16),
                tla.make_layout_with_tag((128, 128), BF16, tla.arch.nZ),
            )
            d_acc_h = tla.make_tensor(
                l0c + L0C_STRIDE,
                tla.make_layout_with_tag((last_mc, 128), F32, tla.arch.L0Clayout),
            )
            d_ub_qh = _row(tla.recast_ptr(ub + UB_QH, dtype=BF16), last_mc, 128, 128)
            tla.wait_flag(f_l0f0)
            tla.wait_flag(f_l0f1)
            if (n_qt - 1) % 2 == 0:
                dl1_qr = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_QR0, dtype=BF16),
                    tla.make_layout_with_tag((last_mc, 128), BF16, tla.arch.zN),
                )
                tla.cross_core_wait_flag(ub2l1_done, tla.pipes.MTE1, aiv_id=0)
                tla.copy(dh_l0a, dl1_qr)
                tla.copy(dh_l0b, l1_had_b)
                tla.cross_core_set_flag(ub2l1_rdy, tla.pipes.MTE1, aiv_id=0)
            else:
                dl1_qr = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_QR1, dtype=BF16),
                    tla.make_layout_with_tag((last_mc, 128), BF16, tla.arch.zN),
                )
                tla.cross_core_wait_flag(ub2l1_done, tla.pipes.MTE1, aiv_id=1)
                tla.copy(dh_l0a, dl1_qr)
                tla.copy(dh_l0b, l1_had_b)
                tla.cross_core_set_flag(ub2l1_rdy, tla.pipes.MTE1, aiv_id=1)
            tla.set_flag(f_l0r0)
            tla.wait_flag(f_l0r0)
            tla.wait_flag(f_c1_free)
            tla.mmad(d_acc_h, dh_l0a, dh_l0b, init_c=True, unit_flag=0b11)
            tla.set_flag(f_l0f0)
            tla.set_flag(f_l0f1)
            if (n_qt - 1) % 2 == 0:
                tla.cross_core_wait_flag(qhad_rdy, tla.pipes.FIX, aiv_id=0)
                tla.copy(
                    d_ub_qh,
                    d_acc_h,
                    tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0, unit_flag=0b11),
                )
                tla.set_flag(f_c1_free)
                tla.cross_core_set_flag(qhad_done, tla.pipes.FIX, aiv_id=0)
            else:
                tla.cross_core_wait_flag(qhad_rdy, tla.pipes.FIX, aiv_id=1)
                tla.copy(
                    d_ub_qh,
                    d_acc_h,
                    tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1, unit_flag=0b11),
                )
                tla.set_flag(f_c1_free)
                tla.cross_core_set_flag(qhad_done, tla.pipes.FIX, aiv_id=1)

        # Fallback K_Had (when n_qt <= 1 or k_tot > K_CHUNK_MAX)
        if k_tot > 0 and k_had_done_flag == 0:
            for koff in tla.range(0, k_tot, K_CHUNK_MAX):
                kch = k_tot - koff
                if kch > K_CHUNK_MAX:
                    kch = tla.Int32(K_CHUNK_MAX)
                kch_c = ((kch + 15) // 16) * 16
                kh2_l0a = tla.make_tensor(
                    tla.recast_ptr(l0a, dtype=BF16),
                    tla.make_layout_with_tag((kch_c, 128), BF16, tla.arch.zN),
                )
                kh2_l0b = tla.make_tensor(
                    tla.recast_ptr(l0b, dtype=BF16),
                    tla.make_layout_with_tag((128, 128), BF16, tla.arch.nZ),
                )
                kh2_acc = tla.make_tensor(
                    l0c + L0C_STRIDE,
                    tla.make_layout_with_tag((kch_c, 128), F32, tla.arch.L0Clayout),
                )
                kh2_ub = _row(tla.recast_ptr(ub + UB_KQH, dtype=BF16), kch_c, 128, 128)
                kh2_l1 = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_KR, dtype=BF16),
                    tla.make_layout_with_tag((kch_c, 128), BF16, tla.arch.zN),
                )
                tla.wait_flag(f_l0f0)
                tla.wait_flag(f_l0f1)
                if k_aiv == 0:
                    tla.cross_core_wait_flag(ku2l_done, tla.pipes.MTE1, aiv_id=0)
                    tla.copy(kh2_l0a, kh2_l1)
                    tla.copy(kh2_l0b, l1_had_b)
                    tla.cross_core_set_flag(ku2l_rdy, tla.pipes.MTE1, aiv_id=0)
                else:
                    tla.cross_core_wait_flag(ku2l_done, tla.pipes.MTE1, aiv_id=1)
                    tla.copy(kh2_l0a, kh2_l1)
                    tla.copy(kh2_l0b, l1_had_b)
                    tla.cross_core_set_flag(ku2l_rdy, tla.pipes.MTE1, aiv_id=1)
                tla.set_flag(f_l0r0)
                tla.wait_flag(f_l0r0)
                tla.wait_flag(f_c1_free)
                tla.mmad(kh2_acc, kh2_l0a, kh2_l0b, init_c=True, unit_flag=0b11)
                tla.set_flag(f_l0f0)
                tla.set_flag(f_l0f1)
                if k_aiv == 0:
                    tla.cross_core_wait_flag(khad_rdy, tla.pipes.FIX, aiv_id=0)
                    tla.copy(
                        kh2_ub,
                        kh2_acc,
                        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0, unit_flag=0b11),
                    )
                    tla.set_flag(f_c1_free)
                    tla.cross_core_set_flag(khad_done, tla.pipes.FIX, aiv_id=0)
                else:
                    tla.cross_core_wait_flag(khad_rdy, tla.pipes.FIX, aiv_id=1)
                    tla.copy(
                        kh2_ub,
                        kh2_acc,
                        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1, unit_flag=0b11),
                    )
                    tla.set_flag(f_c1_free)
                    tla.cross_core_set_flag(khad_done, tla.pipes.FIX, aiv_id=1)

        # Stage 3B: Finish weight_proj chunk 0 (K=3072..6144) inside Q_MXQuant/GM-write tail
        if wp0_started == 1:
            gm_w0_c2 = _sub(gm_wout, kt0, 0, wp0_cnt, WP_N)
            acc_wp0_2 = tla.make_tensor_like(l0c, gm_w0_c2)
            wpa0_2 = tla.make_tensor(
                tla.recast_ptr(l1 + OFF_WPA0, dtype=BF16),
                tla.make_layout_with_tag((wp0_cnt, WP_K_TILE), BF16, tla.arch.zN),
            )
            wpa1_2 = tla.make_tensor(
                tla.recast_ptr(l1 + OFF_WPA1, dtype=BF16),
                tla.make_layout_with_tag((wp0_cnt, WP_K_TILE), BF16, tla.arch.zN),
            )
            wpb0_2 = tla.make_tensor(
                tla.recast_ptr(l1 + OFF_WPB0, dtype=BF16),
                tla.make_layout_with_tag((WP_K_TILE, WP_N), BF16, tla.arch.zN),
            )
            wpb1_2 = tla.make_tensor(
                tla.recast_ptr(l1 + OFF_WPB1, dtype=BF16),
                tla.make_layout_with_tag((WP_K_TILE, WP_N), BF16, tla.arch.zN),
            )
            w0_l0a0_2 = tla.make_tensor(
                tla.recast_ptr(l0a, dtype=BF16),
                tla.make_layout_with_tag((wp0_cnt, WP_K_TILE), BF16, tla.arch.zN),
            )
            w0_l0a1_2 = tla.make_tensor(
                tla.recast_ptr(l0a + 32768, dtype=BF16),
                tla.make_layout_with_tag((wp0_cnt, WP_K_TILE), BF16, tla.arch.zN),
            )
            w0_l0b0_2 = tla.make_tensor(
                tla.recast_ptr(l0b, dtype=BF16),
                tla.make_layout_with_tag((WP_K_TILE, WP_N), BF16, tla.arch.nZ),
            )
            w0_l0b1_2 = tla.make_tensor(
                tla.recast_ptr(l0b + 32768, dtype=BF16),
                tla.make_layout_with_tag((WP_K_TILE, WP_N), BF16, tla.arch.nZ),
            )
            for wki_b in tla.range_constexpr(WP_SPLIT_A, WP_K_ITERS):
                nk_b = (wki_b + 1) * WP_K_TILE
                if tla.const_expr(wki_b % 2 == 0):
                    if tla.const_expr(wki_b + 1 < WP_K_ITERS):
                        tla.wait_flag(f_l1_1)
                        tla.wait_flag(f_l1_b1)
                        tla.copy(wpa1_2, _sub(gm_h, kt0, nk_b, wp0_cnt, WP_K_TILE), cache_policy=CP_DIS)
                        tla.copy(wpb1_2, _sub(gm_wp, nk_b, 0, WP_K_TILE, WP_N))
                        tla.set_flag(f_a1)
                        tla.set_flag(f_b1)
                    tla.wait_flag(f_a0)
                    tla.wait_flag(f_b0)
                    tla.wait_flag(f_l0f0)
                    tla.copy(w0_l0a0_2, wpa0_2)
                    tla.copy(w0_l0b0_2, wpb0_2)
                    tla.set_flag(f_l1_0)
                    tla.set_flag(f_l1_b0)
                    tla.set_flag(f_l0r0)
                    tla.wait_flag(f_l0r0)
                    if tla.const_expr(wki_b + 1 == WP_K_ITERS):
                        tla.mmad(acc_wp0_2, w0_l0a0_2, w0_l0b0_2, init_c=False, unit_flag=0b11)
                    else:
                        tla.mmad(acc_wp0_2, w0_l0a0_2, w0_l0b0_2, init_c=False)
                    tla.set_flag(f_l0f0)
                else:
                    if tla.const_expr(wki_b + 1 < WP_K_ITERS):
                        tla.wait_flag(f_l1_0)
                        tla.wait_flag(f_l1_b0)
                        tla.copy(wpa0_2, _sub(gm_h, kt0, nk_b, wp0_cnt, WP_K_TILE), cache_policy=CP_DIS)
                        tla.copy(wpb0_2, _sub(gm_wp, nk_b, 0, WP_K_TILE, WP_N))
                        tla.set_flag(f_a0)
                        tla.set_flag(f_b0)
                    tla.wait_flag(f_a1)
                    tla.wait_flag(f_b1)
                    tla.wait_flag(f_l0f1)
                    tla.copy(w0_l0a1_2, wpa1_2)
                    tla.copy(w0_l0b1_2, wpb1_2)
                    tla.set_flag(f_l1_1)
                    tla.set_flag(f_l1_b1)
                    tla.set_flag(f_l0r1)
                    tla.wait_flag(f_l0r1)
                    if tla.const_expr(wki_b + 1 == WP_K_ITERS):
                        tla.mmad(acc_wp0_2, w0_l0a1_2, w0_l0b1_2, init_c=False, unit_flag=0b11)
                    else:
                        tla.mmad(acc_wp0_2, w0_l0a1_2, w0_l0b1_2, init_c=False)
                    tla.set_flag(f_l0f1)
            tla.copy(gm_w0_c2, acc_wp0_2, tla.params.CopyL0C2DstParams(unit_flag=0b11))
            tla.set_flag(f_c0_free)

        # Extra weight_proj chunks (for small ncores where k_tot > WP_M_MAX or n_qt == 0)
        wp_start_off = wp0_cnt if wp0_started == 1 else tla.Int32(0)
        for wp_off in tla.range(wp_start_off, k_tot, WP_M_MAX):
            wc = k_tot - wp_off
            if wc > WP_M_MAX:
                wc = tla.Int32(WP_M_MAX)
            ws = kt0 + wp_off
            gm_w_c = _sub(gm_wout, ws, 0, wc, WP_N)
            acc_w = tla.make_tensor_like(l0c, gm_w_c)
            wa0 = tla.make_tensor(
                tla.recast_ptr(l1 + OFF_WPA0, dtype=BF16),
                tla.make_layout_with_tag((wc, WP_K_TILE), BF16, tla.arch.zN),
            )
            wa1 = tla.make_tensor(
                tla.recast_ptr(l1 + OFF_WPA1, dtype=BF16),
                tla.make_layout_with_tag((wc, WP_K_TILE), BF16, tla.arch.zN),
            )
            wb0 = tla.make_tensor(
                tla.recast_ptr(l1 + OFF_WPB0, dtype=BF16),
                tla.make_layout_with_tag((WP_K_TILE, WP_N), BF16, tla.arch.zN),
            )
            wb1 = tla.make_tensor(
                tla.recast_ptr(l1 + OFF_WPB1, dtype=BF16),
                tla.make_layout_with_tag((WP_K_TILE, WP_N), BF16, tla.arch.zN),
            )
            wl0a0 = tla.make_tensor(
                tla.recast_ptr(l0a, dtype=BF16),
                tla.make_layout_with_tag((wc, WP_K_TILE), BF16, tla.arch.zN),
            )
            wl0a1 = tla.make_tensor(
                tla.recast_ptr(l0a + 32768, dtype=BF16),
                tla.make_layout_with_tag((wc, WP_K_TILE), BF16, tla.arch.zN),
            )
            wl0b0 = tla.make_tensor(
                tla.recast_ptr(l0b, dtype=BF16),
                tla.make_layout_with_tag((WP_K_TILE, WP_N), BF16, tla.arch.nZ),
            )
            wl0b1 = tla.make_tensor(
                tla.recast_ptr(l0b + 32768, dtype=BF16),
                tla.make_layout_with_tag((WP_K_TILE, WP_N), BF16, tla.arch.nZ),
            )
            tla.wait_flag(f_l1_0)
            tla.wait_flag(f_l1_b0)
            tla.copy(wa0, _sub(gm_h, ws, 0, wc, WP_K_TILE), cache_policy=CP_DIS)
            tla.copy(wb0, _sub(gm_wp, 0, 0, WP_K_TILE, WP_N))
            tla.set_flag(f_a0)
            tla.set_flag(f_b0)
            tla.wait_flag(f_c0_free)
            for wki in tla.range_constexpr(WP_K_ITERS):
                nk = (wki + 1) * WP_K_TILE
                if tla.const_expr(wki % 2 == 0):
                    if tla.const_expr(wki + 1 < WP_K_ITERS):
                        tla.wait_flag(f_l1_1)
                        tla.wait_flag(f_l1_b1)
                        tla.copy(wa1, _sub(gm_h, ws, nk, wc, WP_K_TILE), cache_policy=CP_DIS)
                        tla.copy(wb1, _sub(gm_wp, nk, 0, WP_K_TILE, WP_N))
                        tla.set_flag(f_a1)
                        tla.set_flag(f_b1)
                    tla.wait_flag(f_a0)
                    tla.wait_flag(f_b0)
                    tla.wait_flag(f_l0f0)
                    tla.copy(wl0a0, wa0)
                    tla.copy(wl0b0, wb0)
                    tla.set_flag(f_l1_0)
                    tla.set_flag(f_l1_b0)
                    tla.set_flag(f_l0r0)
                    tla.wait_flag(f_l0r0)
                    if tla.const_expr(wki + 1 == WP_K_ITERS):
                        tla.mmad(acc_w, wl0a0, wl0b0, init_c=(wki == 0), unit_flag=0b11)
                    else:
                        tla.mmad(acc_w, wl0a0, wl0b0, init_c=(wki == 0))
                    tla.set_flag(f_l0f0)
                else:
                    if tla.const_expr(wki + 1 < WP_K_ITERS):
                        tla.wait_flag(f_l1_0)
                        tla.wait_flag(f_l1_b0)
                        tla.copy(wa0, _sub(gm_h, ws, nk, wc, WP_K_TILE), cache_policy=CP_DIS)
                        tla.copy(wb0, _sub(gm_wp, nk, 0, WP_K_TILE, WP_N))
                        tla.set_flag(f_a0)
                        tla.set_flag(f_b0)
                    tla.wait_flag(f_a1)
                    tla.wait_flag(f_b1)
                    tla.wait_flag(f_l0f1)
                    tla.copy(wl0a1, wa1)
                    tla.copy(wl0b1, wb1)
                    tla.set_flag(f_l1_1)
                    tla.set_flag(f_l1_b1)
                    tla.set_flag(f_l0r1)
                    tla.wait_flag(f_l0r1)
                    if tla.const_expr(wki + 1 == WP_K_ITERS):
                        tla.mmad(acc_w, wl0a1, wl0b1, init_c=False, unit_flag=0b11)
                    else:
                        tla.mmad(acc_w, wl0a1, wl0b1, init_c=False)
                    tla.set_flag(f_l0f1)
            tla.copy(gm_w_c, acc_w, tla.params.CopyL0C2DstParams(unit_flag=0b11))
            tla.set_flag(f_c0_free)

        tla.cross_core_wait_flag(qproj_rdy, tla.pipes.FIX, aiv_id=0)
        tla.cross_core_wait_flag(qproj_rdy, tla.pipes.FIX, aiv_id=1)
        tla.cross_core_wait_flag(qhad_rdy, tla.pipes.FIX, aiv_id=0)
        tla.cross_core_wait_flag(qhad_rdy, tla.pipes.FIX, aiv_id=1)
        tla.cross_core_wait_flag(khad_rdy, tla.pipes.FIX, aiv_id=0)
        tla.cross_core_wait_flag(khad_rdy, tla.pipes.FIX, aiv_id=1)
        tla.wait_flag(f_l1_0)
        tla.wait_flag(f_l1_1)
        tla.wait_flag(f_l1_b0)
        tla.wait_flag(f_l1_b1)
        tla.wait_flag(f_l0f0)
        tla.wait_flag(f_l0f1)
        tla.wait_flag(f_c0_free)
        tla.wait_flag(f_c1_free)
        tla.pipe_barrier(tla.pipes.ALL)

    with tla.vector():
        f_m2v = tla.flag("m_vm2v", tla.pipes.MTE2, tla.pipes.VECTOR, id=2)
        f_v2m2 = tla.flag("m_vv2m2", tla.pipes.VECTOR, tla.pipes.MTE2, id=2)
        f_v2m3 = tla.flag("m_vv2m3", tla.pipes.VECTOR, tla.pipes.MTE3, id=2)
        f_m3v = tla.flag("m_vm3v", tla.pipes.MTE3, tla.pipes.VECTOR, id=2)
        f_m3m2 = tla.flag("m_vm3m2", tla.pipes.MTE3, tla.pipes.MTE2, id=2)

        ub_qp_ptr = tla.recast_ptr(ub + UB_QP, dtype=BF16)
        ub_qh_ptr = tla.recast_ptr(ub + UB_QH, dtype=BF16)
        ub_sin_ptr = tla.recast_ptr(ub + UB_SIN, dtype=BF16)
        ub_cos_ptr = tla.recast_ptr(ub + UB_COS, dtype=BF16)
        ub_fp8_ptr = ub + UB_FP8
        ub_sc_ptr = ub + UB_SC
        ub_lng_ptr = tla.recast_ptr(ub + UB_LNG, dtype=F32)
        ub_lnb_ptr = tla.recast_ptr(ub + UB_LNB, dtype=F32)
        ub_kbf_ptr = tla.recast_ptr(ub + UB_KBF, dtype=BF16)
        ub_kws_ptr = tla.recast_ptr(ub + UB_KWS, dtype=F32)
        ub_ksin_ptr = tla.recast_ptr(ub + UB_KSIN, dtype=BF16)
        ub_kcos_ptr = tla.recast_ptr(ub + UB_KCOS, dtype=BF16)
        ub_kqh_ptr = tla.recast_ptr(ub + UB_KQH, dtype=BF16)

        if sub == 0:
            tla.cross_core_set_flag(qproj_rdy, tla.pipes.SCALAR, aiv_id=0)
            tla.cross_core_set_flag(qhad_rdy, tla.pipes.SCALAR, aiv_id=0)
            tla.cross_core_set_flag(khad_rdy, tla.pipes.SCALAR, aiv_id=0)
        else:
            tla.cross_core_set_flag(qproj_rdy, tla.pipes.SCALAR, aiv_id=1)
            tla.cross_core_set_flag(qhad_rdy, tla.pipes.SCALAR, aiv_id=1)
            tla.cross_core_set_flag(khad_rdy, tla.pipes.SCALAR, aiv_id=1)

        cur_sin_ms = tla.Int32(-1)
        if k_tot > 0 and sub == k_aiv:
            tla.copy(_row(ub_lng_ptr, 1, 128, 128), _row(ln_gamma.ptr, 1, 128, 128))
            tla.copy(_row(ub_lnb_ptr, 1, 128, 128), _row(ln_beta.ptr, 1, 128, 128))
        if n_qt > sub:
            p_qt = qt0 + sub
            p_h = p_qt // num_m_q
            p_mi = ((p_qt % num_m_q) + p_h) % num_m_q
            p_ms = p_mi * m_tile_q
            p_mc = T - p_ms
            if p_mc > m_tile_q:
                p_mc = m_tile_q
            tla.copy(
                _row(ub_sin_ptr, 1, p_mc * 64, p_mc * 64),
                _row(rope_sin.ptr + p_ms.to(tla.Int64) * tla.Int64(64), 1, p_mc * 64, p_mc * 64),
            )
            tla.copy(
                _row(ub_cos_ptr, 1, p_mc * 64, p_mc * 64),
                _row(rope_cos.ptr + p_ms.to(tla.Int64) * tla.Int64(64), 1, p_mc * 64, p_mc * 64),
            )
            cur_sin_ms = p_ms
        tla.set_flag(f_m2v)
        # Zero per-call ws_kw[:, :128] on Cycle 0 when Split-K AtomicAdd is active (overlapped with Stage-1 W_K).
        if wk_k_splits > 1:
            if k_sub_tot > 0:
                _zero_f32_ub(ub_kws_ptr, K_VEC_CHUNK * Q_DIM)
                tla.set_flag(f_v2m3)
                tla.wait_flag(f_v2m3)
                for z_off in tla.range(0, k_sub_tot, K_VEC_CHUNK):
                    z_cnt = k_sub_tot - z_off
                    if z_cnt > K_VEC_CHUNK:
                        z_cnt = tla.Int32(K_VEC_CHUNK)
                    z_tb = kt0_sub + z_off
                    tla.copy(
                        _row(ws_kw.ptr + z_tb.to(tla.Int64) * tla.Int64(KW_N), z_cnt, Q_DIM, KW_N),
                        _row(ub_kws_ptr, z_cnt, Q_DIM, Q_DIM),
                    )
            tla.pipe_barrier(tla.pipes.MTE3)
            tla.cross_core_set_flag(ws_zero_all, tla.pipes.MTE3)
            tla.cross_core_wait_flag(ws_zero_all, tla.pipes.MTE3)
            if sub == 0:
                tla.cross_core_set_flag(ws_zero_cube, tla.pipes.MTE3, aiv_id=0)
        tla.wait_flag(f_m2v)
        tla.set_flag(f_v2m2)
        tla.set_flag(f_m3v)

        k_early_done = tla.Int32(0)
        if k_tot > 0 and sub == k_aiv and k_tot <= K_CHUNK_MAX and n_qt >= 2:
            tla.cross_core_wait_flag(wk_vec, tla.pipes.SCALAR)
            kc_e = ((k_tot + 15) // 16) * 16
            tla.set_flag(f_m3m2)
            for k_off in tla.range(0, k_tot, K_VEC_CHUNK):
                cnt = k_tot - k_off
                if cnt > K_VEC_CHUNK:
                    cnt = tla.Int32(K_VEC_CHUNK)
                tb = kt0 + k_off
                tla.wait_flag(f_m3m2)
                tla.copy(
                    _row(ub_kws_ptr, cnt, 128, 128),
                    _row(ws_kw.ptr + tb.to(tla.Int64) * tla.Int64(KW_N), cnt, 128, KW_N),
                )
                tla.copy(
                    _row(ub_ksin_ptr, 1, cnt * 64, cnt * 64),
                    _row(rope_sin.ptr + tb.to(tla.Int64) * tla.Int64(64), 1, cnt * 64, cnt * 64),
                )
                tla.copy(
                    _row(ub_kcos_ptr, 1, cnt * 64, cnt * 64),
                    _row(rope_cos.ptr + tb.to(tla.Int64) * tla.Int64(64), 1, cnt * 64, cnt * 64),
                )
                tla.set_flag(f_m2v)
                tla.wait_flag(f_m2v)
                _k_only_ln_rope_and_zero_ub(
                    ub_kws_ptr,
                    ub_lng_ptr,
                    ub_lnb_ptr,
                    ub_kbf_ptr + k_off * 128,
                    ub_ksin_ptr,
                    ub_kcos_ptr,
                    cnt,
                    ln_eps,
                )
                tla.set_flag(f_v2m3)
                tla.wait_flag(f_v2m3)
                tla.set_flag(f_m3m2)
            tla.wait_flag(f_m3m2)
            l1_kr_e = tla.make_tensor(
                tla.recast_ptr(l1 + OFF_KR, dtype=BF16),
                tla.make_layout_with_tag((kc_e, 128), BF16, tla.arch.zN),
            )
            tla.cross_core_wait_flag(ku2l_rdy, tla.pipes.MTE3, aiv_id=1)
            tla.copy(l1_kr_e, _row(ub_kbf_ptr, kc_e, 128, 128))
            tla.cross_core_set_flag(ku2l_done, tla.pipes.MTE3, aiv_id=1)
            k_early_done = tla.Int32(1)

        for v_tile_idx in tla.range(0, n_qt):
            if (v_tile_idx % 2) == sub:
                v_qt = qt0 + v_tile_idx
                v_h = v_qt // num_m_q
                v_mi = ((v_qt % num_m_q) + v_h) % num_m_q
                v_ms = v_mi * m_tile_q
                v_mc = T - v_ms
                if v_mc > m_tile_q:
                    v_mc = m_tile_q
                v_mcube = ((v_mc + 15) // 16) * 16

                tla.wait_flag(f_v2m2)
                if v_ms != cur_sin_ms:
                    tla.copy(
                        _row(ub_sin_ptr, 1, v_mc * 64, v_mc * 64),
                        _row(rope_sin.ptr + v_ms.to(tla.Int64) * tla.Int64(64), 1, v_mc * 64, v_mc * 64),
                    )
                    tla.copy(
                        _row(ub_cos_ptr, 1, v_mc * 64, v_mc * 64),
                        _row(rope_cos.ptr + v_ms.to(tla.Int64) * tla.Int64(64), 1, v_mc * 64, v_mc * 64),
                    )
                    tla.set_flag(f_m2v)
                    cur_sin_ms = v_ms
                    if sub == 0:
                        tla.cross_core_wait_flag(qproj_done, tla.pipes.VECTOR, aiv_id=0)
                    else:
                        tla.cross_core_wait_flag(qproj_done, tla.pipes.VECTOR, aiv_id=1)
                    tla.wait_flag(f_m2v)
                else:
                    if sub == 0:
                        tla.cross_core_wait_flag(qproj_done, tla.pipes.VECTOR, aiv_id=0)
                    else:
                        tla.cross_core_wait_flag(qproj_done, tla.pipes.VECTOR, aiv_id=1)
                _rope64_rows_ub_2x(ub_qp_ptr, ub_sin_ptr, ub_cos_ptr, v_mc)
                tla.set_flag(f_v2m2)
                tla.set_flag(f_v2m3)
                tla.wait_flag(f_v2m3)
                ub_qp_mat = _row(ub_qp_ptr, v_mcube, 128, 128)
                if sub == 0:
                    l1_qr = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_QR0, dtype=BF16),
                        tla.make_layout_with_tag((v_mcube, 128), BF16, tla.arch.zN),
                    )
                    tla.cross_core_wait_flag(ub2l1_rdy, tla.pipes.MTE3, aiv_id=0)
                    tla.copy(l1_qr, ub_qp_mat)
                    tla.cross_core_set_flag(ub2l1_done, tla.pipes.MTE3, aiv_id=0)
                    tla.cross_core_set_flag(qproj_rdy, tla.pipes.MTE3, aiv_id=0)
                else:
                    l1_qr = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_QR1, dtype=BF16),
                        tla.make_layout_with_tag((v_mcube, 128), BF16, tla.arch.zN),
                    )
                    tla.cross_core_wait_flag(ub2l1_rdy, tla.pipes.MTE3, aiv_id=1)
                    tla.copy(l1_qr, ub_qp_mat)
                    tla.cross_core_set_flag(ub2l1_done, tla.pipes.MTE3, aiv_id=1)
                    tla.cross_core_set_flag(qproj_rdy, tla.pipes.MTE3, aiv_id=1)

                if sub == 0:
                    tla.cross_core_wait_flag(qhad_done, tla.pipes.VECTOR, aiv_id=0)
                else:
                    tla.cross_core_wait_flag(qhad_done, tla.pipes.VECTOR, aiv_id=1)
                tla.wait_flag(f_m3v)
                _mx_quant_128_rows_ub_strided_sc(ub_qh_ptr, ub_fp8_ptr, ub_sc_ptr, v_mc, M_MAX)
                if sub == 0:
                    tla.cross_core_set_flag(qhad_rdy, tla.pipes.VECTOR, aiv_id=0)
                else:
                    tla.cross_core_set_flag(qhad_rdy, tla.pipes.VECTOR, aiv_id=1)
                tla.set_flag(f_v2m3)
                tla.wait_flag(f_v2m3)
                tla.copy(
                    _row(
                        q_idx_out.ptr + v_ms.to(tla.Int64) * tla.Int64(Q_N) + v_h.to(tla.Int64) * tla.Int64(128),
                        v_mc,
                        128,
                        Q_N,
                    ),
                    _row(ub_fp8_ptr, v_mc, 128, 128),
                )
                tla.copy(
                    _row(
                        q_sc_out.ptr + v_ms.to(tla.Int64) * tla.Int64(128) + v_h.to(tla.Int64) * tla.Int64(4),
                        v_mc,
                        4,
                        128,
                    ),
                    _row(ub_sc_ptr, v_mc, 4, 32),
                    tla.params.CopyUbToGmParams(),
                )
                tla.set_flag(f_m3v)

                if v_tile_idx == 1 and k_early_done == 1:
                    tla.cross_core_wait_flag(khad_done, tla.pipes.VECTOR, aiv_id=1)
                    tla.wait_flag(f_m3v)
                    _mx_quant_128_rows_ub_strided_sc(ub_kqh_ptr, ub_fp8_ptr, ub_sc_ptr, k_tot, K_CHUNK_MAX)
                    tla.cross_core_set_flag(khad_rdy, tla.pipes.VECTOR, aiv_id=1)
                    tla.set_flag(f_v2m3)
                    tla.wait_flag(f_v2m3)
                    for ki_s in tla.range(0, k_tot):
                        slot_k = slot_map[kt0 + ki_s]
                        if slot_k >= 0:
                            tla.copy(
                                _row(k_cache.ptr + slot_k.to(tla.Int64) * tla.Int64(128), 1, 128, 128),
                                _row(ub_fp8_ptr + ki_s * 128, 1, 128, 128),
                            )
                            tla.copy(
                                _row(k_sc_cache.ptr + slot_k.to(tla.Int64) * tla.Int64(4), 1, 4, 4),
                                _row(ub_sc_ptr + ki_s * 32, 1, 4, 4),
                                tla.params.CopyUbToGmParams(),
                            )
                    tla.set_flag(f_m3v)

        # Fallback K path (when n_qt <= 1 or k_tot > K_CHUNK_MAX)
        if k_tot > 0 and sub == k_aiv and k_early_done == 0:
            tla.cross_core_wait_flag(wk_vec, tla.pipes.SCALAR)
            for f_koff in tla.range(0, k_tot, K_CHUNK_MAX):
                f_kc = k_tot - f_koff
                if f_kc > K_CHUNK_MAX:
                    f_kc = tla.Int32(K_CHUNK_MAX)
                f_kcc = ((f_kc + 15) // 16) * 16
                tla.set_flag(f_m3m2)
                for f_ko2 in tla.range(0, f_kc, K_VEC_CHUNK):
                    f_cnt = f_kc - f_ko2
                    if f_cnt > K_VEC_CHUNK:
                        f_cnt = tla.Int32(K_VEC_CHUNK)
                    f_tb = kt0 + f_koff + f_ko2
                    tla.wait_flag(f_m3m2)
                    tla.copy(
                        _row(ub_kws_ptr, f_cnt, 128, 128),
                        _row(ws_kw.ptr + f_tb.to(tla.Int64) * tla.Int64(KW_N), f_cnt, 128, KW_N),
                    )
                    tla.copy(
                        _row(ub_ksin_ptr, 1, f_cnt * 64, f_cnt * 64),
                        _row(rope_sin.ptr + f_tb.to(tla.Int64) * tla.Int64(64), 1, f_cnt * 64, f_cnt * 64),
                    )
                    tla.copy(
                        _row(ub_kcos_ptr, 1, f_cnt * 64, f_cnt * 64),
                        _row(rope_cos.ptr + f_tb.to(tla.Int64) * tla.Int64(64), 1, f_cnt * 64, f_cnt * 64),
                    )
                    tla.set_flag(f_m2v)
                    tla.wait_flag(f_m2v)
                    _k_only_ln_rope_and_zero_ub(
                        ub_kws_ptr,
                        ub_lng_ptr,
                        ub_lnb_ptr,
                        ub_kbf_ptr + f_ko2 * 128,
                        ub_ksin_ptr,
                        ub_kcos_ptr,
                        f_cnt,
                        ln_eps,
                    )
                    tla.set_flag(f_v2m3)
                    tla.wait_flag(f_v2m3)
                    tla.set_flag(f_m3m2)
                tla.wait_flag(f_m3m2)
                l1_kr_f = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_KR, dtype=BF16),
                    tla.make_layout_with_tag((f_kcc, 128), BF16, tla.arch.zN),
                )
                if sub == 0:
                    tla.cross_core_wait_flag(ku2l_rdy, tla.pipes.MTE3, aiv_id=0)
                    tla.copy(l1_kr_f, _row(ub_kbf_ptr, f_kcc, 128, 128))
                    tla.cross_core_set_flag(ku2l_done, tla.pipes.MTE3, aiv_id=0)
                    tla.cross_core_wait_flag(khad_done, tla.pipes.VECTOR, aiv_id=0)
                else:
                    tla.cross_core_wait_flag(ku2l_rdy, tla.pipes.MTE3, aiv_id=1)
                    tla.copy(l1_kr_f, _row(ub_kbf_ptr, f_kcc, 128, 128))
                    tla.cross_core_set_flag(ku2l_done, tla.pipes.MTE3, aiv_id=1)
                    tla.cross_core_wait_flag(khad_done, tla.pipes.VECTOR, aiv_id=1)
                tla.wait_flag(f_m3v)
                _mx_quant_128_rows_ub_strided_sc(ub_kqh_ptr, ub_fp8_ptr, ub_sc_ptr, f_kc, K_CHUNK_MAX)
                if sub == 0:
                    tla.cross_core_set_flag(khad_rdy, tla.pipes.VECTOR, aiv_id=0)
                else:
                    tla.cross_core_set_flag(khad_rdy, tla.pipes.VECTOR, aiv_id=1)
                tla.set_flag(f_v2m3)
                tla.wait_flag(f_v2m3)
                for f_ki in tla.range(0, f_kc):
                    f_sk = slot_map[kt0 + f_koff + f_ki]
                    if f_sk >= 0:
                        tla.copy(
                            _row(k_cache.ptr + f_sk.to(tla.Int64) * tla.Int64(128), 1, 128, 128),
                            _row(ub_fp8_ptr + f_ki * 128, 1, 128, 128),
                        )
                        tla.copy(
                            _row(k_sc_cache.ptr + f_sk.to(tla.Int64) * tla.Int64(4), 1, 4, 4),
                            _row(ub_sc_ptr + f_ki * 32, 1, 4, 4),
                            tla.params.CopyUbToGmParams(),
                        )
                tla.set_flag(f_m3v)

        tla.wait_flag(f_v2m2)
        tla.wait_flag(f_m3v)
        if sub == 0:
            tla.cross_core_wait_flag(ub2l1_rdy, tla.pipes.MTE3, aiv_id=0)
            tla.cross_core_wait_flag(ku2l_rdy, tla.pipes.MTE3, aiv_id=0)
        else:
            tla.cross_core_wait_flag(ub2l1_rdy, tla.pipes.MTE3, aiv_id=1)
            tla.cross_core_wait_flag(ku2l_rdy, tla.pipes.MTE3, aiv_id=1)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _wp_accum_ub16(acc_ptr, tmp_ptr, rows, is_first):
    """Accumulate [rows, 16] F32 from tmp_ptr into acc_ptr (is_first=1 copies, 0 adds)."""
    n_vecs = (rows * 16 + 63) // 64
    acc_t = _row(acc_ptr, n_vecs, 64, 64)
    tmp_t = _row(tmp_ptr, n_vecs, 64, 64)
    with tla.vec.func(mode="simd"):
        if is_first == 1:
            for vi in tla.range(0, n_vecs):
                _sub(acc_t, vi, 0, 1, 64).store(_sub(tmp_t, vi, 0, 1, 64).load())
        else:
            for vi in tla.range(0, n_vecs):
                a = _sub(acc_t, vi, 0, 1, 64).load()
                b = _sub(tmp_t, vi, 0, 1, 64).load()
                _sub(acc_t, vi, 0, 1, 64).store(tla.add(a, b))


@tla.kernel(core_ratio=tla.arch.C1V2)
def qli_prolog_prefill_kernel(
    hidden: tla.Tensor,
    hidden_fp8: tla.Tensor,
    hidden_scale: tla.Tensor,
    q_norm: tla.Tensor,
    q_norm_scale: tla.Tensor,
    w_k: tla.Tensor,
    s_wk: tla.Tensor,
    weight_proj: tla.Tensor,
    w_q_nz: tla.Tensor,
    s_wq: tla.Tensor,
    ln_gamma: tla.Tensor,
    ln_beta: tla.Tensor,
    rope_sin: tla.Tensor,
    rope_cos: tla.Tensor,
    hadamard: tla.Tensor,
    slot_map: tla.Tensor,
    ws_kw: tla.Tensor,
    weights_out: tla.Tensor,
    q_idx_out: tla.Tensor,
    q_sc_out: tla.Tensor,
    k_cache: tla.Tensor,
    k_sc_cache: tla.Tensor,
    T: tla.Int32,
    ln_eps: tla.Float32,
):
    """High-MFU single-kernel dynamic-core Prefill GLM V5 QLI prolog (T >= 768)."""
    MT, NT, K_TILE, INNER_K = 256, 256, 256, 128
    SK, ISK = 8, 4
    WK_K_TILE, WK_K_IN, WK_SK, WK_ISK = 512, 128, 16, 4
    WK8_K_TILE, WK8_SK = 384, 12
    K_VEC_CHUNK, K_HAD_MAX = 32, 128

    core = tla.arch.block_idx()
    ncores = tla.arch.block_num()
    sub = tla.arch.sub_block_idx()

    # Dynamic Q_proj M-tile: bump num_m_q by +1 for short Prefill (T<=1536) whenever
    # doing so achieves exact divisibility by ncores (eliminates tail core imbalance on any SKU).
    num_n_q = Q_N // NT
    q_mt = tla.Int32(MT)
    num_m_q = (T + MT - 1) // MT
    if T <= 1536 and ((num_m_q * num_n_q) % ncores) != 0:
        num_m_q_up = num_m_q + 1
        if ((num_m_q_up * num_n_q) % ncores) == 0:
            q_mt_cand = (((T + num_m_q_up - 1) // num_m_q_up + 15) // 16) * 16
            if q_mt_cand < 16:
                q_mt_cand = tla.Int32(16)
            if q_mt_cand <= MT:
                q_mt = q_mt_cand
                num_m_q = (T + q_mt_cand - 1) // q_mt_cand

    total_q_tiles = num_m_q * num_n_q
    qt0 = (total_q_tiles * core) // ncores
    qt1 = (total_q_tiles * (core + 1)) // ncores
    n_qt = qt1 - qt0

    last_m_cnt = tla.Int32(0)
    if n_qt > 0:
        last_mi = (qt1 - 1) // num_n_q
        last_m_cnt = T - last_mi * q_mt
        if last_m_cnt > q_mt:
            last_m_cnt = q_mt
    split_last = tla.Int32(1) if (n_qt > 0 and last_m_cnt > 128) else tla.Int32(0)
    n_steps = n_qt + split_last

    kt0 = (T * core) // ncores
    kt1 = (T * (core + 1)) // ncores
    k_tot = kt1 - kt0
    k_tot0 = (k_tot + 1) // 2
    k_tot1 = k_tot - k_tot0
    kt0_sub = kt0 if sub == 0 else kt0 + k_tot0
    k_sub_tot = k_tot0 if sub == 0 else k_tot1

    # Stage-1 W_K tiling:
    # - When MT=256 falls into the 4x..6x gap vs ncores, check if wk_mt=192 achieves exact 4x balance
    # - num_m_wk*8 <= ncores: wk_k_splits=8 with WK8_K_TILE=384 (zero extra W_K reads)
    wk_mt = tla.Int32(MT)
    num_m_wk = (T + MT - 1) // MT
    if (num_m_wk * 4) < ncores and (num_m_wk * 6) > ncores:
        num_m_wk_192 = (T + 191) // 192
        if (num_m_wk_192 * 4) == ncores:
            wk_mt = tla.Int32(192)
            num_m_wk = num_m_wk_192

    wk_k_splits = tla.Int32(1)
    if num_m_wk * 8 <= ncores:
        wk_k_splits = tla.Int32(8)
    else:
        if num_m_wk * 6 <= ncores:
            wk_k_splits = tla.Int32(6)
        else:
            if num_m_wk * 4 <= ncores:
                wk_k_splits = tla.Int32(4)
            else:
                if num_m_wk * 3 <= ncores:
                    wk_k_splits = tla.Int32(3)
                else:
                    if num_m_wk * 2 <= ncores:
                        wk_k_splits = tla.Int32(2)
    wk_k_part = H // wk_k_splits
    wk_num_k = tla.Int32(2) if wk_k_splits == 8 else (wk_k_part // WK_K_TILE)
    wk_total = num_m_wk * wk_k_splits
    wk_t0 = (wk_total * core) // ncores
    wk_t1 = (wk_total * (core + 1)) // ncores
    wk_local_only = tla.Int32(1) if (wk_k_splits == 1 and (T % (ncores * wk_mt)) == 0) else tla.Int32(0)

    k_ovl = tla.Int32(1) if (n_steps > 0 and k_tot0 > 0) else tla.Int32(0)
    k_ovl_c0 = k_tot0
    if k_ovl_c0 > K_HAD_MAX:
        k_ovl_c0 = tla.Int32(K_HAD_MAX)
    k_ovl_c1 = k_tot1
    if k_ovl_c1 > K_HAD_MAX:
        k_ovl_c1 = tla.Int32(K_HAD_MAX)

    wp_mode = tla.Int32(0)
    if k_tot > 128:
        wp_mode = tla.Int32(2)
    else:
        if k_tot > 64:
            wp_mode = tla.Int32(1)
    use_wpub = tla.Int32(0) if wp_mode == 0 else tla.Int32(1)

    wp_tile_m = tla.Int32(64) if wp_mode == 0 else (tla.Int32(128) if wp_mode == 1 else tla.Int32(256))
    wp_spt = tla.Int32(12) if wp_mode == 0 else (tla.Int32(12) if wp_mode == 1 else tla.Int32(24))
    wp_k_step = tla.Int32(512) if wp_mode == 0 else (tla.Int32(512) if wp_mode == 1 else tla.Int32(256))
    n_wp_tiles = (k_tot + wp_tile_m - 1) // wp_tile_m
    tot_wp_slices = n_wp_tiles * wp_spt
    wp_int_cnt = n_steps
    if wp_int_cnt > tot_wp_slices:
        wp_int_cnt = tot_wp_slices

    rem_has_partial = tla.Int32(1) if (wp_int_cnt < tot_wp_slices and (wp_int_cnt % wp_spt) > 0) else tla.Int32(0)
    part_wt = wp_int_cnt // wp_spt
    part_m0 = kt0 + part_wt * wp_tile_m
    part_mc = k_tot - part_wt * wp_tile_m
    if part_mc > wp_tile_m:
        part_mc = wp_tile_m
    part_mc_c = ((part_mc + 15) // 16) * 16
    rem_k0_tot = (wp_int_cnt % wp_spt) * wp_k_step
    rem_k256_tot = (H - rem_k0_tot) // 256 if rem_has_partial == 1 else tla.Int32(0)

    # For wp_mode == 0 (k_tot <= 64): wp_k_step = 512, so rem_k256_tot is ALWAYS even -> exact K=512 chunks!
    rem_chunks = (rem_k256_tot // 2) if wp_mode == 0 else rem_k256_tot
    s3a_cap = tla.Int32(2) if wp_mode == 0 else (tla.Int32(0) if wp_mode == 1 else tla.Int32(4))
    s3a_n = tla.Int32(0)
    if rem_has_partial == 1 and n_steps > 0 and rem_chunks >= 2:
        s3a_n = rem_chunks - 1
        if s3a_n > s3a_cap:
            s3a_n = s3a_cap
    s3b_n = (rem_chunks - s3a_n) if rem_has_partial == 1 else tla.Int32(0)
    s3_stride_k = tla.Int32(512) if wp_mode == 0 else tla.Int32(256)

    OFF_WKB0 = 128 * 1024
    OFF_WKSB0 = 196 * 1024
    OFF_WKA1 = 208 * 1024
    OFF_WKB1 = 336 * 1024
    OFF_WKSB1 = 404 * 1024
    OFF_WKHSC_PIN = 408 * 1024
    OFF_WK8_B0 = 96 * 1024
    OFF_WK8_SB0 = 144 * 1024
    OFF_WK8_A1 = 148 * 1024
    OFF_WK8_B1 = 244 * 1024
    OFF_WK8_SB1 = 292 * 1024
    OFF_QA0 = 0
    OFF_QB0 = 64 * 1024
    OFF_QA1 = 128 * 1024
    OFF_QB1 = 192 * 1024
    OFF_QR0 = 256 * 1024
    OFF_QR1 = 320 * 1024
    OFF_QSA = 384 * 1024
    OFF_HADB = 400 * 1024
    OFF_QSB0 = 432 * 1024
    OFF_QSB1 = 448 * 1024
    OFF_WPB_DED = 464 * 1024
    OFF_WPB_S3_0 = 480 * 1024

    l1 = tla.allocate(496 * 1024, U8, tla.AddressSpace.l1, 512)
    l0a = tla.allocate(64 * 1024, U8, tla.AddressSpace.l0a, 1024)
    l0b = tla.allocate(64 * 1024, U8, tla.AddressSpace.l0b, 1024)
    l0c = tla.allocate(65536, F32, tla.AddressSpace.l0c, 1024)
    L0C_WP_OFF = 57344

    UB_QP = 0
    UB_QH = 64 * 1024
    UB_KBF = 64 * 1024
    UB_KW = 96 * 1024
    UB_LNG = 112 * 1024
    UB_LNB = 112 * 1024 + 512
    UB_KSIN = 120 * 1024
    UB_KCOS = 124 * 1024
    UB_SIN = 128 * 1024
    UB_COS = 160 * 1024
    UB_FP8 = 192 * 1024
    UB_SC = 208 * 1024
    UB_WP_TMP = 212 * 1024
    UB_WP_ACC = 228 * 1024
    ub = tla.allocate(248 * 1024, U8, tla.AddressSpace.ub, 256)

    wk_done = tla.cross_flag("pf_wkd", mode=0)
    wk_vec = tla.cross_flag("pf_wkv", mode=2)
    ws_zero_all = tla.cross_flag("pf_ws_zall", mode=0)
    ws_zero_cube = tla.cross_flag("pf_ws_zcube", mode=4)
    qproj_rdy = tla.cross_flag("pf_qpr", mode=4)
    qproj_done = tla.cross_flag("pf_qpd", mode=4)
    ub2l1_rdy = tla.cross_flag("pf_u2r", mode=4)
    ub2l1_done = tla.cross_flag("pf_u2d", mode=4)
    qhad_rdy = tla.cross_flag("pf_qhr", mode=4)
    qhad_done = tla.cross_flag("pf_qhd", mode=4)
    wpub_rdy = tla.cross_flag("pf_wpr", mode=4)
    wpub_done = tla.cross_flag("pf_wpd", mode=4)

    with tla.cube():
        f_a0 = tla.flag("pf_a0", tla.pipes.MTE2, tla.pipes.MTE1, id=0)
        f_a1 = tla.flag("pf_a1", tla.pipes.MTE2, tla.pipes.MTE1, id=1)
        f_had_b = tla.flag("pf_hb", tla.pipes.MTE2, tla.pipes.MTE1, id=2)
        f_wp0 = tla.flag("pf_wp0", tla.pipes.MTE2, tla.pipes.MTE1, id=3)
        f_l1_0 = tla.flag("pf_l10", tla.pipes.MTE1, tla.pipes.MTE2, id=0)
        f_l1_1 = tla.flag("pf_l11", tla.pipes.MTE1, tla.pipes.MTE2, id=1)
        f_saf = tla.flag("pf_saf", tla.pipes.MTE1, tla.pipes.MTE2, id=2)
        f_l0r0 = tla.flag("pf_l0r0", tla.pipes.MTE1, tla.pipes.CUBE, id=0)
        f_l0r1 = tla.flag("pf_l0r1", tla.pipes.MTE1, tla.pipes.CUBE, id=1)
        f_l0f0 = tla.flag("pf_l0f0", tla.pipes.CUBE, tla.pipes.MTE1, id=0)
        f_l0f1 = tla.flag("pf_l0f1", tla.pipes.CUBE, tla.pipes.MTE1, id=1)
        f_c0_free = tla.flag("pf_c0f", tla.pipes.FIX, tla.pipes.CUBE, id=0)
        f_c1_free = tla.flag("pf_c1f", tla.pipes.FIX, tla.pipes.CUBE, id=1)
        f_cwp_free = tla.flag("pf_cwpf", tla.pipes.FIX, tla.pipes.CUBE, id=2)
        tla.set_flag(f_l1_0)
        tla.set_flag(f_l1_1)
        tla.set_flag(f_l0f0)
        tla.set_flag(f_l0f1)
        tla.set_flag(f_c0_free)
        tla.set_flag(f_c1_free)
        tla.set_flag(f_cwp_free)

        zero = core - core
        gm_h = _row(hidden.ptr, T, H, H)
        gm_hfp8 = _row(tla.recast_ptr(hidden_fp8.ptr, dtype=FP8), T, H, H)
        gm_hsc = tla.make_tensor(
            tla.recast_ptr(hidden_scale.ptr, dtype=E8),
            tla.make_layout(
                tla.make_shape((1, T), (2, (H // MX_G) // 2)),
                tla.make_stride((zero, H // MX_G), (1, 2)),
                origin_shape=tla.make_shape(T, H // MX_G),
                layoutTag=tla.arch.RowMajorMxScaleA,
            ),
        )
        gm_wk = _row(tla.recast_ptr(w_k.ptr, dtype=FP8), H, Q_DIM, Q_DIM)
        gm_swk = tla.make_tensor(
            tla.recast_ptr(s_wk.ptr, dtype=E8),
            tla.make_layout(
                tla.make_shape((2, (H // MX_G) // 2), (1, Q_DIM)),
                tla.make_stride((1, 2 * Q_DIM), (zero, 2)),
                origin_shape=tla.make_shape(H // MX_G, Q_DIM),
                layoutTag=tla.arch.RowMajorMxScaleB,
            ),
        )
        gm_wp = _row(weight_proj.ptr, H, WP_N, WP_N)
        gm_wsk = _row(ws_kw.ptr, T, Q_DIM, Q_DIM)
        gm_wout = _row(weights_out.ptr, T, WP_N, WP_N)
        gm_qa = _row(tla.recast_ptr(q_norm.ptr, dtype=FP8), T, R, R)
        gm_qsa = tla.make_tensor(
            tla.recast_ptr(q_norm_scale.ptr, dtype=E8),
            tla.make_layout(
                tla.make_shape((1, T), (2, (R // MX_G) // 2)),
                tla.make_stride((zero, R // MX_G), (1, 2)),
                origin_shape=tla.make_shape(T, R // MX_G),
                layoutTag=tla.arch.RowMajorMxScaleA,
            ),
        )
        gm_wq = tla.make_tensor(
            tla.recast_ptr(w_q_nz.ptr, dtype=FP8),
            tla.make_layout(
                tla.make_shape((16, R // 16), (32, Q_N // 32)),
                tla.make_stride((32, 512), (1, R * 32)),
                origin_shape=tla.make_shape(R, Q_N),
                layoutTag=tla.arch.zN,
            ),
        )
        gm_swq = tla.make_tensor(
            tla.recast_ptr(s_wq.ptr, dtype=E8),
            tla.make_layout(
                tla.make_shape((2, (R // MX_G) // 2), (1, Q_N)),
                tla.make_stride((1, 2 * Q_N), (zero, 2)),
                origin_shape=tla.make_shape(R // MX_G, Q_N),
                layoutTag=tla.arch.RowMajorMxScaleB,
            ),
        )

        l1_had_b = tla.make_tensor(
            tla.recast_ptr(l1 + OFF_HADB, dtype=BF16), tla.make_layout_with_tag((128, 128), BF16, tla.arch.zN)
        )
        l1b0 = tla.make_tensor(
            tla.recast_ptr(l1 + OFF_QB0, dtype=FP8), tla.make_layout_with_tag((K_TILE, NT), FP8, tla.arch.zN)
        )
        l1b1 = tla.make_tensor(
            tla.recast_ptr(l1 + OFF_QB1, dtype=FP8), tla.make_layout_with_tag((K_TILE, NT), FP8, tla.arch.zN)
        )
        l1sb0 = tla.make_tensor(
            tla.recast_ptr(l1 + OFF_QSB0, dtype=E8), tla.make_layout_with_tag((R // MX_G, NT), E8, tla.arch.nNMxScale)
        )
        l1sb1 = tla.make_tensor(
            tla.recast_ptr(l1 + OFF_QSB1, dtype=E8), tla.make_layout_with_tag((R // MX_G, NT), E8, tla.arch.nNMxScale)
        )
        t_l0b0 = tla.make_tensor(
            tla.recast_ptr(l0b, dtype=FP8), tla.make_layout_with_tag((INNER_K, NT), FP8, tla.arch.nZ)
        )
        t_l0b1 = tla.make_tensor(
            tla.recast_ptr(l0b + 32768, dtype=FP8), tla.make_layout_with_tag((INNER_K, NT), FP8, tla.arch.nZ)
        )
        h_l0b1 = tla.make_tensor(
            tla.recast_ptr(l0b + 32768, dtype=BF16), tla.make_layout_with_tag((128, 128), BF16, tla.arch.nZ)
        )

        s0_mi = qt0 // num_n_q
        s0_ni = ((qt0 % num_n_q) + s0_mi) % num_n_q
        s0_ms = s0_mi * q_mt
        s0_mc = T - s0_ms
        if s0_mc > q_mt:
            s0_mc = q_mt
        if split_last == 1 and n_qt == 1:
            s0_mc = tla.Int32(128)
        q0_prefetched = tla.Int32(0)
        cur_sa_m = tla.Int32(-1)
        cur_sa_mc = tla.Int32(-1)
        cur_sb_ni = tla.Int32(-1)

        # STAGE 1: MXFP8 W_K + pinned hidden_scale + BOTH odd & even Q_proj(0) prefetch
        ws_zero_waited = tla.Int32(0)
        if wk_k_splits == 8:
            for wk8_t in tla.range(wk_t0, wk_t1):
                m8_id = wk8_t // 8
                k8_part = wk8_t % 8
                m8_0 = m8_id * wk_mt
                m8_c = T - m8_0
                if m8_c > wk_mt:
                    m8_c = wk_mt
                k8_base = k8_part * 768

                w8_l1a0 = tla.make_tensor(
                    tla.recast_ptr(l1, dtype=FP8), tla.make_layout_with_tag((m8_c, WK8_K_TILE), FP8, tla.arch.zN)
                )
                w8_l1b0 = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_WK8_B0, dtype=FP8),
                    tla.make_layout_with_tag((WK8_K_TILE, Q_DIM), FP8, tla.arch.zN),
                )
                w8_l1sb0 = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_WK8_SB0, dtype=E8),
                    tla.make_layout_with_tag((WK8_SK, Q_DIM), E8, tla.arch.nNMxScale),
                )
                w8_l1a1 = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_WK8_A1, dtype=FP8),
                    tla.make_layout_with_tag((m8_c, WK8_K_TILE), FP8, tla.arch.zN),
                )
                w8_l1b1 = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_WK8_B1, dtype=FP8),
                    tla.make_layout_with_tag((WK8_K_TILE, Q_DIM), FP8, tla.arch.zN),
                )
                w8_l1sb1 = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_WK8_SB1, dtype=E8),
                    tla.make_layout_with_tag((WK8_SK, Q_DIM), E8, tla.arch.nNMxScale),
                )
                w8_l1sa_pin = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_WKHSC_PIN, dtype=E8),
                    tla.make_layout_with_tag((m8_c, 24), E8, tla.arch.zZMxScale),
                )
                w8_l0a0 = tla.make_tensor(
                    tla.recast_ptr(l0a, dtype=FP8), tla.make_layout_with_tag((m8_c, WK_K_IN), FP8, tla.arch.zN)
                )
                w8_l0a1 = tla.make_tensor(
                    tla.recast_ptr(l0a + 32768, dtype=FP8), tla.make_layout_with_tag((m8_c, WK_K_IN), FP8, tla.arch.zN)
                )
                w8_l0b0 = tla.make_tensor(
                    tla.recast_ptr(l0b, dtype=FP8), tla.make_layout_with_tag((WK_K_IN, Q_DIM), FP8, tla.arch.nZ)
                )
                w8_l0b1 = tla.make_tensor(
                    tla.recast_ptr(l0b + 32768, dtype=FP8), tla.make_layout_with_tag((WK_K_IN, Q_DIM), FP8, tla.arch.nZ)
                )
                gm_w8_c = _sub(gm_wsk, m8_0, 0, m8_c, Q_DIM)
                acc_w8 = tla.make_tensor_like(l0c, gm_w8_c)

                k8_s0 = k8_base + (m8_id % 2) * 384
                sk8_s0 = k8_s0 // MX_G
                off8_0 = (m8_id % 2) * 12
                k8_s1 = k8_base + ((m8_id + 1) % 2) * 384
                sk8_s1 = k8_s1 // MX_G
                off8_1 = ((m8_id + 1) % 2) * 12
                tla.wait_flag(f_l1_0)
                tla.wait_flag(f_l1_1)
                tla.copy(w8_l1a0, _sub(gm_hfp8, m8_0, k8_s0, m8_c, WK8_K_TILE), cache_policy=CP_DIS)
                tla.copy(w8_l1b0, _sub(gm_wk, k8_s0, 0, WK8_K_TILE, Q_DIM))
                tla.copy(w8_l1sa_pin, _sub(gm_hsc, m8_0, k8_base // MX_G, m8_c, 24))
                tla.copy(w8_l1sb0, _sub(gm_swk, sk8_s0, 0, WK8_SK, Q_DIM))
                tla.set_flag(f_a0)
                tla.copy(w8_l1a1, _sub(gm_hfp8, m8_0, k8_s1, m8_c, WK8_K_TILE), cache_policy=CP_DIS)
                tla.copy(w8_l1b1, _sub(gm_wk, k8_s1, 0, WK8_K_TILE, Q_DIM))
                tla.copy(w8_l1sb1, _sub(gm_swk, sk8_s1, 0, WK8_SK, Q_DIM))
                tla.set_flag(f_a1)

                tla.wait_flag(f_a0)
                tla.wait_flag(f_l0f0)
                tla.copy(w8_l0a0, _sub(w8_l1a0, 0, 0, m8_c, WK_K_IN), scale=_sub(w8_l1sa_pin, 0, off8_0, m8_c, WK_ISK))
                tla.copy(w8_l0b0, _sub(w8_l1b0, 0, 0, WK_K_IN, Q_DIM), scale=_sub(w8_l1sb0, 0, 0, WK_ISK, Q_DIM))
                tla.set_flag(f_l0r0)
                tla.wait_flag(f_l0f1)
                tla.copy(
                    w8_l0a1, _sub(w8_l1a0, 0, 128, m8_c, WK_K_IN), scale=_sub(w8_l1sa_pin, 0, off8_0 + 4, m8_c, WK_ISK)
                )
                tla.copy(w8_l0b1, _sub(w8_l1b0, 128, 0, WK_K_IN, Q_DIM), scale=_sub(w8_l1sb0, 4, 0, WK_ISK, Q_DIM))
                tla.set_flag(f_l0r1)
                tla.wait_flag(f_l0r0)
                tla.wait_flag(f_c0_free)
                tla.mmad_mx(acc_w8, w8_l0a0, w8_l0b0, init_c=True)
                tla.set_flag(f_l0f0)
                tla.wait_flag(f_l0f0)
                tla.copy(
                    w8_l0a0, _sub(w8_l1a0, 0, 256, m8_c, WK_K_IN), scale=_sub(w8_l1sa_pin, 0, off8_0 + 8, m8_c, WK_ISK)
                )
                tla.copy(w8_l0b0, _sub(w8_l1b0, 256, 0, WK_K_IN, Q_DIM), scale=_sub(w8_l1sb0, 8, 0, WK_ISK, Q_DIM))
                tla.set_flag(f_l0r0)
                tla.set_flag(f_l1_0)
                tla.wait_flag(f_l0r1)
                tla.mmad_mx(acc_w8, w8_l0a1, w8_l0b1, init_c=False)
                tla.set_flag(f_l0f1)

                if (wk8_t + 1 == wk_t1) and (n_steps > 0):
                    l1a0_p8 = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_QA0, dtype=FP8),
                        tla.make_layout_with_tag((s0_mc, K_TILE), FP8, tla.arch.zN),
                    )
                    l1sa_p8 = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_QSA, dtype=E8),
                        tla.make_layout_with_tag((s0_mc, R // MX_G), E8, tla.arch.zZMxScale),
                    )
                    tla.wait_flag(f_l1_0)
                    tla.copy(l1a0_p8, _sub(gm_qa, s0_ms, 0, s0_mc, K_TILE))
                    tla.copy(l1b0, _sub(gm_wq, 0, s0_ni * NT, K_TILE, NT))
                    tla.copy(l1sa_p8, _sub(gm_qsa, s0_ms, 0, s0_mc, R // MX_G))
                    tla.copy(l1sb0, _sub(gm_swq, 0, s0_ni * NT, R // MX_G, NT))
                    tla.set_flag(f_a0)
                    q0_prefetched = tla.Int32(1)
                    cur_sa_m = s0_ms
                    cur_sa_mc = s0_mc
                    cur_sb_ni = s0_ni

                tla.wait_flag(f_l0r0)
                tla.mmad_mx(acc_w8, w8_l0a0, w8_l0b0, init_c=False)
                tla.set_flag(f_l0f0)

                tla.wait_flag(f_a1)
                tla.wait_flag(f_l0f0)
                tla.copy(w8_l0a0, _sub(w8_l1a1, 0, 0, m8_c, WK_K_IN), scale=_sub(w8_l1sa_pin, 0, off8_1, m8_c, WK_ISK))
                tla.copy(w8_l0b0, _sub(w8_l1b1, 0, 0, WK_K_IN, Q_DIM), scale=_sub(w8_l1sb1, 0, 0, WK_ISK, Q_DIM))
                tla.set_flag(f_l0r0)
                tla.wait_flag(f_l0f1)
                tla.copy(
                    w8_l0a1, _sub(w8_l1a1, 0, 128, m8_c, WK_K_IN), scale=_sub(w8_l1sa_pin, 0, off8_1 + 4, m8_c, WK_ISK)
                )
                tla.copy(w8_l0b1, _sub(w8_l1b1, 128, 0, WK_K_IN, Q_DIM), scale=_sub(w8_l1sb1, 4, 0, WK_ISK, Q_DIM))
                tla.set_flag(f_l0r1)
                tla.wait_flag(f_l0r0)
                tla.mmad_mx(acc_w8, w8_l0a0, w8_l0b0, init_c=False)
                tla.set_flag(f_l0f0)
                tla.wait_flag(f_l0f0)
                tla.copy(
                    w8_l0a0, _sub(w8_l1a1, 0, 256, m8_c, WK_K_IN), scale=_sub(w8_l1sa_pin, 0, off8_1 + 8, m8_c, WK_ISK)
                )
                tla.copy(w8_l0b0, _sub(w8_l1b1, 256, 0, WK_K_IN, Q_DIM), scale=_sub(w8_l1sb1, 8, 0, WK_ISK, Q_DIM))
                tla.set_flag(f_l0r0)
                tla.set_flag(f_l1_1)
                tla.wait_flag(f_l0r1)
                tla.mmad_mx(acc_w8, w8_l0a1, w8_l0b1, init_c=False)
                tla.set_flag(f_l0f1)
                tla.wait_flag(f_l0r0)
                tla.mmad_mx(acc_w8, w8_l0a0, w8_l0b0, init_c=False, unit_flag=0b11)
                tla.set_flag(f_l0f0)

                if ws_zero_waited == 0:
                    tla.cross_core_wait_flag(ws_zero_cube, tla.pipes.FIX, aiv_id=0)
                    ws_zero_waited = tla.Int32(1)
                tla.copy(
                    gm_w8_c, acc_w8, tla.params.CopyL0C2DstParams(atomic_mode=tla.params.AtomicMode.ADD, unit_flag=0b11)
                )
                tla.set_flag(f_c0_free)
        else:
            for wk_t in tla.range(wk_t0, wk_t1):
                m_id = wk_t // wk_k_splits
                k_part = wk_t % wk_k_splits
                m0 = m_id * wk_mt
                mc = T - m0
                if mc > wk_mt:
                    mc = wk_mt
                k_base = k_part * wk_k_part
                wk_sa_tot = wk_k_part // MX_G

                wk_l1a0 = tla.make_tensor(
                    tla.recast_ptr(l1, dtype=FP8), tla.make_layout_with_tag((mc, WK_K_TILE), FP8, tla.arch.zN)
                )
                wk_l1b0 = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_WKB0, dtype=FP8),
                    tla.make_layout_with_tag((WK_K_TILE, Q_DIM), FP8, tla.arch.zN),
                )
                wk_l1sb0 = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_WKSB0, dtype=E8),
                    tla.make_layout_with_tag((WK_SK, Q_DIM), E8, tla.arch.nNMxScale),
                )
                wk_l1a1 = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_WKA1, dtype=FP8),
                    tla.make_layout_with_tag((mc, WK_K_TILE), FP8, tla.arch.zN),
                )
                wk_l1b1 = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_WKB1, dtype=FP8),
                    tla.make_layout_with_tag((WK_K_TILE, Q_DIM), FP8, tla.arch.zN),
                )
                wk_l1sb1 = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_WKSB1, dtype=E8),
                    tla.make_layout_with_tag((WK_SK, Q_DIM), E8, tla.arch.nNMxScale),
                )
                wk_l1sa_pin = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_WKHSC_PIN, dtype=E8),
                    tla.make_layout_with_tag((mc, wk_sa_tot), E8, tla.arch.zZMxScale),
                )
                wk_l0a0 = tla.make_tensor(
                    tla.recast_ptr(l0a, dtype=FP8), tla.make_layout_with_tag((mc, WK_K_IN), FP8, tla.arch.zN)
                )
                wk_l0a1 = tla.make_tensor(
                    tla.recast_ptr(l0a + 32768, dtype=FP8), tla.make_layout_with_tag((mc, WK_K_IN), FP8, tla.arch.zN)
                )
                wk_l0b0 = tla.make_tensor(
                    tla.recast_ptr(l0b, dtype=FP8), tla.make_layout_with_tag((WK_K_IN, Q_DIM), FP8, tla.arch.nZ)
                )
                wk_l0b1 = tla.make_tensor(
                    tla.recast_ptr(l0b + 32768, dtype=FP8), tla.make_layout_with_tag((WK_K_IN, Q_DIM), FP8, tla.arch.nZ)
                )
                gm_wk_c = _sub(gm_wsk, m0, 0, mc, Q_DIM)
                acc_wk = tla.make_tensor_like(l0c, gm_wk_c)

                k0_init = k_base + (m_id % wk_num_k) * WK_K_TILE
                sk0_init = k0_init // MX_G
                tla.wait_flag(f_l1_0)
                tla.wait_flag(f_l1_1)
                tla.set_flag(f_l1_1)
                tla.copy(wk_l1a0, _sub(gm_hfp8, m0, k0_init, mc, WK_K_TILE), cache_policy=CP_DIS)
                tla.copy(wk_l1b0, _sub(gm_wk, k0_init, 0, WK_K_TILE, Q_DIM))
                tla.copy(wk_l1sa_pin, _sub(gm_hsc, m0, k_base // MX_G, mc, wk_sa_tot))
                tla.copy(wk_l1sb0, _sub(gm_swk, sk0_init, 0, WK_SK, Q_DIM))
                tla.set_flag(f_a0)

                for wk_s in tla.range(0, wk_num_k):
                    k_cur_off = ((wk_s + m_id) % wk_num_k) * WK_SK
                    if wk_s + 1 < wk_num_k:
                        k_nxt = k_base + ((wk_s + 1 + m_id) % wk_num_k) * WK_K_TILE
                        sk_nxt = k_nxt // MX_G
                        if wk_s % 2 == 0:
                            tla.wait_flag(f_l1_1)
                            tla.copy(wk_l1a1, _sub(gm_hfp8, m0, k_nxt, mc, WK_K_TILE), cache_policy=CP_DIS)
                            tla.copy(wk_l1b1, _sub(gm_wk, k_nxt, 0, WK_K_TILE, Q_DIM))
                            tla.copy(wk_l1sb1, _sub(gm_swk, sk_nxt, 0, WK_SK, Q_DIM))
                            tla.set_flag(f_a1)
                        else:
                            tla.wait_flag(f_l1_0)
                            tla.copy(wk_l1a0, _sub(gm_hfp8, m0, k_nxt, mc, WK_K_TILE), cache_policy=CP_DIS)
                            tla.copy(wk_l1b0, _sub(gm_wk, k_nxt, 0, WK_K_TILE, Q_DIM))
                            tla.copy(wk_l1sb0, _sub(gm_swk, sk_nxt, 0, WK_SK, Q_DIM))
                            tla.set_flag(f_a0)
                    else:
                        if (wk_t + 1 == wk_t1) and (n_steps > 0) and (wk_s % 2 == 1):
                            l1a0_p = tla.make_tensor(
                                tla.recast_ptr(l1 + OFF_QA0, dtype=FP8),
                                tla.make_layout_with_tag((s0_mc, K_TILE), FP8, tla.arch.zN),
                            )
                            tla.wait_flag(f_l1_0)
                            tla.copy(l1a0_p, _sub(gm_qa, s0_ms, 0, s0_mc, K_TILE))
                            tla.copy(l1b0, _sub(gm_wq, 0, s0_ni * NT, K_TILE, NT))
                            q0_prefetched = tla.Int32(1)
                            cur_sa_m = s0_ms
                            cur_sa_mc = s0_mc
                            cur_sb_ni = s0_ni
                    if wk_s % 2 == 0:
                        tla.wait_flag(f_a0)
                        for wk_p0 in tla.range_constexpr(2):
                            o0 = wk_p0 * 256
                            o1 = o0 + 128
                            sg0 = wk_p0 * 8
                            sg1 = sg0 + 4
                            tla.wait_flag(f_l0f0)
                            tla.copy(
                                wk_l0a0,
                                _sub(wk_l1a0, 0, o0, mc, WK_K_IN),
                                scale=_sub(wk_l1sa_pin, 0, k_cur_off + sg0, mc, WK_ISK),
                            )
                            tla.copy(
                                wk_l0b0,
                                _sub(wk_l1b0, o0, 0, WK_K_IN, Q_DIM),
                                scale=_sub(wk_l1sb0, sg0, 0, WK_ISK, Q_DIM),
                            )
                            tla.set_flag(f_l0r0)
                            tla.wait_flag(f_l0f1)
                            tla.copy(
                                wk_l0a1,
                                _sub(wk_l1a0, 0, o1, mc, WK_K_IN),
                                scale=_sub(wk_l1sa_pin, 0, k_cur_off + sg1, mc, WK_ISK),
                            )
                            tla.copy(
                                wk_l0b1,
                                _sub(wk_l1b0, o1, 0, WK_K_IN, Q_DIM),
                                scale=_sub(wk_l1sb0, sg1, 0, WK_ISK, Q_DIM),
                            )
                            tla.set_flag(f_l0r1)
                            if tla.const_expr(wk_p0 == 1):
                                tla.set_flag(f_l1_0)
                                if (wk_s + 1 == wk_num_k) and (wk_t + 1 == wk_t1) and (n_steps > 0):
                                    l1a0_po = tla.make_tensor(
                                        tla.recast_ptr(l1 + OFF_QA0, dtype=FP8),
                                        tla.make_layout_with_tag((s0_mc, K_TILE), FP8, tla.arch.zN),
                                    )
                                    l1sa_po = tla.make_tensor(
                                        tla.recast_ptr(l1 + OFF_QSA, dtype=E8),
                                        tla.make_layout_with_tag((s0_mc, R // MX_G), E8, tla.arch.zZMxScale),
                                    )
                                    tla.wait_flag(f_l1_0)
                                    tla.copy(l1a0_po, _sub(gm_qa, s0_ms, 0, s0_mc, K_TILE))
                                    tla.copy(l1b0, _sub(gm_wq, 0, s0_ni * NT, K_TILE, NT))
                                    tla.copy(l1sa_po, _sub(gm_qsa, s0_ms, 0, s0_mc, R // MX_G))
                                    tla.copy(l1sb0, _sub(gm_swq, 0, s0_ni * NT, R // MX_G, NT))
                                    tla.set_flag(f_a0)
                                    q0_prefetched = tla.Int32(1)
                                    cur_sa_m = s0_ms
                                    cur_sa_mc = s0_mc
                                    cur_sb_ni = s0_ni
                            tla.wait_flag(f_l0r0)
                            if tla.const_expr(wk_p0 == 0):
                                if wk_s == 0:
                                    tla.wait_flag(f_c0_free)
                                    tla.mmad_mx(acc_wk, wk_l0a0, wk_l0b0, init_c=True)
                                else:
                                    tla.mmad_mx(acc_wk, wk_l0a0, wk_l0b0, init_c=False)
                            else:
                                tla.mmad_mx(acc_wk, wk_l0a0, wk_l0b0, init_c=False)
                            tla.set_flag(f_l0f0)
                            tla.wait_flag(f_l0r1)
                            if tla.const_expr(wk_p0 == 1):
                                if wk_s + 1 == wk_num_k:
                                    tla.mmad_mx(acc_wk, wk_l0a1, wk_l0b1, init_c=False, unit_flag=0b11)
                                else:
                                    tla.mmad_mx(acc_wk, wk_l0a1, wk_l0b1, init_c=False)
                            else:
                                tla.mmad_mx(acc_wk, wk_l0a1, wk_l0b1, init_c=False)
                            tla.set_flag(f_l0f1)
                    else:
                        tla.wait_flag(f_a1)
                        for wk_p1 in tla.range_constexpr(2):
                            o0b = wk_p1 * 256
                            o1b = o0b + 128
                            sg0b = wk_p1 * 8
                            sg1b = sg0b + 4
                            tla.wait_flag(f_l0f0)
                            tla.copy(
                                wk_l0a0,
                                _sub(wk_l1a1, 0, o0b, mc, WK_K_IN),
                                scale=_sub(wk_l1sa_pin, 0, k_cur_off + sg0b, mc, WK_ISK),
                            )
                            tla.copy(
                                wk_l0b0,
                                _sub(wk_l1b1, o0b, 0, WK_K_IN, Q_DIM),
                                scale=_sub(wk_l1sb1, sg0b, 0, WK_ISK, Q_DIM),
                            )
                            tla.set_flag(f_l0r0)
                            tla.wait_flag(f_l0f1)
                            tla.copy(
                                wk_l0a1,
                                _sub(wk_l1a1, 0, o1b, mc, WK_K_IN),
                                scale=_sub(wk_l1sa_pin, 0, k_cur_off + sg1b, mc, WK_ISK),
                            )
                            tla.copy(
                                wk_l0b1,
                                _sub(wk_l1b1, o1b, 0, WK_K_IN, Q_DIM),
                                scale=_sub(wk_l1sb1, sg1b, 0, WK_ISK, Q_DIM),
                            )
                            tla.set_flag(f_l0r1)
                            if tla.const_expr(wk_p1 == 1):
                                tla.set_flag(f_l1_1)
                                if q0_prefetched == 1:
                                    l1sa_p = tla.make_tensor(
                                        tla.recast_ptr(l1 + OFF_QSA, dtype=E8),
                                        tla.make_layout_with_tag((s0_mc, R // MX_G), E8, tla.arch.zZMxScale),
                                    )
                                    tla.wait_flag(f_l1_1)
                                    tla.set_flag(f_l1_1)
                                    tla.copy(l1sa_p, _sub(gm_qsa, s0_ms, 0, s0_mc, R // MX_G))
                                    tla.copy(l1sb0, _sub(gm_swq, 0, s0_ni * NT, R // MX_G, NT))
                                    tla.set_flag(f_a0)
                            tla.wait_flag(f_l0r0)
                            tla.mmad_mx(acc_wk, wk_l0a0, wk_l0b0, init_c=False)
                            tla.set_flag(f_l0f0)
                            tla.wait_flag(f_l0r1)
                            if tla.const_expr(wk_p1 == 1):
                                if wk_s + 1 == wk_num_k:
                                    tla.mmad_mx(acc_wk, wk_l0a1, wk_l0b1, init_c=False, unit_flag=0b11)
                                else:
                                    tla.mmad_mx(acc_wk, wk_l0a1, wk_l0b1, init_c=False)
                            else:
                                tla.mmad_mx(acc_wk, wk_l0a1, wk_l0b1, init_c=False)
                            tla.set_flag(f_l0f1)

                if wk_k_splits == 1:
                    tla.copy(gm_wk_c, acc_wk, tla.params.CopyL0C2DstParams(unit_flag=0b11))
                else:
                    if ws_zero_waited == 0:
                        tla.cross_core_wait_flag(ws_zero_cube, tla.pipes.FIX, aiv_id=0)
                        ws_zero_waited = tla.Int32(1)
                    tla.copy(
                        gm_wk_c,
                        acc_wk,
                        tla.params.CopyL0C2DstParams(atomic_mode=tla.params.AtomicMode.ADD, unit_flag=0b11),
                    )
                tla.set_flag(f_c0_free)

        if wk_k_splits > 1 and ws_zero_waited == 0:
            tla.cross_core_wait_flag(ws_zero_cube, tla.pipes.FIX, aiv_id=0)

        if wk_local_only == 1:
            tla.cross_core_set_flag(wk_vec, tla.pipes.FIX)
        else:
            tla.cross_core_set_flag(wk_done, tla.pipes.FIX)
            tla.cross_core_wait_flag(wk_done, tla.pipes.FIX)
            tla.cross_core_set_flag(wk_vec, tla.pipes.FIX)

        if n_steps == 0:
            tla.copy(l1_had_b, _row(hadamard.ptr, 128, 128, 128))
            tla.set_flag(f_had_b)
        tla.cross_core_set_flag(ub2l1_rdy, tla.pipes.MTE1, aiv_id=0)
        tla.cross_core_set_flag(ub2l1_rdy, tla.pipes.MTE1, aiv_id=1)

        if n_steps > 0 and q0_prefetched == 0:
            tla.wait_flag(f_l1_0)
            tla.wait_flag(f_l1_1)
            tla.set_flag(f_l1_1)
            l1a0_i = tla.make_tensor(
                tla.recast_ptr(l1 + OFF_QA0, dtype=FP8), tla.make_layout_with_tag((s0_mc, K_TILE), FP8, tla.arch.zN)
            )
            l1sa_i = tla.make_tensor(
                tla.recast_ptr(l1 + OFF_QSA, dtype=E8),
                tla.make_layout_with_tag((s0_mc, R // MX_G), E8, tla.arch.zZMxScale),
            )
            tla.copy(l1a0_i, _sub(gm_qa, s0_ms, 0, s0_mc, K_TILE))
            tla.copy(l1b0, _sub(gm_wq, 0, s0_ni * NT, K_TILE, NT))
            tla.copy(l1sa_i, _sub(gm_qsa, s0_ms, 0, s0_mc, R // MX_G))
            tla.copy(l1sb0, _sub(gm_swq, 0, s0_ni * NT, R // MX_G, NT))
            tla.set_flag(f_a0)
            cur_sa_m = s0_ms
            cur_sa_mc = s0_mc
            cur_sb_ni = s0_ni

        prev_mc = tla.Int32(0)
        had_flag_pending = tla.Int32(1) if n_steps == 0 else tla.Int32(0)
        sb_slot = tla.Int32(0)

        for s_idx in tla.range(0, n_steps):
            ni = tla.Int32(0)
            m_start = tla.Int32(0)
            m_cnt = tla.Int32(0)
            if split_last == 0 or s_idx < n_qt - 1:
                qt = qt0 + s_idx
                mi = qt // num_n_q
                ni = ((qt % num_n_q) + mi) % num_n_q
                m_start = mi * q_mt
                m_cnt = T - m_start
                if m_cnt > q_mt:
                    m_cnt = q_mt
            else:
                qt = qt1 - 1
                mi = qt // num_n_q
                ni = ((qt % num_n_q) + mi) % num_n_q
                if s_idx == n_qt - 1:
                    m_start = mi * q_mt
                    m_cnt = tla.Int32(128)
                else:
                    m_start = mi * q_mt + 128
                    m_cnt = last_m_cnt - 128
            n_start = ni * NT
            m_cube = ((m_cnt + 15) // 16) * 16
            sa_byte_off = (m_start - cur_sa_m) * (R // MX_G)

            has_next = tla.Int32(1) if (s_idx + 1 < n_steps) else tla.Int32(0)
            mn_s = tla.Int32(0)
            nn_i = tla.Int32(0)
            mn_c = tla.Int32(0)
            if has_next == 1:
                ns = s_idx + 1
                if split_last == 0 or ns < n_qt - 1:
                    qtn = qt0 + ns
                    min_ = qtn // num_n_q
                    nn_i = ((qtn % num_n_q) + min_) % num_n_q
                    mn_s = min_ * q_mt
                    mn_c = T - mn_s
                    if mn_c > q_mt:
                        mn_c = q_mt
                else:
                    qtn = qt1 - 1
                    min_ = qtn // num_n_q
                    nn_i = ((qtn % num_n_q) + min_) % num_n_q
                    if ns == n_qt - 1:
                        mn_s = min_ * q_mt
                        mn_c = tla.Int32(128)
                    else:
                        mn_s = min_ * q_mt + 128
                        mn_c = last_m_cnt - 128

            l1a0 = tla.make_tensor(
                tla.recast_ptr(l1 + OFF_QA0, dtype=FP8), tla.make_layout_with_tag((m_cnt, K_TILE), FP8, tla.arch.zN)
            )
            l1a1 = tla.make_tensor(
                tla.recast_ptr(l1 + OFF_QA1, dtype=FP8), tla.make_layout_with_tag((m_cnt, K_TILE), FP8, tla.arch.zN)
            )
            l1sa = tla.make_tensor(
                tla.recast_ptr(l1 + OFF_QSA + sa_byte_off, dtype=E8),
                tla.make_layout_with_tag((m_cnt, R // MX_G), E8, tla.arch.zZMxScale),
            )
            t_l0a0 = tla.make_tensor(
                tla.recast_ptr(l0a, dtype=FP8), tla.make_layout_with_tag((m_cnt, INNER_K), FP8, tla.arch.zN)
            )
            t_l0a1 = tla.make_tensor(
                tla.recast_ptr(l0a + 32768, dtype=FP8), tla.make_layout_with_tag((m_cnt, INNER_K), FP8, tla.arch.zN)
            )
            acc_q = tla.make_tensor(l0c, tla.make_layout_with_tag((m_cube, NT), F32, tla.arch.L0Clayout))

            wi_t = s_idx // wp_spt
            wi_ks = s_idx % wp_spt
            wi_m0 = kt0 + wi_t * wp_tile_m
            wi_mc = k_tot - wi_t * wp_tile_m
            if wi_mc > wp_tile_m:
                wi_mc = wp_tile_m

            for kk in tla.range_constexpr(8):
                nxt = kk + 1
                s0 = kk * SK
                if tla.const_expr(kk % 2 == 0):
                    if tla.const_expr(kk == 2):
                        if s_idx == 0:
                            tla.copy(l1_had_b, _row(hadamard.ptr, 128, 128, 128))
                            tla.set_flag(f_had_b)
                            had_flag_pending = tla.Int32(1)
                    if tla.const_expr(nxt < 8):
                        tla.wait_flag(f_l1_1)
                        tla.copy(l1a1, _sub(gm_qa, m_start, nxt * K_TILE, m_cnt, K_TILE))
                        tla.copy(l1b1, _sub(gm_wq, nxt * K_TILE, n_start, K_TILE, NT))
                        tla.set_flag(f_a1)
                    tla.wait_flag(f_a0)
                    tla.wait_flag(f_l0f0)
                    tla.copy(t_l0a0, _sub(l1a0, 0, 0, m_cnt, INNER_K), scale=_sub(l1sa, 0, s0, m_cnt, ISK))
                    if sb_slot == 0:
                        tla.copy(t_l0b0, _sub(l1b0, 0, 0, INNER_K, NT), scale=_sub(l1sb0, s0, 0, ISK, NT))
                    else:
                        tla.copy(t_l0b0, _sub(l1b0, 0, 0, INNER_K, NT), scale=_sub(l1sb1, s0, 0, ISK, NT))
                    tla.set_flag(f_l0r0)
                    tla.wait_flag(f_l0f1)
                    tla.copy(t_l0a1, _sub(l1a0, 0, INNER_K, m_cnt, INNER_K), scale=_sub(l1sa, 0, s0 + ISK, m_cnt, ISK))
                    if sb_slot == 0:
                        tla.copy(t_l0b1, _sub(l1b0, INNER_K, 0, INNER_K, NT), scale=_sub(l1sb0, s0 + ISK, 0, ISK, NT))
                    else:
                        tla.copy(t_l0b1, _sub(l1b0, INNER_K, 0, INNER_K, NT), scale=_sub(l1sb1, s0 + ISK, 0, ISK, NT))
                    tla.set_flag(f_l0r1)
                    tla.set_flag(f_l1_0)
                    if tla.const_expr(kk == 6):
                        if has_next == 1:
                            l1a0_n = tla.make_tensor(
                                tla.recast_ptr(l1 + OFF_QA0, dtype=FP8),
                                tla.make_layout_with_tag((mn_c, K_TILE), FP8, tla.arch.zN),
                            )
                            tla.wait_flag(f_l1_0)
                            tla.copy(l1a0_n, _sub(gm_qa, mn_s, 0, mn_c, K_TILE))
                            tla.copy(l1b0, _sub(gm_wq, 0, nn_i * NT, K_TILE, NT))
                            if nn_i != cur_sb_ni:
                                if sb_slot == 0:
                                    tla.copy(l1sb1, _sub(gm_swq, 0, nn_i * NT, R // MX_G, NT))
                                else:
                                    tla.copy(l1sb0, _sub(gm_swq, 0, nn_i * NT, R // MX_G, NT))
                        else:
                            if rem_has_partial == 1:
                                tla.wait_flag(f_l1_0)
                                if wp_mode == 0:
                                    p_a0 = tla.make_tensor(
                                        tla.recast_ptr(l1, dtype=BF16),
                                        tla.make_layout_with_tag((part_mc, 512), BF16, tla.arch.zN),
                                    )
                                    p_b0 = tla.make_tensor(
                                        tla.recast_ptr(l1 + 64 * 1024, dtype=BF16),
                                        tla.make_layout_with_tag((512, WP_N), BF16, tla.arch.zN),
                                    )
                                    tla.copy(p_a0, _sub(gm_h, part_m0, rem_k0_tot, part_mc, 512), cache_policy=CP_DIS)
                                    tla.copy(p_b0, _sub(gm_wp, rem_k0_tot, 0, 512, WP_N))
                                else:
                                    if wp_mode == 1:
                                        p_a0 = tla.make_tensor(
                                            tla.recast_ptr(l1, dtype=BF16),
                                            tla.make_layout_with_tag((part_mc, 256), BF16, tla.arch.zN),
                                        )
                                        p_b0 = tla.make_tensor(
                                            tla.recast_ptr(l1 + 64 * 1024, dtype=BF16),
                                            tla.make_layout_with_tag((256, WP_N), BF16, tla.arch.zN),
                                        )
                                        tla.copy(
                                            p_a0, _sub(gm_h, part_m0, rem_k0_tot, part_mc, 256), cache_policy=CP_DIS
                                        )
                                        tla.copy(p_b0, _sub(gm_wp, rem_k0_tot, 0, 256, WP_N))
                                    else:
                                        p_a0 = tla.make_tensor(
                                            tla.recast_ptr(l1, dtype=BF16),
                                            tla.make_layout_with_tag((part_mc, 256), BF16, tla.arch.zN),
                                        )
                                        p_b0 = tla.make_tensor(
                                            tla.recast_ptr(l1 + OFF_WPB_S3_0, dtype=BF16),
                                            tla.make_layout_with_tag((256, WP_N), BF16, tla.arch.zN),
                                        )
                                        tla.copy(
                                            p_a0, _sub(gm_h, part_m0, rem_k0_tot, part_mc, 256), cache_policy=CP_DIS
                                        )
                                        tla.copy(p_b0, _sub(gm_wp, rem_k0_tot, 0, 256, WP_N))
                                tla.set_flag(f_a0)
                    tla.wait_flag(f_l0r0)
                    if tla.const_expr(kk == 0):
                        tla.wait_flag(f_c0_free)
                        tla.wait_flag(f_c1_free)
                    tla.mmad_mx(acc_q, t_l0a0, t_l0b0, init_c=(kk == 0))
                    tla.set_flag(f_l0f0)
                    tla.wait_flag(f_l0r1)
                    tla.mmad_mx(acc_q, t_l0a1, t_l0b1, init_c=False)
                    tla.set_flag(f_l0f1)
                else:
                    if tla.const_expr(nxt < 8):
                        tla.wait_flag(f_l1_0)
                        tla.copy(l1a0, _sub(gm_qa, m_start, nxt * K_TILE, m_cnt, K_TILE))
                        tla.copy(l1b0, _sub(gm_wq, nxt * K_TILE, n_start, K_TILE, NT))
                        tla.set_flag(f_a0)
                    tla.wait_flag(f_a1)
                    tla.wait_flag(f_l0f0)
                    tla.copy(t_l0a0, _sub(l1a1, 0, 0, m_cnt, INNER_K), scale=_sub(l1sa, 0, s0, m_cnt, ISK))
                    if sb_slot == 0:
                        tla.copy(t_l0b0, _sub(l1b1, 0, 0, INNER_K, NT), scale=_sub(l1sb0, s0, 0, ISK, NT))
                    else:
                        tla.copy(t_l0b0, _sub(l1b1, 0, 0, INNER_K, NT), scale=_sub(l1sb1, s0, 0, ISK, NT))
                    tla.set_flag(f_l0r0)
                    tla.wait_flag(f_l0f1)
                    tla.copy(t_l0a1, _sub(l1a1, 0, INNER_K, m_cnt, INNER_K), scale=_sub(l1sa, 0, s0 + ISK, m_cnt, ISK))
                    if sb_slot == 0:
                        tla.copy(t_l0b1, _sub(l1b1, INNER_K, 0, INNER_K, NT), scale=_sub(l1sb0, s0 + ISK, 0, ISK, NT))
                    else:
                        tla.copy(t_l0b1, _sub(l1b1, INNER_K, 0, INNER_K, NT), scale=_sub(l1sb1, s0 + ISK, 0, ISK, NT))
                    tla.set_flag(f_l0r1)
                    tla.set_flag(f_l1_1)
                    if tla.const_expr(kk == 7):
                        if has_next == 1:
                            sa_hit = tla.Int32(0)
                            if (
                                cur_sa_mc == q_mt
                                and mn_s >= cur_sa_m
                                and (mn_s + mn_c) <= (cur_sa_m + cur_sa_mc)
                                and ((mn_s - cur_sa_m) % 128) == 0
                            ):
                                sa_hit = tla.Int32(1)
                            if sa_hit == 0:
                                tla.set_flag(f_saf)
                                tla.wait_flag(f_saf)
                                l1sa_n = tla.make_tensor(
                                    tla.recast_ptr(l1 + OFF_QSA, dtype=E8),
                                    tla.make_layout_with_tag((mn_c, R // MX_G), E8, tla.arch.zZMxScale),
                                )
                                tla.copy(l1sa_n, _sub(gm_qsa, mn_s, 0, mn_c, R // MX_G))
                                cur_sa_m = mn_s
                                cur_sa_mc = mn_c
                            if nn_i != cur_sb_ni:
                                sb_slot = 1 - sb_slot
                                cur_sb_ni = nn_i
                            tla.set_flag(f_a0)
                        if s_idx < wp_int_cnt:
                            tla.wait_flag(f_l1_1)
                            if wp_mode == 0:
                                kw0_p = wi_ks * 512
                                wa = tla.make_tensor(
                                    tla.recast_ptr(l1 + 128 * 1024, dtype=BF16),
                                    tla.make_layout_with_tag((wi_mc, 512), BF16, tla.arch.zN),
                                )
                                wb0 = tla.make_tensor(
                                    tla.recast_ptr(l1 + 192 * 1024, dtype=BF16),
                                    tla.make_layout_with_tag((512, WP_N), BF16, tla.arch.zN),
                                )
                                tla.copy(wa, _sub(gm_h, wi_m0, kw0_p, wi_mc, 512), cache_policy=CP_DIS)
                                tla.copy(wb0, _sub(gm_wp, kw0_p, 0, 512, WP_N))
                            else:
                                if wp_mode == 1:
                                    kw1_p = wi_ks * 512
                                    wa = tla.make_tensor(
                                        tla.recast_ptr(l1 + 128 * 1024, dtype=BF16),
                                        tla.make_layout_with_tag((wi_mc, 512), BF16, tla.arch.zN),
                                    )
                                    wb = tla.make_tensor(
                                        tla.recast_ptr(l1 + OFF_WPB_DED, dtype=BF16),
                                        tla.make_layout_with_tag((512, WP_N), BF16, tla.arch.zN),
                                    )
                                    tla.copy(wa, _sub(gm_h, wi_m0, kw1_p, wi_mc, 512), cache_policy=CP_DIS)
                                    tla.copy(wb, _sub(gm_wp, kw1_p, 0, 512, WP_N))
                                else:
                                    kw2_p = wi_ks * 256
                                    wa = tla.make_tensor(
                                        tla.recast_ptr(l1 + 128 * 1024, dtype=BF16),
                                        tla.make_layout_with_tag((wi_mc, 256), BF16, tla.arch.zN),
                                    )
                                    wb = tla.make_tensor(
                                        tla.recast_ptr(l1 + OFF_WPB_DED, dtype=BF16),
                                        tla.make_layout_with_tag((256, WP_N), BF16, tla.arch.zN),
                                    )
                                    tla.copy(wa, _sub(gm_h, wi_m0, kw2_p, wi_mc, 256), cache_policy=CP_DIS)
                                    tla.copy(wb, _sub(gm_wp, kw2_p, 0, 256, WP_N))
                            tla.set_flag(f_wp0)
                    tla.wait_flag(f_l0r0)
                    tla.mmad_mx(acc_q, t_l0a0, t_l0b0, init_c=False)
                    tla.set_flag(f_l0f0)
                    tla.wait_flag(f_l0r1)
                    if tla.const_expr(kk == 7):
                        tla.mmad_mx(acc_q, t_l0a1, t_l0b1, init_c=False, unit_flag=0b11)
                    else:
                        tla.mmad_mx(acc_q, t_l0a1, t_l0b1, init_c=False)
                    tla.set_flag(f_l0f1)

            acc_q_h0 = tla.make_tensor(l0c, tla.make_layout_with_tag((m_cube, 128), F32, tla.arch.L0Clayout))
            acc_q_h1 = tla.make_tensor(
                l0c + m_cube * 128, tla.make_layout_with_tag((m_cube, 128), F32, tla.arch.L0Clayout)
            )
            ub_qp_t = _row(tla.recast_ptr(ub + UB_QP, dtype=BF16), m_cube, 128, 128)
            tla.cross_core_wait_flag(qproj_rdy, tla.pipes.FIX, aiv_id=0)
            tla.copy(
                ub_qp_t,
                acc_q_h0,
                tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0, unit_flag=0b11),
            )
            tla.set_flag(f_c0_free)
            tla.cross_core_set_flag(qproj_done, tla.pipes.FIX, aiv_id=0)
            tla.cross_core_wait_flag(qproj_rdy, tla.pipes.FIX, aiv_id=1)
            tla.copy(
                ub_qp_t,
                acc_q_h1,
                tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1, unit_flag=0b11),
            )
            tla.set_flag(f_c1_free)
            tla.cross_core_set_flag(qproj_done, tla.pipes.FIX, aiv_id=1)

            # Q_Had / K_Had FIRST (hides wp_int HBM load prefetched at kk=7!)
            if s_idx == 0:
                if k_ovl == 1:
                    if had_flag_pending == 1:
                        tla.wait_flag(f_had_b)
                        had_flag_pending = tla.Int32(0)
                    ko_mc0 = ((k_ovl_c0 + 15) // 16) * 16
                    ko_l0a0 = tla.make_tensor(
                        tla.recast_ptr(l0a, dtype=BF16), tla.make_layout_with_tag((ko_mc0, 128), BF16, tla.arch.zN)
                    )
                    ko_acc0 = tla.make_tensor(l0c, tla.make_layout_with_tag((ko_mc0, 128), F32, tla.arch.L0Clayout))
                    ko_ub0 = _row(tla.recast_ptr(ub + UB_QH, dtype=BF16), ko_mc0, 128, 128)
                    ko_l1_0 = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_QR0, dtype=BF16),
                        tla.make_layout_with_tag((ko_mc0, 128), BF16, tla.arch.zN),
                    )
                    tla.wait_flag(f_l0f0)
                    tla.wait_flag(f_l0f1)
                    tla.cross_core_wait_flag(ub2l1_done, tla.pipes.MTE1, aiv_id=0)
                    tla.copy(ko_l0a0, ko_l1_0)
                    tla.copy(h_l0b1, l1_had_b)
                    tla.cross_core_set_flag(ub2l1_rdy, tla.pipes.MTE1, aiv_id=0)
                    tla.set_flag(f_l0r0)
                    tla.wait_flag(f_l0r0)
                    tla.wait_flag(f_c0_free)
                    tla.mmad(ko_acc0, ko_l0a0, h_l0b1, init_c=True, unit_flag=0b11)
                    tla.set_flag(f_l0f0)
                    if k_ovl_c1 > 0:
                        ko_mc1 = ((k_ovl_c1 + 15) // 16) * 16
                        ko_l0a1 = tla.make_tensor(
                            tla.recast_ptr(l0a + 32768, dtype=BF16),
                            tla.make_layout_with_tag((ko_mc1, 128), BF16, tla.arch.zN),
                        )
                        ko_acc1 = tla.make_tensor(
                            l0c + 32768, tla.make_layout_with_tag((ko_mc1, 128), F32, tla.arch.L0Clayout)
                        )
                        ko_ub1 = _row(tla.recast_ptr(ub + UB_QH, dtype=BF16), ko_mc1, 128, 128)
                        ko_l1_1 = tla.make_tensor(
                            tla.recast_ptr(l1 + OFF_QR1, dtype=BF16),
                            tla.make_layout_with_tag((ko_mc1, 128), BF16, tla.arch.zN),
                        )
                        tla.cross_core_wait_flag(ub2l1_done, tla.pipes.MTE1, aiv_id=1)
                        tla.copy(ko_l0a1, ko_l1_1)
                        tla.cross_core_set_flag(ub2l1_rdy, tla.pipes.MTE1, aiv_id=1)
                        tla.set_flag(f_l0r1)
                        tla.cross_core_wait_flag(qhad_rdy, tla.pipes.FIX, aiv_id=0)
                        tla.copy(
                            ko_ub0,
                            ko_acc0,
                            tla.params.CopyL0C2DstParams(
                                l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0, unit_flag=0b11
                            ),
                        )
                        tla.set_flag(f_c0_free)
                        tla.cross_core_set_flag(qhad_done, tla.pipes.FIX, aiv_id=0)
                        tla.wait_flag(f_l0r1)
                        tla.wait_flag(f_c1_free)
                        tla.mmad(ko_acc1, ko_l0a1, h_l0b1, init_c=True, unit_flag=0b11)
                        tla.set_flag(f_l0f1)
                        tla.cross_core_wait_flag(qhad_rdy, tla.pipes.FIX, aiv_id=1)
                        tla.copy(
                            ko_ub1,
                            ko_acc1,
                            tla.params.CopyL0C2DstParams(
                                l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1, unit_flag=0b11
                            ),
                        )
                        tla.set_flag(f_c1_free)
                        tla.cross_core_set_flag(qhad_done, tla.pipes.FIX, aiv_id=1)
                    else:
                        tla.set_flag(f_l0f1)
                        tla.cross_core_wait_flag(qhad_rdy, tla.pipes.FIX, aiv_id=0)
                        tla.copy(
                            ko_ub0,
                            ko_acc0,
                            tla.params.CopyL0C2DstParams(
                                l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0, unit_flag=0b11
                            ),
                        )
                        tla.set_flag(f_c0_free)
                        tla.cross_core_set_flag(qhad_done, tla.pipes.FIX, aiv_id=0)
            else:
                if had_flag_pending == 1:
                    tla.wait_flag(f_had_b)
                    had_flag_pending = tla.Int32(0)
                p_mc = ((prev_mc + 15) // 16) * 16
                if p_mc <= 128:
                    l1_qr0 = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_QR0, dtype=BF16),
                        tla.make_layout_with_tag((p_mc, 128), BF16, tla.arch.zN),
                    )
                    l1_qr1 = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_QR1, dtype=BF16),
                        tla.make_layout_with_tag((p_mc, 128), BF16, tla.arch.zN),
                    )
                    h_l0a0 = tla.make_tensor(
                        tla.recast_ptr(l0a, dtype=BF16), tla.make_layout_with_tag((p_mc, 128), BF16, tla.arch.zN)
                    )
                    h_l0a1 = tla.make_tensor(
                        tla.recast_ptr(l0a + 32768, dtype=BF16),
                        tla.make_layout_with_tag((p_mc, 128), BF16, tla.arch.zN),
                    )
                    acc_h0 = tla.make_tensor(l0c, tla.make_layout_with_tag((p_mc, 128), F32, tla.arch.L0Clayout))
                    acc_h1 = tla.make_tensor(
                        l0c + p_mc * 128, tla.make_layout_with_tag((p_mc, 128), F32, tla.arch.L0Clayout)
                    )
                    ub_qh_t = _row(tla.recast_ptr(ub + UB_QH, dtype=BF16), p_mc, 128, 128)
                    tla.wait_flag(f_l0f0)
                    tla.wait_flag(f_l0f1)
                    tla.cross_core_wait_flag(ub2l1_done, tla.pipes.MTE1, aiv_id=0)
                    tla.copy(h_l0a0, l1_qr0)
                    tla.copy(h_l0b1, l1_had_b)
                    tla.cross_core_set_flag(ub2l1_rdy, tla.pipes.MTE1, aiv_id=0)
                    tla.set_flag(f_l0r0)
                    tla.wait_flag(f_l0r0)
                    tla.wait_flag(f_c0_free)
                    tla.mmad(acc_h0, h_l0a0, h_l0b1, init_c=True, unit_flag=0b11)
                    tla.set_flag(f_l0f0)
                    tla.cross_core_wait_flag(ub2l1_done, tla.pipes.MTE1, aiv_id=1)
                    tla.copy(h_l0a1, l1_qr1)
                    tla.cross_core_set_flag(ub2l1_rdy, tla.pipes.MTE1, aiv_id=1)
                    tla.set_flag(f_l0r1)
                    tla.cross_core_wait_flag(qhad_rdy, tla.pipes.FIX, aiv_id=0)
                    tla.copy(
                        ub_qh_t,
                        acc_h0,
                        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0, unit_flag=0b11),
                    )
                    tla.set_flag(f_c0_free)
                    tla.cross_core_set_flag(qhad_done, tla.pipes.FIX, aiv_id=0)
                    tla.wait_flag(f_l0r1)
                    tla.wait_flag(f_c1_free)
                    tla.mmad(acc_h1, h_l0a1, h_l0b1, init_c=True, unit_flag=0b11)
                    tla.set_flag(f_l0f1)
                    tla.cross_core_wait_flag(qhad_rdy, tla.pipes.FIX, aiv_id=1)
                    tla.copy(
                        ub_qh_t,
                        acc_h1,
                        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1, unit_flag=0b11),
                    )
                    tla.set_flag(f_c1_free)
                    tla.cross_core_set_flag(qhad_done, tla.pipes.FIX, aiv_id=1)
                else:
                    p_bot = p_mc - 128
                    l1_qr0 = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_QR0, dtype=BF16),
                        tla.make_layout_with_tag((p_mc, 128), BF16, tla.arch.zN),
                    )
                    l1_qr1 = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_QR1, dtype=BF16),
                        tla.make_layout_with_tag((p_mc, 128), BF16, tla.arch.zN),
                    )
                    h_a0 = tla.make_tensor(
                        tla.recast_ptr(l0a, dtype=BF16), tla.make_layout_with_tag((128, 128), BF16, tla.arch.zN)
                    )
                    h_a1 = tla.make_tensor(
                        tla.recast_ptr(l0a + 32768, dtype=BF16),
                        tla.make_layout_with_tag((p_bot, 128), BF16, tla.arch.zN),
                    )
                    acc_h0_t = tla.make_tensor(l0c, tla.make_layout_with_tag((128, 128), F32, tla.arch.L0Clayout))
                    acc_h0_b = tla.make_tensor(
                        l0c + 128 * 128, tla.make_layout_with_tag((p_bot, 128), F32, tla.arch.L0Clayout)
                    )
                    acc_h1_t = tla.make_tensor(
                        l0c + p_mc * 128, tla.make_layout_with_tag((128, 128), F32, tla.arch.L0Clayout)
                    )
                    acc_h1_b = tla.make_tensor(
                        l0c + (p_mc + 128) * 128, tla.make_layout_with_tag((p_bot, 128), F32, tla.arch.L0Clayout)
                    )
                    ub_qh_t0 = _row(tla.recast_ptr(ub + UB_QH, dtype=BF16), 128, 128, 128)
                    ub_qh_b0 = _row(tla.recast_ptr(ub + UB_QH + 32768, dtype=BF16), p_bot, 128, 128)
                    tla.wait_flag(f_l0f0)
                    tla.wait_flag(f_l0f1)
                    tla.cross_core_wait_flag(ub2l1_done, tla.pipes.MTE1, aiv_id=0)
                    tla.copy(h_a0, _sub(l1_qr0, 0, 0, 128, 128))
                    tla.copy(h_l0b1, l1_had_b)
                    tla.set_flag(f_l0r0)
                    tla.copy(h_a1, _sub(l1_qr0, 128, 0, p_bot, 128))
                    tla.cross_core_set_flag(ub2l1_rdy, tla.pipes.MTE1, aiv_id=0)
                    tla.set_flag(f_l0r1)
                    tla.wait_flag(f_l0r0)
                    tla.wait_flag(f_c0_free)
                    tla.mmad(acc_h0_t, h_a0, h_l0b1, init_c=True, unit_flag=0b11)
                    tla.set_flag(f_l0f0)
                    tla.cross_core_wait_flag(qhad_rdy, tla.pipes.FIX, aiv_id=0)
                    tla.copy(
                        ub_qh_t0,
                        acc_h0_t,
                        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0, unit_flag=0b11),
                    )
                    tla.wait_flag(f_l0f0)
                    tla.cross_core_wait_flag(ub2l1_done, tla.pipes.MTE1, aiv_id=1)
                    tla.copy(h_a0, _sub(l1_qr1, 0, 0, 128, 128))
                    tla.set_flag(f_l0r0)
                    tla.wait_flag(f_l0r1)
                    tla.mmad(acc_h0_b, h_a1, h_l0b1, init_c=True, unit_flag=0b11)
                    tla.set_flag(f_l0f1)
                    tla.wait_flag(f_l0f1)
                    tla.copy(h_a1, _sub(l1_qr1, 128, 0, p_bot, 128))
                    tla.cross_core_set_flag(ub2l1_rdy, tla.pipes.MTE1, aiv_id=1)
                    tla.set_flag(f_l0r1)
                    tla.copy(
                        ub_qh_b0,
                        acc_h0_b,
                        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0, unit_flag=0b11),
                    )
                    tla.set_flag(f_c0_free)
                    tla.cross_core_set_flag(qhad_done, tla.pipes.FIX, aiv_id=0)
                    tla.wait_flag(f_l0r0)
                    tla.wait_flag(f_c1_free)
                    tla.mmad(acc_h1_t, h_a0, h_l0b1, init_c=True, unit_flag=0b11)
                    tla.set_flag(f_l0f0)
                    tla.cross_core_wait_flag(qhad_rdy, tla.pipes.FIX, aiv_id=1)
                    tla.copy(
                        ub_qh_t0,
                        acc_h1_t,
                        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1, unit_flag=0b11),
                    )
                    tla.wait_flag(f_l0r1)
                    tla.mmad(acc_h1_b, h_a1, h_l0b1, init_c=True, unit_flag=0b11)
                    tla.set_flag(f_l0f1)
                    tla.copy(
                        ub_qh_b0,
                        acc_h1_b,
                        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1, unit_flag=0b11),
                    )
                    tla.set_flag(f_c1_free)
                    tla.cross_core_set_flag(qhad_done, tla.pipes.FIX, aiv_id=1)

            # Execute prefetched wp_int(s)
            if s_idx < wp_int_cnt:
                wi_mc_c = ((wi_mc + 15) // 16) * 16
                tla.wait_flag(f_wp0)
                if wp_mode == 0:
                    wa = tla.make_tensor(
                        tla.recast_ptr(l1 + 128 * 1024, dtype=BF16),
                        tla.make_layout_with_tag((wi_mc, 512), BF16, tla.arch.zN),
                    )
                    wb0 = tla.make_tensor(
                        tla.recast_ptr(l1 + 192 * 1024, dtype=BF16),
                        tla.make_layout_with_tag((512, WP_N), BF16, tla.arch.zN),
                    )
                    wl0a0 = tla.make_tensor(
                        tla.recast_ptr(l0a, dtype=BF16), tla.make_layout_with_tag((wi_mc, 256), BF16, tla.arch.zN)
                    )
                    wl0a1 = tla.make_tensor(
                        tla.recast_ptr(l0a + 32768, dtype=BF16),
                        tla.make_layout_with_tag((wi_mc, 256), BF16, tla.arch.zN),
                    )
                    wl0b0 = tla.make_tensor(
                        tla.recast_ptr(l0b, dtype=BF16), tla.make_layout_with_tag((256, WP_N), BF16, tla.arch.nZ)
                    )
                    wl0b1 = tla.make_tensor(
                        tla.recast_ptr(l0b + 32768, dtype=BF16),
                        tla.make_layout_with_tag((256, WP_N), BF16, tla.arch.nZ),
                    )
                    gm_wpi_c = _sub(gm_wout, wi_m0, 0, wi_mc, WP_N)
                    acc_wpi_gm = tla.make_tensor_like(l0c, gm_wpi_c)
                    tla.wait_flag(f_l0f0)
                    tla.copy(wl0a0, _sub(wa, 0, 0, wi_mc, 256))
                    tla.copy(wl0b0, _sub(wb0, 0, 0, 256, WP_N))
                    tla.set_flag(f_l0r0)
                    tla.wait_flag(f_l0f1)
                    tla.copy(wl0a1, _sub(wa, 0, 256, wi_mc, 256))
                    tla.copy(wl0b1, _sub(wb0, 256, 0, 256, WP_N))
                    tla.set_flag(f_l0r1)
                    tla.set_flag(f_l1_1)
                    tla.wait_flag(f_l0r0)
                    tla.wait_flag(f_c0_free)
                    tla.mmad(acc_wpi_gm, wl0a0, wl0b0, init_c=True)
                    tla.set_flag(f_l0f0)
                    tla.wait_flag(f_l0r1)
                    tla.mmad(acc_wpi_gm, wl0a1, wl0b1, init_c=False, unit_flag=0b11)
                    tla.set_flag(f_l0f1)
                    if wi_ks == 0:
                        tla.copy(gm_wpi_c, acc_wpi_gm, tla.params.CopyL0C2DstParams(unit_flag=0b11))
                    else:
                        tla.copy(
                            gm_wpi_c,
                            acc_wpi_gm,
                            tla.params.CopyL0C2DstParams(atomic_mode=tla.params.AtomicMode.ADD, unit_flag=0b11),
                        )
                    tla.set_flag(f_c0_free)
                else:
                    acc_wpi = tla.make_tensor(l0c, tla.make_layout_with_tag((wi_mc_c, WP_N), F32, tla.arch.L0Clayout))
                    if wp_mode == 1:
                        wa = tla.make_tensor(
                            tla.recast_ptr(l1 + 128 * 1024, dtype=BF16),
                            tla.make_layout_with_tag((wi_mc, 512), BF16, tla.arch.zN),
                        )
                        wb = tla.make_tensor(
                            tla.recast_ptr(l1 + OFF_WPB_DED, dtype=BF16),
                            tla.make_layout_with_tag((512, WP_N), BF16, tla.arch.zN),
                        )
                        wl0a0 = tla.make_tensor(
                            tla.recast_ptr(l0a, dtype=BF16), tla.make_layout_with_tag((wi_mc_c, 128), BF16, tla.arch.zN)
                        )
                        wl0a1 = tla.make_tensor(
                            tla.recast_ptr(l0a + 32768, dtype=BF16),
                            tla.make_layout_with_tag((wi_mc_c, 128), BF16, tla.arch.zN),
                        )
                        wl0b0 = tla.make_tensor(
                            tla.recast_ptr(l0b, dtype=BF16), tla.make_layout_with_tag((128, WP_N), BF16, tla.arch.nZ)
                        )
                        wl0b1 = tla.make_tensor(
                            tla.recast_ptr(l0b + 32768, dtype=BF16),
                            tla.make_layout_with_tag((128, WP_N), BF16, tla.arch.nZ),
                        )
                        for wq in tla.range_constexpr(2):
                            wr0 = wq * 256
                            wr1 = wr0 + 128
                            tla.wait_flag(f_l0f0)
                            tla.copy(wl0a0, _sub(wa, 0, wr0, wi_mc, 128))
                            tla.copy(wl0b0, _sub(wb, wr0, 0, 128, WP_N))
                            tla.set_flag(f_l0r0)
                            tla.wait_flag(f_l0f1)
                            tla.copy(wl0a1, _sub(wa, 0, wr1, wi_mc, 128))
                            tla.copy(wl0b1, _sub(wb, wr1, 0, 128, WP_N))
                            tla.set_flag(f_l0r1)
                            if tla.const_expr(wq == 1):
                                tla.set_flag(f_l1_1)
                            tla.wait_flag(f_l0r0)
                            if tla.const_expr(wq == 0):
                                tla.wait_flag(f_c0_free)
                                tla.mmad(acc_wpi, wl0a0, wl0b0, init_c=True)
                            else:
                                tla.mmad(acc_wpi, wl0a0, wl0b0, init_c=False)
                            tla.set_flag(f_l0f0)
                            tla.wait_flag(f_l0r1)
                            if tla.const_expr(wq == 1):
                                tla.mmad(acc_wpi, wl0a1, wl0b1, init_c=False, unit_flag=0b11)
                            else:
                                tla.mmad(acc_wpi, wl0a1, wl0b1, init_c=False)
                            tla.set_flag(f_l0f1)
                    else:
                        wa = tla.make_tensor(
                            tla.recast_ptr(l1 + 128 * 1024, dtype=BF16),
                            tla.make_layout_with_tag((wi_mc, 256), BF16, tla.arch.zN),
                        )
                        wb = tla.make_tensor(
                            tla.recast_ptr(l1 + OFF_WPB_DED, dtype=BF16),
                            tla.make_layout_with_tag((256, WP_N), BF16, tla.arch.zN),
                        )
                        wl0a0 = tla.make_tensor(
                            tla.recast_ptr(l0a, dtype=BF16), tla.make_layout_with_tag((wi_mc_c, 64), BF16, tla.arch.zN)
                        )
                        wl0a1 = tla.make_tensor(
                            tla.recast_ptr(l0a + 32768, dtype=BF16),
                            tla.make_layout_with_tag((wi_mc_c, 64), BF16, tla.arch.zN),
                        )
                        wl0b0 = tla.make_tensor(
                            tla.recast_ptr(l0b, dtype=BF16), tla.make_layout_with_tag((64, WP_N), BF16, tla.arch.nZ)
                        )
                        wl0b1 = tla.make_tensor(
                            tla.recast_ptr(l0b + 32768, dtype=BF16),
                            tla.make_layout_with_tag((64, WP_N), BF16, tla.arch.nZ),
                        )
                        for wq2 in tla.range_constexpr(2):
                            wr0b = wq2 * 128
                            wr1b = wr0b + 64
                            tla.wait_flag(f_l0f0)
                            tla.copy(wl0a0, _sub(wa, 0, wr0b, wi_mc, 64))
                            tla.copy(wl0b0, _sub(wb, wr0b, 0, 64, WP_N))
                            tla.set_flag(f_l0r0)
                            tla.wait_flag(f_l0f1)
                            tla.copy(wl0a1, _sub(wa, 0, wr1b, wi_mc, 64))
                            tla.copy(wl0b1, _sub(wb, wr1b, 0, 64, WP_N))
                            tla.set_flag(f_l0r1)
                            if tla.const_expr(wq2 == 1):
                                tla.set_flag(f_l1_1)
                            tla.wait_flag(f_l0r0)
                            if tla.const_expr(wq2 == 0):
                                tla.wait_flag(f_c0_free)
                                tla.mmad(acc_wpi, wl0a0, wl0b0, init_c=True)
                            else:
                                tla.mmad(acc_wpi, wl0a0, wl0b0, init_c=False)
                            tla.set_flag(f_l0f0)
                            tla.wait_flag(f_l0r1)
                            if tla.const_expr(wq2 == 1):
                                tla.mmad(acc_wpi, wl0a1, wl0b1, init_c=False, unit_flag=0b11)
                            else:
                                tla.mmad(acc_wpi, wl0a1, wl0b1, init_c=False)
                            tla.set_flag(f_l0f1)
                    acc_c0 = tla.make_tensor(l0c, tla.make_layout_with_tag((wi_mc_c, 16), F32, tla.arch.L0Clayout))
                    acc_c1 = tla.make_tensor(
                        l0c + wi_mc_c * 16, tla.make_layout_with_tag((wi_mc_c, 16), F32, tla.arch.L0Clayout)
                    )
                    ub_wp_t = _row(tla.recast_ptr(ub + UB_WP_TMP, dtype=F32), wi_mc_c, 16, 16)
                    tla.cross_core_wait_flag(wpub_rdy, tla.pipes.FIX, aiv_id=0)
                    tla.copy(
                        ub_wp_t,
                        acc_c0,
                        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0, unit_flag=0b11),
                    )
                    tla.cross_core_set_flag(wpub_done, tla.pipes.FIX, aiv_id=0)
                    tla.cross_core_wait_flag(wpub_rdy, tla.pipes.FIX, aiv_id=1)
                    tla.copy(
                        ub_wp_t,
                        acc_c1,
                        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1, unit_flag=0b11),
                    )
                    tla.set_flag(f_c0_free)
                    tla.cross_core_set_flag(wpub_done, tla.pipes.FIX, aiv_id=1)
            prev_mc = m_cnt

        # STAGE 3A: Zero-sync keep-in-L0C WP slices + Stage 3B double-prefetch!
        if n_steps > 0:
            tla.wait_flag(f_c1_free)
        gm_part_c = _sub(gm_wout, part_m0, 0, part_mc, WP_N)
        acc_part = tla.make_tensor(
            l0c + L0C_WP_OFF, tla.make_layout_with_tag((part_mc_c, WP_N), F32, tla.arch.L0Clayout)
        )
        acc_part_gm = tla.make_tensor_like(l0c + L0C_WP_OFF, gm_part_c)
        if rem_has_partial == 1 and n_steps > 0:
            if s3a_n > 0:
                if wp_mode == 0:
                    s3a_a0 = tla.make_tensor(
                        tla.recast_ptr(l1, dtype=BF16), tla.make_layout_with_tag((part_mc, 512), BF16, tla.arch.zN)
                    )
                    s3a_b0 = tla.make_tensor(
                        tla.recast_ptr(l1 + 64 * 1024, dtype=BF16),
                        tla.make_layout_with_tag((512, WP_N), BF16, tla.arch.zN),
                    )
                    s3a_a1 = tla.make_tensor(
                        tla.recast_ptr(l1 + 128 * 1024, dtype=BF16),
                        tla.make_layout_with_tag((part_mc, 512), BF16, tla.arch.zN),
                    )
                    s3a_b1 = tla.make_tensor(
                        tla.recast_ptr(l1 + 192 * 1024, dtype=BF16),
                        tla.make_layout_with_tag((512, WP_N), BF16, tla.arch.zN),
                    )
                    s3a_l0a0 = tla.make_tensor(
                        tla.recast_ptr(l0a, dtype=BF16), tla.make_layout_with_tag((part_mc, 256), BF16, tla.arch.zN)
                    )
                    s3a_l0a1 = tla.make_tensor(
                        tla.recast_ptr(l0a + 32768, dtype=BF16),
                        tla.make_layout_with_tag((part_mc, 256), BF16, tla.arch.zN),
                    )
                    s3a_l0b0 = tla.make_tensor(
                        tla.recast_ptr(l0b, dtype=BF16), tla.make_layout_with_tag((256, WP_N), BF16, tla.arch.nZ)
                    )
                    s3a_l0b1 = tla.make_tensor(
                        tla.recast_ptr(l0b + 32768, dtype=BF16),
                        tla.make_layout_with_tag((256, WP_N), BF16, tla.arch.nZ),
                    )
                    for ja0 in tla.range(0, s3a_n):
                        if ja0 % 2 == 0:
                            if ja0 + 1 < s3a_n:
                                kn_a = rem_k0_tot + (ja0 + 1) * 512
                                tla.wait_flag(f_l1_1)
                                tla.copy(s3a_a1, _sub(gm_h, part_m0, kn_a, part_mc, 512), cache_policy=CP_DIS)
                                tla.copy(s3a_b1, _sub(gm_wp, kn_a, 0, 512, WP_N))
                                tla.set_flag(f_a1)
                            tla.wait_flag(f_a0)
                            tla.wait_flag(f_l0f0)
                            tla.copy(s3a_l0a0, _sub(s3a_a0, 0, 0, part_mc, 256))
                            tla.copy(s3a_l0b0, _sub(s3a_b0, 0, 0, 256, WP_N))
                            tla.set_flag(f_l0r0)
                            tla.wait_flag(f_l0f1)
                            tla.copy(s3a_l0a1, _sub(s3a_a0, 0, 256, part_mc, 256))
                            tla.copy(s3a_l0b1, _sub(s3a_b0, 256, 0, 256, WP_N))
                            tla.set_flag(f_l0r1)
                            tla.set_flag(f_l1_0)
                        else:
                            if ja0 + 1 < s3a_n:
                                kn_a = rem_k0_tot + (ja0 + 1) * 512
                                tla.wait_flag(f_l1_0)
                                tla.copy(s3a_a0, _sub(gm_h, part_m0, kn_a, part_mc, 512), cache_policy=CP_DIS)
                                tla.copy(s3a_b0, _sub(gm_wp, kn_a, 0, 512, WP_N))
                                tla.set_flag(f_a0)
                            tla.wait_flag(f_a1)
                            tla.wait_flag(f_l0f0)
                            tla.copy(s3a_l0a0, _sub(s3a_a1, 0, 0, part_mc, 256))
                            tla.copy(s3a_l0b0, _sub(s3a_b1, 0, 0, 256, WP_N))
                            tla.set_flag(f_l0r0)
                            tla.wait_flag(f_l0f1)
                            tla.copy(s3a_l0a1, _sub(s3a_a1, 0, 256, part_mc, 256))
                            tla.copy(s3a_l0b1, _sub(s3a_b1, 256, 0, 256, WP_N))
                            tla.set_flag(f_l0r1)
                            tla.set_flag(f_l1_1)
                        tla.wait_flag(f_l0r0)
                        if ja0 == 0:
                            tla.wait_flag(f_cwp_free)
                            tla.mmad(acc_part_gm, s3a_l0a0, s3a_l0b0, init_c=True)
                        else:
                            tla.mmad(acc_part_gm, s3a_l0a0, s3a_l0b0, init_c=False)
                        tla.set_flag(f_l0f0)
                        tla.wait_flag(f_l0r1)
                        tla.mmad(acc_part_gm, s3a_l0a1, s3a_l0b1, init_c=False)
                        tla.set_flag(f_l0f1)
                else:
                    if wp_mode == 1:
                        s3a_a0 = tla.make_tensor(
                            tla.recast_ptr(l1, dtype=BF16), tla.make_layout_with_tag((part_mc, 256), BF16, tla.arch.zN)
                        )
                        s3a_b0 = tla.make_tensor(
                            tla.recast_ptr(l1 + 64 * 1024, dtype=BF16),
                            tla.make_layout_with_tag((256, WP_N), BF16, tla.arch.zN),
                        )
                        s3a_a1 = tla.make_tensor(
                            tla.recast_ptr(l1 + 128 * 1024, dtype=BF16),
                            tla.make_layout_with_tag((part_mc, 256), BF16, tla.arch.zN),
                        )
                        s3a_b1 = tla.make_tensor(
                            tla.recast_ptr(l1 + 192 * 1024, dtype=BF16),
                            tla.make_layout_with_tag((256, WP_N), BF16, tla.arch.zN),
                        )
                        s3a_l0a0 = tla.make_tensor(
                            tla.recast_ptr(l0a, dtype=BF16),
                            tla.make_layout_with_tag((part_mc_c, 128), BF16, tla.arch.zN),
                        )
                        s3a_l0a1 = tla.make_tensor(
                            tla.recast_ptr(l0a + 32768, dtype=BF16),
                            tla.make_layout_with_tag((part_mc_c, 128), BF16, tla.arch.zN),
                        )
                        s3a_l0b0 = tla.make_tensor(
                            tla.recast_ptr(l0b, dtype=BF16), tla.make_layout_with_tag((128, WP_N), BF16, tla.arch.nZ)
                        )
                        s3a_l0b1 = tla.make_tensor(
                            tla.recast_ptr(l0b + 32768, dtype=BF16),
                            tla.make_layout_with_tag((128, WP_N), BF16, tla.arch.nZ),
                        )
                        for ja1 in tla.range(0, s3a_n):
                            if ja1 % 2 == 0:
                                if ja1 + 1 < s3a_n:
                                    kn_a1 = rem_k0_tot + (ja1 + 1) * 256
                                    tla.wait_flag(f_l1_1)
                                    tla.copy(s3a_a1, _sub(gm_h, part_m0, kn_a1, part_mc, 256), cache_policy=CP_DIS)
                                    tla.copy(s3a_b1, _sub(gm_wp, kn_a1, 0, 256, WP_N))
                                    tla.set_flag(f_a1)
                                tla.wait_flag(f_a0)
                                tla.wait_flag(f_l0f0)
                                tla.copy(s3a_l0a0, _sub(s3a_a0, 0, 0, part_mc, 128))
                                tla.copy(s3a_l0b0, _sub(s3a_b0, 0, 0, 128, WP_N))
                                tla.set_flag(f_l0r0)
                                tla.wait_flag(f_l0f1)
                                tla.copy(s3a_l0a1, _sub(s3a_a0, 0, 128, part_mc, 128))
                                tla.copy(s3a_l0b1, _sub(s3a_b0, 128, 0, 128, WP_N))
                                tla.set_flag(f_l0r1)
                                tla.set_flag(f_l1_0)
                            else:
                                if ja1 + 1 < s3a_n:
                                    kn_a1 = rem_k0_tot + (ja1 + 1) * 256
                                    tla.wait_flag(f_l1_0)
                                    tla.copy(s3a_a0, _sub(gm_h, part_m0, kn_a1, part_mc, 256), cache_policy=CP_DIS)
                                    tla.copy(s3a_b0, _sub(gm_wp, kn_a1, 0, 256, WP_N))
                                    tla.set_flag(f_a0)
                                tla.wait_flag(f_a1)
                                tla.wait_flag(f_l0f0)
                                tla.copy(s3a_l0a0, _sub(s3a_a1, 0, 0, part_mc, 128))
                                tla.copy(s3a_l0b0, _sub(s3a_b1, 0, 0, 128, WP_N))
                                tla.set_flag(f_l0r0)
                                tla.wait_flag(f_l0f1)
                                tla.copy(s3a_l0a1, _sub(s3a_a1, 0, 128, part_mc, 128))
                                tla.copy(s3a_l0b1, _sub(s3a_b1, 128, 0, 128, WP_N))
                                tla.set_flag(f_l0r1)
                                tla.set_flag(f_l1_1)
                            tla.wait_flag(f_l0r0)
                            if ja1 == 0:
                                tla.wait_flag(f_cwp_free)
                                tla.mmad(acc_part, s3a_l0a0, s3a_l0b0, init_c=True)
                            else:
                                tla.mmad(acc_part, s3a_l0a0, s3a_l0b0, init_c=False)
                            tla.set_flag(f_l0f0)
                            tla.wait_flag(f_l0r1)
                            tla.mmad(acc_part, s3a_l0a1, s3a_l0b1, init_c=False)
                            tla.set_flag(f_l0f1)
                    else:
                        s3a_a0 = tla.make_tensor(
                            tla.recast_ptr(l1, dtype=BF16), tla.make_layout_with_tag((part_mc, 256), BF16, tla.arch.zN)
                        )
                        s3a_b0 = tla.make_tensor(
                            tla.recast_ptr(l1 + OFF_WPB_S3_0, dtype=BF16),
                            tla.make_layout_with_tag((256, WP_N), BF16, tla.arch.zN),
                        )
                        s3a_a1 = tla.make_tensor(
                            tla.recast_ptr(l1 + 128 * 1024, dtype=BF16),
                            tla.make_layout_with_tag((part_mc, 256), BF16, tla.arch.zN),
                        )
                        s3a_b1 = tla.make_tensor(
                            tla.recast_ptr(l1 + OFF_WPB_DED, dtype=BF16),
                            tla.make_layout_with_tag((256, WP_N), BF16, tla.arch.zN),
                        )
                        s3a_l0a0 = tla.make_tensor(
                            tla.recast_ptr(l0a, dtype=BF16),
                            tla.make_layout_with_tag((part_mc_c, 64), BF16, tla.arch.zN),
                        )
                        s3a_l0a1 = tla.make_tensor(
                            tla.recast_ptr(l0a + 32768, dtype=BF16),
                            tla.make_layout_with_tag((part_mc_c, 64), BF16, tla.arch.zN),
                        )
                        s3a_l0b0 = tla.make_tensor(
                            tla.recast_ptr(l0b, dtype=BF16), tla.make_layout_with_tag((64, WP_N), BF16, tla.arch.nZ)
                        )
                        s3a_l0b1 = tla.make_tensor(
                            tla.recast_ptr(l0b + 32768, dtype=BF16),
                            tla.make_layout_with_tag((64, WP_N), BF16, tla.arch.nZ),
                        )
                        for ja2 in tla.range(0, s3a_n):
                            if ja2 % 2 == 0:
                                if ja2 + 1 < s3a_n:
                                    kn_a2 = rem_k0_tot + (ja2 + 1) * 256
                                    tla.wait_flag(f_l1_1)
                                    tla.copy(s3a_a1, _sub(gm_h, part_m0, kn_a2, part_mc, 256), cache_policy=CP_DIS)
                                    tla.copy(s3a_b1, _sub(gm_wp, kn_a2, 0, 256, WP_N))
                                    tla.set_flag(f_a1)
                                tla.wait_flag(f_a0)
                                for pq0 in tla.range_constexpr(2):
                                    pr0 = pq0 * 128
                                    pr1 = pr0 + 64
                                    tla.wait_flag(f_l0f0)
                                    tla.copy(s3a_l0a0, _sub(s3a_a0, 0, pr0, part_mc, 64))
                                    tla.copy(s3a_l0b0, _sub(s3a_b0, pr0, 0, 64, WP_N))
                                    tla.set_flag(f_l0r0)
                                    tla.wait_flag(f_l0f1)
                                    tla.copy(s3a_l0a1, _sub(s3a_a0, 0, pr1, part_mc, 64))
                                    tla.copy(s3a_l0b1, _sub(s3a_b0, pr1, 0, 64, WP_N))
                                    tla.set_flag(f_l0r1)
                                    if tla.const_expr(pq0 == 1):
                                        tla.set_flag(f_l1_0)
                                    tla.wait_flag(f_l0r0)
                                    if tla.const_expr(pq0 == 0):
                                        if ja2 == 0:
                                            tla.wait_flag(f_cwp_free)
                                            tla.mmad(acc_part, s3a_l0a0, s3a_l0b0, init_c=True)
                                        else:
                                            tla.mmad(acc_part, s3a_l0a0, s3a_l0b0, init_c=False)
                                    else:
                                        tla.mmad(acc_part, s3a_l0a0, s3a_l0b0, init_c=False)
                                    tla.set_flag(f_l0f0)
                                    tla.wait_flag(f_l0r1)
                                    tla.mmad(acc_part, s3a_l0a1, s3a_l0b1, init_c=False)
                                    tla.set_flag(f_l0f1)
                            else:
                                if ja2 + 1 < s3a_n:
                                    kn_a2 = rem_k0_tot + (ja2 + 1) * 256
                                    tla.wait_flag(f_l1_0)
                                    tla.copy(s3a_a0, _sub(gm_h, part_m0, kn_a2, part_mc, 256), cache_policy=CP_DIS)
                                    tla.copy(s3a_b0, _sub(gm_wp, kn_a2, 0, 256, WP_N))
                                    tla.set_flag(f_a0)
                                tla.wait_flag(f_a1)
                                for pq1 in tla.range_constexpr(2):
                                    pr0b = pq1 * 128
                                    pr1b = pr0b + 64
                                    tla.wait_flag(f_l0f0)
                                    tla.copy(s3a_l0a0, _sub(s3a_a1, 0, pr0b, part_mc, 64))
                                    tla.copy(s3a_l0b0, _sub(s3a_b1, pr0b, 0, 64, WP_N))
                                    tla.set_flag(f_l0r0)
                                    tla.wait_flag(f_l0f1)
                                    tla.copy(s3a_l0a1, _sub(s3a_a1, 0, pr1b, part_mc, 64))
                                    tla.copy(s3a_l0b1, _sub(s3a_b1, pr1b, 0, 64, WP_N))
                                    tla.set_flag(f_l0r1)
                                    if tla.const_expr(pq1 == 1):
                                        tla.set_flag(f_l1_1)
                                    tla.wait_flag(f_l0r0)
                                    tla.mmad(acc_part, s3a_l0a0, s3a_l0b0, init_c=False)
                                    tla.set_flag(f_l0f0)
                                    tla.wait_flag(f_l0r1)
                                    tla.mmad(acc_part, s3a_l0a1, s3a_l0b1, init_c=False)
                                    tla.set_flag(f_l0f1)

                k3b_p0 = rem_k0_tot + s3a_n * s3_stride_k
                tla.wait_flag(f_l1_0)
                if wp_mode == 0:
                    p3_a0 = tla.make_tensor(
                        tla.recast_ptr(l1, dtype=BF16), tla.make_layout_with_tag((part_mc, 512), BF16, tla.arch.zN)
                    )
                    p3_b0 = tla.make_tensor(
                        tla.recast_ptr(l1 + 64 * 1024, dtype=BF16),
                        tla.make_layout_with_tag((512, WP_N), BF16, tla.arch.zN),
                    )
                    tla.copy(p3_a0, _sub(gm_h, part_m0, k3b_p0, part_mc, 512), cache_policy=CP_DIS)
                    tla.copy(p3_b0, _sub(gm_wp, k3b_p0, 0, 512, WP_N))
                    tla.set_flag(f_a0)
                    if s3b_n >= 2:
                        tla.wait_flag(f_l1_1)
                        p3_a1 = tla.make_tensor(
                            tla.recast_ptr(l1 + 128 * 1024, dtype=BF16),
                            tla.make_layout_with_tag((part_mc, 512), BF16, tla.arch.zN),
                        )
                        p3_b1 = tla.make_tensor(
                            tla.recast_ptr(l1 + 192 * 1024, dtype=BF16),
                            tla.make_layout_with_tag((512, WP_N), BF16, tla.arch.zN),
                        )
                        tla.copy(p3_a1, _sub(gm_h, part_m0, k3b_p0 + 512, part_mc, 512), cache_policy=CP_DIS)
                        tla.copy(p3_b1, _sub(gm_wp, k3b_p0 + 512, 0, 512, WP_N))
                        tla.set_flag(f_a1)
                else:
                    if wp_mode == 1:
                        p3_a0 = tla.make_tensor(
                            tla.recast_ptr(l1, dtype=BF16), tla.make_layout_with_tag((part_mc, 256), BF16, tla.arch.zN)
                        )
                        p3_b0 = tla.make_tensor(
                            tla.recast_ptr(l1 + 64 * 1024, dtype=BF16),
                            tla.make_layout_with_tag((256, WP_N), BF16, tla.arch.zN),
                        )
                        tla.copy(p3_a0, _sub(gm_h, part_m0, k3b_p0, part_mc, 256), cache_policy=CP_DIS)
                        tla.copy(p3_b0, _sub(gm_wp, k3b_p0, 0, 256, WP_N))
                        tla.set_flag(f_a0)
                        if s3b_n >= 2:
                            tla.wait_flag(f_l1_1)
                            p3_a1 = tla.make_tensor(
                                tla.recast_ptr(l1 + 128 * 1024, dtype=BF16),
                                tla.make_layout_with_tag((part_mc, 256), BF16, tla.arch.zN),
                            )
                            p3_b1 = tla.make_tensor(
                                tla.recast_ptr(l1 + 192 * 1024, dtype=BF16),
                                tla.make_layout_with_tag((256, WP_N), BF16, tla.arch.zN),
                            )
                            tla.copy(p3_a1, _sub(gm_h, part_m0, k3b_p0 + 256, part_mc, 256), cache_policy=CP_DIS)
                            tla.copy(p3_b1, _sub(gm_wp, k3b_p0 + 256, 0, 256, WP_N))
                            tla.set_flag(f_a1)
                    else:
                        p3_a0 = tla.make_tensor(
                            tla.recast_ptr(l1, dtype=BF16), tla.make_layout_with_tag((part_mc, 256), BF16, tla.arch.zN)
                        )
                        p3_b0 = tla.make_tensor(
                            tla.recast_ptr(l1 + OFF_WPB_S3_0, dtype=BF16),
                            tla.make_layout_with_tag((256, WP_N), BF16, tla.arch.zN),
                        )
                        tla.copy(p3_a0, _sub(gm_h, part_m0, k3b_p0, part_mc, 256), cache_policy=CP_DIS)
                        tla.copy(p3_b0, _sub(gm_wp, k3b_p0, 0, 256, WP_N))
                        tla.set_flag(f_a0)
                        if s3b_n >= 2:
                            tla.wait_flag(f_l1_1)
                            p3_a1 = tla.make_tensor(
                                tla.recast_ptr(l1 + 128 * 1024, dtype=BF16),
                                tla.make_layout_with_tag((part_mc, 256), BF16, tla.arch.zN),
                            )
                            p3_b1 = tla.make_tensor(
                                tla.recast_ptr(l1 + OFF_WPB_DED, dtype=BF16),
                                tla.make_layout_with_tag((256, WP_N), BF16, tla.arch.zN),
                            )
                            tla.copy(p3_a1, _sub(gm_h, part_m0, k3b_p0 + 256, part_mc, 256), cache_policy=CP_DIS)
                            tla.copy(p3_b1, _sub(gm_wp, k3b_p0 + 256, 0, 256, WP_N))
                            tla.set_flag(f_a1)
            else:
                if s3b_n >= 2:
                    k3b_p1 = rem_k0_tot + s3_stride_k
                    tla.wait_flag(f_l1_1)
                    if wp_mode == 0:
                        p3_a1 = tla.make_tensor(
                            tla.recast_ptr(l1 + 128 * 1024, dtype=BF16),
                            tla.make_layout_with_tag((part_mc, 512), BF16, tla.arch.zN),
                        )
                        p3_b1 = tla.make_tensor(
                            tla.recast_ptr(l1 + 192 * 1024, dtype=BF16),
                            tla.make_layout_with_tag((512, WP_N), BF16, tla.arch.zN),
                        )
                        tla.copy(p3_a1, _sub(gm_h, part_m0, k3b_p1, part_mc, 512), cache_policy=CP_DIS)
                        tla.copy(p3_b1, _sub(gm_wp, k3b_p1, 0, 512, WP_N))
                    else:
                        if wp_mode == 1:
                            p3_a1 = tla.make_tensor(
                                tla.recast_ptr(l1 + 128 * 1024, dtype=BF16),
                                tla.make_layout_with_tag((part_mc, 256), BF16, tla.arch.zN),
                            )
                            p3_b1 = tla.make_tensor(
                                tla.recast_ptr(l1 + 192 * 1024, dtype=BF16),
                                tla.make_layout_with_tag((256, WP_N), BF16, tla.arch.zN),
                            )
                            tla.copy(p3_a1, _sub(gm_h, part_m0, k3b_p1, part_mc, 256), cache_policy=CP_DIS)
                            tla.copy(p3_b1, _sub(gm_wp, k3b_p1, 0, 256, WP_N))
                        else:
                            p3_a1 = tla.make_tensor(
                                tla.recast_ptr(l1 + 128 * 1024, dtype=BF16),
                                tla.make_layout_with_tag((part_mc, 256), BF16, tla.arch.zN),
                            )
                            p3_b1 = tla.make_tensor(
                                tla.recast_ptr(l1 + OFF_WPB_DED, dtype=BF16),
                                tla.make_layout_with_tag((256, WP_N), BF16, tla.arch.zN),
                            )
                            tla.copy(p3_a1, _sub(gm_h, part_m0, k3b_p1, part_mc, 256), cache_policy=CP_DIS)
                            tla.copy(p3_b1, _sub(gm_wp, k3b_p1, 0, 256, WP_N))
                    tla.set_flag(f_a1)

        # Drain Q_Had(last) -> UB_QP (via qproj_rdy/qproj_done, eliminates qhad_rdy stall)
        if had_flag_pending == 1:
            tla.wait_flag(f_had_b)
            had_flag_pending = tla.Int32(0)
        if n_steps > 0:
            dp_mc = ((prev_mc + 15) // 16) * 16
            dh_a0 = tla.make_tensor(
                tla.recast_ptr(l0a, dtype=BF16), tla.make_layout_with_tag((dp_mc, 128), BF16, tla.arch.zN)
            )
            dh_a1 = tla.make_tensor(
                tla.recast_ptr(l0a + 32768, dtype=BF16), tla.make_layout_with_tag((dp_mc, 128), BF16, tla.arch.zN)
            )
            dacc_h0 = tla.make_tensor(l0c, tla.make_layout_with_tag((dp_mc, 128), F32, tla.arch.L0Clayout))
            dacc_h1 = tla.make_tensor(
                l0c + dp_mc * 128, tla.make_layout_with_tag((dp_mc, 128), F32, tla.arch.L0Clayout)
            )
            dub_qp_t = _row(tla.recast_ptr(ub + UB_QP, dtype=BF16), dp_mc, 128, 128)
            dl1_qr0 = tla.make_tensor(
                tla.recast_ptr(l1 + OFF_QR0, dtype=BF16), tla.make_layout_with_tag((dp_mc, 128), BF16, tla.arch.zN)
            )
            dl1_qr1 = tla.make_tensor(
                tla.recast_ptr(l1 + OFF_QR1, dtype=BF16), tla.make_layout_with_tag((dp_mc, 128), BF16, tla.arch.zN)
            )
            tla.wait_flag(f_l0f0)
            tla.wait_flag(f_l0f1)
            tla.cross_core_wait_flag(ub2l1_done, tla.pipes.MTE1, aiv_id=0)
            tla.copy(dh_a0, dl1_qr0)
            tla.copy(h_l0b1, l1_had_b)
            tla.cross_core_set_flag(ub2l1_rdy, tla.pipes.MTE1, aiv_id=0)
            tla.set_flag(f_l0r0)
            tla.wait_flag(f_l0r0)
            tla.wait_flag(f_c0_free)
            tla.mmad(dacc_h0, dh_a0, h_l0b1, init_c=True, unit_flag=0b11)
            tla.set_flag(f_l0f0)
            tla.cross_core_wait_flag(ub2l1_done, tla.pipes.MTE1, aiv_id=1)
            tla.copy(dh_a1, dl1_qr1)
            tla.cross_core_set_flag(ub2l1_rdy, tla.pipes.MTE1, aiv_id=1)
            tla.set_flag(f_l0r1)
            tla.cross_core_wait_flag(qproj_rdy, tla.pipes.FIX, aiv_id=0)
            tla.copy(
                dub_qp_t,
                dacc_h0,
                tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0, unit_flag=0b11),
            )
            tla.set_flag(f_c0_free)
            tla.cross_core_set_flag(qproj_done, tla.pipes.FIX, aiv_id=0)
            tla.wait_flag(f_l0r1)
            tla.mmad(dacc_h1, dh_a1, h_l0b1, init_c=True, unit_flag=0b11)
            tla.set_flag(f_l0f1)
            tla.cross_core_wait_flag(qproj_rdy, tla.pipes.FIX, aiv_id=1)
            tla.copy(
                dub_qp_t,
                dacc_h1,
                tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1, unit_flag=0b11),
            )
            tla.set_flag(f_c1_free)
            tla.cross_core_set_flag(qproj_done, tla.pipes.FIX, aiv_id=1)

        # Tail K_Hadamard
        k_tail_start = k_ovl_c0 if k_ovl == 1 else tla.Int32(0)
        if k_tail_start < k_tot0:
            for koff0 in tla.range(k_tail_start, k_tot0, K_HAD_MAX):
                tkc0 = k_tot0 - koff0
                if tkc0 > K_HAD_MAX:
                    tkc0 = tla.Int32(K_HAD_MAX)
                tkc0_c = ((tkc0 + 15) // 16) * 16
                kh0_l0a = tla.make_tensor(
                    tla.recast_ptr(l0a, dtype=BF16), tla.make_layout_with_tag((tkc0_c, 128), BF16, tla.arch.zN)
                )
                kh0_acc = tla.make_tensor(l0c, tla.make_layout_with_tag((tkc0_c, 128), F32, tla.arch.L0Clayout))
                kh0_ub = _row(tla.recast_ptr(ub + UB_QH, dtype=BF16), tkc0_c, 128, 128)
                kh0_l1 = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_QR0, dtype=BF16), tla.make_layout_with_tag((tkc0_c, 128), BF16, tla.arch.zN)
                )
                tla.wait_flag(f_l0f0)
                tla.wait_flag(f_l0f1)
                tla.cross_core_wait_flag(ub2l1_done, tla.pipes.MTE1, aiv_id=0)
                tla.copy(kh0_l0a, kh0_l1)
                tla.copy(h_l0b1, l1_had_b)
                tla.cross_core_set_flag(ub2l1_rdy, tla.pipes.MTE1, aiv_id=0)
                tla.set_flag(f_l0r0)
                tla.wait_flag(f_l0r0)
                tla.wait_flag(f_c0_free)
                tla.mmad(kh0_acc, kh0_l0a, h_l0b1, init_c=True, unit_flag=0b11)
                tla.set_flag(f_l0f0)
                if koff0 < k_tot1:
                    tkc1 = k_tot1 - koff0
                    if tkc1 > K_HAD_MAX:
                        tkc1 = tla.Int32(K_HAD_MAX)
                    tkc1_c = ((tkc1 + 15) // 16) * 16
                    kh1_l0a = tla.make_tensor(
                        tla.recast_ptr(l0a + 32768, dtype=BF16),
                        tla.make_layout_with_tag((tkc1_c, 128), BF16, tla.arch.zN),
                    )
                    kh1_acc = tla.make_tensor(
                        l0c + 16384, tla.make_layout_with_tag((tkc1_c, 128), F32, tla.arch.L0Clayout)
                    )
                    kh1_ub = _row(tla.recast_ptr(ub + UB_QH, dtype=BF16), tkc1_c, 128, 128)
                    kh1_l1 = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_QR1, dtype=BF16),
                        tla.make_layout_with_tag((tkc1_c, 128), BF16, tla.arch.zN),
                    )
                    tla.cross_core_wait_flag(ub2l1_done, tla.pipes.MTE1, aiv_id=1)
                    tla.copy(kh1_l0a, kh1_l1)
                    tla.cross_core_set_flag(ub2l1_rdy, tla.pipes.MTE1, aiv_id=1)
                    tla.set_flag(f_l0r1)
                    tla.cross_core_wait_flag(qhad_rdy, tla.pipes.FIX, aiv_id=0)
                    tla.copy(
                        kh0_ub,
                        kh0_acc,
                        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0, unit_flag=0b11),
                    )
                    tla.set_flag(f_c0_free)
                    tla.cross_core_set_flag(qhad_done, tla.pipes.FIX, aiv_id=0)
                    tla.wait_flag(f_l0r1)
                    tla.wait_flag(f_c1_free)
                    tla.mmad(kh1_acc, kh1_l0a, h_l0b1, init_c=True, unit_flag=0b11)
                    tla.set_flag(f_l0f1)
                    tla.cross_core_wait_flag(qhad_rdy, tla.pipes.FIX, aiv_id=1)
                    tla.copy(
                        kh1_ub,
                        kh1_acc,
                        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1, unit_flag=0b11),
                    )
                    tla.set_flag(f_c1_free)
                    tla.cross_core_set_flag(qhad_done, tla.pipes.FIX, aiv_id=1)
                else:
                    tla.set_flag(f_l0f1)
                    tla.cross_core_wait_flag(qhad_rdy, tla.pipes.FIX, aiv_id=0)
                    tla.copy(
                        kh0_ub,
                        kh0_acc,
                        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0, unit_flag=0b11),
                    )
                    tla.set_flag(f_c0_free)
                    tla.cross_core_set_flag(qhad_done, tla.pipes.FIX, aiv_id=0)

        # STAGE 3B: Finish partial tile + any full tiles
        if rem_has_partial == 1 and n_steps > 0:
            k3b_base = rem_k0_tot + s3a_n * s3_stride_k
            if wp_mode == 0:
                s3b_a0 = tla.make_tensor(
                    tla.recast_ptr(l1, dtype=BF16), tla.make_layout_with_tag((part_mc, 512), BF16, tla.arch.zN)
                )
                s3b_b0 = tla.make_tensor(
                    tla.recast_ptr(l1 + 64 * 1024, dtype=BF16), tla.make_layout_with_tag((512, WP_N), BF16, tla.arch.zN)
                )
                s3b_a1 = tla.make_tensor(
                    tla.recast_ptr(l1 + 128 * 1024, dtype=BF16),
                    tla.make_layout_with_tag((part_mc, 512), BF16, tla.arch.zN),
                )
                s3b_b1 = tla.make_tensor(
                    tla.recast_ptr(l1 + 192 * 1024, dtype=BF16),
                    tla.make_layout_with_tag((512, WP_N), BF16, tla.arch.zN),
                )
                s3b_l0a0 = tla.make_tensor(
                    tla.recast_ptr(l0a, dtype=BF16), tla.make_layout_with_tag((part_mc, 256), BF16, tla.arch.zN)
                )
                s3b_l0a1 = tla.make_tensor(
                    tla.recast_ptr(l0a + 32768, dtype=BF16), tla.make_layout_with_tag((part_mc, 256), BF16, tla.arch.zN)
                )
                s3b_l0b0 = tla.make_tensor(
                    tla.recast_ptr(l0b, dtype=BF16), tla.make_layout_with_tag((256, WP_N), BF16, tla.arch.nZ)
                )
                s3b_l0b1 = tla.make_tensor(
                    tla.recast_ptr(l0b + 32768, dtype=BF16), tla.make_layout_with_tag((256, WP_N), BF16, tla.arch.nZ)
                )
                for jb0 in tla.range(0, s3b_n):
                    if jb0 % 2 == 0:
                        tla.wait_flag(f_a0)
                        tla.wait_flag(f_l0f0)
                        tla.copy(s3b_l0a0, _sub(s3b_a0, 0, 0, part_mc, 256))
                        tla.copy(s3b_l0b0, _sub(s3b_b0, 0, 0, 256, WP_N))
                        tla.set_flag(f_l0r0)
                        tla.wait_flag(f_l0f1)
                        tla.copy(s3b_l0a1, _sub(s3b_a0, 0, 256, part_mc, 256))
                        tla.copy(s3b_l0b1, _sub(s3b_b0, 256, 0, 256, WP_N))
                        tla.set_flag(f_l0r1)
                        tla.set_flag(f_l1_0)
                        if jb0 + 2 < s3b_n:
                            kn_b0 = k3b_base + (jb0 + 2) * 512
                            tla.wait_flag(f_l1_0)
                            tla.copy(s3b_a0, _sub(gm_h, part_m0, kn_b0, part_mc, 512), cache_policy=CP_DIS)
                            tla.copy(s3b_b0, _sub(gm_wp, kn_b0, 0, 512, WP_N))
                            tla.set_flag(f_a0)
                    else:
                        tla.wait_flag(f_a1)
                        tla.wait_flag(f_l0f0)
                        tla.copy(s3b_l0a0, _sub(s3b_a1, 0, 0, part_mc, 256))
                        tla.copy(s3b_l0b0, _sub(s3b_b1, 0, 0, 256, WP_N))
                        tla.set_flag(f_l0r0)
                        tla.wait_flag(f_l0f1)
                        tla.copy(s3b_l0a1, _sub(s3b_a1, 0, 256, part_mc, 256))
                        tla.copy(s3b_l0b1, _sub(s3b_b1, 256, 0, 256, WP_N))
                        tla.set_flag(f_l0r1)
                        tla.set_flag(f_l1_1)
                        if jb0 + 2 < s3b_n:
                            kn_b0 = k3b_base + (jb0 + 2) * 512
                            tla.wait_flag(f_l1_1)
                            tla.copy(s3b_a1, _sub(gm_h, part_m0, kn_b0, part_mc, 512), cache_policy=CP_DIS)
                            tla.copy(s3b_b1, _sub(gm_wp, kn_b0, 0, 512, WP_N))
                            tla.set_flag(f_a1)
                    tla.wait_flag(f_l0r0)
                    if jb0 == 0 and s3a_n == 0:
                        tla.wait_flag(f_cwp_free)
                        tla.mmad(acc_part_gm, s3b_l0a0, s3b_l0b0, init_c=True)
                    else:
                        tla.mmad(acc_part_gm, s3b_l0a0, s3b_l0b0, init_c=False)
                    tla.set_flag(f_l0f0)
                    tla.wait_flag(f_l0r1)
                    if jb0 + 1 == s3b_n:
                        tla.mmad(acc_part_gm, s3b_l0a1, s3b_l0b1, init_c=False, unit_flag=0b11)
                    else:
                        tla.mmad(acc_part_gm, s3b_l0a1, s3b_l0b1, init_c=False)
                    tla.set_flag(f_l0f1)
                tla.copy(
                    gm_part_c,
                    acc_part_gm,
                    tla.params.CopyL0C2DstParams(atomic_mode=tla.params.AtomicMode.ADD, unit_flag=0b11),
                )
                tla.set_flag(f_cwp_free)
            else:
                if wp_mode == 1:
                    s3b_a0 = tla.make_tensor(
                        tla.recast_ptr(l1, dtype=BF16), tla.make_layout_with_tag((part_mc, 256), BF16, tla.arch.zN)
                    )
                    s3b_b0 = tla.make_tensor(
                        tla.recast_ptr(l1 + 64 * 1024, dtype=BF16),
                        tla.make_layout_with_tag((256, WP_N), BF16, tla.arch.zN),
                    )
                    s3b_a1 = tla.make_tensor(
                        tla.recast_ptr(l1 + 128 * 1024, dtype=BF16),
                        tla.make_layout_with_tag((part_mc, 256), BF16, tla.arch.zN),
                    )
                    s3b_b1 = tla.make_tensor(
                        tla.recast_ptr(l1 + 192 * 1024, dtype=BF16),
                        tla.make_layout_with_tag((256, WP_N), BF16, tla.arch.zN),
                    )
                    s3b_l0a0 = tla.make_tensor(
                        tla.recast_ptr(l0a, dtype=BF16), tla.make_layout_with_tag((part_mc_c, 128), BF16, tla.arch.zN)
                    )
                    s3b_l0a1 = tla.make_tensor(
                        tla.recast_ptr(l0a + 32768, dtype=BF16),
                        tla.make_layout_with_tag((part_mc_c, 128), BF16, tla.arch.zN),
                    )
                    s3b_l0b0 = tla.make_tensor(
                        tla.recast_ptr(l0b, dtype=BF16), tla.make_layout_with_tag((128, WP_N), BF16, tla.arch.nZ)
                    )
                    s3b_l0b1 = tla.make_tensor(
                        tla.recast_ptr(l0b + 32768, dtype=BF16),
                        tla.make_layout_with_tag((128, WP_N), BF16, tla.arch.nZ),
                    )
                    for jb1 in tla.range(0, s3b_n):
                        if jb1 % 2 == 0:
                            tla.wait_flag(f_a0)
                            tla.wait_flag(f_l0f0)
                            tla.copy(s3b_l0a0, _sub(s3b_a0, 0, 0, part_mc, 128))
                            tla.copy(s3b_l0b0, _sub(s3b_b0, 0, 0, 128, WP_N))
                            tla.set_flag(f_l0r0)
                            tla.wait_flag(f_l0f1)
                            tla.copy(s3b_l0a1, _sub(s3b_a0, 0, 128, part_mc, 128))
                            tla.copy(s3b_l0b1, _sub(s3b_b0, 128, 0, 128, WP_N))
                            tla.set_flag(f_l0r1)
                            tla.set_flag(f_l1_0)
                            if jb1 + 2 < s3b_n:
                                kn_b1 = k3b_base + (jb1 + 2) * 256
                                tla.wait_flag(f_l1_0)
                                tla.copy(s3b_a0, _sub(gm_h, part_m0, kn_b1, part_mc, 256), cache_policy=CP_DIS)
                                tla.copy(s3b_b0, _sub(gm_wp, kn_b1, 0, 256, WP_N))
                                tla.set_flag(f_a0)
                        else:
                            tla.wait_flag(f_a1)
                            tla.wait_flag(f_l0f0)
                            tla.copy(s3b_l0a0, _sub(s3b_a1, 0, 0, part_mc, 128))
                            tla.copy(s3b_l0b0, _sub(s3b_b1, 0, 0, 128, WP_N))
                            tla.set_flag(f_l0r0)
                            tla.wait_flag(f_l0f1)
                            tla.copy(s3b_l0a1, _sub(s3b_a1, 0, 128, part_mc, 128))
                            tla.copy(s3b_l0b1, _sub(s3b_b1, 128, 0, 128, WP_N))
                            tla.set_flag(f_l0r1)
                            tla.set_flag(f_l1_1)
                            if jb1 + 2 < s3b_n:
                                kn_b1 = k3b_base + (jb1 + 2) * 256
                                tla.wait_flag(f_l1_1)
                                tla.copy(s3b_a1, _sub(gm_h, part_m0, kn_b1, part_mc, 256), cache_policy=CP_DIS)
                                tla.copy(s3b_b1, _sub(gm_wp, kn_b1, 0, 256, WP_N))
                                tla.set_flag(f_a1)
                        tla.wait_flag(f_l0r0)
                        if jb1 == 0 and s3a_n == 0:
                            tla.wait_flag(f_cwp_free)
                            tla.mmad(acc_part, s3b_l0a0, s3b_l0b0, init_c=True)
                        else:
                            tla.mmad(acc_part, s3b_l0a0, s3b_l0b0, init_c=False)
                        tla.set_flag(f_l0f0)
                        tla.wait_flag(f_l0r1)
                        if jb1 + 1 == s3b_n:
                            tla.mmad(acc_part, s3b_l0a1, s3b_l0b1, init_c=False, unit_flag=0b11)
                        else:
                            tla.mmad(acc_part, s3b_l0a1, s3b_l0b1, init_c=False)
                        tla.set_flag(f_l0f1)
                else:
                    s3b_a0 = tla.make_tensor(
                        tla.recast_ptr(l1, dtype=BF16), tla.make_layout_with_tag((part_mc, 256), BF16, tla.arch.zN)
                    )
                    s3b_b0 = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_WPB_S3_0, dtype=BF16),
                        tla.make_layout_with_tag((256, WP_N), BF16, tla.arch.zN),
                    )
                    s3b_a1 = tla.make_tensor(
                        tla.recast_ptr(l1 + 128 * 1024, dtype=BF16),
                        tla.make_layout_with_tag((part_mc, 256), BF16, tla.arch.zN),
                    )
                    s3b_b1 = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_WPB_DED, dtype=BF16),
                        tla.make_layout_with_tag((256, WP_N), BF16, tla.arch.zN),
                    )
                    s3b_l0a0 = tla.make_tensor(
                        tla.recast_ptr(l0a, dtype=BF16), tla.make_layout_with_tag((part_mc_c, 64), BF16, tla.arch.zN)
                    )
                    s3b_l0a1 = tla.make_tensor(
                        tla.recast_ptr(l0a + 32768, dtype=BF16),
                        tla.make_layout_with_tag((part_mc_c, 64), BF16, tla.arch.zN),
                    )
                    s3b_l0b0 = tla.make_tensor(
                        tla.recast_ptr(l0b, dtype=BF16), tla.make_layout_with_tag((64, WP_N), BF16, tla.arch.nZ)
                    )
                    s3b_l0b1 = tla.make_tensor(
                        tla.recast_ptr(l0b + 32768, dtype=BF16), tla.make_layout_with_tag((64, WP_N), BF16, tla.arch.nZ)
                    )
                    for jb2 in tla.range(0, s3b_n):
                        if jb2 % 2 == 0:
                            tla.wait_flag(f_a0)
                            for bq0 in tla.range_constexpr(2):
                                br0 = bq0 * 128
                                br1 = br0 + 64
                                tla.wait_flag(f_l0f0)
                                tla.copy(s3b_l0a0, _sub(s3b_a0, 0, br0, part_mc, 64))
                                tla.copy(s3b_l0b0, _sub(s3b_b0, br0, 0, 64, WP_N))
                                tla.set_flag(f_l0r0)
                                tla.wait_flag(f_l0f1)
                                tla.copy(s3b_l0a1, _sub(s3b_a0, 0, br1, part_mc, 64))
                                tla.copy(s3b_l0b1, _sub(s3b_b0, br1, 0, 64, WP_N))
                                tla.set_flag(f_l0r1)
                                if tla.const_expr(bq0 == 1):
                                    tla.set_flag(f_l1_0)
                                    if jb2 + 2 < s3b_n:
                                        kn_b2 = k3b_base + (jb2 + 2) * 256
                                        tla.wait_flag(f_l1_0)
                                        tla.copy(s3b_a0, _sub(gm_h, part_m0, kn_b2, part_mc, 256), cache_policy=CP_DIS)
                                        tla.copy(s3b_b0, _sub(gm_wp, kn_b2, 0, 256, WP_N))
                                        tla.set_flag(f_a0)
                                tla.wait_flag(f_l0r0)
                                if tla.const_expr(bq0 == 0):
                                    if jb2 == 0 and s3a_n == 0:
                                        tla.wait_flag(f_cwp_free)
                                        tla.mmad(acc_part, s3b_l0a0, s3b_l0b0, init_c=True)
                                    else:
                                        tla.mmad(acc_part, s3b_l0a0, s3b_l0b0, init_c=False)
                                else:
                                    tla.mmad(acc_part, s3b_l0a0, s3b_l0b0, init_c=False)
                                tla.set_flag(f_l0f0)
                                tla.wait_flag(f_l0r1)
                                if tla.const_expr(bq0 == 1):
                                    if jb2 + 1 == s3b_n:
                                        tla.mmad(acc_part, s3b_l0a1, s3b_l0b1, init_c=False, unit_flag=0b11)
                                    else:
                                        tla.mmad(acc_part, s3b_l0a1, s3b_l0b1, init_c=False)
                                else:
                                    tla.mmad(acc_part, s3b_l0a1, s3b_l0b1, init_c=False)
                                tla.set_flag(f_l0f1)
                        else:
                            tla.wait_flag(f_a1)
                            for bq1 in tla.range_constexpr(2):
                                br0b = bq1 * 128
                                br1b = br0b + 64
                                tla.wait_flag(f_l0f0)
                                tla.copy(s3b_l0a0, _sub(s3b_a1, 0, br0b, part_mc, 64))
                                tla.copy(s3b_l0b0, _sub(s3b_b1, br0b, 0, 64, WP_N))
                                tla.set_flag(f_l0r0)
                                tla.wait_flag(f_l0f1)
                                tla.copy(s3b_l0a1, _sub(s3b_a1, 0, br1b, part_mc, 64))
                                tla.copy(s3b_l0b1, _sub(s3b_b1, br1b, 0, 64, WP_N))
                                tla.set_flag(f_l0r1)
                                if tla.const_expr(bq1 == 1):
                                    tla.set_flag(f_l1_1)
                                    if jb2 + 2 < s3b_n:
                                        kn_b2 = k3b_base + (jb2 + 2) * 256
                                        tla.wait_flag(f_l1_1)
                                        tla.copy(s3b_a1, _sub(gm_h, part_m0, kn_b2, part_mc, 256), cache_policy=CP_DIS)
                                        tla.copy(s3b_b1, _sub(gm_wp, kn_b2, 0, 256, WP_N))
                                        tla.set_flag(f_a1)
                                tla.wait_flag(f_l0r0)
                                tla.mmad(acc_part, s3b_l0a0, s3b_l0b0, init_c=False)
                                tla.set_flag(f_l0f0)
                                tla.wait_flag(f_l0r1)
                                if tla.const_expr(bq1 == 1):
                                    if jb2 + 1 == s3b_n:
                                        tla.mmad(acc_part, s3b_l0a1, s3b_l0b1, init_c=False, unit_flag=0b11)
                                    else:
                                        tla.mmad(acc_part, s3b_l0a1, s3b_l0b1, init_c=False)
                                else:
                                    tla.mmad(acc_part, s3b_l0a1, s3b_l0b1, init_c=False)
                                tla.set_flag(f_l0f1)
                ap_c0 = tla.make_tensor(
                    l0c + L0C_WP_OFF, tla.make_layout_with_tag((part_mc_c, 16), F32, tla.arch.L0Clayout)
                )
                ap_c1 = tla.make_tensor(
                    l0c + L0C_WP_OFF + part_mc_c * 16,
                    tla.make_layout_with_tag((part_mc_c, 16), F32, tla.arch.L0Clayout),
                )
                ub_ap = _row(tla.recast_ptr(ub + UB_WP_TMP, dtype=F32), part_mc_c, 16, 16)
                tla.cross_core_wait_flag(wpub_rdy, tla.pipes.FIX, aiv_id=0)
                tla.copy(
                    ub_ap,
                    ap_c0,
                    tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0, unit_flag=0b11),
                )
                tla.cross_core_set_flag(wpub_done, tla.pipes.FIX, aiv_id=0)
                tla.cross_core_wait_flag(wpub_rdy, tla.pipes.FIX, aiv_id=1)
                tla.copy(
                    ub_ap,
                    ap_c1,
                    tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1, unit_flag=0b11),
                )
                tla.set_flag(f_cwp_free)
                tla.cross_core_set_flag(wpub_done, tla.pipes.FIX, aiv_id=1)

        # Remaining FULL WP tiles
        full_start_wt = (part_wt + 1) if (rem_has_partial == 1 and n_steps > 0) else (wp_int_cnt // wp_spt)
        if full_start_wt < n_wp_tiles:
            for wt in tla.range(full_start_wt, n_wp_tiles):
                w_m0 = kt0 + wt * wp_tile_m
                w_mc = k_tot - wt * wp_tile_m
                if w_mc > wp_tile_m:
                    w_mc = wp_tile_m
                gm_wp_c = _sub(gm_wout, w_m0, 0, w_mc, WP_N)
                acc_w = tla.make_tensor_like(l0c + L0C_WP_OFF, gm_wp_c)
                f_wa0 = tla.make_tensor(
                    tla.recast_ptr(l1, dtype=BF16), tla.make_layout_with_tag((w_mc, 256), BF16, tla.arch.zN)
                )
                f_wb0 = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_WPB_S3_0, dtype=BF16),
                    tla.make_layout_with_tag((256, WP_N), BF16, tla.arch.zN),
                )
                f_wa1 = tla.make_tensor(
                    tla.recast_ptr(l1 + 128 * 1024, dtype=BF16),
                    tla.make_layout_with_tag((w_mc, 256), BF16, tla.arch.zN),
                )
                f_wb1 = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_WPB_DED, dtype=BF16),
                    tla.make_layout_with_tag((256, WP_N), BF16, tla.arch.zN),
                )
                tla.wait_flag(f_l1_0)
                tla.copy(f_wa0, _sub(gm_h, w_m0, 0, w_mc, 256), cache_policy=CP_DIS)
                tla.copy(f_wb0, _sub(gm_wp, 0, 0, 256, WP_N))
                tla.set_flag(f_a0)
                for ck in tla.range(0, 24):
                    if ck + 1 < 24:
                        kn = (ck + 1) * 256
                        if ck % 2 == 0:
                            tla.wait_flag(f_l1_1)
                            tla.copy(f_wa1, _sub(gm_h, w_m0, kn, w_mc, 256), cache_policy=CP_DIS)
                            tla.copy(f_wb1, _sub(gm_wp, kn, 0, 256, WP_N))
                            tla.set_flag(f_a1)
                        else:
                            tla.wait_flag(f_l1_0)
                            tla.copy(f_wa0, _sub(gm_h, w_m0, kn, w_mc, 256), cache_policy=CP_DIS)
                            tla.copy(f_wb0, _sub(gm_wp, kn, 0, 256, WP_N))
                            tla.set_flag(f_a0)
                    if ck % 2 == 0:
                        tla.wait_flag(f_a0)
                    else:
                        tla.wait_flag(f_a1)
                    f_l0a0 = tla.make_tensor(
                        tla.recast_ptr(l0a, dtype=BF16), tla.make_layout_with_tag((w_mc, 64), BF16, tla.arch.zN)
                    )
                    f_l0a1 = tla.make_tensor(
                        tla.recast_ptr(l0a + 32768, dtype=BF16), tla.make_layout_with_tag((w_mc, 64), BF16, tla.arch.zN)
                    )
                    f_l0b0 = tla.make_tensor(
                        tla.recast_ptr(l0b, dtype=BF16), tla.make_layout_with_tag((64, WP_N), BF16, tla.arch.nZ)
                    )
                    f_l0b1 = tla.make_tensor(
                        tla.recast_ptr(l0b + 32768, dtype=BF16), tla.make_layout_with_tag((64, WP_N), BF16, tla.arch.nZ)
                    )
                    for wq3 in tla.range_constexpr(2):
                        r0 = wq3 * 128
                        r1 = r0 + 64
                        tla.wait_flag(f_l0f0)
                        if ck % 2 == 0:
                            tla.copy(f_l0a0, _sub(f_wa0, 0, r0, w_mc, 64))
                            tla.copy(f_l0b0, _sub(f_wb0, r0, 0, 64, WP_N))
                        else:
                            tla.copy(f_l0a0, _sub(f_wa1, 0, r0, w_mc, 64))
                            tla.copy(f_l0b0, _sub(f_wb1, r0, 0, 64, WP_N))
                        tla.set_flag(f_l0r0)
                        tla.wait_flag(f_l0f1)
                        if ck % 2 == 0:
                            tla.copy(f_l0a1, _sub(f_wa0, 0, r1, w_mc, 64))
                            tla.copy(f_l0b1, _sub(f_wb0, r1, 0, 64, WP_N))
                        else:
                            tla.copy(f_l0a1, _sub(f_wa1, 0, r1, w_mc, 64))
                            tla.copy(f_l0b1, _sub(f_wb1, r1, 0, 64, WP_N))
                        tla.set_flag(f_l0r1)
                        if tla.const_expr(wq3 == 1):
                            if ck % 2 == 0:
                                tla.set_flag(f_l1_0)
                            else:
                                tla.set_flag(f_l1_1)
                        tla.wait_flag(f_l0r0)
                        if tla.const_expr(wq3 == 0):
                            if ck == 0:
                                tla.wait_flag(f_cwp_free)
                                tla.mmad(acc_w, f_l0a0, f_l0b0, init_c=True)
                            else:
                                tla.mmad(acc_w, f_l0a0, f_l0b0, init_c=False)
                        else:
                            tla.mmad(acc_w, f_l0a0, f_l0b0, init_c=False)
                        tla.set_flag(f_l0f0)
                        tla.wait_flag(f_l0r1)
                        if tla.const_expr(wq3 == 1):
                            if ck + 1 == 24:
                                tla.mmad(acc_w, f_l0a1, f_l0b1, init_c=False, unit_flag=0b11)
                            else:
                                tla.mmad(acc_w, f_l0a1, f_l0b1, init_c=False)
                        else:
                            tla.mmad(acc_w, f_l0a1, f_l0b1, init_c=False)
                        tla.set_flag(f_l0f1)
                tla.copy(gm_wp_c, acc_w, tla.params.CopyL0C2DstParams(unit_flag=0b11))
                tla.set_flag(f_cwp_free)

        tla.cross_core_wait_flag(qproj_rdy, tla.pipes.FIX, aiv_id=0)
        tla.cross_core_wait_flag(qproj_rdy, tla.pipes.FIX, aiv_id=1)
        tla.cross_core_wait_flag(qhad_rdy, tla.pipes.FIX, aiv_id=0)
        tla.cross_core_wait_flag(qhad_rdy, tla.pipes.FIX, aiv_id=1)
        tla.wait_flag(f_l1_0)
        tla.wait_flag(f_l1_1)
        tla.wait_flag(f_l0f0)
        tla.wait_flag(f_l0f1)
        tla.wait_flag(f_c0_free)
        tla.wait_flag(f_c1_free)
        tla.wait_flag(f_cwp_free)
        tla.pipe_barrier(tla.pipes.ALL)

    with tla.vector():
        f_m2v = tla.flag("pf_vm2v", tla.pipes.MTE2, tla.pipes.VECTOR, id=2)
        f_v2m2 = tla.flag("pf_vv2m2", tla.pipes.VECTOR, tla.pipes.MTE2, id=2)
        f_v2m3 = tla.flag("pf_vv2m3", tla.pipes.VECTOR, tla.pipes.MTE3, id=2)
        f_m3v = tla.flag("pf_vm3v", tla.pipes.MTE3, tla.pipes.VECTOR, id=2)
        f_m3m2 = tla.flag("pf_vm3m2", tla.pipes.MTE3, tla.pipes.MTE2, id=2)
        f_wp_v2m3 = tla.flag("pf_wpv2m3", tla.pipes.VECTOR, tla.pipes.MTE3, id=3)
        f_wp_m3v = tla.flag("pf_wpm3v", tla.pipes.MTE3, tla.pipes.VECTOR, id=3)
        f_v2m3_b = tla.flag("pf_vv2m3b", tla.pipes.VECTOR, tla.pipes.MTE3, id=4)
        f_m3v_b = tla.flag("pf_vm3vb", tla.pipes.MTE3, tla.pipes.VECTOR, id=4)

        ub_qp_ptr = tla.recast_ptr(ub + UB_QP, dtype=BF16)
        ub_qh_ptr = tla.recast_ptr(ub + UB_QH, dtype=BF16)
        ub_kbf_ptr = tla.recast_ptr(ub + UB_KBF, dtype=BF16)
        ub_kw_ptr = tla.recast_ptr(ub + UB_KW, dtype=F32)
        ub_ksin_ptr = tla.recast_ptr(ub + UB_KSIN, dtype=BF16)
        ub_kcos_ptr = tla.recast_ptr(ub + UB_KCOS, dtype=BF16)
        ub_sin_ptr = tla.recast_ptr(ub + UB_SIN, dtype=BF16)
        ub_cos_ptr = tla.recast_ptr(ub + UB_COS, dtype=BF16)
        ub_fp8_ptr = ub + UB_FP8
        ub_sc_ptr = ub + UB_SC
        ub_wp_tmp = tla.recast_ptr(ub + UB_WP_TMP, dtype=F32)
        ub_wp_acc = tla.recast_ptr(ub + UB_WP_ACC, dtype=F32)
        ub_lng_ptr = tla.recast_ptr(ub + UB_LNG, dtype=F32)
        ub_lnb_ptr = tla.recast_ptr(ub + UB_LNB, dtype=F32)

        if sub == 0:
            tla.cross_core_set_flag(qproj_rdy, tla.pipes.SCALAR, aiv_id=0)
            if use_wpub == 1 and wp_int_cnt > 0:
                tla.cross_core_set_flag(wpub_rdy, tla.pipes.SCALAR, aiv_id=0)
        else:
            tla.cross_core_set_flag(qproj_rdy, tla.pipes.SCALAR, aiv_id=1)
            if use_wpub == 1 and wp_int_cnt > 0:
                tla.cross_core_set_flag(wpub_rdy, tla.pipes.SCALAR, aiv_id=1)

        tla.copy(_row(ub_lng_ptr, 1, 128, 128), _row(ln_gamma.ptr, 1, 128, 128))
        tla.copy(_row(ub_lnb_ptr, 1, 128, 128), _row(ln_beta.ptr, 1, 128, 128))
        cur_sin_ms = tla.Int32(-1)
        cur_sin_end = tla.Int32(-1)
        if n_steps > 0:
            v0_ms = (qt0 // num_n_q) * q_mt
            v0_mc = T - v0_ms
            if v0_mc > q_mt:
                v0_mc = q_mt
            tla.copy(
                _row(ub_sin_ptr, 1, v0_mc * 64, v0_mc * 64),
                _row(rope_sin.ptr + v0_ms.to(tla.Int64) * tla.Int64(64), 1, v0_mc * 64, v0_mc * 64),
            )
            tla.copy(
                _row(ub_cos_ptr, 1, v0_mc * 64, v0_mc * 64),
                _row(rope_cos.ptr + v0_ms.to(tla.Int64) * tla.Int64(64), 1, v0_mc * 64, v0_mc * 64),
            )
            cur_sin_ms = v0_ms
            cur_sin_end = v0_ms + v0_mc
        tla.set_flag(f_m2v)
        # Zero per-call ws_kw on Cycle 0 when Split-K AtomicAdd is active (overlapped with Stage-1 W_K).
        # Uses scalar Int64 UB zeroing (0 extra tla.vec.func regions, preserving Prefill SIMD codegen).
        if wk_k_splits > 1:
            if k_sub_tot > 0:
                ub_kw_i64 = tla.make_tensor(
                    tla.recast_ptr(ub + UB_KW, dtype=tla.Int64),
                    tla.make_layout(tla.make_shape(1024), tla.make_stride(1), layoutTag=tla.arch.RowMajor),
                )
                for zi in tla.range(0, 1024):
                    ub_kw_i64[zi] = tla.Int64(0)
                tla.pipe_barrier(tla.pipes.ALL)
                for z_off in tla.range(0, k_sub_tot, 16):
                    z_cnt = k_sub_tot - z_off
                    if z_cnt > 16:
                        z_cnt = tla.Int32(16)
                    z_tb = kt0_sub + z_off
                    tla.copy(
                        _row(ws_kw.ptr + z_tb.to(tla.Int64) * tla.Int64(Q_DIM), 1, z_cnt * Q_DIM, z_cnt * Q_DIM),
                        _row(ub_kw_ptr, 1, z_cnt * Q_DIM, z_cnt * Q_DIM),
                    )
            tla.pipe_barrier(tla.pipes.MTE3)
            tla.cross_core_set_flag(ws_zero_all, tla.pipes.MTE3)
            tla.cross_core_wait_flag(ws_zero_all, tla.pipes.MTE3)
            if sub == 0:
                tla.cross_core_set_flag(ws_zero_cube, tla.pipes.MTE3, aiv_id=0)
        tla.wait_flag(f_m2v)
        tla.set_flag(f_m3v)
        tla.set_flag(f_m3v_b)
        tla.set_flag(f_wp_m3v)
        tla.cross_core_wait_flag(wk_vec, tla.pipes.SCALAR)

        k_ovl_sub = k_ovl_c0 if sub == 0 else k_ovl_c1
        if k_ovl == 1 and k_ovl_sub > 0:
            tla.set_flag(f_m3m2)
            for ko_v in tla.range(0, k_ovl_sub, K_VEC_CHUNK):
                cnt_v = k_ovl_sub - ko_v
                if cnt_v > K_VEC_CHUNK:
                    cnt_v = tla.Int32(K_VEC_CHUNK)
                tb_v = kt0_sub + ko_v
                tla.wait_flag(f_m3m2)
                tla.copy(
                    _row(ub_kw_ptr, 1, cnt_v * Q_DIM, cnt_v * Q_DIM),
                    _row(ws_kw.ptr + tb_v.to(tla.Int64) * tla.Int64(Q_DIM), 1, cnt_v * Q_DIM, cnt_v * Q_DIM),
                )
                tla.copy(
                    _row(ub_ksin_ptr, 1, cnt_v * 64, cnt_v * 64),
                    _row(rope_sin.ptr + tb_v.to(tla.Int64) * tla.Int64(64), 1, cnt_v * 64, cnt_v * 64),
                )
                tla.copy(
                    _row(ub_kcos_ptr, 1, cnt_v * 64, cnt_v * 64),
                    _row(rope_cos.ptr + tb_v.to(tla.Int64) * tla.Int64(64), 1, cnt_v * 64, cnt_v * 64),
                )
                tla.set_flag(f_m2v)
                tla.wait_flag(f_m2v)
                _k_only_ln_rope_and_zero_ub(
                    ub_kw_ptr, ub_lng_ptr, ub_lnb_ptr, ub_kbf_ptr + ko_v * 128, ub_ksin_ptr, ub_kcos_ptr, cnt_v, ln_eps
                )
                tla.set_flag(f_v2m3)
                tla.wait_flag(f_v2m3)
                tla.set_flag(f_m3m2)
            tla.wait_flag(f_m3m2)
            k_oc = ((k_ovl_sub + 15) // 16) * 16
            ub_kbf_m = _row(ub_kbf_ptr, k_oc, 128, 128)
            if sub == 0:
                l1_kr0 = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_QR0, dtype=BF16), tla.make_layout_with_tag((k_oc, 128), BF16, tla.arch.zN)
                )
                tla.cross_core_wait_flag(ub2l1_rdy, tla.pipes.MTE3, aiv_id=0)
                tla.copy(l1_kr0, ub_kbf_m)
                tla.cross_core_set_flag(ub2l1_done, tla.pipes.MTE3, aiv_id=0)
            else:
                l1_kr1 = tla.make_tensor(
                    tla.recast_ptr(l1 + OFF_QR1, dtype=BF16), tla.make_layout_with_tag((k_oc, 128), BF16, tla.arch.zN)
                )
                tla.cross_core_wait_flag(ub2l1_rdy, tla.pipes.MTE3, aiv_id=1)
                tla.copy(l1_kr1, ub_kbf_m)
                tla.cross_core_set_flag(ub2l1_done, tla.pipes.MTE3, aiv_id=1)

        if sub == 0:
            tla.cross_core_set_flag(qhad_rdy, tla.pipes.SCALAR, aiv_id=0)
        else:
            tla.cross_core_set_flag(qhad_rdy, tla.pipes.SCALAR, aiv_id=1)

        prev_ms = tla.Int32(0)
        prev_mc_v = tla.Int32(0)
        prev_h = tla.Int32(0)
        for s_idx in tla.range(0, n_steps):
            v_ni = tla.Int32(0)
            v_ms = tla.Int32(0)
            v_mc = tla.Int32(0)
            if split_last == 0 or s_idx < n_qt - 1:
                v_qt = qt0 + s_idx
                v_mi = v_qt // num_n_q
                v_ni = ((v_qt % num_n_q) + v_mi) % num_n_q
                v_ms = v_mi * q_mt
                v_mc = T - v_ms
                if v_mc > q_mt:
                    v_mc = q_mt
            else:
                v_qt = qt1 - 1
                v_mi = v_qt // num_n_q
                v_ni = ((v_qt % num_n_q) + v_mi) % num_n_q
                if s_idx == n_qt - 1:
                    v_ms = v_mi * q_mt
                    v_mc = tla.Int32(128)
                else:
                    v_ms = v_mi * q_mt + 128
                    v_mc = last_m_cnt - 128
            v_h = v_ni * 2 + sub
            v_mcube = ((v_mc + 15) // 16) * 16

            if (v_ms < cur_sin_ms) or ((v_ms + v_mc) > cur_sin_end):
                load_mc = T - v_ms
                if load_mc > q_mt:
                    load_mc = q_mt
                tla.set_flag(f_v2m2)
                tla.wait_flag(f_v2m2)
                tla.copy(
                    _row(ub_sin_ptr, 1, load_mc * 64, load_mc * 64),
                    _row(rope_sin.ptr + v_ms.to(tla.Int64) * tla.Int64(64), 1, load_mc * 64, load_mc * 64),
                )
                tla.copy(
                    _row(ub_cos_ptr, 1, load_mc * 64, load_mc * 64),
                    _row(rope_cos.ptr + v_ms.to(tla.Int64) * tla.Int64(64), 1, load_mc * 64, load_mc * 64),
                )
                tla.set_flag(f_m2v)
                cur_sin_ms = v_ms
                cur_sin_end = v_ms + load_mc
                if sub == 0:
                    tla.cross_core_wait_flag(qproj_done, tla.pipes.VECTOR, aiv_id=0)
                else:
                    tla.cross_core_wait_flag(qproj_done, tla.pipes.VECTOR, aiv_id=1)
                tla.wait_flag(f_m2v)
            else:
                if sub == 0:
                    tla.cross_core_wait_flag(qproj_done, tla.pipes.VECTOR, aiv_id=0)
                else:
                    tla.cross_core_wait_flag(qproj_done, tla.pipes.VECTOR, aiv_id=1)

            sin_off = (v_ms - cur_sin_ms) * 64
            # Double-buffered 128+128 half-tile Q_RoPE + UB->L1
            if v_mc > 128:
                v_bot = v_mc - 128
                v_bot_c = v_mcube - 128
                _rope64_rows_ub_2x(ub_qp_ptr, ub_sin_ptr + sin_off, ub_cos_ptr + sin_off, tla.Int32(128))
                tla.set_flag(f_v2m3)
                tla.wait_flag(f_v2m3)
                if sub == 0:
                    l1_qr_t = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_QR0, dtype=BF16),
                        tla.make_layout_with_tag((v_mcube, 128), BF16, tla.arch.zN),
                    )
                    tla.cross_core_wait_flag(ub2l1_rdy, tla.pipes.MTE3, aiv_id=0)
                    tla.copy(_sub(l1_qr_t, 0, 0, 128, 128), _row(ub_qp_ptr, 128, 128, 128))
                else:
                    l1_qr_t = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_QR1, dtype=BF16),
                        tla.make_layout_with_tag((v_mcube, 128), BF16, tla.arch.zN),
                    )
                    tla.cross_core_wait_flag(ub2l1_rdy, tla.pipes.MTE3, aiv_id=1)
                    tla.copy(_sub(l1_qr_t, 0, 0, 128, 128), _row(ub_qp_ptr, 128, 128, 128))
                _rope64_rows_ub_2x(
                    ub_qp_ptr + 128 * 128, ub_sin_ptr + sin_off + 128 * 64, ub_cos_ptr + sin_off + 128 * 64, v_bot
                )
                tla.set_flag(f_v2m3_b)
                tla.wait_flag(f_v2m3_b)
                if sub == 0:
                    l1_qr_b = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_QR0, dtype=BF16),
                        tla.make_layout_with_tag((v_mcube, 128), BF16, tla.arch.zN),
                    )
                    tla.copy(_sub(l1_qr_b, 128, 0, v_bot_c, 128), _row(ub_qp_ptr + 128 * 128, v_bot_c, 128, 128))
                    tla.cross_core_set_flag(ub2l1_done, tla.pipes.MTE3, aiv_id=0)
                    tla.cross_core_set_flag(qproj_rdy, tla.pipes.MTE3, aiv_id=0)
                else:
                    l1_qr_b = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_QR1, dtype=BF16),
                        tla.make_layout_with_tag((v_mcube, 128), BF16, tla.arch.zN),
                    )
                    tla.copy(_sub(l1_qr_b, 128, 0, v_bot_c, 128), _row(ub_qp_ptr + 128 * 128, v_bot_c, 128, 128))
                    tla.cross_core_set_flag(ub2l1_done, tla.pipes.MTE3, aiv_id=1)
                    tla.cross_core_set_flag(qproj_rdy, tla.pipes.MTE3, aiv_id=1)
            else:
                _rope64_rows_ub_2x(ub_qp_ptr, ub_sin_ptr + sin_off, ub_cos_ptr + sin_off, v_mc)
                tla.set_flag(f_v2m3)
                tla.wait_flag(f_v2m3)
                ub_qp_mat = _row(ub_qp_ptr, v_mcube, 128, 128)
                if sub == 0:
                    l1_qr = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_QR0, dtype=BF16),
                        tla.make_layout_with_tag((v_mcube, 128), BF16, tla.arch.zN),
                    )
                    tla.cross_core_wait_flag(ub2l1_rdy, tla.pipes.MTE3, aiv_id=0)
                    tla.copy(l1_qr, ub_qp_mat)
                    tla.cross_core_set_flag(ub2l1_done, tla.pipes.MTE3, aiv_id=0)
                    tla.cross_core_set_flag(qproj_rdy, tla.pipes.MTE3, aiv_id=0)
                else:
                    l1_qr = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_QR1, dtype=BF16),
                        tla.make_layout_with_tag((v_mcube, 128), BF16, tla.arch.zN),
                    )
                    tla.cross_core_wait_flag(ub2l1_rdy, tla.pipes.MTE3, aiv_id=1)
                    tla.copy(l1_qr, ub_qp_mat)
                    tla.cross_core_set_flag(ub2l1_done, tla.pipes.MTE3, aiv_id=1)
                    tla.cross_core_set_flag(qproj_rdy, tla.pipes.MTE3, aiv_id=1)

            # wp_mode == 2: release dedicated UB_WP_TMP immediately BEFORE Q_MXQuant
            if wp_mode == 2 and s_idx < wp_int_cnt:
                v_wi_t = s_idx // wp_spt
                v_wi_ks = s_idx % wp_spt
                v_wi_m0 = kt0 + v_wi_t * wp_tile_m
                v_wi_mc = k_tot - v_wi_t * wp_tile_m
                if v_wi_mc > wp_tile_m:
                    v_wi_mc = wp_tile_m
                if sub == 0:
                    tla.cross_core_wait_flag(wpub_done, tla.pipes.VECTOR, aiv_id=0)
                else:
                    tla.cross_core_wait_flag(wpub_done, tla.pipes.VECTOR, aiv_id=1)
                if v_wi_ks == 0:
                    tla.wait_flag(f_wp_m3v)
                _wp_accum_ub16(ub_wp_acc, ub_wp_tmp, v_wi_mc, tla.Int32(1) if v_wi_ks == 0 else tla.Int32(0))
                if (s_idx + 1 < wp_int_cnt) or (rem_has_partial == 1 and s_idx + 1 == wp_int_cnt):
                    if sub == 0:
                        tla.cross_core_set_flag(wpub_rdy, tla.pipes.VECTOR, aiv_id=0)
                    else:
                        tla.cross_core_set_flag(wpub_rdy, tla.pipes.VECTOR, aiv_id=1)
                if v_wi_ks + 1 == wp_spt:
                    tla.set_flag(f_wp_v2m3)
                    tla.wait_flag(f_wp_v2m3)
                    tla.copy(
                        _row(
                            weights_out.ptr
                            + (v_wi_m0.to(tla.Int64) * tla.Int64(WP_N) + sub.to(tla.Int64) * tla.Int64(16)),
                            v_wi_mc,
                            16,
                            WP_N,
                        ),
                        _row(ub_wp_acc, v_wi_mc, 16, 16),
                    )
                    tla.set_flag(f_wp_m3v)

            if s_idx == 0:
                if k_ovl == 1 and k_ovl_sub > 0:
                    if sub == 0:
                        tla.cross_core_wait_flag(qhad_done, tla.pipes.VECTOR, aiv_id=0)
                    else:
                        tla.cross_core_wait_flag(qhad_done, tla.pipes.VECTOR, aiv_id=1)
                    tla.wait_flag(f_m3v)
                    tla.wait_flag(f_m3v_b)
                    _mx_quant_128_rows_ub_strided_sc(ub_qh_ptr, ub_fp8_ptr, ub_sc_ptr, k_ovl_sub, K_HAD_MAX)
                    if sub == 0:
                        tla.cross_core_set_flag(qhad_rdy, tla.pipes.VECTOR, aiv_id=0)
                    else:
                        tla.cross_core_set_flag(qhad_rdy, tla.pipes.VECTOR, aiv_id=1)
                    tla.set_flag(f_v2m3)
                    tla.wait_flag(f_v2m3)
                    for ki_o in tla.range(0, k_ovl_sub):
                        sk_o = slot_map[kt0_sub + ki_o]
                        if sk_o >= 0:
                            tla.copy(
                                _row(k_cache.ptr + sk_o.to(tla.Int64) * tla.Int64(128), 1, 128, 128),
                                _row(ub_fp8_ptr + ki_o * 128, 1, 128, 128),
                            )
                            tla.copy(
                                _row(k_sc_cache.ptr + sk_o.to(tla.Int64) * tla.Int64(4), 1, 4, 4),
                                _row(ub_sc_ptr + ki_o * 32, 1, 4, 4),
                                tla.params.CopyUbToGmParams(),
                            )
                    tla.set_flag(f_m3v)
                    tla.set_flag(f_m3v_b)
            else:
                if sub == 0:
                    tla.cross_core_wait_flag(qhad_done, tla.pipes.VECTOR, aiv_id=0)
                else:
                    tla.cross_core_wait_flag(qhad_done, tla.pipes.VECTOR, aiv_id=1)
                # Quarter-tile 64-row double-buffered Q_MXQuant + UB->GM (75% MTE3 hidden!)
                n_q64 = (prev_mc_v + 63) // 64
                for q64_i in tla.range(0, n_q64):
                    qr_off = q64_i * 64
                    qr_cnt = prev_mc_v - qr_off
                    if qr_cnt > 64:
                        qr_cnt = tla.Int32(64)
                    if q64_i % 2 == 0:
                        tla.wait_flag(f_m3v)
                        _mx_quant_128_rows_ub_strided_sc(ub_qh_ptr + qr_off * 128, ub_fp8_ptr, ub_sc_ptr, qr_cnt, 64)
                        if q64_i + 1 == n_q64:
                            if sub == 0:
                                tla.cross_core_set_flag(qhad_rdy, tla.pipes.VECTOR, aiv_id=0)
                            else:
                                tla.cross_core_set_flag(qhad_rdy, tla.pipes.VECTOR, aiv_id=1)
                        tla.set_flag(f_v2m3)
                        tla.wait_flag(f_v2m3)
                        tla.copy(
                            _row(
                                q_idx_out.ptr
                                + (
                                    (prev_ms + qr_off).to(tla.Int64) * tla.Int64(Q_N)
                                    + prev_h.to(tla.Int64) * tla.Int64(128)
                                ),
                                qr_cnt,
                                128,
                                Q_N,
                            ),
                            _row(ub_fp8_ptr, qr_cnt, 128, 128),
                        )
                        tla.copy(
                            _row(
                                q_sc_out.ptr
                                + (
                                    (prev_ms + qr_off).to(tla.Int64) * tla.Int64(128)
                                    + prev_h.to(tla.Int64) * tla.Int64(4)
                                ),
                                qr_cnt,
                                4,
                                128,
                            ),
                            _row(ub_sc_ptr, qr_cnt, 4, 32),
                            tla.params.CopyUbToGmParams(),
                        )
                        tla.set_flag(f_m3v)
                    else:
                        tla.wait_flag(f_m3v_b)
                        _mx_quant_128_rows_ub_strided_sc(
                            ub_qh_ptr + qr_off * 128, ub_fp8_ptr + 8192, ub_sc_ptr + 2048, qr_cnt, 64
                        )
                        if q64_i + 1 == n_q64:
                            if sub == 0:
                                tla.cross_core_set_flag(qhad_rdy, tla.pipes.VECTOR, aiv_id=0)
                            else:
                                tla.cross_core_set_flag(qhad_rdy, tla.pipes.VECTOR, aiv_id=1)
                        tla.set_flag(f_v2m3_b)
                        tla.wait_flag(f_v2m3_b)
                        tla.copy(
                            _row(
                                q_idx_out.ptr
                                + (
                                    (prev_ms + qr_off).to(tla.Int64) * tla.Int64(Q_N)
                                    + prev_h.to(tla.Int64) * tla.Int64(128)
                                ),
                                qr_cnt,
                                128,
                                Q_N,
                            ),
                            _row(ub_fp8_ptr + 8192, qr_cnt, 128, 128),
                        )
                        tla.copy(
                            _row(
                                q_sc_out.ptr
                                + (
                                    (prev_ms + qr_off).to(tla.Int64) * tla.Int64(128)
                                    + prev_h.to(tla.Int64) * tla.Int64(4)
                                ),
                                qr_cnt,
                                4,
                                128,
                            ),
                            _row(ub_sc_ptr + 2048, qr_cnt, 4, 32),
                            tla.params.CopyUbToGmParams(),
                        )
                        tla.set_flag(f_m3v_b)

            # wp_mode == 1: run _wp_accum_ub16 AFTER Q_MXQuant so qhad_rdy releases earlier!
            if wp_mode == 1 and s_idx < wp_int_cnt:
                v1_wi_t = s_idx // wp_spt
                v1_wi_ks = s_idx % wp_spt
                v1_wi_m0 = kt0 + v1_wi_t * wp_tile_m
                v1_wi_mc = k_tot - v1_wi_t * wp_tile_m
                if v1_wi_mc > wp_tile_m:
                    v1_wi_mc = wp_tile_m
                if sub == 0:
                    tla.cross_core_wait_flag(wpub_done, tla.pipes.VECTOR, aiv_id=0)
                else:
                    tla.cross_core_wait_flag(wpub_done, tla.pipes.VECTOR, aiv_id=1)
                if v1_wi_ks == 0:
                    tla.wait_flag(f_wp_m3v)
                _wp_accum_ub16(ub_wp_acc, ub_wp_tmp, v1_wi_mc, tla.Int32(1) if v1_wi_ks == 0 else tla.Int32(0))
                if (s_idx + 1 < wp_int_cnt) or (rem_has_partial == 1 and s_idx + 1 == wp_int_cnt):
                    if sub == 0:
                        tla.cross_core_set_flag(wpub_rdy, tla.pipes.VECTOR, aiv_id=0)
                    else:
                        tla.cross_core_set_flag(wpub_rdy, tla.pipes.VECTOR, aiv_id=1)
                if v1_wi_ks + 1 == wp_spt:
                    tla.set_flag(f_wp_v2m3)
                    tla.wait_flag(f_wp_v2m3)
                    tla.copy(
                        _row(
                            weights_out.ptr
                            + (v1_wi_m0.to(tla.Int64) * tla.Int64(WP_N) + sub.to(tla.Int64) * tla.Int64(16)),
                            v1_wi_mc,
                            16,
                            WP_N,
                        ),
                        _row(ub_wp_acc, v1_wi_mc, 16, 16),
                    )
                    tla.set_flag(f_wp_m3v)

            prev_ms = v_ms
            prev_mc_v = v_mc
            prev_h = v_h

        # Final Q_MXQuant(last) — reads UB_QP via qproj_done/qproj_rdy, 1-shot 128-row
        if n_steps > 0:
            if sub == 0:
                tla.cross_core_wait_flag(qproj_done, tla.pipes.VECTOR, aiv_id=0)
            else:
                tla.cross_core_wait_flag(qproj_done, tla.pipes.VECTOR, aiv_id=1)
            tla.wait_flag(f_m3v)
            tla.wait_flag(f_m3v_b)
            _mx_quant_128_rows_ub_strided_sc(
                ub_qp_ptr + (prev_mc_v - prev_mc_v), ub_fp8_ptr, ub_sc_ptr, prev_mc_v, K_HAD_MAX
            )
            if sub == 0:
                tla.cross_core_set_flag(qproj_rdy, tla.pipes.VECTOR, aiv_id=0)
            else:
                tla.cross_core_set_flag(qproj_rdy, tla.pipes.VECTOR, aiv_id=1)
            tla.set_flag(f_v2m3)
            tla.wait_flag(f_v2m3)
            tla.copy(
                _row(
                    q_idx_out.ptr + (prev_ms.to(tla.Int64) * tla.Int64(Q_N) + prev_h.to(tla.Int64) * tla.Int64(128)),
                    prev_mc_v,
                    128,
                    Q_N,
                ),
                _row(ub_fp8_ptr, prev_mc_v, 128, 128),
            )
            tla.copy(
                _row(
                    q_sc_out.ptr + (prev_ms.to(tla.Int64) * tla.Int64(128) + prev_h.to(tla.Int64) * tla.Int64(4)),
                    prev_mc_v,
                    4,
                    128,
                ),
                _row(ub_sc_ptr, prev_mc_v, 4, 32),
                tla.params.CopyUbToGmParams(),
            )
            tla.set_flag(f_m3v)
            tla.set_flag(f_m3v_b)

        k_tail_sub = k_ovl_sub if k_ovl == 1 else tla.Int32(0)
        if k_tail_sub < k_sub_tot:
            tla.copy(_row(ub_lng_ptr, 1, 128, 128), _row(ln_gamma.ptr, 1, 128, 128))
            tla.copy(_row(ub_lnb_ptr, 1, 128, 128), _row(ln_beta.ptr, 1, 128, 128))
            tla.set_flag(f_m2v)
            tla.wait_flag(f_m2v)
            for koff_s3 in tla.range(k_tail_sub, k_sub_tot, K_HAD_MAX):
                kc_s3 = k_sub_tot - koff_s3
                if kc_s3 > K_HAD_MAX:
                    kc_s3 = tla.Int32(K_HAD_MAX)
                kc_s3_c = ((kc_s3 + 15) // 16) * 16
                tla.set_flag(f_m3m2)
                for k_sub in tla.range(0, kc_s3, K_VEC_CHUNK):
                    cnt_s3 = kc_s3 - k_sub
                    if cnt_s3 > K_VEC_CHUNK:
                        cnt_s3 = tla.Int32(K_VEC_CHUNK)
                    tok_s3 = kt0_sub + koff_s3 + k_sub
                    tla.wait_flag(f_m3m2)
                    tla.copy(
                        _row(ub_kw_ptr, 1, cnt_s3 * Q_DIM, cnt_s3 * Q_DIM),
                        _row(ws_kw.ptr + tok_s3.to(tla.Int64) * tla.Int64(Q_DIM), 1, cnt_s3 * Q_DIM, cnt_s3 * Q_DIM),
                    )
                    tla.copy(
                        _row(ub_ksin_ptr, 1, cnt_s3 * 64, cnt_s3 * 64),
                        _row(rope_sin.ptr + tok_s3.to(tla.Int64) * tla.Int64(64), 1, cnt_s3 * 64, cnt_s3 * 64),
                    )
                    tla.copy(
                        _row(ub_kcos_ptr, 1, cnt_s3 * 64, cnt_s3 * 64),
                        _row(rope_cos.ptr + tok_s3.to(tla.Int64) * tla.Int64(64), 1, cnt_s3 * 64, cnt_s3 * 64),
                    )
                    tla.set_flag(f_m2v)
                    tla.wait_flag(f_m2v)
                    _k_only_ln_rope_and_zero_ub(
                        ub_kw_ptr,
                        ub_lng_ptr,
                        ub_lnb_ptr,
                        ub_kbf_ptr + k_sub * 128,
                        ub_ksin_ptr,
                        ub_kcos_ptr,
                        cnt_s3,
                        ln_eps,
                    )
                    tla.set_flag(f_v2m3)
                    tla.wait_flag(f_v2m3)
                    tla.set_flag(f_m3m2)
                tla.wait_flag(f_m3m2)
                ub_kbf_m3 = _row(ub_kbf_ptr, kc_s3_c, 128, 128)
                if sub == 0:
                    l1_kr = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_QR0, dtype=BF16),
                        tla.make_layout_with_tag((kc_s3_c, 128), BF16, tla.arch.zN),
                    )
                    tla.cross_core_wait_flag(ub2l1_rdy, tla.pipes.MTE3, aiv_id=0)
                    tla.copy(l1_kr, ub_kbf_m3)
                    tla.cross_core_set_flag(ub2l1_done, tla.pipes.MTE3, aiv_id=0)
                    tla.cross_core_wait_flag(qhad_done, tla.pipes.VECTOR, aiv_id=0)
                else:
                    l1_kr = tla.make_tensor(
                        tla.recast_ptr(l1 + OFF_QR1, dtype=BF16),
                        tla.make_layout_with_tag((kc_s3_c, 128), BF16, tla.arch.zN),
                    )
                    tla.cross_core_wait_flag(ub2l1_rdy, tla.pipes.MTE3, aiv_id=1)
                    tla.copy(l1_kr, ub_kbf_m3)
                    tla.cross_core_set_flag(ub2l1_done, tla.pipes.MTE3, aiv_id=1)
                    tla.cross_core_wait_flag(qhad_done, tla.pipes.VECTOR, aiv_id=1)
                tla.wait_flag(f_m3v)
                tla.wait_flag(f_m3v_b)
                _mx_quant_128_rows_ub_strided_sc(ub_qh_ptr, ub_fp8_ptr, ub_sc_ptr, kc_s3, K_HAD_MAX)
                if sub == 0:
                    tla.cross_core_set_flag(qhad_rdy, tla.pipes.VECTOR, aiv_id=0)
                else:
                    tla.cross_core_set_flag(qhad_rdy, tla.pipes.VECTOR, aiv_id=1)
                tla.set_flag(f_v2m3)
                tla.wait_flag(f_v2m3)
                for ki_s in tla.range(0, kc_s3):
                    slot_k = slot_map[kt0_sub + koff_s3 + ki_s]
                    if slot_k >= 0:
                        tla.copy(
                            _row(k_cache.ptr + slot_k.to(tla.Int64) * tla.Int64(128), 1, 128, 128),
                            _row(ub_fp8_ptr + ki_s * 128, 1, 128, 128),
                        )
                        tla.copy(
                            _row(k_sc_cache.ptr + slot_k.to(tla.Int64) * tla.Int64(4), 1, 4, 4),
                            _row(ub_sc_ptr + ki_s * 32, 1, 4, 4),
                            tla.params.CopyUbToGmParams(),
                        )
                tla.set_flag(f_m3v)
                tla.set_flag(f_m3v_b)

        if use_wpub == 1 and rem_has_partial == 1 and n_steps > 0:
            if sub == 0:
                tla.cross_core_wait_flag(wpub_done, tla.pipes.VECTOR, aiv_id=0)
            else:
                tla.cross_core_wait_flag(wpub_done, tla.pipes.VECTOR, aiv_id=1)
            _wp_accum_ub16(ub_wp_acc, ub_wp_tmp, part_mc, tla.Int32(0))
            tla.set_flag(f_wp_v2m3)
            tla.wait_flag(f_wp_v2m3)
            tla.copy(
                _row(
                    weights_out.ptr + (part_m0.to(tla.Int64) * tla.Int64(WP_N) + sub.to(tla.Int64) * tla.Int64(16)),
                    part_mc,
                    16,
                    WP_N,
                ),
                _row(ub_wp_acc, part_mc, 16, 16),
            )
            tla.set_flag(f_wp_m3v)

        tla.wait_flag(f_m3v)
        tla.wait_flag(f_m3v_b)
        tla.wait_flag(f_wp_m3v)
        if sub == 0:
            tla.cross_core_wait_flag(ub2l1_rdy, tla.pipes.MTE3, aiv_id=0)
        else:
            tla.cross_core_wait_flag(ub2l1_rdy, tla.pipes.MTE3, aiv_id=1)
        tla.pipe_barrier(tla.pipes.ALL)
