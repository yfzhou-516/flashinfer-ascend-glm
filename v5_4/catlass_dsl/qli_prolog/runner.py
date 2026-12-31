"""Host compilation, zero-view fast ABI launch, and workspace management for GLM V5 QLI prolog."""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess
from threading import Lock, RLock

from flashinfer import config
from flashinfer.catlass_dsl._launcher import PreparedLaunch
from flashinfer.catlass_dsl.models.glm_v5._attention_cores import attention_cores
from flashinfer.catlass_dsl.models.glm_v5._capture import launch_owners
from flashinfer.operators.models.glm_v5.qli_prolog.operator import KW_WIDTH, Q_HEADS
from flashinfer.runtime.targets import canonical_soc_model

_NPU_ARCH = "--npu-arch 3510"
_NUM_TENSORS = 22
# Tiny-decode 1-slice W_K requires wk_k_len <= 256 (H/256 = 24 cores min) and at least
# 1 Q-head per core (Q_HEADS = 32 max); any other core count uses the general decode kernel.
_TINY_DECODE_MAX_T = 128
_TINY_DECODE_MIN_CORES = 24
_TINY_DECODE_MAX_CORES = Q_HEADS
_PREFILL_T_THRESHOLD = 768

_GM13 = struct.Struct("<13Q")
_GM5 = struct.Struct("<5Q")
_PAIR_Q = struct.Struct("<QQ")
_ONE_Q = struct.Struct("<Q")
_SCALARS = struct.Struct("<if")

_LOCK = RLock()
_FALLBACK_LOCK = Lock()
_HANDLES = {}  # (dev_idx, mode) -> _CompiledHandle (tiny_decode / decode / prefill binaries per device)
_HW_CORES = {}  # dev_idx -> (physical_cubes, physical_vectors)
_VERIFIED_SOC = set()  # dev_idx already verified as Ascend950
_C_FALLBACK = None  # (submit_payload_fn, submit_fast_fn)

_ORIG_ATTENTION_CORES = attention_cores
_ORIG_JIT_DISABLED = config.jit_disabled


def _make_jit_disabled_reader():
    data = getattr(os.environ, "_data", None)
    encode_k = getattr(os.environ, "encodekey", None)
    encode_v = getattr(os.environ, "encodevalue", None)
    if isinstance(data, dict) and callable(encode_k) and callable(encode_v):
        try:
            key = encode_k("FLASHINFER_NPU_JIT_DISABLE")
            val_one = encode_v("1")
        except Exception:
            key = None
        if key is not None:
            get = data.get
            return lambda: get(key) == val_one
    return config.jit_disabled


_JIT_DISABLED_RAW = _make_jit_disabled_reader()

_NPU_READY = False
_TORCH = None
_U8_DTYPE = None
_F32_DTYPE = None
_IS_CAPTURING = None
_GET_CUR_DEV_C = None
_GET_CUR_STREAM_C = None
_GET_DEV_LIMIT_C = None
_GET_STM_LIMIT_C = None
_ORIG_GET_DEV_LIMIT = None
_ORIG_GET_STM_LIMIT = None
_ORIG_CURRENT_STREAM = None


def _init_npu_runtime():
    global _NPU_READY, _TORCH, _U8_DTYPE, _F32_DTYPE, _IS_CAPTURING  # pylint: disable=global-statement
    global _GET_CUR_DEV_C, _GET_CUR_STREAM_C, _GET_DEV_LIMIT_C, _GET_STM_LIMIT_C  # pylint: disable=global-statement
    global _ORIG_GET_DEV_LIMIT, _ORIG_GET_STM_LIMIT, _ORIG_CURRENT_STREAM  # pylint: disable=global-statement
    import torch
    import torch_npu

    _TORCH = torch
    _U8_DTYPE = torch.uint8
    _F32_DTYPE = torch.float32
    _IS_CAPTURING = torch.npu.is_current_stream_capturing
    c_mod = getattr(torch_npu, "_C", None)
    _GET_CUR_DEV_C = getattr(c_mod, "_npu_getDevice", None)
    _GET_CUR_STREAM_C = getattr(c_mod, "_npu_getCurrentStream", None)
    _GET_DEV_LIMIT_C = getattr(c_mod, "_npu_get_device_res_limit", None)
    _GET_STM_LIMIT_C = getattr(c_mod, "_npu_get_stream_res_limit", None)
    _ORIG_GET_DEV_LIMIT = getattr(torch.npu, "get_device_limit", None)
    _ORIG_GET_STM_LIMIT = getattr(torch.npu, "get_stream_limit", None)
    _ORIG_CURRENT_STREAM = getattr(torch.npu, "current_stream", None)
    _NPU_READY = True


def _query_cube_cores(dev, dev_idx: int) -> int:
    """Dynamically query live Cube core budget on the active stream (~0.57 us via C bindings)."""
    npu = _TORCH.npu
    if (
        attention_cores is _ORIG_ATTENTION_CORES
        and _GET_CUR_STREAM_C is not None
        and _GET_DEV_LIMIT_C is not None
        and _GET_STM_LIMIT_C is not None
        and getattr(npu, "get_device_limit", None) is _ORIG_GET_DEV_LIMIT
        and getattr(npu, "get_stream_limit", None) is _ORIG_GET_STM_LIMIT
        and getattr(npu, "current_stream", None) is _ORIG_CURRENT_STREAM
    ):
        hw = _HW_CORES.get(dev_idx)
        if hw is None:
            props = npu.get_device_properties(dev)
            hw_c = int(props.cube_core_num)
            hw_v = int(getattr(props, "vector_core_num", 2 * hw_c))
            hw = (hw_c, hw_v)
            _HW_CORES[dev_idx] = hw
        cubes, vectors = hw
        dc = _GET_DEV_LIMIT_C(dev_idx, 0)
        dv = _GET_DEV_LIMIT_C(dev_idx, 1)
        sid, didx, dtype = _GET_CUR_STREAM_C(dev_idx)
        sc = _GET_STM_LIMIT_C(sid, didx, dtype, 0)
        sv = _GET_STM_LIMIT_C(sid, didx, dtype, 1)
        if 0 < dc < cubes:
            cubes = dc
        if 0 < dv < vectors:
            vectors = dv
        if 0 < sc < cubes:
            cubes = sc
        if 0 < sv < vectors:
            vectors = sv
        mixed = cubes if cubes <= (vectors >> 1) else (vectors >> 1)
        if mixed < 1:
            raise RuntimeError("GLM sparse attention needs at least one Cube and two Vector cores")
        return mixed
    mixed, _ = attention_cores(npu, dev)
    return mixed


# Minimal zero-Python.h C-ABI fallback for stripped runtime containers where PreparedLaunch
# cannot compile pybind11 launcher.cpp. Preserves OpCommand::RunOpApiV2 + NPUGraph support
# and patches all 18 tensor descriptors + (T, ln_eps) directly in C++ with zero Python loops.
_C_FALLBACK_SRC = r"""
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>

#include <acl/acl_rt.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

extern "C" {

int qli_prolog_submit_c(
    const char* name,
    uintptr_t handle,
    uint32_t blocks,
    const void* payload_data,
    size_t payload_len
) {
    if (!handle || blocks == 0 || !payload_data || payload_len == 0) {
        return -1;
    }
    auto stream = c10_npu::getCurrentNPUStream();
    auto raw = stream.stream(false);
    std::string data(reinterpret_cast<const char*>(payload_data), payload_len);
    auto enqueue = [handle, blocks, raw, data = std::move(data)]() mutable -> int {
        return aclrtLaunchKernelWithHostArgs(
            reinterpret_cast<aclrtFuncHandle>(handle),
            blocks, raw, nullptr, data.data(), data.size(), nullptr, 0);
    };
    at_npu::native::OpCommand::RunOpApiV2(std::string(name), enqueue);
    return 0;
}

int qli_prolog_submit_fast_c(
    const char* name,
    uintptr_t handle,
    uint32_t blocks,
    const void* template_data,
    size_t template_len,
    size_t step,
    int32_t T,
    float ln_eps,
    uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3, uint64_t p4,
    uint64_t p5, uint64_t p6, uint64_t p7, uint64_t p8, uint64_t p9,
    uint64_t p10, uint64_t p11, uint64_t p12, uint64_t p13, uint64_t p14,
    uint64_t p15, uint64_t p16, uint64_t p17, uint64_t p18, uint64_t p19,
    uint64_t p20, uint64_t p21,
    uint64_t n20, uint64_t n21
) {
    if (!handle || blocks == 0 || (step != 40 && step != 104) ||
        template_len != 22 * step + 8) {
        return -1;
    }
    const uint64_t tu = static_cast<uint64_t>(T);
    const uint64_t ptrs[22] = {
        p0, p1, p2, p3, p4, p5, p6, p7, p8, p9,
        p10, p11, p12, p13, p14, p15, p16, p17, p18, p19, p20, p21
    };
    const uint64_t numels[22] = {
        tu * 6144ULL,      // 0: hidden
        tu * 6144ULL,      // 1: hidden_fp8
        tu * 192ULL,       // 2: hidden_scale
        tu * 2048ULL,      // 3: q_norm
        tu * 64ULL,        // 4: q_norm_scale
        6144ULL * 128ULL,  // 5: w_k
        192ULL * 128ULL,   // 6: s_wk
        6144ULL * 32ULL,   // 7: weight_proj
        2048ULL * 4096ULL, // 8: w_q_nz
        64ULL * 4096ULL,   // 9: s_wq
        128ULL,            // 10: ln_gamma
        128ULL,            // 11: ln_beta
        tu * 64ULL,        // 12: rope_sin
        tu * 64ULL,        // 13: rope_cos
        128ULL * 128ULL,   // 14: hadamard
        tu,                // 15: slot_map
        tu * 160ULL,       // 16: ws_kw
        tu * 32ULL,        // 17: weights_out
        tu * 4096ULL,      // 18: q_idx_out
        tu * 128ULL,       // 19: q_sc_out
        n20,               // 20: k_cache
        n21                // 21: k_sc_cache
    };
    std::string data(reinterpret_cast<const char*>(template_data), template_len);
    char* base = data.data();
    for (size_t i = 0; i < 22; ++i) {
        char* slot = base + i * step;
        const uint64_t addr = ptrs[i];
        const uint64_t n = numels[i];
        std::memcpy(slot, &addr, sizeof(addr));
        std::memcpy(slot + 8, &addr, sizeof(addr));
        std::memcpy(slot + 24, &n, sizeof(n));
        if (step == 104) {
            std::memcpy(slot + 88, &n, sizeof(n));
        }
    }
    char* sc = base + 22 * step;
    std::memcpy(sc, &T, sizeof(T));
    std::memcpy(sc + 4, &ln_eps, sizeof(ln_eps));

    auto stream = c10_npu::getCurrentNPUStream();
    auto raw = stream.stream(false);
    auto enqueue = [handle, blocks, raw, data = std::move(data)]() mutable -> int {
        return aclrtLaunchKernelWithHostArgs(
            reinterpret_cast<aclrtFuncHandle>(handle),
            blocks, raw, nullptr, data.data(), data.size(), nullptr, 0);
    };
    at_npu::native::OpCommand::RunOpApiV2(std::string(name), enqueue);
    return 0;
}

}  // extern "C"
"""


def _load_c_fallback():
    """Compile and cache the zero-Python.h C-ABI launcher when PreparedLaunch is unavailable."""
    global _C_FALLBACK  # pylint: disable=global-statement
    if _C_FALLBACK is not None:
        return _C_FALLBACK
    with _FALLBACK_LOCK:
        if _C_FALLBACK is not None:
            return _C_FALLBACK
        import torch
        from torch.utils.cpp_extension import include_paths, library_paths

        from flashinfer._cxx import cxx_standard
        from flashinfer.aclnn.build import torch_npu_root

        compiler = shutil.which("c++")
        cann_root = os.environ.get("ASCEND_HOME_PATH")
        if compiler is None or not cann_root:
            raise RuntimeError("CATLASS DSL launcher fallback requires c++ and ASCEND_HOME_PATH")
        cann = Path(cann_root).resolve(strict=True)
        npu = torch_npu_root()

        cache_dir = Path(os.environ.get("FLASHINFER_CACHE_DIR", Path.home() / ".cache" / "flashinfer")) / "jit"
        cache_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(
            (_C_FALLBACK_SRC + str(cann) + str(int(torch.compiled_with_cxx11_abi()))).encode("utf-8")
        ).hexdigest()[:16]
        so_path = cache_dir / f"libqli_prolog_c_launcher_{digest}.so"
        if not so_path.exists():
            tmp_cpp = cache_dir / f".qli_prolog_c_launcher_{digest}_{os.getpid()}.cpp"
            tmp_so = cache_dir / f".libqli_prolog_c_launcher_{digest}_{os.getpid()}.so"
            tmp_cpp.write_text(_C_FALLBACK_SRC, encoding="utf-8")
            includes = [*include_paths(), npu / "include", cann / "include"]
            libraries = [*library_paths(), npu / "lib", cann / "lib64"]
            cmd = [
                compiler,
                "-std=" + cxx_standard(compiler),
                "-O2",
                "-g0",
                "-fPIC",
                "-shared",
                f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
                str(tmp_cpp),
                "-o",
                str(tmp_so),
                *(f"-I{p}" for p in includes),
                *(f"-L{p}" for p in libraries),
                "-ltorch",
                "-ltorch_cpu",
                "-lc10",
                "-ltorch_npu",
                "-lascendcl",
            ]
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if res.returncode != 0:
                    raise RuntimeError(f"QLI prolog C-ABI launcher compilation failed:\n{res.stderr}")
                os.replace(tmp_so, so_path)
            finally:
                tmp_cpp.unlink(missing_ok=True)
                tmp_so.unlink(missing_ok=True)
        lib = ctypes.CDLL(str(so_path))
        fn_raw = lib.qli_prolog_submit_c
        fn_raw.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t]
        fn_raw.restype = ctypes.c_int

        fn_fast = lib.qli_prolog_submit_fast_c
        fn_fast.argtypes = [
            ctypes.c_char_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_int32,
            ctypes.c_float,
            *([ctypes.c_uint64] * 24),
        ]
        fn_fast.restype = ctypes.c_int
        _C_FALLBACK = (fn_raw, fn_fast)
        return _C_FALLBACK


def _pack_flat_payload(step: int, ptrs_nums, tokens: int, ln_eps: float) -> bytes:
    layout = _GM13 if step == _GM13.size else _GM5
    buf = bytearray(step * _NUM_TENSORS + 8)
    off = 0
    if step == _GM13.size:
        for ptr, numel in ptrs_nums:
            layout.pack_into(buf, off, ptr, ptr, 0, numel, 1, 1, 1, 1, 1, 1, 1, numel, 1)
            off += step
    else:
        for ptr, numel in ptrs_nums:
            layout.pack_into(buf, off, ptr, ptr, 0, numel, 1)
            off += step
    _SCALARS.pack_into(buf, off, tokens, ln_eps)
    return bytes(buf)


def _pack_template_104(template: bytes, ptrs, tokens: int, ln_eps: float, n20: int, n21: int) -> bytes:
    """Thread-safe unrolled GM13 (104B/tensor) flat-ABI packet builder skipping constant weight numels."""
    buf = bytearray(template)
    pp = _PAIR_Q.pack_into
    op = _ONE_Q.pack_into
    n_h = tokens * 6144
    n_hsc = tokens * 192
    n_qn = tokens * 2048
    n_qsc = tokens * 64
    n_ws = tokens * 160
    n_w = tokens * 32
    n_qi = tokens * 4096
    n_qis = tokens * 128

    p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15, p16, p17, p18, p19, p20, p21 = ptrs
    pp(buf, 0, p0, p0)
    op(buf, 24, n_h)
    op(buf, 88, n_h)
    pp(buf, 104, p1, p1)
    op(buf, 128, n_h)
    op(buf, 192, n_h)
    pp(buf, 208, p2, p2)
    op(buf, 232, n_hsc)
    op(buf, 296, n_hsc)
    pp(buf, 312, p3, p3)
    op(buf, 336, n_qn)
    op(buf, 400, n_qn)
    pp(buf, 416, p4, p4)
    op(buf, 440, n_qsc)
    op(buf, 504, n_qsc)
    pp(buf, 520, p5, p5)
    pp(buf, 624, p6, p6)
    pp(buf, 728, p7, p7)
    pp(buf, 832, p8, p8)
    pp(buf, 936, p9, p9)
    pp(buf, 1040, p10, p10)
    pp(buf, 1144, p11, p11)
    pp(buf, 1248, p12, p12)
    op(buf, 1272, n_qsc)
    op(buf, 1336, n_qsc)
    pp(buf, 1352, p13, p13)
    op(buf, 1376, n_qsc)
    op(buf, 1440, n_qsc)
    pp(buf, 1456, p14, p14)
    pp(buf, 1560, p15, p15)
    op(buf, 1584, tokens)
    op(buf, 1648, tokens)
    pp(buf, 1664, p16, p16)
    op(buf, 1688, n_ws)
    op(buf, 1752, n_ws)
    pp(buf, 1768, p17, p17)
    op(buf, 1792, n_w)
    op(buf, 1856, n_w)
    pp(buf, 1872, p18, p18)
    op(buf, 1896, n_qi)
    op(buf, 1960, n_qi)
    pp(buf, 1976, p19, p19)
    op(buf, 2000, n_qis)
    op(buf, 2064, n_qis)
    pp(buf, 2080, p20, p20)
    op(buf, 2104, n20)
    op(buf, 2168, n20)
    pp(buf, 2184, p21, p21)
    op(buf, 2208, n21)
    op(buf, 2272, n21)
    _SCALARS.pack_into(buf, 2288, tokens, ln_eps)
    return bytes(buf)


def _pack_template_40(template: bytes, ptrs, tokens: int, ln_eps: float, n20: int, n21: int) -> bytes:
    """Thread-safe unrolled GM5 (40B/tensor) flat-ABI packet builder skipping constant weight numels."""
    buf = bytearray(template)
    pp = _PAIR_Q.pack_into
    op = _ONE_Q.pack_into
    p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15, p16, p17, p18, p19, p20, p21 = ptrs
    pp(buf, 0, p0, p0)
    op(buf, 24, tokens * 6144)
    pp(buf, 40, p1, p1)
    op(buf, 64, tokens * 6144)
    pp(buf, 80, p2, p2)
    op(buf, 104, tokens * 192)
    pp(buf, 120, p3, p3)
    op(buf, 144, tokens * 2048)
    pp(buf, 160, p4, p4)
    op(buf, 184, tokens * 64)
    pp(buf, 200, p5, p5)
    pp(buf, 240, p6, p6)
    pp(buf, 280, p7, p7)
    pp(buf, 320, p8, p8)
    pp(buf, 360, p9, p9)
    pp(buf, 400, p10, p10)
    pp(buf, 440, p11, p11)
    pp(buf, 480, p12, p12)
    op(buf, 504, tokens * 64)
    pp(buf, 520, p13, p13)
    op(buf, 544, tokens * 64)
    pp(buf, 560, p14, p14)
    pp(buf, 600, p15, p15)
    op(buf, 624, tokens)
    pp(buf, 640, p16, p16)
    op(buf, 664, tokens * 160)
    pp(buf, 680, p17, p17)
    op(buf, 704, tokens * 32)
    pp(buf, 720, p18, p18)
    op(buf, 744, tokens * 4096)
    pp(buf, 760, p19, p19)
    op(buf, 784, tokens * 128)
    pp(buf, 800, p20, p20)
    op(buf, 824, n20)
    pp(buf, 840, p21, p21)
    op(buf, 864, n21)
    _SCALARS.pack_into(buf, 880, tokens, ln_eps)
    return bytes(buf)


def _capture_safe_owners(owners):
    if not _IS_CAPTURING():
        return owners
    u8 = _U8_DTYPE
    safe = tuple(t.view(u8) if t.element_size() == 1 and t.dtype is not u8 else t for t in owners)
    return launch_owners(safe)


class _CompiledHandle:
    """Device-bound single compiled binary with verified fast flat-ABI packet builder."""

    __slots__ = (
        "_executor",
        "name",
        "name_bytes",
        "handle",
        "step",
        "template",
        "template_len",
        "pack_fast",
        "pack",
        "prepared",
        "prepared_launch",
        "c_raw",
        "c_fast",
    )

    def __init__(self, compiled, args, tensors, tokens: int, ln_eps: float):
        self._executor = compiled._get_executor()
        self.name = compiled.entrypoint
        self.name_bytes = self.name.encode("utf-8")
        self.handle = int(self._executor.function_handle)
        self.pack = compiled.execution_args.generate_launch_payload
        self.prepared = None
        self.prepared_launch = None
        self.c_raw = None
        self.c_fast = None

        try:
            self.prepared = PreparedLaunch(compiled)
            self.prepared_launch = self.prepared._launch
        except Exception:
            self.c_raw, self.c_fast = _load_c_fallback()

        # Verify flat descriptor layout byte-for-byte once against CATLASS ABI packer.
        payload = self.pack(args)
        self.step = 0
        self.template = None
        self.template_len = 0
        self.pack_fast = None
        ptrs_nums = tuple((t.data_ptr(), t.numel()) for t in tensors)
        for layout in (_GM13, _GM5):
            if len(payload) == layout.size * _NUM_TENSORS + 8:
                if _pack_flat_payload(layout.size, ptrs_nums, tokens, ln_eps) == payload:
                    self.step = layout.size
                    self.template = bytes(payload)
                    self.template_len = len(self.template)
                    self.pack_fast = _pack_template_104 if layout.size == 104 else _pack_template_40
                    break

    def launch_fast_contig(
        self,
        owners,
        ws_buf,
        ws_ptr: int,
        tokens: int,
        ln_eps: float,
        block_num: int,
    ):
        """Zero-view fast launch for contiguous inputs/outputs."""
        (
            hidden,
            hidden_fp8,
            hidden_scale,
            q_norm,
            q_norm_scale,
            w_k,
            s_wk,
            weight_proj,
            w_q_nz,
            s_wq,
            ln_gamma,
            ln_beta,
            rope_sin,
            rope_cos,
            hadamard,
            slot_map,
            w_dst,
            q_idx_dst,
            q_sc_dst,
            k_cache,
            k_sc_cache,
        ) = owners
        if self.c_fast is not None:
            rc = self.c_fast(
                self.name_bytes,
                self.handle,
                block_num,
                self.template,
                self.template_len,
                self.step,
                tokens,
                ln_eps,
                hidden.data_ptr(),
                hidden_fp8.data_ptr(),
                hidden_scale.data_ptr(),
                q_norm.data_ptr(),
                q_norm_scale.data_ptr(),
                w_k.data_ptr(),
                s_wk.data_ptr(),
                weight_proj.data_ptr(),
                w_q_nz.data_ptr(),
                s_wq.data_ptr(),
                ln_gamma.data_ptr(),
                ln_beta.data_ptr(),
                rope_sin.data_ptr(),
                rope_cos.data_ptr(),
                hadamard.data_ptr(),
                slot_map.data_ptr(),
                ws_ptr,
                w_dst.data_ptr(),
                q_idx_dst.data_ptr(),
                q_sc_dst.data_ptr(),
                k_cache.data_ptr(),
                k_sc_cache.data_ptr(),
                k_cache.numel(),
                k_sc_cache.numel(),
            )
            if rc != 0:
                raise RuntimeError(f"QLI prolog C-ABI fast launch failed with code {rc}")
            return

        ptrs = (
            hidden.data_ptr(),
            hidden_fp8.data_ptr(),
            hidden_scale.data_ptr(),
            q_norm.data_ptr(),
            q_norm_scale.data_ptr(),
            w_k.data_ptr(),
            s_wk.data_ptr(),
            weight_proj.data_ptr(),
            w_q_nz.data_ptr(),
            s_wq.data_ptr(),
            ln_gamma.data_ptr(),
            ln_beta.data_ptr(),
            rope_sin.data_ptr(),
            rope_cos.data_ptr(),
            hadamard.data_ptr(),
            slot_map.data_ptr(),
            ws_ptr,
            w_dst.data_ptr(),
            q_idx_dst.data_ptr(),
            q_sc_dst.data_ptr(),
            k_cache.data_ptr(),
            k_sc_cache.data_ptr(),
        )
        payload = self.pack_fast(self.template, ptrs, tokens, ln_eps, k_cache.numel(), k_sc_cache.numel())
        # Same-stream temp ws_buf is intentionally omitted from Eager owners so NPUCachingAllocator
        # reuses it in O(1) without recordStream/aclrtRecordEvent churn; capture still retains it.
        if _IS_CAPTURING():
            owners = _capture_safe_owners((*owners, ws_buf))
        self.prepared_launch(self.name, self.handle, block_num, payload, owners)

    def launch_generic(self, tensors, tokens: int, ln_eps: float, block_num: int):
        if self.step:
            ptrs_nums = tuple((t.data_ptr(), t.numel()) for t in tensors)
            payload = _pack_flat_payload(self.step, ptrs_nums, tokens, ln_eps)
        else:
            from catlass import tla

            views = tuple(tla.from_dlpack(t, layout_tag=tla.arch.RowMajor).mark_layout_dynamic() for t in tensors)
            payload = self.pack((*views, tla.Int32(tokens), tla.Float32(ln_eps)))

        if self.prepared is not None:
            owners = _capture_safe_owners(tensors) if _IS_CAPTURING() else (*tensors[:16], *tensors[17:])
            self.prepared._launch(self.name, self.handle, block_num, payload, owners)
            return

        rc = self.c_raw(self.name_bytes, self.handle, block_num, payload, len(payload))
        if rc != 0:
            raise RuntimeError(f"QLI prolog C-ABI launch failed with code {rc}")


def _as_contiguous(tensor):
    return tensor if tensor.is_contiguous() else tensor.contiguous()


def _as_u8_flat(tensor):
    import torch

    t = _as_contiguous(tensor)
    if t.dtype != torch.uint8:
        t = t.view(torch.uint8)
    return t.reshape(-1)


def _get_handle(dev_idx: int, mode: str, tensors, tokens: int, ln_eps: float) -> _CompiledHandle:
    key = (dev_idx, mode)
    handle = _HANDLES.get(key)
    if handle is not None:
        return handle
    import torch

    if torch.npu.is_current_stream_capturing():
        raise RuntimeError("Warm up flashinfer.glm_v5.qli_prolog before capturing an NPUGraph")
    with _LOCK:
        handle = _HANDLES.get(key)
        if handle is not None:
            return handle
        try:
            from catlass import tla
            from .kernels import qli_prolog_kernel, qli_prolog_prefill_kernel, qli_prolog_tiny_decode_kernel
        except ModuleNotFoundError as exc:
            if exc.name != "catlass":
                raise
            raise RuntimeError("Install the catlass-dsl extra to run glm_v5.qli_prolog") from exc

        if mode == "prefill":
            kernel_fn = qli_prolog_prefill_kernel
        elif mode == "tiny_decode":
            kernel_fn = qli_prolog_tiny_decode_kernel
        else:
            kernel_fn = qli_prolog_kernel
        views = tuple(tla.from_dlpack(t, layout_tag=tla.arch.RowMajor).mark_layout_dynamic() for t in tensors)
        args = (*views, tla.Int32(tokens), tla.Float32(ln_eps))
        compiled = tla.compile(kernel_fn, *views, tla.Int32(tokens), tla.Float32(ln_eps), options=_NPU_ARCH)
        handle = _CompiledHandle(compiled, args, tensors, tokens, ln_eps)
        _HANDLES[key] = handle
        return handle


def _run_on_device(
    hidden,
    hidden_fp8,
    hidden_scale,
    q_norm,
    q_norm_scale,
    w_k,
    s_wk,
    weight_proj,
    w_q_nz,
    s_wq,
    ln_gamma,
    ln_beta,
    rope_sin,
    rope_cos,
    hadamard,
    slot_map,
    k_cache,
    k_sc_cache,
    q_idx_out,
    q_sc_out,
    weights_out,
    dev,
    dev_idx: int,
    tokens: int,
    eps: float,
):
    # Dynamically query physical/stream Cube core budget (never hardcoded, not a user arg).
    cube_cores = _query_cube_cores(dev, dev_idx)
    if tokens >= _PREFILL_T_THRESHOLD:
        mode = "prefill"
    elif tokens <= _TINY_DECODE_MAX_T and _TINY_DECODE_MIN_CORES <= cube_cores <= _TINY_DECODE_MAX_CORES:
        mode = "tiny_decode"
    else:
        mode = "decode"
    # Per-call temporary workspace (zero global cache; managed by PyTorch caching allocator / NPUGraph pool).
    ws_buf = _TORCH.empty((tokens, KW_WIDTH), dtype=_F32_DTYPE, device=dev)
    ws_ptr = ws_buf.data_ptr()
    handle = _HANDLES.get((dev_idx, mode))

    # Ultra-low-overhead zero-view fast path for contiguous inputs & outputs.
    if (
        handle is not None
        and handle.step
        and hidden.is_contiguous()
        and hidden_fp8.is_contiguous()
        and hidden_scale.is_contiguous()
        and q_norm.is_contiguous()
        and q_norm_scale.is_contiguous()
        and w_k.is_contiguous()
        and s_wk.is_contiguous()
        and weight_proj.is_contiguous()
        and w_q_nz.is_contiguous()
        and s_wq.is_contiguous()
        and ln_gamma.is_contiguous()
        and ln_beta.is_contiguous()
        and rope_sin.is_contiguous()
        and rope_cos.is_contiguous()
        and hadamard.is_contiguous()
        and slot_map.is_contiguous()
        and q_idx_out.is_contiguous()
        and q_sc_out.is_contiguous()
        and weights_out.is_contiguous()
    ):
        owners = (
            hidden,
            hidden_fp8,
            hidden_scale,
            q_norm,
            q_norm_scale,
            w_k,
            s_wk,
            weight_proj,
            w_q_nz,
            s_wq,
            ln_gamma,
            ln_beta,
            rope_sin,
            rope_cos,
            hadamard,
            slot_map,
            weights_out,
            q_idx_out,
            q_sc_out,
            k_cache,
            k_sc_cache,
        )
        handle.launch_fast_contig(owners, ws_buf, ws_ptr, tokens, eps, cube_cores)
        return

    # Compile / non-contiguous fallback path.
    q_idx_dst = (
        q_idx_out
        if q_idx_out.is_contiguous()
        else _TORCH.empty(q_idx_out.shape, dtype=q_idx_out.dtype, device=q_idx_out.device)
    )
    q_sc_dst = (
        q_sc_out
        if q_sc_out.is_contiguous()
        else _TORCH.empty(q_sc_out.shape, dtype=q_sc_out.dtype, device=q_sc_out.device)
    )
    w_dst = (
        weights_out
        if weights_out.is_contiguous()
        else _TORCH.empty(weights_out.shape, dtype=weights_out.dtype, device=weights_out.device)
    )

    flat_tensors = (
        _as_contiguous(hidden).reshape(-1),
        _as_u8_flat(hidden_fp8),
        _as_u8_flat(hidden_scale),
        _as_u8_flat(q_norm),
        _as_u8_flat(q_norm_scale),
        _as_u8_flat(w_k),
        _as_u8_flat(s_wk),
        _as_contiguous(weight_proj).reshape(-1),
        _as_u8_flat(w_q_nz),
        _as_u8_flat(s_wq),
        _as_contiguous(ln_gamma).reshape(-1),
        _as_contiguous(ln_beta).reshape(-1),
        _as_contiguous(rope_sin).reshape(-1),
        _as_contiguous(rope_cos).reshape(-1),
        _as_contiguous(hadamard).reshape(-1),
        _as_contiguous(slot_map).reshape(-1),
        ws_buf.reshape(-1),
        w_dst.reshape(-1),
        q_idx_dst.view(_U8_DTYPE).reshape(-1),
        q_sc_dst.view(_U8_DTYPE).reshape(-1),
        k_cache.view(_U8_DTYPE).reshape(-1),
        k_sc_cache.view(_U8_DTYPE).reshape(-1),
    )

    handle = _get_handle(dev_idx, mode, flat_tensors, tokens, eps)
    handle.launch_generic(flat_tensors, tokens, eps, cube_cores)

    if q_idx_dst is not q_idx_out:
        q_idx_out.copy_(q_idx_dst)
    if q_sc_dst is not q_sc_out:
        q_sc_out.copy_(q_sc_dst)
    if w_dst is not weights_out:
        weights_out.copy_(w_dst)


def run(
    hidden,
    hidden_fp8,
    hidden_scale,
    q_norm,
    q_norm_scale,
    w_k,
    s_wk,
    weight_proj,
    w_q_nz,
    s_wq,
    ln_gamma,
    ln_beta,
    rope_sin,
    rope_cos,
    hadamard,
    slot_map,
    k_cache,
    k_sc_cache,
    q_idx_out,
    q_sc_out,
    weights_out,
    *,
    ln_eps=1e-6,
):
    """Execute the single-kernel dynamic-core GLM V5 QLI prolog on the active NPU stream."""
    if not _NPU_READY:
        _init_npu_runtime()

    if _JIT_DISABLED_RAW() if config.jit_disabled is _ORIG_JIT_DISABLED else config.jit_disabled():
        raise RuntimeError("glm_v5.qli_prolog requires CATLASS DSL JIT")
    dev = hidden.device
    if dev.type != "npu":
        raise ValueError("glm_v5.qli_prolog requires Ascend950")
    dev_idx = dev.index
    if dev_idx not in _VERIFIED_SOC:
        if canonical_soc_model(_TORCH.npu.get_device_name(dev)) != "Ascend950":
            raise ValueError("glm_v5.qli_prolog requires Ascend950")
        _VERIFIED_SOC.add(dev_idx)
    if not k_cache.is_contiguous() or not k_sc_cache.is_contiguous():
        raise ValueError("glm_v5.qli_prolog requires contiguous k_cache and k_sc_cache")

    tokens = int(hidden.shape[0])
    eps = float(ln_eps)
    cur_dev = _GET_CUR_DEV_C() if _GET_CUR_DEV_C is not None else _TORCH.npu.current_device()
    if dev_idx == cur_dev:
        _run_on_device(
            hidden,
            hidden_fp8,
            hidden_scale,
            q_norm,
            q_norm_scale,
            w_k,
            s_wk,
            weight_proj,
            w_q_nz,
            s_wq,
            ln_gamma,
            ln_beta,
            rope_sin,
            rope_cos,
            hadamard,
            slot_map,
            k_cache,
            k_sc_cache,
            q_idx_out,
            q_sc_out,
            weights_out,
            dev,
            dev_idx,
            tokens,
            eps,
        )
        return
    with _TORCH.npu.device(dev):
        _run_on_device(
            hidden,
            hidden_fp8,
            hidden_scale,
            q_norm,
            q_norm_scale,
            w_k,
            s_wk,
            weight_proj,
            w_q_nz,
            s_wq,
            ln_gamma,
            ln_beta,
            rope_sin,
            rope_cos,
            hadamard,
            slot_map,
            k_cache,
            k_sc_cache,
            q_idx_out,
            q_sc_out,
            weights_out,
            dev,
            dev_idx,
            tokens,
            eps,
        )
