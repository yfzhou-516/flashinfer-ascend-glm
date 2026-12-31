"""Host compilation, zero-view fast ABI launch, and per-call workspace dispatch for GLM V5 atten_epilogue."""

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
from flashinfer.operators.models.glm_v5.atten_epilogue.operator import (
    U_DIM,
    U_SC,
    WO_N_BLOCKS,
)
from flashinfer.runtime.targets import canonical_soc_model

_NPU_ARCH = "--npu-arch 3510"
_NUM_TENSORS = 7
_PREFILL_MIN_T = 2048
_PREFILL_CHUNK_M = 4096

_GM13 = struct.Struct("<13Q")
_GM5 = struct.Struct("<5Q")
_PAIR_Q = struct.Struct("<QQ")
_ONE_Q = struct.Struct("<Q")
_SCALAR_I4 = struct.Struct("<i")
_SCALAR_I8 = struct.Struct("<i4x")

_LOCK = RLock()
_FALLBACK_LOCK = Lock()
_HANDLES = {}  # (dev_idx, regime_key) -> _CompiledHandle
_HW_CORES = {}  # dev_idx -> (physical_cubes, physical_vectors)
_VERIFIED_SOC = set()  # dev_idx already verified as Ascend950
_C_FALLBACK = None  # (submit_payload_fn, submit_fast_fn)

_ORIG_ATTENTION_CORES = attention_cores
_ORIG_JIT_DISABLED = config.jit_disabled


# Fast direct os.environ._data reader avoiding torch_npu's patched os.environ.get overhead (~2.2 us -> ~0.03 us).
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

# Lazily bound NPU runtime handles (initialized on first run() to keep module import lightweight).
_NPU_READY = False
_TORCH = None
_U8_DTYPE = None
_IS_CAPTURING = None
_GET_CUR_DEV_C = None
_GET_CUR_STREAM_C = None
_GET_DEV_LIMIT_C = None
_GET_STM_LIMIT_C = None
_ORIG_GET_DEV_LIMIT = None
_ORIG_GET_STM_LIMIT = None
_ORIG_CURRENT_STREAM = None


def _init_npu_runtime():
    global _NPU_READY, _TORCH, _U8_DTYPE, _IS_CAPTURING, _GET_CUR_DEV_C  # pylint: disable=global-statement
    global _GET_CUR_STREAM_C, _GET_DEV_LIMIT_C, _GET_STM_LIMIT_C  # pylint: disable=global-statement
    global _ORIG_GET_DEV_LIMIT, _ORIG_GET_STM_LIMIT, _ORIG_CURRENT_STREAM  # pylint: disable=global-statement
    import torch
    import torch_npu

    _TORCH = torch
    _U8_DTYPE = torch.uint8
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
    """Dynamically query live Cube core budget on the active stream (~0.57 us via C bindings).

    Preserves exact semantics of ``attention_cores`` (including dynamic per-stream and
    per-device resource limits and monkeypatch compatibility for tests).
    """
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
# and patches all 7 tensor descriptors + T directly in C++ with zero Python loops.
_C_FALLBACK_SRC = r"""
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>

#include <acl/acl_rt.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

extern "C" {

int atten_epilogue_submit_c(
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

int atten_epilogue_submit_fast_c(
    const char* name,
    uintptr_t handle,
    uint32_t blocks,
    const void* template_data,
    size_t template_len,
    size_t step,
    size_t tail_bytes,
    int32_t T,
    uint64_t ws_rows,
    uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
    uint64_t p4, uint64_t p5, uint64_t p6
) {
    if (!handle || blocks == 0 || (step != 40 && step != 104) ||
        (tail_bytes != 4 && tail_bytes != 8) ||
        template_len != 7 * step + tail_bytes) {
        return -1;
    }
    const uint64_t tu = static_cast<uint64_t>(T);
    const uint64_t ptrs[7] = {p0, p1, p2, p3, p4, p5, p6};
    const uint64_t numels[7] = {
        tu * 32768ULL,        // 0: attn_out [T, 64, 512]
        8388608ULL,           // 1: w_uv     [64, 512, 256]
        100663296ULL,         // 2: w_o_nz   [192, 1024, 16, 32]
        3145728ULL,           // 3: s_wo     [512, 6144]
        ws_rows * 16384ULL,   // 4: ws_aq    [ws_rows, 16384]
        ws_rows * 512ULL,     // 5: ws_asc   [ws_rows, 512]
        tu * 6144ULL          // 6: out      [T, 6144]
    };
    std::string data(reinterpret_cast<const char*>(template_data), template_len);
    char* base = data.data();
    for (size_t i = 0; i < 7; ++i) {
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
    char* sc = base + 7 * step;
    std::memcpy(sc, &T, sizeof(T));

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
        so_path = cache_dir / f"libatten_epilogue_c_launcher_{digest}.so"
        if not so_path.exists():
            tmp_cpp = cache_dir / f".atten_epilogue_c_launcher_{digest}_{os.getpid()}.cpp"
            tmp_so = cache_dir / f".libatten_epilogue_c_launcher_{digest}_{os.getpid()}.so"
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
                    raise RuntimeError(f"atten_epilogue C-ABI launcher compilation failed:\n{res.stderr}")
                os.replace(tmp_so, so_path)
            finally:
                tmp_cpp.unlink(missing_ok=True)
                tmp_so.unlink(missing_ok=True)
        lib = ctypes.CDLL(str(so_path))
        fn_raw = lib.atten_epilogue_submit_c
        fn_raw.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t]
        fn_raw.restype = ctypes.c_int

        fn_fast = lib.atten_epilogue_submit_fast_c
        fn_fast.argtypes = [
            ctypes.c_char_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_int32,
            ctypes.c_uint64,
            *([ctypes.c_uint64] * _NUM_TENSORS),
        ]
        fn_fast.restype = ctypes.c_int
        _C_FALLBACK = (fn_raw, fn_fast)
        return _C_FALLBACK


def _pack_flat_payload(step: int, tail_bytes: int, ptrs_nums, tokens: int) -> bytes:
    layout = _GM13 if step == _GM13.size else _GM5
    scalar_pack = _SCALAR_I8 if tail_bytes == 8 else _SCALAR_I4
    buf = bytearray(step * _NUM_TENSORS + tail_bytes)
    off = 0
    if step == _GM13.size:
        for ptr, numel in ptrs_nums:
            layout.pack_into(buf, off, ptr, ptr, 0, numel, 1, 1, 1, 1, 1, 1, 1, numel, 1)
            off += step
    else:
        for ptr, numel in ptrs_nums:
            layout.pack_into(buf, off, ptr, ptr, 0, numel, 1)
            off += step
    scalar_pack.pack_into(buf, off, tokens)
    return bytes(buf)


def _pack_template_104(
    template: bytes,
    p0: int,
    p1: int,
    p2: int,
    p3: int,
    p4: int,
    p5: int,
    p6: int,
    tokens: int,
    ws_rows: int,
) -> bytes:
    """Thread-safe unrolled GM13 (104B/tensor) flat-ABI packet builder skipping constant weight numels."""
    buf = bytearray(template)
    n0 = tokens * 32768
    n4 = ws_rows * 16384
    n5 = ws_rows * 512
    n6 = tokens * 6144
    pp = _PAIR_Q.pack_into
    op = _ONE_Q.pack_into
    pp(buf, 0, p0, p0)
    op(buf, 24, n0)
    op(buf, 88, n0)
    pp(buf, 104, p1, p1)
    pp(buf, 208, p2, p2)
    pp(buf, 312, p3, p3)
    pp(buf, 416, p4, p4)
    op(buf, 440, n4)
    op(buf, 504, n4)
    pp(buf, 520, p5, p5)
    op(buf, 544, n5)
    op(buf, 608, n5)
    pp(buf, 624, p6, p6)
    op(buf, 648, n6)
    op(buf, 712, n6)
    _SCALAR_I4.pack_into(buf, 728, tokens)
    return bytes(buf)


def _pack_template_40(
    template: bytes,
    p0: int,
    p1: int,
    p2: int,
    p3: int,
    p4: int,
    p5: int,
    p6: int,
    tokens: int,
    ws_rows: int,
) -> bytes:
    """Thread-safe unrolled GM5 (40B/tensor) flat-ABI packet builder skipping constant weight numels."""
    buf = bytearray(template)
    pp = _PAIR_Q.pack_into
    op = _ONE_Q.pack_into
    pp(buf, 0, p0, p0)
    op(buf, 24, tokens * 32768)
    pp(buf, 40, p1, p1)
    pp(buf, 80, p2, p2)
    pp(buf, 120, p3, p3)
    pp(buf, 160, p4, p4)
    op(buf, 184, ws_rows * 16384)
    pp(buf, 200, p5, p5)
    op(buf, 224, ws_rows * 512)
    pp(buf, 240, p6, p6)
    op(buf, 264, tokens * 6144)
    _SCALAR_I4.pack_into(buf, 280, tokens)
    return bytes(buf)


def _select_wo_regime(tokens: int, cube_cores: int):
    """Select universal 5-regime Decode / Medium-T schedule based on ``(T, cube_cores)``.

    Returns ``(K_TILE_B, K_TILE_A, INNER_K, M_TILE, A_SZ, SA_SZ, B_SZ, SB_SZ, SWIZZLE_2D, BYPASS_WO)``.
    """
    max_strip_1d = ((WO_N_BLOCKS + cube_cores - 1) // cube_cores) * 32 if cube_cores * 7 >= WO_N_BLOCKS else 224
    m_max_1d = 320 if max_strip_1d <= 192 else 288
    m_cube = ((tokens + 15) // 16) * 16

    # Mode 0: Sym K=1024 single-pass (32 KB HBM bursts, 16 K-steps)
    if max_strip_1d <= 192 and m_cube <= 48:
        return (1024, 1024, 128, 256, 48 * 1024, 2 * 1024, 192 * 1024, 6 * 1024, False, True)
    if max_strip_1d <= 224 and m_cube <= 16:
        return (1024, 1024, 128, 256, 16 * 1024, 1 * 1024, 224 * 1024, 7 * 1024, False, True)

    # Mode 0b: Asym KB=1024 / KA=512 single-pass (32 KB W_O bursts extended to T=96 DT / T=32 PR)
    if max_strip_1d <= 192 and m_cube <= 96:
        return (1024, 512, 128, 256, 48 * 1024, 4 * 1024, 192 * 1024, 6 * 1024, False, True)
    if max_strip_1d <= 224 and m_cube <= 32:
        return (1024, 512, 128, 256, 16 * 1024, 2 * 1024, 224 * 1024, 7 * 1024, False, True)

    # Mode 1: Sym K=512 single-pass up to T=256 (both DT & PR)
    if m_cube <= 256:
        return (512, 512, 128, 256, 128 * 1024, 4 * 1024, 112 * 1024, 4 * 1024, False, True)

    # Mode 2: Asym KB=512 / KA=256 / IK=64 single-pass up to T=320 DT / T=288 PR
    if m_cube <= m_max_1d:
        if max_strip_1d <= 192:
            return (512, 256, 64, 320, 80 * 1024, 4 * 1024, 96 * 1024, 4 * 1024, False, True)
        return (512, 256, 64, 288, 72 * 1024, 4 * 1024, 112 * 1024, 4 * 1024, False, True)

    # Mode 3: 2D L2-Swizzled Multi-Pass (m_max_1d < T < _PREFILL_MIN_T)
    return (512, 512, 128, 256, 128 * 1024, 4 * 1024, 112 * 1024, 4 * 1024, True, False)


def _capture_safe_owners(owners):
    if not _IS_CAPTURING():
        return owners
    # TorchNPU's from_dlpack does not accept FP8/E8M0 dtypes directly; zero-copy
    # uint8 views preserve storage lifetime identically for launch_owners.
    u8 = _U8_DTYPE
    safe = tuple(t.view(u8) if t.element_size() == 1 and t.dtype is not u8 else t for t in owners)
    return launch_owners(safe)


class _CompiledHandle:
    """Device-bound compiled binary with verified fast flat-ABI packet builder."""

    __slots__ = (
        "_executor",
        "name",
        "name_bytes",
        "handle",
        "step",
        "tail_bytes",
        "template",
        "template_len",
        "pack_fast",
        "pack",
        "prepared",
        "prepared_launch",
        "c_raw",
        "c_fast",
    )

    def __init__(self, compiled, args, tensors, tokens: int):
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
        self.tail_bytes = 0
        self.template = None
        self.template_len = 0
        self.pack_fast = None
        ptrs_nums = tuple((t.data_ptr(), t.numel()) for t in tensors)
        for layout in (_GM13, _GM5):
            for tb in (4, 8):
                if len(payload) == layout.size * _NUM_TENSORS + tb:
                    if _pack_flat_payload(layout.size, tb, ptrs_nums, tokens) == payload:
                        self.step = layout.size
                        self.tail_bytes = tb
                        self.template = bytes(payload)
                        self.template_len = len(self.template)
                        self.pack_fast = _pack_template_104 if layout.size == 104 else _pack_template_40
                        return

    def launch_fast_contig(
        self,
        attn_out,
        w_uv,
        w_o_nz,
        s_wo,
        ws_buf,
        ws_aq_ptr: int,
        ws_asc_ptr: int,
        out,
        ws_rows: int,
        tokens: int,
        block_num: int,
    ):
        """Zero-view fast launch for contiguous inputs/outputs."""
        p0 = attn_out.data_ptr()
        p1 = w_uv.data_ptr()
        p2 = w_o_nz.data_ptr()
        p3 = s_wo.data_ptr()
        p6 = out.data_ptr()
        if self.c_fast is not None:
            rc = self.c_fast(
                self.name_bytes,
                self.handle,
                block_num,
                self.template,
                self.template_len,
                self.step,
                self.tail_bytes,
                tokens,
                ws_rows,
                p0,
                p1,
                p2,
                p3,
                ws_aq_ptr,
                ws_asc_ptr,
                p6,
            )
            if rc != 0:
                raise RuntimeError(f"atten_epilogue C-ABI fast launch failed with code {rc}")
            return

        payload = self.pack_fast(self.template, p0, p1, p2, p3, ws_aq_ptr, ws_asc_ptr, p6, tokens, ws_rows)
        # Same-stream temp ws_buf is intentionally omitted from Eager owners so NPUCachingAllocator
        # reuses it in O(1) without recordStream/aclrtRecordEvent churn; capture still retains it.
        if _IS_CAPTURING():
            owners = _capture_safe_owners((attn_out, w_uv, w_o_nz, s_wo, ws_buf, out))
        else:
            owners = (attn_out, w_uv, w_o_nz, s_wo, out)
        self.prepared_launch(self.name, self.handle, block_num, payload, owners)

    def launch_generic(self, tensors, tokens: int, block_num: int):
        if self.step:
            ptrs_nums = tuple((t.data_ptr(), t.numel()) for t in tensors)
            payload = _pack_flat_payload(self.step, self.tail_bytes, ptrs_nums, tokens)
        else:
            from catlass import tla

            views = tuple(tla.from_dlpack(t, layout_tag=tla.arch.RowMajor).mark_layout_dynamic() for t in tensors)
            payload = self.pack((*views, tla.Int32(tokens)))

        if self.prepared is not None:
            owners = _capture_safe_owners(tensors) if _IS_CAPTURING() else (*tensors[:4], tensors[6])
            self.prepared._launch(self.name, self.handle, block_num, payload, owners)
            return

        rc = self.c_raw(self.name_bytes, self.handle, block_num, payload, len(payload))
        if rc != 0:
            raise RuntimeError(f"atten_epilogue C-ABI launch failed with code {rc}")


def _as_contiguous(tensor):
    return tensor if tensor.is_contiguous() else tensor.contiguous()


def _as_u8_flat(tensor):
    import torch

    t = _as_contiguous(tensor)
    if t.dtype != torch.uint8:
        t = t.view(torch.uint8)
    return t.reshape(-1)


def _get_handle(dev_idx: int, regime_key, tensors, tokens: int) -> _CompiledHandle:
    cache_key = (dev_idx, regime_key)
    handle = _HANDLES.get(cache_key)
    if handle is not None:
        return handle
    import torch

    if torch.npu.is_current_stream_capturing():
        raise RuntimeError(
            "Warm up flashinfer.glm_v5.atten_epilogue for this token regime before capturing an NPUGraph"
        )
    with _LOCK:
        handle = _HANDLES.get(cache_key)
        if handle is not None:
            return handle
        try:
            from catlass import tla
            from .kernels import atten_epilogue_decode_kernel, atten_epilogue_prefill_kernel
        except ModuleNotFoundError as exc:
            if exc.name != "catlass":
                raise
            raise RuntimeError("Install the catlass-dsl extra to run glm_v5.atten_epilogue") from exc

        views = tuple(tla.from_dlpack(t, layout_tag=tla.arch.RowMajor).mark_layout_dynamic() for t in tensors)
        args = (*views, tla.Int32(tokens))
        if regime_key == ("prefill",):
            compiled = tla.compile(
                atten_epilogue_prefill_kernel,
                *views,
                tla.Int32(tokens),
                True,
                False,
                options=_NPU_ARCH,
            )
        else:
            wo_ktb, wo_kta, wo_ik, wo_mt, a_sz, sa_sz, b_sz, sb_sz, swiz_2d, byp_wo = regime_key
            compiled = tla.compile(
                atten_epilogue_decode_kernel,
                *views,
                tla.Int32(tokens),
                True,
                byp_wo,
                byp_wo,
                False,
                wo_ktb,
                wo_kta,
                wo_ik,
                wo_mt,
                a_sz,
                sa_sz,
                b_sz,
                sb_sz,
                swiz_2d,
                options=_NPU_ARCH,
            )
        handle = _CompiledHandle(compiled, args, tensors, tokens)
        _HANDLES[cache_key] = handle
        return handle


def _run_on_device(
    attn_out,
    w_uv,
    w_o_nz,
    s_wo,
    out,
    dev,
    dev_idx: int,
    tokens: int,
    use_prefill: bool,
    ws_rows: int,
):
    # Dynamically query physical/stream Cube core budget (never hardcoded, not a user arg).
    cube_cores = _query_cube_cores(dev, dev_idx)
    regime_key = ("prefill",) if use_prefill else _select_wo_regime(tokens, cube_cores)
    # Single per-call combined workspace (zero global cache; ws_rows * U_DIM is 16KB-aligned).
    aq_bytes = ws_rows * U_DIM
    ws_buf = _TORCH.empty((aq_bytes + ws_rows * U_SC,), dtype=_U8_DTYPE, device=dev)
    ws_aq_ptr = ws_buf.data_ptr()
    ws_asc_ptr = ws_aq_ptr + aq_bytes
    handle = _HANDLES.get((dev_idx, regime_key))

    # Ultra-low-overhead zero-view fast path for contiguous inputs & outputs.
    if (
        handle is not None
        and handle.step
        and attn_out.is_contiguous()
        and w_uv.is_contiguous()
        and w_o_nz.is_contiguous()
        and s_wo.is_contiguous()
        and out.is_contiguous()
    ):
        handle.launch_fast_contig(
            attn_out,
            w_uv,
            w_o_nz,
            s_wo,
            ws_buf,
            ws_aq_ptr,
            ws_asc_ptr,
            out,
            ws_rows,
            tokens,
            cube_cores,
        )
        return

    # Compile / non-contiguous fallback path.
    out_dst = out if out.is_contiguous() else _TORCH.empty(out.shape, dtype=out.dtype, device=out.device)
    flat_tensors = (
        _as_contiguous(attn_out).reshape(-1),
        _as_contiguous(w_uv).reshape(-1),
        _as_u8_flat(w_o_nz),
        _as_u8_flat(s_wo),
        ws_buf[:aq_bytes],
        ws_buf[aq_bytes:],
        out_dst.reshape(-1),
    )

    handle = _get_handle(dev_idx, regime_key, flat_tensors, tokens)
    handle.launch_generic(flat_tensors, tokens, cube_cores)

    if out_dst is not out:
        out.copy_(out_dst)


def run(
    attn_out,
    w_uv,
    w_o_nz,
    s_wo,
    out,
):
    """Execute the single-kernel dynamic-core GLM V5 attention epilogue on the active NPU stream."""
    if not _NPU_READY:
        _init_npu_runtime()

    if _JIT_DISABLED_RAW() if config.jit_disabled is _ORIG_JIT_DISABLED else config.jit_disabled():
        raise RuntimeError("glm_v5.atten_epilogue requires CATLASS DSL JIT")
    dev = attn_out.device
    if dev.type != "npu":
        raise ValueError("glm_v5.atten_epilogue requires Ascend950")
    dev_idx = dev.index
    if dev_idx not in _VERIFIED_SOC:
        if canonical_soc_model(_TORCH.npu.get_device_name(dev)) != "Ascend950":
            raise ValueError("glm_v5.atten_epilogue requires Ascend950")
        _VERIFIED_SOC.add(dev_idx)

    tokens = int(attn_out.shape[0])
    use_prefill = tokens >= _PREFILL_MIN_T
    ws_rows = min(tokens, _PREFILL_CHUNK_M) if use_prefill else tokens

    cur_dev = _GET_CUR_DEV_C() if _GET_CUR_DEV_C is not None else _TORCH.npu.current_device()
    if dev_idx == cur_dev:
        _run_on_device(attn_out, w_uv, w_o_nz, s_wo, out, dev, dev_idx, tokens, use_prefill, ws_rows)
        return
    with _TORCH.npu.device(dev):
        _run_on_device(attn_out, w_uv, w_o_nz, s_wo, out, dev, dev_idx, tokens, use_prefill, ws_rows)
