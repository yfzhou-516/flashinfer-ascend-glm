"""Ascend950 (DT & PR) CATLASS DSL implementation of GLM V5 fused QLI prolog."""

from itertools import product

from flashinfer.operators.author_api import CatlassDslImplementation, PythonKernel, Support
from flashinfer.operators.models.glm_v5.qli_prolog.operator import OPERATOR
from flashinfer.runtime import CapabilityCase, GraphCapability, KernelConstraints
from flashinfer.runtime.schema import GraphReplaySpec

from .runner import run

KERNEL_ID = "catlass_dsl/glm_v5/qli_prolog/Ascend950"

_FP8 = ("float8_e4m3fn", "uint8")
_E8M0 = ("float8_e8m0fnu", "uint8")

DTYPE_SIGNATURES = tuple(
    (
        "bfloat16",  # hidden
        hidden_fp8,
        hidden_scale,
        q_norm,
        q_norm_scale,
        w_k,
        s_wk,
        "bfloat16",  # weight_proj
        w_q_nz,
        s_wq,
        "float32",  # ln_gamma
        "float32",  # ln_beta
        "bfloat16",  # rope_sin
        "bfloat16",  # rope_cos
        "bfloat16",  # hadamard
        "int32",  # slot_map
        k_cache,
        k_sc_cache,
        "float8_e4m3fn",  # q_idx_out
        "float8_e8m0fnu",  # q_sc_out
        "float32",  # weights_out
    )
    for (
        hidden_fp8,
        hidden_scale,
        q_norm,
        q_norm_scale,
        w_k,
        s_wk,
        w_q_nz,
        s_wq,
        k_cache,
        k_sc_cache,
    ) in product(_FP8, _E8M0, _FP8, _E8M0, _FP8, _E8M0, _FP8, _E8M0, _FP8, _E8M0)
)


def _admission(signature):
    for index, layout in enumerate(signature.physical_layouts):
        if layout and layout != "ND":
            return (f"input tensor {index} physical layout {layout} is not supported; requires ND",)
    return ()


IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id=KERNEL_ID,
    target_soc="Ascend950",
    graph_capability=GraphCapability.CAPTURE_SAFE,
    graph_replay=GraphReplaySpec(
        validated_kernel_id=KERNEL_ID,
        validation_tests=(
            "v5_4/tests/test_qli_prolog.py::test_qli_prolog_npu_graph_replay",
            "v5_4/tests/test_qli_prolog.py::test_qli_prolog_prefill_npu_graph_replay",
        ),
        validated_environment=(
            "Ascend950DT_9582 (32 Cube / 64 Vector); CANN 9.3.0.P257; "
            "torch_npu; ascend-catlass; dynamic T=1..16384 (Decode + Prefill) and NPUGraph replay"
        ),
        strategy="none",
    ),
    source=PythonKernel(language="catlass_dsl"),
    runner=run,
    admission=_admission,
    support=Support(
        dtypes=("bfloat16", "float32", "float8_e4m3fn", "float8_e8m0fnu", "uint8", "int32"),
        soc_models=("Ascend950",),
        contiguous=False,
        cases=(
            CapabilityCase(
                name="qli_prolog",
                compute_dtypes=("bfloat16",),
                accumulator_dtypes=("float32",),
                dtype_signatures=DTYPE_SIGNATURES,
            ),
        ),
        specializations=(("tensor_contract", ("supported",)),),
    ),
    constraints=KernelConstraints(dtype_signatures=DTYPE_SIGNATURES),
)
