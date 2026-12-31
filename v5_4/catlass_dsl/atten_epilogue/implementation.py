"""Ascend950 (DT & PR) CATLASS DSL implementation of GLM V5 fused attention epilogue."""

from itertools import product

from flashinfer.operators.author_api import CatlassDslImplementation, PythonKernel, Support
from flashinfer.operators.models.glm_v5.atten_epilogue.operator import OPERATOR
from flashinfer.runtime import CapabilityCase, GraphCapability, KernelConstraints
from flashinfer.runtime.schema import GraphReplaySpec

from .runner import run

KERNEL_ID = "catlass_dsl/glm_v5/atten_epilogue/Ascend950"

_FP8 = ("float8_e4m3fn", "uint8")
_E8M0 = ("float8_e8m0fnu", "uint8")

DTYPE_SIGNATURES = tuple(
    (
        "bfloat16",  # attn_out
        "bfloat16",  # w_uv
        w_o_nz,
        s_wo,
        "bfloat16",  # out
    )
    for w_o_nz, s_wo in product(_FP8, _E8M0)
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
            "v5_4/tests/test_atten_epilogue.py::test_atten_epilogue_npu_graph_replay",
        ),
        validated_environment=(
            "Ascend950DT_9582 (32 Cube / 64 Vector); CANN 9.3.0.P257; "
            "torch_npu; ascend-catlass; dynamic Decode T=1..2047 & Prefill T=2048..512K and NPUGraph replay"
        ),
        strategy="none",
    ),
    source=PythonKernel(language="catlass_dsl"),
    runner=run,
    admission=_admission,
    support=Support(
        dtypes=("bfloat16", "float8_e4m3fn", "float8_e8m0fnu", "uint8"),
        soc_models=("Ascend950",),
        contiguous=False,
        cases=(
            CapabilityCase(
                name="atten_epilogue",
                compute_dtypes=("bfloat16",),
                accumulator_dtypes=("float32",),
                dtype_signatures=DTYPE_SIGNATURES,
            ),
        ),
        specializations=(("tensor_contract", ("supported",)),),
    ),
    constraints=KernelConstraints(dtype_signatures=DTYPE_SIGNATURES),
)
