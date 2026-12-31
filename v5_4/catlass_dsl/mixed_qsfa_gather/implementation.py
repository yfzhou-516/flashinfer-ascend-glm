"""Register the Ascend950 CATLASS DSL fused gather + QSFA implementation."""

from itertools import product

from flashinfer.operators.author_api import CatlassDslImplementation, PythonKernel, Support
from flashinfer.operators.models.glm_v5.mixed_qsfa_gather.operator import (
    KV_QUANTIZATION,
    OPERATOR,
)
from flashinfer.runtime import CapabilityCase, GraphCapability, KernelConstraints
from flashinfer.runtime.schema import GraphReplaySpec

from .runner import Runner

KERNEL_ID = "catlass_dsl/glm_v5/mixed_qsfa_gather/Ascend950"
DTYPE_SIGNATURES = tuple(
    ("bfloat16", "uint8", "int32", "int32", host_dtype, counts_dtype, "bfloat16")
    for host_dtype, counts_dtype in product(("none", "uint8"), ("none", "int32"))
)

IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id=KERNEL_ID,
    target_soc="Ascend950",
    graph_capability=GraphCapability.CAPTURE_SAFE,
    graph_replay=GraphReplaySpec(
        validated_kernel_id=KERNEL_ID,
        validation_tests=(
            "v5_4/tests/test_mixed_qsfa_gather.py::test_aclgraph_capture_and_replay",
            "v5_4/tests/test_mixed_qsfa_gather.py::test_aclgraph_dynamic_metadata_replay",
        ),
        validated_environment=(
            "Ascend950DT_9582, CANN 9.2.0, torch 2.13.0+cpu, torch_npu 2.13.0.rc1, ascend-catlass 2.3.0"
        ),
        strategy="none",
    ),
    source=PythonKernel(language="catlass_dsl"),
    runner_factory=Runner,
    constraints=KernelConstraints(dtype_signatures=DTYPE_SIGNATURES),
    support=Support(
        soc_models=("Ascend950",),
        dtypes=("bfloat16", "uint8", "int32", "none"),
        contiguous=True,
        cases=(
            CapabilityCase(
                name="gather_attention",
                compute_dtypes=("bfloat16",),
                accumulator_dtypes=("float32",),
                attention_variants=("mla",),
                kv_cache_types=("paged",),
                sparse_formats=("token_sparse",),
                causal_values=(False, True),
                quantization=((1, KV_QUANTIZATION),),
            ),
        ),
    ),
)
