"""GLM 5.3 Flash MXFP4 expert projections."""
import torch

from ..common.linear import grouped_matmul_swiglu_quant_v2


def mxfp4_grouped_swiglu(x, weight, weight_scale, x_scale, groups, *, group_list_type=0):
    """GLM Flash packed MXFP4/E8M0 GMM1. Return packed FP4 and E8M0 for GMM2."""
    import torch_npu
    if group_list_type not in (0, 1):
        raise ValueError("use group ends (0) or counts (1)")
    if group_list_type == 1:
        groups = groups.cumsum(0)
    fp4 = torch_npu.float4_e2m1fn_x2
    e8 = torch_npu.float8_e8m0fnu
    return grouped_matmul_swiglu_quant_v2(
        x, [weight], [weight_scale], x_scale, groups.to(x.device, dtype=torch.long),
        dequant_mode=2, quant_mode=2, dequant_dtype=torch.float32, quant_dtype=fp4,
        x_dtype=fp4, weight_dtype=fp4, weight_scale_dtype=e8, x_scale_dtype=e8,
    )
