"""Matrix and selection operations for GLM. Weight matrices use [K,N]."""
import torch


def gemm(x, weight, *, transpose_x=False, transpose_weight=False):
    """2-D GEMM or batched GEMM. BF16 stays BF16, including on Ascend."""
    if min(x.ndim, weight.ndim) < 2:
        raise ValueError("expected matrices or batches of matrices")
    if transpose_x:
        x = x.transpose(-1, -2)
    if transpose_weight:
        weight = weight.transpose(-1, -2)
    return torch.matmul(x, weight)


def topk(x, k, dim=-1, *, largest=True, sorted=True):
    """Return values and indices. Only selected values propagate gradients."""
    return torch.topk(x, k, dim=dim, largest=largest, sorted=sorted)


def _native_gmm(x, weight, groups, mode, axis=0):
    import torch_npu
    return torch_npu.npu_grouped_matmul(
        x=[x], weight=[weight], bias=None, group_list=groups, group_list_type=mode,
        group_type=axis, split_item=3 if axis == 2 else 2, output_dtype=x.dtype,
    )[0]


class _GroupedMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, groups, mode):
        ctx.save_for_backward(x, weight, groups)
        ctx.mode = mode
        return _native_gmm(x, weight, groups, mode)

    @staticmethod
    def backward(ctx, dy):
        x, weight, groups = ctx.saved_tensors
        dy = dy.contiguous()
        dx = dw = None
        if ctx.needs_input_grad[0]:
            dx = _native_gmm(dy, weight.transpose(1, 2), groups, ctx.mode)
        if ctx.needs_input_grad[1]:
            dw = _native_gmm(x.T, dy, groups, ctx.mode, axis=2)
        return dx, dw, None, None


def grouped_matmul(x, weight, groups, *, group_list_type=1):
    """Sorted [T,K] tokens and [E,K,N] weights. Mode 1 uses counts, 0 uses end offsets."""
    if x.ndim != 2 or weight.ndim != 3 or x.shape[1] != weight.shape[1]:
        raise ValueError("expected [T,K] and [E,K,N]")
    if groups.shape != weight.shape[:1] or not groups.numel() or groups.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected one integer count or offset per expert")
    if group_list_type not in (0, 1):
        raise ValueError("group_list_type must be 0 or 1")
    if x.device != weight.device or x.dtype != weight.dtype:
        raise ValueError("input and weights must share a device and dtype")
    sizes = groups.to(device=x.device, dtype=torch.int64).contiguous()
    if x.device.type == "npu" and x.dtype == torch.bfloat16 and x.size(0):
        return _GroupedMatmul.apply(x.contiguous(), weight.contiguous(), sizes, group_list_type)
    if group_list_type == 0:
        sizes = torch.diff(sizes, prepend=sizes.new_zeros(1))
    counts = sizes.tolist()
    if min(counts) < 0 or sum(counts) != x.size(0):
        raise ValueError("expert counts must partition the token dimension")
    return torch.cat([a @ b for a, b in zip(x.split(counts), weight.unbind())])


def grouped_matmul_swiglu_quant(x, weight, group_list, weight_scale, x_scale, **kwargs):
    """CANN V1. Returns quantized output, scales and auxiliary output."""
    import torch_npu
    return torch_npu.npu_grouped_matmul_swiglu_quant(
        x, weight, group_list, weight_scale, x_scale, **kwargs
    )


def grouped_matmul_swiglu_quant_v2(x, weight, weight_scale, x_scale, group_list, **kwargs):
    """Flash V2 expects lists of packed weights and scales. Returns output and scales."""
    import torch_npu
    return torch_npu.npu_grouped_matmul_swiglu_quant_v2(
        x, weight, weight_scale, x_scale, group_list, **kwargs
    )
