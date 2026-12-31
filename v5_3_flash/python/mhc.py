# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hyper-connection width helpers used by the GLM-5.3-Flash decoder layers.

Upstream keeps these next to the MHC ops in ``vllm.model_executor.layers.mhc``.
They are plain shape ops with no backend-specific behavior, so vLLM Ascend
carries its own copy while the GLM-5.3-Flash architecture lives downstream.
"""

import torch


def hc_expand(x: torch.Tensor, n: int) -> torch.Tensor:
    """[s, hidden_size] -> [s, n * hidden_size] by replication."""
    return x.unsqueeze(1).expand(-1, n, -1).contiguous()


def hc_contract(x: torch.Tensor, n: int) -> torch.Tensor:
    """[s, n * hidden_size] -> [s, hidden_size] by averaging."""
    return x.mean(dim=1)


# Adapted from Glm5NextDecoderLayer. Keep HC shape conventions, including the
# singleton post dimension used between adjacent attention/FFN sublayers.
def _hc_ops():
    if not hasattr(torch.ops._C_ascend, "npu_hc_pre_v2"):
        raise RuntimeError("load the Ascend mHC extension with torch.ops.load_library first")
    return torch.ops._C_ascend


def hc_pre(x, hc_fn, hc_scale, hc_base, *, n=4, iterations=20, rms_eps=1e-5,
           hc_eps=1e-6, post_mult=2.0, norm_weight=None, norm_eps=1e-5):
    layer_input, post, comb = _hc_ops().npu_hc_pre_v2(
        x, hc_fn, hc_scale, hc_base, n, iterations, rms_eps, hc_eps
    )
    if post_mult != 2.0:
        post = post * (post_mult / 2.0)
    if norm_weight is not None:
        import torch_npu
        layer_input = torch_npu.npu_rms_norm(layer_input, norm_weight, epsilon=norm_eps)[0]
    return post.unsqueeze(-1), comb, layer_input


def hc_post(x, residual, post, comb):
    return _hc_ops().npu_hc_post(
        x.unsqueeze(0), residual.unsqueeze(0), post.squeeze(-1).unsqueeze(0), comb.unsqueeze(0)
    ).squeeze(0)


def hc_post_pre(x, residual, post, comb, hc_fn, hc_scale, hc_base, **opts):
    residual = hc_post(x, residual, post, comb)
    return (residual, *hc_pre(residual, hc_fn, hc_scale, hc_base, **opts))
