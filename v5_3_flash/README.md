# GLM 5.3 Flash · Ascend 950

[Python 入口](../v5_3_flash/python) · [训练](../v5_3_flash/python/training.py) · [稀疏注意力测试](../tests/test_flash_sparse.py)

## NoPE 量化稀疏注意力

GLM 5.3 Flash 在 A5 上使用 FP8 KV 缓存时走 C8 分支。可对照 [A5 测试配置](https://github.com/vllm-project/vllm-ascend/blob/ae56f4084158b0afbda7f49ff32be1220a13fff3/tests/e2e/pull_request/four_card/test_glm5_3_flash_pd.py#L158-L170)、[KPool 的 C8 开关](https://github.com/vllm-project/vllm-ascend/blob/ae56f4084158b0afbda7f49ff32be1220a13fff3/vllm_ascend/ascend_config.py#L1099-L1109) 和 [NoPE 原生调用](https://github.com/vllm-project/vllm-ascend/blob/ae56f4084158b0afbda7f49ff32be1220a13fff3/vllm_ascend/device/device_op.py#L749-L787)。

- [kv_quant_sparse_flash_attention_vllm](vllm/csrc/attention/kv_quant_sparse_flash_attention_vllm) 由 vLLM-Ascend 扩展提供。加载匹配的扩展后，`flashinfer.v5_3_flash.npu_kv_quant_sparse_flash_attention_vllm` 直接指向 `torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm`。
- 按[原生接口](https://github.com/vllm-project/vllm-ascend/blob/ae56f4084158b0afbda7f49ff32be1220a13fff3/csrc/torch_binding.cpp#L3287-L3310)传入分页 KV 和稀疏索引。NoPE 使用 `rope_head_dim=0`，`key_quant_mode=value_quant_mode=2`，Q 和 KV 的布局分别为 TND 和 PA_BSND。
- [主机测试](../tests/test_flash_sparse.py) 检查原生算子绑定。[真机用例](../tests/test_vllm_a5.py) 使用非连续页表和 FP8 KV 缓存，对照 CPU 反量化和稀疏注意力结果，运行前需[加载配套扩展](../tests/README.md#vllm-ascend-扩展)。

## KDA

A5 的 KDA 内核统一使用 [FLA-NPU 固定版本](https://github.com/flashserve/flash-linear-attention-npu/tree/5abde6da28d628405b8b2a53678578cdf297e9e1)。需要安装对应的 FLA-NPU wheel 和设备算子包，见 [构建步骤](../docs/A5.md#源码溯源与校验)。以下入口均位于 `flashinfer.v5_3_flash`。

| 用途 | Python 入口 | FLA 源码 |
| --- | --- | --- |
| C32 融合预填充 | `chunk_kda(..., chunk_size=32)` 或 `run_chunk_kda_c32` | [chunk_kda_fwd_fused](fla/fla/ops/ascendc/kda/chunk_kda_fwd_fused) · [V2 分发](fla/fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/chunk_kda_fwd_chunk32_route.h) |
| C64 预填充（默认） | `chunk_kda(..., chunk_size=64)` | [chunk_kda_fwd](fla/fla/ops/ascendc/kda/chunk_kda_fwd) |
| 递归解码 | `recurrent_kda` | [recurrent_kda](fla/fla/ops/ascendc/kda/recurrent_kda) |
| C64 训练前向和反向 | `training.kda(..., fused=True)` | [chunk_kda_fwd](fla/fla/ops/ascendc/kda/chunk_kda_fwd) · [chunk_kda_bwd](fla/fla/ops/ascendc/kda/chunk_kda_bwd) |

- [预填充入口](python/kda.py) 接收原始 beta。C32 由融合核完成 Q/K 归一化、beta sigmoid 和安全门控。Q/K/V 使用 BF16，头维为 128，`-5 <= lower_bound < 0`。传 `chunk_indices=None` 可让 FLA 根据 `cu_seqlens` 和块长生成索引。使用显式索引时，切换块长需要重算。
- [直接调用](python/fla.py) 时，`run_chunk_kda_c32` 接收原始 beta，`run_chunk_kda` 沿用 C64 的已激活 beta。两者都以 [B,H,V,K] 传递 FP32 状态。
- C32 只提供推理前向。[融合训练](python/training.py) 使用 C64 保存中间量，支持对输出求导。A5 的 FLA 反向要求零初态，且不支持末状态梯度。需要带初态训练或对末状态求导时使用 `fused=False` 的 PyTorch 参考路径。

[本仓回归测试](../tests/test_fla_kda.py) · [FLA C32 A5 测试用例](fla/tests/atk/smoke/cases/chunk_kda_fwd_fused/arch35/cases.json)

## 其他算子

[MXFP4 分组 SwiGLU](python/moe.py) 复用通用分组矩阵乘。

[NoPE 前后处理](../v5_3_flash/python/nope.py)、[KPool](../v5_3_flash/python/kpool_adapter.py)、[mHC](../v5_3_flash/python/mhc.py) 使用显式张量接口。设备源码分布在 [CANN](cann)、[FLA](fla) 和 [vLLM-Ascend 扩展](vllm/csrc)。共享矩阵乘及分组 SwiGLU 量化在 [common](../common)。

## 源码与许可

- cann　[源码清单](cann/sources.json) · [许可证](cann/LICENSE)
- fla　[源码清单](fla/sources.json) · [许可证](fla/LICENSE)
- vllm　[源码清单](vllm/sources.json) · [许可证](vllm/LICENSE)
