# 通用算子

[Python 入口](../common/python) · [训练](../common/python/training.py) · [接口与 profiling 对照](../docs/A5_EXTENSIONS.md)

- [CANN ops-transformer](cann) 包括稀疏 Indexer 梯度（SLIG）、分组矩阵乘、MoE 路由与通信算子。
- [CANN ops-nn](nn) 和 [ops-math](math) 包括 BF16 矩阵乘、量化、交叉熵和 TopK。
- [vLLM-Ascend 扩展](vllm/csrc/moe) 提供 MoE 算子。

## Indexer 与稀疏注意力

LI 和 QLI 的实现与测试见 [GLM 5.4](../v5_4)。使用 `flashinfer.v5_4.lightning_indexer` 选点，再通过 `flashinfer.common.training.indexer_kl_loss(..., indices=ids)` 计算[稀疏 KL 损失](../docs/A5_EXTENSIONS.md#索引器的稀疏训练)。

GLM 5.4 的稀疏注意力见 [5.4 算子表](../v5_4/README.md#稀疏注意力的训练与推理)。Pass 1 训练使用 SFA/SFAG，推理使用 QSFA。Pass 2 训练使用 SMLA/SMLAG，推理使用 QSMLA。原有的 `flashinfer.common.sparse_flash_attention` 和 `flashinfer.common.sparse_flash_attention_grad` 仍可使用。

## 源码与许可

- cann　[源码清单](cann/sources.json) · [许可证](cann/LICENSE)
- math　[源码清单](math/sources.json) · [许可证](math/LICENSE)
- nn　[源码清单](nn/sources.json) · [许可证](nn/LICENSE)
- vllm　[源码清单](vllm/sources.json) · [许可证](vllm/LICENSE)
