# GLM 5.4 与 5.3 Flash 的 A5 算子补充

入口为 `from flashinfer import glm_a5 as a5` 和 `from flashinfer.glm_a5 import training as tr`。本页列出的接口通过 PyTorch、torch_npu、CANN 或独立库调度。FlashInfer 注册表包含 12 个 A5 算子。未修改 Dense MLA。

## 从 profiling 核对的名字

只统计所列采样文件中对应的 Type 或算子类型列。采样窗口不同，行数不能用来比较性能。原始 trace 未上传。表中的 DeepGEMM 仅为 profiling 记录，本仓的 BF16 矩阵乘入口见下方。

| 记录 | 相关算子与行数 |
| --- | --- |
| GLM 5.4，78L16E，EP8，16K，rank0 official，kernel_details.csv | MatMulV3 × 4123，BatchMatMulV3 × 848，GroupedMatmul × 1648，DeepGEMM bf16_gemm_impl × 848，TopKV2 × 206 |
| GLM 5.4，78L32E，EP16，16K，auto champion t27b，kernel_details.csv | MatMulV3 × 16179，BatchMatMulV3 × 848，DeepGEMM bf16_gemm_impl × 848，TopKV2 × 206 |
| GLM-5.3-Flash-A5-KDA-MoE.csv，KDA 与 MoE 片段 | MatMulV3 × 5，QuantBatchMatmulV3 × 2，GroupedMatmulSwigluQuantV2 × 1，GroupedMatmul × 1，MoeGatingTopK × 1 |

Flash 片段中，QuantBatchMatmulV3 用 E4M3FN 输入和 E8M0 标度，输出 BF16。GroupedMatmulSwigluQuantV2 使用 E2M1 输入和权重、E8M0 标度，36 个专家，逻辑输入 [23040,4096]，输出 [23040,2048]。下投影由 aclnnGroupedMatmulV4 完成，输出 [23040,4096] BF16。这个组合的输入是量化值。BF16 的 GroupedMatmul 单独提供浮点训练路径。未使用 5.3 非 Flash 的整网数据。

## 矩阵与 TopK

| 目标 | 入口与限制 |
| --- | --- |
| MatMulV3、BatchMatMulV3 | `tr.gemm(x, w, transpose_x=False, transpose_weight=False)` 支持 BF16、批量及反向，具体 kernel 由 PyTorch 后端选择。[MatMulV3](../common/nn/matmul/mat_mul_v3) · [BatchMatMulV3](../common/nn/matmul/batch_mat_mul_v3) |
| GroupedMatmul | `tr.grouped_matmul(x, weight, groups, group_list_type=1)`，排序后的 [T,K] 与 [E,K,N]。1 表示分组计数，0 表示累计结束位置。分组必须完整划分 T。NPU BF16 用 [GMM](../common/cann/gmm/grouped_matmul) 计算前向、dX 和按 K 分组的 dW，支持一阶反向。 |
| GroupedMatmulSwigluQuant | [V1](../common/cann/gmm/grouped_matmul_swiglu_quant) 使用 `a5.grouped_matmul_swiglu_quant(x, weight, group_list, weight_scale, x_scale)`，返回三项。950DT 上的 INT8 权重先执行 `torch_npu.npu_format_cast(weight.npu(), 29)` 转为 NZ 格式。 |
| GroupedMatmulSwigluQuantV2 | [V2](../common/cann/gmm/grouped_matmul_swiglu_quant_v2) 使用 `a5.grouped_matmul_swiglu_quant_v2(x, [w], [ws], xs, group_list, **opts)`，返回两项。Flash MXFP4 快捷入口为 `a5.mxfp4_grouped_swiglu(x, w, ws, xs, groups)`，默认累计结束位置。权重与标度在专家维后转置，标度保持最后一维 2。 |
| QuantBatchMatmulV3 | [源码](../common/nn/matmul/quant_batch_matmul_v3) 与 `a5.npu_quant_matmul`。推理量化接口沿用供应商 dtype 和打包格式，反向使用浮点主权重。 |
| TopKV2 | [通用 TopK](../common/math/math/top_k_v2) 和 [接口](../common/math/math/topk)。`tr.topk(x, k, dim=-1, largest=True, sorted=True)` 返回值和索引，只有选中的值传梯度。专家路由仍用 `a5.moe_topk`。 |

## 索引器的稀疏训练

[可求导实现](../common/python/indexer.py) 接单条序列 Q[T,H,D]、K[S,D]、权重 W[T,H]，与 `tr.qli_prolog` 的三个输出一致。分数为每个头的 ReLU(QKᵀ) 按 W 加权求和。默认右对齐因果遮罩，只在选中位置计算 KL。teacher 为主注意力的非负概率质量，按头求和后归一化，不反传至主注意力。默认按查询数求平均。

```python
import torch
from flashinfer import v5_4
from flashinfer.common import training as tr

# q, k, w 来自 tr.qli_prolog，q 和 k 为 NPU 上的 BF16 或 FP16，teacher 为 [T,S]
with torch.no_grad():
    indices, _ = v5_4.lightning_indexer(
        q, k[:, None], w.to(q.dtype), layout="TND", topk_length=min(2048, k.size(0))
    )
    # 将 [T,1,K] 转为 [T,K]，把 -1 填充排在末尾，再按相同顺序取 teacher。
    ids = indices[:, 0].long().sort(descending=True).values
    selected = teacher.gather(-1, ids.clamp_min(0))
sparse = tr.indexer_kl_loss(q, k, w, selected, indices=ids, fused=True)
sparse.backward()
```

- `indexer_kl_loss` 必须传入 `indices`。索引为 [T,K] 整数张量，每行有效位置唯一，末尾用 -1 填充。选中位置的 teacher 形状为 [T,K] 或 [T,heads,K]。默认使用 PyTorch 参考实现。已有索引时可直接传入，避免重新计算完整分数。
- `fused=True` 调用 CANN 950 的稀疏 KL Loss Grad 和配套 metadata。支持 BF16/FP16、D=128、单 KV 头，K 为 1 到 2048。算子一次产生概率与 dQ、dK、dW，封装提供一阶反向。
- 前向选点使用 [GLM 5.4 的 CATLASS LI](operators/models/glm_v5/lightning_indexer.md)。[通用设备源码](../common/cann/attention) 保留 LightningIndexerGrad 和稀疏 KL 梯度（SLIG）。融合入口为 `a5.sparse_lightning_indexer_kl_loss_grad` 及其 metadata。

## 语言模型交叉熵

选取 [CANN ops-nn 多分类损失](../common/nn/loss) 和 [融合线性层反向](../common/nn/matmul/fused_linear_cross_entropy_loss_grad)，依据为 GLM 词表分类与词表并行训练需求。两个 profiling 片段没有出现交叉熵，不能据此声称 vLLM 推理调用了训练损失。

- `tr.cross_entropy(logits, labels, ignore_index=-100, reduction="mean", fused=True)` 接受 [...,V] 和 [...]。调用方负责 next-token 对齐。融合路径先替换忽略位置的无效类别，再屏蔽损失和梯度。请勿把无效的负标签直接传入底层内核。原始接口为 `a5.npu_cross_entropy_loss` 与 `a5.npu_cross_entropy_loss_backward`。
- `tr.vocab_parallel_cross_entropy(logits, labels, group=tp_group)` 使用按 rank 顺序等宽分片的词表和复制的全局标签。用 MAX 和 SUM 两次归约，不收集整个词表。各 rank 只回传其本地梯度。CANN 源码还包括 CrossEntropySumExpAndIndexLogit 及原地版、FusedCrossEntropyLossWithMaxSum 和 FusedLinearCrossEntropyLossGrad。底层融合入口为 `a5.npu_fused_cross_entropy_loss_with_max_sum`、`a5.npu_fused_linear_cross_entropy_loss_with_max_sum_backward`，与上述分布式 PyTorch 实现独立。

## 验证和依赖

[通用算子测试](../tests/test_glm_extensions.py) 的 `sparse` 和 `padded` 用例使用 GLM 5.4 LI 选点，核对 SLIG 损失和梯度。[设备数值测试](../tests/test_a5_inference.py) 包括 INT8 V1 的反量化输出和融合线性交叉熵的梯度。

```bash
python -m pytest --soc=A5 -s -v tests/test_glm_extensions.py
python -m tools.verify_glm_vocab_parallel
```

词表并行脚本默认使用 Linux Gloo 双进程。[双卡 HCCL 命令](../tests/README.md#双卡-hccl) 可同时检查词表并行和 MoE 分发合并。外部设备源码按[各算子目录的锁定版本](A5.md#源码溯源与校验)收录，编译需要对应上游的完整构建环境。
