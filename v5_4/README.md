# GLM 5.4

[Python 入口](../v5_4/python) 提供 MLA Prolog、QLI Prolog、LI、QLI、Attention Epilogue、单路和双路稀疏注意力。

- CANN 稀疏 Indexer 梯度（SLIG）见 [common](../common)。
- 浮点训练投影和 MoE 见 [common.training](../common/python/training.py)。

## Lightning Indexer

[LI](../docs/operators/models/glm_v5/lightning_indexer.md) 和 [QLI](../docs/operators/models/glm_v5/quant_lightning_indexer.md) 分别通过 `flashinfer.v5_4.lightning_indexer` 和 `flashinfer.v5_4.quant_lightning_indexer` 调用。原 `flashinfer.common` 和 `flashinfer.glm_v5` 下的同名入口继续可用。

## 稀疏注意力的训练与推理

| 阶段 | KV 结构 | 训练前向 | 训练反向 | 量化推理 |
| --- | --- | --- | --- | --- |
| Pass 1 | 单路稀疏 KV | [SFA](../docs/operators/models/glm_v5/sparse_flash_attention.md) | [SFAG](../docs/operators/models/glm_v5/sparse_flash_attention_grad.md) | [QSFA](../docs/operators/models/glm_v5/quant_sparse_flash_attention.md) |
| Pass 2 | 双路 KV，滑窗与稀疏分支共享 Softmax | [SMLA（CSA）](../docs/operators/models/glm_v5/sparse_flash_mla_csa.md) | [SMLAG](../docs/operators/models/glm_v5/sparse_flash_mla_grad.md) | [QSMLA](../docs/operators/models/glm_v5/mixed_quant_sparse_flash_mla.md) |

Pass 1 使用单路 KV，Pass 2 使用双路 KV。推理时，QSFA 和 QSMLA 均可用于 Prefill 和 Decode。

这六个算子均通过 `flashinfer.v5_4` 调用，使用 CATLASS DSL 在 A5 上按需编译。SFA 和 SFAG 也保留了 `flashinfer.common.sparse_flash_attention` 和 `flashinfer.common.sparse_flash_attention_grad` 入口。

## FlashInfer 算子

[注册定义](operators) · [CATLASS DSL](catlass_dsl) · [回归测试](tests) · [接口文档](../docs/operators/README.md)

`flashinfer.v5_4` 与原 `flashinfer.glm_v5` 中的同名函数共用注册。以下 12 个算子的源码与测试均在本目录。

| 算子 | 实现 | 测试 |
| --- | --- | --- |
| MLA Prolog | [mla_prolog_opt](catlass_dsl/mla_prolog_opt) | [用例](tests/test_mla_prolog_opt.py) |
| QLI Prolog | [qli_prolog](catlass_dsl/qli_prolog) | [用例](tests/test_qli_prolog.py) |
| LI（BF16 / FP16） | [lightning_indexer](catlass_dsl/lightning_indexer) | [用例](tests/test_lightning_indexer.py) |
| QLI（MXFP8） | [quant_lightning_indexer](catlass_dsl/quant_lightning_indexer) | [用例](tests/test_quant_lightning_indexer.py) |
| Attention Epilogue | [atten_epilogue](catlass_dsl/atten_epilogue) | [用例](tests/test_atten_epilogue.py) |
| Pass 1 · 训练前向 SFA | [sparse_flash_attention](catlass_dsl/sparse_flash_attention) | [用例](tests/test_sparse_flash_attention_catlass_dsl.py) |
| Pass 1 · 训练反向 SFAG | [sparse_flash_attention_grad](catlass_dsl/sparse_flash_attention_grad) | [用例](tests/test_sparse_flash_attention_grad.py) |
| Pass 1 · 推理 QSFA | [quant_sparse_flash_attention](catlass_dsl/quant_sparse_flash_attention) | [用例](tests/test_quant_sparse_flash_attention.py) |
| Pass 1 · 推理 QSFA Gather（回填） | [mixed_qsfa_gather](catlass_dsl/mixed_qsfa_gather) | [用例](tests/test_mixed_qsfa_gather.py) |
| Pass 2 · 训练前向 SMLA（CSA） | [sparse_flash_mla_csa](catlass_dsl/sparse_flash_mla_csa) | [用例](tests/test_sparse_flash_mla_csa.py) |
| Pass 2 · 训练反向 SMLAG | [sparse_flash_mla_grad](catlass_dsl/sparse_flash_mla_grad) | [用例](tests/test_sparse_flash_mla_grad.py) |
| Pass 2 · 推理 QSMLA（混合量化） | [mixed_quant_sparse_flash_mla](catlass_dsl/mixed_quant_sparse_flash_mla) | [用例](tests/test_mixed_quant_sparse_flash_mla.py) |
