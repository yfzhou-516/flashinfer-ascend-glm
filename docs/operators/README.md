# GLM 算子索引

[通用](../../common) · [5.3 Flash 量化稀疏注意力等](../../v5_3_flash) · [5.4](../../v5_4)

[A5 扩展入口及 profiling 对照](../A5_EXTENSIONS.md)包括 GEMM、分组矩阵乘、通用 TopK、训练 Indexer 和交叉熵。

A5 训练、推理和外部后端另见 [A5 接口与来源](../A5.md)。以下为注册表条目。接口位于 `flashinfer.glm_v5`。A5 的 KDA 算子见 [5.3 Flash](../../v5_3_flash)。点击算子名称可查看参数、张量布局、实现与测试。

| 算子 | SoC | 说明 |
| --- | --- | --- |
| [`mla_prolog_opt`](models/glm_v5/mla_prolog_opt.md) | A5 | MXFP8 MLA 前处理与分页 KV 写回 |
| [`qli_prolog`](models/glm_v5/qli_prolog.md) | A5 | MXFP8 索引前处理与 K、Scale 缓存写回 |
| [`atten_epilogue`](models/glm_v5/atten_epilogue.md) | A5 | W_UV、量化与 W_O |
| [`lightning_indexer`](models/glm_v5/lightning_indexer.md) | A5 | GLM 5.4 LI，稀疏注意力全可见 / 右对齐因果 TopK 索引打分 |
| [`quant_lightning_indexer`](models/glm_v5/quant_lightning_indexer.md) | A5 | GLM 5.4 QLI，MXFP8 分页量化索引，支持 DCP 和非 DCP 模式，返回 Top-2048 索引 |
| [`sparse_flash_attention`](models/glm_v5/sparse_flash_attention.md) | A5 | Pass 1 · 训练前向 SFA，支持 16K 连续 KV 和分页 KV |
| [`sparse_flash_mla_csa`](models/glm_v5/sparse_flash_mla_csa.md) | A5 | Pass 2 · 训练前向 SMLA，双 KV 稀疏 MLA 与独立 RoPE，支持 BSND 和 TND |
| [`quant_sparse_flash_attention`](models/glm_v5/quant_sparse_flash_attention.md) | A5 | Pass 1 · 推理 QSFA，单路分页 FP8 稀疏注意力，支持变长 Query、逐行 Top-K 长度和逐头 sink |
| [`mixed_qsfa_gather`](models/glm_v5/mixed_qsfa_gather.md) | A5 | Pass 1 · 推理 QSFA Gather，Host 池 compact plan 回填与 656 字节 FP8 稀疏注意力的融合算子 |
| [`mixed_quant_sparse_flash_mla`](models/glm_v5/mixed_quant_sparse_flash_mla.md) | A5 | Pass 2 · 推理 QSMLA，双路分页稀疏 MLA：FP8 `catlass_dsl`，支持变长 Query、128-token 滑窗与稀疏 KV 共享 softmax |
| [`sparse_flash_attention_grad`](models/glm_v5/sparse_flash_attention_grad.md) | A5 | Pass 1 · 训练反向 SFAG，BSND 布局，计算 Q、K、V 和可选的 RoPE 梯度 |
| [`sparse_flash_mla_grad`](models/glm_v5/sparse_flash_mla_grad.md) | A5 | Pass 2 · 训练反向 SMLAG，BSND 双路 MLA 反向，结合 128-token 滑窗与因果稀疏注意力 |

## 公共入口约定

模型算子只在各自的模型命名空间中导出。自动生成的入口支持以下关键字参数。手写入口的参数以对应文档和实际函数签名为准。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `out` | `None` | 不传则由框架分配输出。传入时改调 `_out` 变体写进调用方的缓冲，须按该页 `输出说明` 的顺序给齐每个输出；只有一个输出时可以直接给一个 Tensor |
| `backend` | `None` | 指定后端，接受字符串或 `Backend` 枚举；不传按运行时规则选择 |
| `kernel_id` | `None` | 指定具体 kernel，取值见该页 `实现` 表 |
