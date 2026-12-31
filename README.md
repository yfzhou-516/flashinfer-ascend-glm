# FlashInfer Ascend · GLM

本仓收录 GLM 的训练与推理算子、设备内核、注册与构建工具、测试和文档。按场景查找 Ascend 950 算子，多个版本共用的实现只保存一份。

| 场景及设备源码 | Python 入口 | 重点算子 |
| --- | --- | --- |
| [common](common) | [flashinfer.common](common/python) | GEMM、GroupGEMM、SwiGLU 量化、MoE、Indexer 稀疏 KL 损失与梯度、TopK、交叉熵 |
| [v5_3_flash](v5_3_flash) | [flashinfer.v5_3_flash](v5_3_flash/python) | C8 量化稀疏注意力、KDA、KPool、mHC |
| [v5_4](v5_4) | [flashinfer.v5_4](v5_4/python) | MXFP8 投影、QLI Prolog、[LI 和 QLI](v5_4/README.md#lightning-indexer)、Attention Epilogue、[Pass 1 和 Pass 2 稀疏注意力](v5_4/README.md#稀疏注意力的训练与推理) |

```python
from flashinfer import common, v5_3_flash, v5_4
from flashinfer.common import training
from flashinfer.v5_3_flash import training as flash_training
```

[5.3 Flash 的稀疏注意力调用与布局](v5_3_flash/README.md) · [A5 构建与验证](docs/A5.md) · [profiling 对照](docs/A5_EXTENSIONS.md) · [源码溯源与校验](docs/A5.md#源码溯源与校验)

各场景的 Python 实现位于本目录下的 `python/`。通用的按需加载与原 `flashinfer.glm_a5` 接口位于 [common/bindings](common/bindings)。`flashinfer/` 提供注册、编译、运行、硬件识别和调优等基础设施。

## 兼容接口

本仓从 [Ascend/flashinfer-ascend 的 `495c59f` 快照](https://gitcode.com/Ascend/flashinfer-ascend/tree/495c59f5cf342d0c223b0b8889f8edafa7f01cad) 起步，目前有 **12 个 Ascend 950 注册算子**。完整的接口、芯片范围和测试见[算子索引](docs/operators/README.md)。

| 命名空间 | 数量 | 功能 |
| --- | ---: | --- |
| `flashinfer.glm_v5` | 12 | MLA/QLI Prolog、Attention Epilogue、Lightning Indexer、MXFP8 QLI、Pass 1（训练 SFA/SFAG、推理 QSFA）、Pass 2（训练 SMLA/SMLAG、推理 QSMLA） |

上述数量只统计 FlashInfer 注册表。外部算子绑定和训练参考实现单独维护。`flashinfer.glm_a5` 兼容原有算子调用。全部 12 个注册算子使用 [v5_4 的 CATLASS DSL 实现](v5_4/catlass_dsl)，保留 `flashinfer.glm_v5` 和 `flashinfer.catlass_dsl.models.glm_v5` 导入路径。

### LI 和 QLI

[LI](docs/operators/models/glm_v5/lightning_indexer.md) 和 MXFP8 QLI 的入口为 `flashinfer.v5_4.lightning_indexer` 和 `flashinfer.v5_4.quant_lightning_indexer`。原 `flashinfer.common` 和 `flashinfer.glm_v5` 下的同名调用保持兼容。QLI 在 A5 上的 DCP 模式返回索引和分数，非 DCP 模式的分数为空张量。详见[QLI 接口与示例](docs/operators/models/glm_v5/quant_lightning_indexer.md)。

## 从源码使用

在仓库根目录运行。建议使用独立的 Python 3.10+ 环境，避免与其他提供 `flashinfer` 导入名的软件包混装。先安装适合当前平台的 PyTorch 和 NumPy。主机检查可使用 CPU 版 PyTorch。若旧版已生成注册表，请先按[构建说明](docs/A5.md#注册表与源码包)备份旧的 `build/generated` 目录。

```bash
python -m pip install "pytest>=8.3.2,<9" ml_dtypes "wheel==0.45.1" "setuptools>=61,<81"
python -m flashinfer.operators generate
python -m flashinfer.operators check
python -m pytest --soc=all -m "not real_compile" -q
python -c "from flashinfer import glm_v5, v5_3_flash; print(glm_v5.__all__, v5_3_flash.__all__)"
```

默认生成源码 wheel，可在 Linux 下执行 `python -m pip wheel . --no-build-isolation --no-deps`。Windows 主机验证若遇到路径过长，可在仓库根目录执行 `python setup.py bdist_wheel --bdist-dir b`。

## 在昇腾设备上运行

准备匹配芯片的 Linux、CANN、PyTorch、torch_npu 和 C++ 工具链。PyTorch 2.14 的 ATen 头文件要求 C++20。注册算子在 Ascend 950 上按需编译，需要 `ascend-catlass==2.3.0`。

```bash
python -m pip install "ascend-catlass==2.3.0"
python -m flashinfer.aclnn.build --output-dir "$PWD/build/adapter"
export FLASHINFER_ACLNN_ADAPTER_PATH="$PWD/build/adapter"
python -m pytest --soc=A5 -m real_compile -q -ra v5_4/tests
```

[5.3 Flash 的 KDA](v5_3_flash/README.md#kda) 使用 FLA-NPU，支持 C32 融合预填充、C64 训练前反向和递归解码。上面的命令覆盖 5.4 的 12 个注册算子。通用算子、5.3 Flash 和外部扩展的依赖及分组运行命令见[真机测试说明](tests/README.md)。检查测试汇总中的跳过项，只有实际执行的用例才能验证设备结果。

CATLASS 子模块固定到 `599d727990147bcfe8ebacc7ef01c849acc389d5`。保留上游[许可证](LICENSE)和[第三方声明](THIRD_PARTY_NOTICES.md)。
